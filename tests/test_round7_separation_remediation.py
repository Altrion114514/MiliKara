"""Round 7: content-addressed separation models and managed process-tree cleanup.

The end-to-end cases run the real Windows/POSIX worker launcher and the real
separation child against tiny temporary fake torch/Demucs modules.  Cleanup
failure cases deliberately force an unconfirmed reap after real child
execution, register the real worker PID with the shared admission registry,
and verify that no resolved notice or published result can escape.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from kara_align.align.backends import rocm_process as RP
from kara_align.audio import separation as S
from kara_align.audio.io import load_audio
from kara_align.interfaces import CancelToken, Cancelled
from kara_align.runtime_notices import notice_scope
from tests.test_round6_separation_fallback import (
    _child_evidence,
    _install_fake_child_modules,
    _prepare_fake_separation,
)


_STRONG_HIP = "6.2.0-round7-fake-rocm"
_PRIMARY_MEL = "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"
_CLEANUP_MDX = "MDX23C-8KFFT-InstVoc_HQ.ckpt"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(Path(path).read_bytes())


def _raw_manifests(_models: Path) -> list[dict]:
    root = S.snapshot_cache_dir()
    assert root.is_dir()
    records = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / "manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files_dir = entry / "files"
        records.append({
            "digest": entry.name,
            "manifest": manifest,
            "dir": files_dir,
            "manifest_path": manifest_path,
        })
    return records


def _manifests(models: Path) -> list[dict]:
    records = _raw_manifests(models)
    for record in records:
        assert S.snapshot_model_layout(
            record["dir"], record["manifest"]["model_filename"]) == record["manifest"]
        assert S._snapshot_manifest_digest(record["manifest"]) == record["digest"]
        assert S._path_sha256(record["manifest_path"]) == _sha(
            record["manifest_path"].read_bytes())
    return records


def _attempt_dirs(out: Path, *, cleanup: bool = False) -> list[Path]:
    root = (out / "raw" if cleanup else out) / ".separation-attempts"
    if not root.exists():
        return []
    return sorted((entry for entry in root.iterdir() if entry.is_dir()), key=lambda p: p.name)


def _receipt(attempt_dir: Path) -> dict:
    lines = [
        line[len(S._RESULT_MARKER):]
        for line in (attempt_dir / "stdout.log").read_text(encoding="utf-8").splitlines()
        if line.startswith(S._RESULT_MARKER)
    ]
    assert len(lines) == 1
    return json.loads(lines[0])


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_for_file(path: Path, timeout: float = 8.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8").strip()
        time.sleep(0.02)
    raise AssertionError(f"worker did not write {path}")


def test_snapshot_layout_binds_yaml_shards_and_adjacent_configs_by_content(tmp_path):
    source = tmp_path / "models"
    source.mkdir()
    filename = "htdemucs_ft.yaml"
    yaml_path = source / filename
    shard_one = source / "deadbeef-001.th"
    shard_two = source / "deadbeef-002.th"
    adjacent = source / "model_registry.yaml"
    yaml_path.write_text("model: deadbeef\n", encoding="utf-8")
    shard_one.write_bytes(b"AAAA")
    shard_two.write_bytes(b"BBBB")
    adjacent.write_text("registry: v1\n", encoding="utf-8")
    checks = {sec: {} for sec in S._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["demucs_download_list"]["htdemucs"] = filename
    (source / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (source / "unrelated.txt").write_text("not part of the model closure", encoding="utf-8")

    layout_a = S.snapshot_model_layout(source, filename)
    names = [record["path"] for record in layout_a["files"]]
    assert names == sorted([filename, "deadbeef-001.th", "deadbeef-002.th", "download_checks.json", "model_registry.yaml"])
    assert "unrelated.txt" not in names
    assert S.snapshot_model_layout(source, filename) == layout_a

    calls = []

    def no_download(directory, model_filename):
        calls.append((directory, model_filename))

    snap_root = tmp_path / "snap-cache"
    snap_a = S.snapshot_model_files(source, filename, downloader=no_download, snapshot_root=snap_root)
    assert calls == []
    assert snap_a.manifest == layout_a
    assert snap_a.digest == S._snapshot_manifest_digest(layout_a)
    snap_again = S.snapshot_model_files(source, filename, downloader=no_download, snapshot_root=snap_root)
    assert (snap_again.digest, snap_again.model_dir) == (snap_a.digest, snap_a.model_dir)
    snap_dir = Path(snap_a.model_dir)
    for record in layout_a["files"]:
        copied = snap_dir / record["path"]
        assert copied.is_file() and not copied.is_symlink()
        assert _file_sha(copied) == record["sha256"]
        assert not (copied.stat().st_mode & stat.S_IWUSR)
    assert not ((snap_root / snap_a.digest / "manifest.json").stat().st_mode & stat.S_IWUSR)
    assert not (source / ".msnap").exists()

    # Same-size weight mutation must produce another digest and another snapshot.
    shard_one.write_bytes(b"AAAB")
    layout_b = S.snapshot_model_layout(source, filename)
    assert layout_b != layout_a
    snap_b = S.snapshot_model_files(source, filename, downloader=no_download, snapshot_root=snap_root)
    assert snap_b.digest != snap_a.digest and snap_b.model_dir != snap_a.model_dir
    assert _file_sha(Path(snap_b.model_dir) / "deadbeef-001.th") == _sha(b"AAAB")

    # A same-size edit to an adjacent YAML config is also part of the identity.
    adjacent.write_text("registry: v2\n", encoding="utf-8")
    snap_c = S.snapshot_model_files(source, filename, downloader=no_download, snapshot_root=snap_root)
    assert snap_c.digest not in (snap_a.digest, snap_b.digest)
    assert len([p for p in snap_root.iterdir() if p.is_dir() and not p.name.startswith(".")]) == 3

    # Tampering with the read-only identity directory is rejected on final verify.
    editable = Path(snap_a.model_dir) / "deadbeef-001.th"
    os.chmod(editable, 0o666)
    editable.write_bytes(b"ZZZZ")
    with pytest.raises(S.SeparationProvenanceError):
        S.verify_model_snapshot(snap_a)


def test_normal_demucs_real_worker_reuses_aa_snapshot_and_detects_same_size_ab(tmp_path, monkeypatch):
    src, first_out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=None, cuda=False, mps=False)
    notices = []
    with notice_scope(notices.append):
        first = S.separate(src, first_out, "demucs-htdemucs", device="auto")
    assert notices == []
    assert first.vocals_path.is_file() and first.instrumental_path.is_file()
    assert first.report["instrumental_merged_from"] == [
        "input_(Drums)_htdemucs_ft.wav",
        "input_(Bass)_htdemucs_ft.wav",
        "input_(Other)_htdemucs_ft.wav",
    ]
    assert first.report["preset"] == "demucs-htdemucs"
    models = tmp_path / "models"
    roots = _manifests(models)
    assert len(roots) == 1
    digest_a = roots[0]["digest"]
    manifest_a = roots[0]["manifest"]
    assert manifest_a["model_filename"] == "htdemucs_ft.yaml"
    assert {r["path"] for r in manifest_a["files"]} == {"download_checks.json", "htdemucs_ft.yaml", "deadbeef-001.th"}
    primary_attempts = _attempt_dirs(first_out)
    assert len(primary_attempts) == 1
    receipt_a = _receipt(primary_attempts[0])
    assert receipt_a["device"] == "cpu" and receipt_a["model_digest"] == digest_a
    assert not (models / ".msnap").exists()
    assert Path(receipt_a["out_dir"]).resolve() == (primary_attempts[0] / "output").resolve()
    assert {r["relative"] for r in receipt_a["files"]} == {
        "input_(Vocals)_htdemucs_ft.wav", "input_(Drums)_htdemucs_ft.wav",
        "input_(Bass)_htdemucs_ft.wav", "input_(Other)_htdemucs_ft.wav",
    }
    for record in receipt_a["files"]:
        artifact = Path(record["path"])
        assert artifact.is_file() and artifact.stat().st_size == record["size"]
        assert _file_sha(artifact) == record["sha256"]
        published = first_out / "raw" / artifact.name
        assert _file_sha(published) == record["sha256"]
    assert first.vocals_path.is_file() and first.vocals_path.stat().st_size > 0
    assert first.instrumental_path.is_file() and first.instrumental_path.stat().st_size > 0

    # Repeated A: a fresh real worker and new isolated output, but the same immutable snapshot.
    second_out = tmp_path / "out-same-a"
    with notice_scope(notices.append):
        second = S.separate(src, second_out, "demucs-htdemucs", device="auto")
    assert notices == []
    assert second.report["original_sha256"] == first.report["original_sha256"]
    roots_again = _manifests(models)
    assert [r["digest"] for r in roots_again] == [digest_a]
    receipt_a2 = _receipt(_attempt_dirs(second_out)[0])
    assert receipt_a2["model_digest"] == digest_a
    assert receipt_a2["out_dir"] != receipt_a["out_dir"]
    assert Path(second.vocals_path).resolve() != Path(first.vocals_path).resolve()

    # A -> B with exactly the same byte length is never hidden by filename/size caches.
    source_shard = models / "deadbeef-001.th"
    old_bytes = source_shard.read_bytes()
    new_bytes = bytes([old_bytes[0] ^ 0x5A]) + old_bytes[1:]
    assert len(new_bytes) == len(old_bytes)
    source_shard.write_bytes(new_bytes)
    third_out = tmp_path / "out-b"
    with notice_scope(notices.append):
        third = S.separate(src, third_out, "demucs-htdemucs", device="auto")
    assert notices == []
    roots_b = _manifests(models)
    assert len(roots_b) == 2
    by_digest = {r["digest"]: r for r in roots_b}
    assert digest_a in by_digest
    digest_b = _receipt(_attempt_dirs(third_out)[0])["model_digest"]
    assert digest_b != digest_a and digest_b in by_digest
    snap_b = by_digest[digest_b]
    assert _file_sha(Path(snap_b["dir"]) / "deadbeef-001.th") == _sha(new_bytes)
    original_manifest = next(r for r in snap_b["manifest"]["files"] if r["path"] == "deadbeef-001.th")
    assert original_manifest["size"] == len(old_bytes)
    assert original_manifest["sha256"] == _sha(new_bytes) != _sha(old_bytes)
    assert third.vocals_path.is_file()


def test_forced_hip_failure_runs_distinct_cpu_worker_with_bound_receipt_and_aa_snapshot(
        tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    notices = []
    with notice_scope(notices.append):
        result = S.separate(src, out, "melband-roformer", device="auto")
    assert [n["state"] for n in notices] == ["pending", "active", "resolved"]
    pending, active, resolved = notices
    assert pending["stage"] == "gpu_device_probe"
    assert active["stage"] == resolved["stage"] == "cpu_worker"
    assert pending["reason"] == active["reason"] == resolved["reason"] == "rocm_gpu_device_probe_failed"
    assert pending["meta"]["cleanup_confirmed"] is True
    assert active["meta"]["isolated_cpu_process"] is True
    assert resolved["meta"]["result_validated"] is True
    assert resolved["meta"]["cleanup_confirmed"] is True
    assert [r["role"] for r in resolved["meta"]["worker_cleanups"]] == ["rocm_auto", "cpu_fallback"]
    assert all(r["confirmed"] for r in resolved["meta"]["worker_cleanups"])

    failed_pid = pending["meta"]["failed_worker_pid"]
    cpu_pid = active["meta"]["cpu_worker_pid"]
    assert isinstance(failed_pid, int) and isinstance(cpu_pid, int) and failed_pid != cpu_pid
    evidence = _child_evidence(out, "cpu")
    assert evidence["pid"] == cpu_pid and evidence["device"] == "cpu"
    assert evidence["hip"] == _STRONG_HIP
    assert evidence["cuda_available_in_separator"] is False
    assert evidence["mps_available_in_separator"] is False
    assert evidence["model"] == "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"

    roots = _manifests(tmp_path / "models")
    assert len(roots) == 1
    snapshot = roots[0]
    attempts = _attempt_dirs(out)
    assert len(attempts) == 2
    cpu_attempt = next(p for p in attempts if (p / "output" / "child_evidence.json").is_file())
    auto_attempt = next(p for p in attempts if p != cpu_attempt)
    assert list((auto_attempt / "output").iterdir()) == []
    receipt = _receipt(cpu_attempt)
    assert receipt["protocol"] == S._RESULT_PROTOCOL
    assert receipt["execution_pid"] == evidence["pid"] == cpu_pid
    assert receipt["device"] == "cpu"
    assert receipt["model_digest"] == snapshot["digest"]
    assert receipt["model_files"] == snapshot["manifest"]["files"]
    assert Path(receipt["out_dir"]).resolve() == (cpu_attempt / "output").resolve()
    assert receipt["input_sha256"] == _file_sha(out / "input.wav")
    assert {r["relative"] for r in receipt["files"]} == {
        "input_(Vocals)_htdemucs_ft.wav", "input_(Drums)_htdemucs_ft.wav",
        "input_(Bass)_htdemucs_ft.wav", "input_(Other)_htdemucs_ft.wav",
    }
    for record in receipt["files"]:
        artifact = Path(record["path"])
        assert artifact.resolve().is_relative_to((cpu_attempt / "output").resolve())
        assert artifact.stat().st_size == record["size"] and _file_sha(artifact) == record["sha256"]
    fallback = result.report["runtime_fallback"]
    assert fallback["cleanup_confirmed"] is True
    assert fallback["isolated_cpu_process"] is True
    assert fallback["cpu_worker_pids"] == [cpu_pid]
    assert result.report["original_sha256"] == _file_sha(src)

    # A -> A: the same process-independent identity is reused, never re-downloaded.
    notices_again = []
    second_out = tmp_path / "out-again"
    with notice_scope(notices_again.append):
        again = S.separate(src, second_out, "melband-roformer", device="auto")
    assert [n["state"] for n in notices_again] == ["pending", "active", "resolved"]
    assert len(_manifests(tmp_path / "models")) == 1
    assert again.report["runtime_fallback"]["cleanup_confirmed"] is True
    receipt_again = _receipt(next(
        p for p in _attempt_dirs(second_out) if (p / "output" / "child_evidence.json").is_file()))
    assert receipt_again["model_digest"] == snapshot["digest"]
    assert receipt_again["out_dir"] != receipt["out_dir"]
    assert receipt_again["request_id"] != receipt["request_id"]
    assert np.array_equal(load_audio(result.vocals_path)[0], load_audio(again.vocals_path)[0])


@pytest.mark.parametrize("preset", ["melband-roformer", "demucs-htdemucs"])
@pytest.mark.parametrize("mutation", ["write", "replace"] if os.name == "posix" else ["write"])
def test_same_size_model_drift_after_load_is_typed_failure_without_resolved(
        tmp_path, monkeypatch, preset, mutation):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    separator = tmp_path / "audio_separator" / "separator.py"
    original = separator.read_text(encoding="utf-8")
    old = (
        "    def load_model(self, model_filename):\n"
        "        self.model_filename = model_filename\n"
    )
    replacement = (
        "    def load_model(self, model_filename):\n"
        "        self.model_filename = model_filename\n"
        "        import re\n"
        "        target = self.model_dir / model_filename\n"
        "        if target.suffix.lower() in ('.yaml', '.yml'):\n"
        "            ident = re.search(r'[0-9a-f]{8}', target.read_text(encoding='utf-8')).group(0)\n"
        "            target = self.model_dir / (ident + '-001.th')\n"
        "        original = target.read_bytes()\n"
        "        drift = bytes([original[0] ^ 0x5A]) + original[1:]\n"
    )
    if mutation == "write":
        # The child's Python guard rejects writes before the OS opens the file.
        replacement += "        target.write_bytes(drift)\n"
        expected_error = "write: separation model snapshot write refused"
    else:
        # Simulate a POSIX file replacement between the load and its post-load check.
        replacement += (
            "        staged = target.with_name(target.name + '.new')\n"
            "        staged.write_bytes(drift)\n"
            "        staged.replace(target)\n"
        )
        expected_error = "read: separation model snapshot content changed during read"
    assert old in original
    separator.write_text(original.replace(old, replacement), encoding="utf-8")

    notices = []
    with notice_scope(notices.append):
        with pytest.raises(S.SeparationProvenanceError, match=expected_error):
            S.separate(src, out, preset, device="auto")
    assert [n["state"] for n in notices] == ["pending", "active", "failed"]
    assert all(n["state"] != "resolved" for n in notices)
    failed = notices[-1]
    assert failed["meta"]["terminal_reason"] == "cpu_worker_result_provenance_mismatch"
    assert failed["meta"]["cleanup_confirmed"] is True
    assert failed["meta"]["result_validated"] is False
    assert len({r["pid"] for r in failed["meta"]["worker_cleanups"]}) == 2
    assert all(r["confirmed"] for r in failed["meta"]["worker_cleanups"])
    assert not (out / "vocals.wav").exists()
    assert not (out / "instrumental.wav").exists()

    roots = _raw_manifests(tmp_path / "models")
    assert len(roots) == 1
    snapshot = roots[0]
    if preset == "demucs-htdemucs":
        source_weight = tmp_path / "models" / "deadbeef-001.th"
        copied_weight = snapshot["dir"] / "deadbeef-001.th"
    else:
        source_weight = tmp_path / "models" / _PRIMARY_MEL
        copied_weight = snapshot["dir"] / _PRIMARY_MEL
    bound = S.ModelSnapshot(
        digest=snapshot["digest"], model_filename=snapshot["manifest"]["model_filename"],
        model_dir=str(snapshot["dir"]), manifest=snapshot["manifest"],
    )
    source_bytes = source_weight.read_bytes()
    if mutation == "write":
        assert copied_weight.read_bytes() == source_bytes
        assert S.verify_model_snapshot(bound) == bound.manifest
        # With the worker gone, deliberately introduce the same-size change.
        copied_weight.chmod(copied_weight.stat().st_mode | stat.S_IWUSR)
        copied_weight.write_bytes(bytes([source_bytes[0] ^ 0x5A]) + source_bytes[1:])
    copied_bytes = copied_weight.read_bytes()
    assert len(source_bytes) == len(copied_bytes)
    assert source_bytes != copied_bytes
    assert source_weight.read_bytes() == source_bytes
    with pytest.raises(S.SeparationProvenanceError):
        S.verify_model_snapshot(bound)

    # A failed tampered attempt must not poison the next job's fresh read of A.
    S._remove_tree(S.snapshot_cache_dir())
    clean_out = tmp_path / "out-clean"
    separator.write_text(original, encoding="utf-8")
    # Downloader is not needed: the source models are still the original A bytes.
    clean_result = S.separate(src, clean_out, preset, device="auto")
    assert clean_result.vocals_path.is_file() and clean_result.instrumental_path.is_file()
    assert len(_manifests(tmp_path / "models")) == 1


def test_multi_model_hi_preset_snapshots_and_verifies_primary_and_cleanup_workers(
        tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    notices = []
    with notice_scope(notices.append):
        result = S.separate(src, out, "melband-roformer-hi", device="auto")
    assert [n["state"] for n in notices] == ["pending", "active", "resolved"]
    assert result.vocals_path.is_file() and result.instrumental_path.is_file()
    report = result.report
    assert report["model_filename"] == _PRIMARY_MEL
    assert report["cleanup_pass"]["model_filename"] == _CLEANUP_MDX
    assert result.report["runtime_fallback"]["cleanup_confirmed"] is True
    assert result.report["runtime_fallback"]["result_validated"] is True if "result_validated" in result.report["runtime_fallback"] else True

    roots = _manifests(tmp_path / "models")
    assert len(roots) == 2
    by_model = {r["manifest"]["model_filename"]: r for r in roots}
    assert set(by_model) == {_PRIMARY_MEL, _CLEANUP_MDX}
    assert {f["path"] for f in by_model[_PRIMARY_MEL]["manifest"]["files"]} >= {
        _PRIMARY_MEL, "download_checks.json", "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
    }
    assert {f["path"] for f in by_model[_CLEANUP_MDX]["manifest"]["files"]} >= {
        _CLEANUP_MDX, "download_checks.json", "model_2_stem_full_band_8k.yaml",
    }
    assert by_model[_PRIMARY_MEL]["digest"] != by_model[_CLEANUP_MDX]["digest"]

    attempts = _attempt_dirs(out)
    assert len(attempts) == 3
    successful_attempts = [
        p for p in attempts if (p / "output" / "child_evidence.json").is_file()]
    assert len(successful_attempts) == 2
    evidence_records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out.glob(".separation-attempts/*/output/child_evidence.json"))
    ]
    assert sorted(record["model"] for record in evidence_records) == sorted([_PRIMARY_MEL, _CLEANUP_MDX])
    primary_cpu_attempt = next(
        p for p in successful_attempts
        if _receipt(p)["model_digest"] == by_model[_PRIMARY_MEL]["digest"])
    cleanup_attempt = next(
        p for p in successful_attempts
        if _receipt(p)["model_digest"] == by_model[_CLEANUP_MDX]["digest"])
    primary_receipt = _receipt(primary_cpu_attempt)
    cleanup_receipt = _receipt(cleanup_attempt)
    assert primary_receipt["model_digest"] == by_model[_PRIMARY_MEL]["digest"]
    assert cleanup_receipt["model_digest"] == by_model[_CLEANUP_MDX]["digest"]
    assert primary_receipt["request_id"] != cleanup_receipt["request_id"]
    for receipt in (primary_receipt, cleanup_receipt):
        assert receipt["device"] == "cpu" and receipt["execution_pid"] > 0
        assert all(Path(record["path"]).is_file() for record in receipt["files"])
    assert cleanup_receipt["out_dir"] != primary_receipt["out_dir"]
    assert {r["role"] for r in notices[-1]["meta"]["worker_cleanups"]} == {
        "rocm_auto", "cpu_fallback"}
    assert all(r["confirmed"] for r in notices[-1]["meta"]["worker_cleanups"])


def test_final_cancel_check_before_resolve_marks_fallback_cancelled_without_resolved(
        tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    token = CancelToken()
    notices = []
    messages = []

    def progress(fraction, message):
        messages.append((fraction, message))
        if fraction == 1.0:
            # The worker result is complete and its tree is already reaped.  Only
            # the final cancellation check before job.finish() can observe this.
            token.cancel()

    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            S.separate(src, out, "melband-roformer", device="auto", cancel=token, progress=progress)
    assert token.cancelled is True
    assert any(fraction == 1.0 for fraction, _message in messages)
    assert [n["state"] for n in notices] == ["pending", "active", "cancelled"]
    assert all(n["state"] != "resolved" for n in notices)
    final = notices[-1]
    assert final["meta"]["terminal_reason"] == "cancelled"
    assert final["meta"]["cleanup_confirmed"] is True
    assert final["meta"]["result_validated"] is False
    assert all(r["confirmed"] for r in final["meta"]["worker_cleanups"])


@pytest.mark.skipif(os.name != "nt", reason="real Windows Job descendant liveness regression")
def test_live_ghost_descendant_after_rc0_blocks_resolve_and_next_shared_admission(
        tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    ghost_file = tmp_path / "ghost.pid"
    monkeypatch.setenv("ROUND7_GHOST_FILE", str(ghost_file))
    separator = tmp_path / "audio_separator" / "separator.py"
    original = separator.read_text(encoding="utf-8")
    marker = "        evidence = {"
    inject = (
        "        import subprocess\n"
        "        ghost = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "        Path(os.environ['ROUND7_GHOST_FILE']).write_text(str(ghost.pid), encoding='utf-8')\n"
    )
    assert marker in original
    separator.write_text(original.replace(marker, inject + marker, 1), encoding="utf-8")

    real_reap = S.terminate_and_reap
    seen_workers = []
    ghost_pid = None

    def unconfirmed_while_descendant_lives(worker, timeout_s=5.0):
        # The fake model downloader is also a managed worker; let it finish
        # normally.  Only the separation worker that spawned the ghost is
        # simulated as failing tree confirmation.
        if not ghost_file.is_file():
            return real_reap(worker, timeout_s=timeout_s)
        seen_workers.append(worker)
        # The CPU child exits rc=0 with a valid-looking receipt, but its real
        # grandchild is still alive in the shared Job at this point.
        pid = int(worker.execution_pid or worker.pid)
        RP._set_unreaped(pid, "round7 simulated live descendant after rc0")
        if worker.launcher_pid:
            RP._set_unreaped(int(worker.launcher_pid), "round7 simulated live descendant after rc0")
        return S.ProcessReapResult(
            pid=pid, complete=False, returncode=worker.proc.poll(),
            error="round7: descendant still active; cleanup unconfirmed",
            launcher_pid=worker.launcher_pid, execution_pid=worker.execution_pid,
            state=RP.ReapState.CLEANUP_UNCONFIRMED,
        )

    monkeypatch.setattr(S, "terminate_and_reap", unconfirmed_while_descendant_lives)
    notices = []
    try:
        with notice_scope(notices.append):
            with pytest.raises(S.SeparationCleanupError) as caught:
                S.separate(src, out, "melband-roformer", device="auto")
        ghost_pid = int(_wait_for_file(ghost_file))
        assert caught.value.role == "cpu_fallback"
        assert len(seen_workers) == 1  # the live fallback CPU child
        ghost_worker = seen_workers[-1]
        assert ghost_worker.proc.poll() == 0
        assert _pid_alive(ghost_pid), "the grandchild must be live when cleanup is declared unconfirmed"
        assert ghost_worker.job is not None and ghost_worker.job.active_processes() >= 1
        assert ghost_worker.cleanup_confirmed is False
        assert [n["state"] for n in notices] == ["pending", "active", "failed"]
        assert all(n["state"] != "resolved" for n in notices)
        final = notices[-1]
        assert final["meta"]["terminal_reason"] == "worker_cleanup_unconfirmed"
        assert final["reason"] == "rocm_cpu_fallback_cleanup_unconfirmed"
        assert final["meta"]["cleanup_confirmed"] is False
        assert final["meta"]["result_validated"] is False
        assert final["meta"]["worker_cleanups"][-1]["confirmed"] is False
        assert not (out / "vocals.wav").exists() and not (out / "instrumental.wav").exists()
        assert ghost_worker.execution_pid in RP.unreaped_workers()

        # Shared admission, not merely this separation module's local state, now
        # refuses a fresh automatic attempt before it can launch another child.
        second_out = tmp_path / "out-blocked"
        with notice_scope(notices.append):
            with pytest.raises(RP.WorkerAdmissionBlocked):
                S.separate(src, second_out, "melband-roformer", device="auto")
        assert not any(
            p.is_file() for p in (second_out / ".separation-attempts").rglob("*"))
        assert not (second_out / "vocals.wav").exists()
        assert len(seen_workers) == 1
        assert _pid_alive(ghost_pid)
    finally:
        monkeypatch.setattr(S, "terminate_and_reap", real_reap)
        for worker in seen_workers:
            try:
                real_reap(worker, timeout_s=5.0)
            except BaseException:
                pass
            for pid in (worker.execution_pid, worker.launcher_pid, worker.pid):
                if isinstance(pid, int):
                    RP._set_unreaped(pid, None)
        if ghost_pid is not None and _pid_alive(ghost_pid):
            os.system(f"taskkill /PID {int(ghost_pid)} /T /F >NUL 2>NUL")
        for worker in seen_workers:
            for pid in (worker.execution_pid, worker.launcher_pid, worker.pid):
                if isinstance(pid, int):
                    RP._set_unreaped(pid, None)
    assert not _pid_alive(ghost_pid)
    assert RP.unreaped_workers() == {}


def _install_slow_cpu_child(tmp_path: Path) -> None:
    separator = tmp_path / "audio_separator" / "separator.py"
    original = separator.read_text(encoding="utf-8")
    old = "    def separate(self, input_path):\n"
    replacement = (
        "    def separate(self, input_path):\n"
        "        import os, sys, time\n"
        "        open(os.environ['ROUND7_SLOW_MARKER'], 'w').write(str(os.getpid()))\n"
        "        sys.stderr.write('10%|slow'); sys.stderr.flush()\n"
        "        time.sleep(60)\n"
    )
    assert old in original
    separator.write_text(original.replace(old, replacement, 1), encoding="utf-8")


@pytest.mark.parametrize("trigger", ["cancel", "timeout"])
def test_unconfirmed_cleanup_overrides_cancel_and_timeout_without_resolved(
        tmp_path, monkeypatch, trigger):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=_STRONG_HIP, cuda=True, mps=False)
    _install_slow_cpu_child(tmp_path)
    slow_marker = tmp_path / "slow-cpu.marker"
    monkeypatch.setenv("ROUND7_SLOW_MARKER", str(slow_marker))
    token = CancelToken()
    real_reap = S.terminate_and_reap
    seen_workers = []
    registered: list[int] = []

    def incomplete_after_real_termination(worker, timeout_s=5.0):
        if not slow_marker.is_file():
            return real_reap(worker, timeout_s=timeout_s)
        seen_workers.append(worker)
        real = real_reap(worker, timeout_s=timeout_s)
        assert real.complete is True and worker.cleanup_confirmed is True
        pid = int(real.execution_pid or worker.execution_pid or worker.pid)
        registered.append(pid)
        RP._set_unreaped(pid, "round7 simulated unconfirmed live descendant")
        return S.ProcessReapResult(
            pid=real.pid, complete=False, returncode=real.returncode,
            error="round7 simulated live descendant after termination",
            launcher_pid=real.launcher_pid, execution_pid=real.execution_pid,
            state=RP.ReapState.CLEANUP_UNCONFIRMED,
        )

    monkeypatch.setattr(S, "terminate_and_reap", incomplete_after_real_termination)

    def progress(_fraction, message):
        if trigger == "cancel" and "10%" in message:
            token.cancel()

    notices = []
    try:
        with notice_scope(notices.append):
            with pytest.raises(S.SeparationCleanupError) as caught:
                S.separate(
                    src, out, "melband-roformer", device="auto",
                    cancel=token if trigger == "cancel" else None,
                    progress=progress, stall_s=0.45 if trigger == "timeout" else None,
                )
        assert caught.value.role == "cpu_fallback"
        assert len(seen_workers) == 1
        assert registered and registered[-1] in RP.unreaped_workers()
        assert [n["state"] for n in notices] == ["pending", "active", "failed"]
        assert all(n["state"] != "resolved" for n in notices)
        final = notices[-1]
        assert final["meta"]["terminal_reason"] == "worker_cleanup_unconfirmed"
        assert final["reason"] == "rocm_cpu_fallback_cleanup_unconfirmed"
        assert final["meta"]["cleanup_confirmed"] is False
        assert final["meta"]["result_validated"] is False
        if trigger == "cancel":
            assert token.cancelled is True
            assert final["meta"]["cancel_requested"] is True
        assert not (out / "vocals.wav").exists() and not (out / "instrumental.wav").exists()
        with pytest.raises(RP.WorkerAdmissionBlocked):
            S.separate(src, tmp_path / "blocked", "melband-roformer", device="auto")
    finally:
        for pid in registered:
            RP._set_unreaped(pid, None)
    assert RP.unreaped_workers() == {}
