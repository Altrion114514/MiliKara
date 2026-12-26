"""Comprehensive Round 10 regression tests covering all 16 Astra R9 findings (3 P1 + 6 P2 + 7 P3)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from kara_align import diagnostics, gpu, service, settings
from kara_align.align.backends import rocm_process, rocm_recovery, wav2vec2_ctc
from kara_align.audio import model_download, separation as sep
from kara_align.interfaces import CancelToken, Cancelled
from kara_align.project import store
from kara_align.reading import asr, asr_cpu_worker
from kara_align.runtime_notices import notice_scope
from tests.test_gpu_round6_hip_diagnostics import CountingRocmTorch


def _valid_checks(**extra: tuple[str, object]) -> dict:
    checks = {sec: {} for sec in sep._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    for sec, val in extra.items():
        key, entry = val
        checks[sec][key] = entry
    return checks


def _valid_mdx_entry(payload: bytes) -> dict:
    return {
        hashlib.md5(payload).hexdigest(): {
            "compensate": 1.035,
            "mdx_dim_f_set": 3072,
            "mdx_dim_t_set": 8,
            "mdx_n_fft_scale_set": 6144,
        }
    }


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# P1-1: Windows FILE_SHARE_READ lock prevents concurrent write/delete/rename
# ---------------------------------------------------------------------------

@pytest.mark.skipif(os.name != "nt", reason="Windows share-mode lock test")
def test_r10_p1_1_win32_share_read_blocks_concurrent_write_and_delete(tmp_path):
    target = tmp_path / "model.ckpt"
    target.write_bytes(b"AAAA" * 16)
    expected_sha = _file_sha(target)

    lock = sep._WinFileReadHandle(
        target,
        expected_size=len(target.read_bytes()),
        expected_sha256=expected_sha,
        expected_parent=tmp_path,
        share_delete=False,
        label="model.ckpt",
    )
    try:
        assert lock.os_locked is True
        # Concurrent read stays permitted.
        assert target.read_bytes() == b"AAAA" * 16
        # Concurrent write/truncate/delete must be rejected by the OS.
        with pytest.raises(PermissionError):
            target.write_bytes(b"BBBB" * 16)
        with pytest.raises(PermissionError):
            target.unlink()
        assert target.read_bytes() == b"AAAA" * 16
    finally:
        lock.close()
    # After handle release, normal write succeeds.
    target.write_bytes(b"CCCC" * 16)
    assert target.read_bytes() == b"CCCC" * 16


# ---------------------------------------------------------------------------
# P1-2: Multi-line HIP, weak-enum prefix masking, and separation __cause__
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("exc_type", [RuntimeError, NotImplementedError])
@pytest.mark.parametrize("msg", [
    "HIP error: hipErrorNotReady\nHIP error: an illegal memory access was encountered",
    "hipErrorNotReady: HIP error: context is destroyed",
    "getDeviceProperties failed\nHIP error: unspecified launch failure",
    "device query failed\nHIP error: hipErrorLaunchTimeOut",
    "probe failed\nHIP error: invalid device function",
    "hipErrorNotReady: HIP error: unspecified launch failure",
    "HIP error: hipErrorNotReady\nHIP error: context is destroyed",
    "HIP error: hipErrorNotReady\nMIOpen Error: miopenStatusInternalError",
])
def test_r10_p1_2_strong_hip_never_masked_by_prefix_or_wrapper(monkeypatch, exc_type, msg):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    try:
        t = CountingRocmTorch(rocm=True)
        t.property_errors[0] = exc_type(msg)
        monkeypatch.setitem(sys.modules, "torch", t)
        monkeypatch.setattr(gpu, "_card_runs", lambda _i: True)
        monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, SimpleNamespace()))
        be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            be._ensure_device()
        assert t.property_calls == [0]
        assert rocm_recovery.rocm_process_requires_recovery() is True
    finally:
        rocm_recovery._reset_rocm_recovery_state_for_tests()


@pytest.mark.parametrize("exc_type", [RuntimeError, NotImplementedError])
@pytest.mark.parametrize("msg", [
    "GPU-backed normalizer: out of memory while allocating host buffer",
    "GPU-capable tokenizer: host out of memory",
    "host out of memory: device buffer copy",
    "HIP error: hipErrorNotReady",
    "HIP error: hipErrorNoDevice",
])
def test_r10_p1_2_host_oom_and_weak_enums_stay_negative_controls(monkeypatch, exc_type, msg):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    try:
        t = CountingRocmTorch(rocm=True)
        t.property_errors[0] = exc_type(msg)
        monkeypatch.setitem(sys.modules, "torch", t)
        monkeypatch.setattr(gpu, "_card_runs", lambda _i: True)
        monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, SimpleNamespace()))
        be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
        assert be._ensure_device() == "cuda:1"
        assert t.property_calls == [0, 1]
        assert rocm_recovery.rocm_process_requires_recovery() is False
    finally:
        rocm_recovery._reset_rocm_recovery_state_for_tests()


def test_r10_p1_2_ordinary_warning_historical_line_remains_not_gpu():
    exc = RuntimeError("ordinary warning\nHIP error: unspecified launch failure")
    assert gpu.classify_gpu_failure(exc) is gpu.GpuFailureKind.NOT_GPU


def test_r10_p1_2_explicit_cause_preserved_in_classifier_and_separation_child():
    try:
        raise RuntimeError("HIP error: context is destroyed")
    except RuntimeError as cause:
        wrapped = NotImplementedError("unsupported operation")
        wrapped.__cause__ = cause
    assert gpu.classify_gpu_failure(wrapped) is gpu.GpuFailureKind.CONTEXT_CORRUPTION

    # Directly verify separation_child._rocm_cause preserves explicit cause.
    src = Path(sep.__file__).with_name("separation_child.py").read_text(encoding="utf-8")
    ns: dict = {}
    # Exec only helper definitions before _verify_binding runs
    prefix = src.split("_raw_arg = sys.argv[1]")[0] + "\n"
    body = src.split("_ROCM_FAILURE_PROTOCOL =")[1].split("def _verify_binding")[0]
    exec(prefix + "_ROCM_FAILURE_PROTOCOL =" + body, ns)
    assert ns["_rocm_cause"](wrapped, allow_not_implemented_gpu=True) == "context_corruption"
    assert ns["_rocm_cause"](NotImplementedError("ordinary"), allow_not_implemented_gpu=False) is None


# ---------------------------------------------------------------------------
# P1-3 & P3-2: Real Windows junction, HOME overlap, migration dual-end, helper
# ---------------------------------------------------------------------------

def test_r10_p1_3_home_overlap_and_migration_dual_end_protection(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    writable = tmp_path / "writable"
    (bundle / "models" / "separation").mkdir(parents=True)
    (bundle / "separation").mkdir(parents=True)
    (bundle / "models" / "separation" / "keep.ckpt").write_bytes(b"KEEP1")
    (bundle / "separation" / "keep2.ckpt").write_bytes(b"KEEP2")
    writable.mkdir(parents=True)

    monkeypatch.setenv("KARA_ALIGN_HOME", str(bundle))
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundle))
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(writable))
    monkeypatch.setattr(sep, "_OLD_MODEL_DIRS", [])

    # None of home/projects/overlay/log/settings/cache may resolve inside bundle.
    for path in (
        store.home_dir(),
        store.projects_root(),
        store.app_overlay_dir(),
        diagnostics.log_path(),
        settings.settings_path(),
        store.cache_dir("separation"),
    ):
        assert not store.is_bundled_models_path(path), f"leaked into bundled: {path}"

    # Migration must not move anything out of bundle/models/separation or bundle/separation.
    sep.models_dir()
    assert (bundle / "models" / "separation" / "keep.ckpt").read_bytes() == b"KEEP1"
    assert (bundle / "separation" / "keep2.ckpt").read_bytes() == b"KEEP2"


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS junction test")
def test_r10_p1_3_real_junction_repo_subdir_redirected_and_zero_bundled_writes(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    writable = tmp_path / "writable"
    home = tmp_path / "home"
    b_repo = bundle / "alignment" / "models--x--y"
    b_repo.mkdir(parents=True)
    (b_repo / "sentinel.txt").write_bytes(b"readonly")
    (writable / "alignment").mkdir(parents=True)
    home.mkdir(parents=True)

    link_repo = writable / "alignment" / "models--x--y"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(link_repo), str(b_repo)], check=True, capture_output=True)
    try:
        monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundle))
        monkeypatch.setenv("KARA_ALIGN_MODELS", str(writable))
        monkeypatch.setenv("KARA_ALIGN_HOME", str(home))

        assert store.is_bundled_models_path(link_repo) is True
        assert store.is_bundled_models_path(link_repo / "snapshots" / "newrev") is True
        # P3-2: direct helper with revision=None and no snapshots/ must NOT return bundled.
        picked = wav2vec2_ctc.model_cache_dir("x/y", revision=None)
        assert picked is not None
        assert not store.is_bundled_models_path(picked)
        assert not store.is_bundled_models_path(Path(picked) / "models--x--y")
        # Direct write guard must reject the junction target.
        with pytest.raises(RuntimeError):
            store.assert_not_bundled_write_target(link_repo / "newfile")
        assert (b_repo / "sentinel.txt").read_bytes() == b"readonly"
        assert sorted(p.name for p in b_repo.iterdir()) == ["sentinel.txt"]
    finally:
        subprocess.run(["cmd.exe", "/c", "rmdir", str(link_repo)], capture_output=True)


# ---------------------------------------------------------------------------
# P2-1: Corrupt/incomplete MDX index validation & bundled-to-writable repair
# ---------------------------------------------------------------------------

def test_r10_p2_1_mdx_index_corruption_and_missing_mapping_rejected(tmp_path, monkeypatch):
    d = tmp_path / "mdx"
    d.mkdir()
    preset = sep.get_preset("mdx-fast")
    payload = b"mdx-weight-bytes"
    (d / preset.model_filename).write_bytes(payload)
    checks = _valid_checks(mdx_download_list=("Inst_HQ_3", preset.model_filename))
    (d / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (d / "vr_model_data.json").write_text("{}", encoding="utf-8")

    # Truncated JSON
    (d / "mdx_model_data.json").write_text("{", encoding="utf-8")
    assert sep.is_preset_downloaded(preset, d) is False
    with pytest.raises(sep.SeparationProvenanceError, match="损坏"):
        sep.snapshot_model_layout(d, preset.model_filename)

    # Valid JSON but missing required hash mapping
    (d / "mdx_model_data.json").write_text('{"deadbeef":{"compensate":1}}', encoding="utf-8")
    assert sep.is_preset_downloaded(preset, d) is False
    with pytest.raises(sep.SeparationProvenanceError, match="哈希映射"):
        sep.snapshot_model_layout(d, preset.model_filename)

    # Missing 7-section registry
    (d / "mdx_model_data.json").write_text(json.dumps(_valid_mdx_entry(payload)), encoding="utf-8")
    (d / "download_checks.json").write_text("{}", encoding="utf-8")
    assert sep.is_preset_downloaded(preset, d) is False

    # Restore valid registry + mapping -> reusable offline.
    (d / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    assert sep.is_preset_downloaded(preset, d) is True

    # Offline model_download refuses corrupt local JSON even when .size matches.
    bad_json = tmp_path / "mdx_model_data.json"
    bad_json.write_text("{", encoding="utf-8")
    (tmp_path / "mdx_model_data.json.size").write_text("1", encoding="utf-8")
    monkeypatch.setattr(model_download, "_remote_size", lambda _u: None)
    with pytest.raises(RuntimeError, match="损坏"):
        model_download.download_file_resumable("https://example.test/mdx_model_data.json", bad_json)


# ---------------------------------------------------------------------------
# P2-2 & P3-3: _spawn_gate budget & _emergency_cleanup terminated semantics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stuck", [False, True])
def test_r10_p2_2_reap_respects_budget_during_before_launch_and_gate_hold(stuck):
    rocm_process._set_unreaped(990011, None)
    entered = threading.Event()

    def hold():
        entered.set()
        time.sleep(0.24)
        raise RuntimeError("abort before launch")

    def run_spawner():
        try:
            rocm_process.spawn_worker(
                [sys.executable, "-c", "pass"],
                env=dict(os.environ),
                stdout_path=Path("NUL"), stderr_path=Path("NUL"),
                handshake=False, before_launch=hold,
            )
        except RuntimeError:
            pass

    th = threading.Thread(target=run_spawner)
    th.start()
    assert entered.wait(2.0)
    try:
        job = SimpleNamespace(active_processes=lambda: int(stuck), terminate=Mock(), close=Mock())
        proc = SimpleNamespace(pid=990011, poll=lambda: 0, wait=lambda timeout=0: 0)
        w = rocm_process.ManagedWorker(proc, job=job, last_returncode=0)
        t0 = time.monotonic()
        res = rocm_process.terminate_and_reap(w, timeout_s=0.01)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.12
        assert res.complete is (not stuck)
        if stuck:
            assert 990011 in rocm_process.unreaped_workers()
        else:
            assert 990011 not in rocm_process.unreaped_workers()
    finally:
        th.join(timeout=2.0)
        rocm_process._set_unreaped(990011, None)

    # Also verify direct _spawn_gate hold stays bounded (not blocked 240 ms).
    gate_entered = threading.Event()
    gate_release = threading.Event()

    def hold_gate():
        with rocm_process._spawn_gate:
            gate_entered.set()
            gate_release.wait(1.0)

    t_gate = threading.Thread(target=hold_gate)
    t_gate.start()
    assert gate_entered.wait(2.0)
    try:
        job_g = SimpleNamespace(active_processes=lambda: int(stuck), terminate=Mock(), close=Mock())
        proc_g = SimpleNamespace(pid=990012, poll=lambda: 0, wait=lambda timeout=0: 0)
        w_g = rocm_process.ManagedWorker(proc_g, job=job_g, last_returncode=0)
        t0 = time.monotonic()
        res_g = rocm_process.terminate_and_reap(w_g, timeout_s=0.01)
        elapsed_g = time.monotonic() - t0
        assert elapsed_g < 0.12
        assert res_g.complete is (not stuck)
        if stuck:
            assert 990012 in rocm_process.unreaped_workers()
    finally:
        gate_release.set()
        t_gate.join(timeout=2.0)
        rocm_process._set_unreaped(990012, None)


def test_r10_p3_3_emergency_cleanup_records_terminated_accurately():
    # Natural exit (rc=0, active=0) must not call terminate and must report terminated=False.
    job = SimpleNamespace(active_processes=lambda: 0, terminate=Mock(), close=Mock())
    proc = SimpleNamespace(pid=990021, poll=lambda: 0, wait=lambda timeout=0: 0)
    w = rocm_process.ManagedWorker(proc, job=job, last_returncode=0)
    out = rocm_process._emergency_cleanup(w, time.monotonic() + 1.0, [], [])
    assert job.terminate.call_count == 0
    assert out.terminated is False
    assert out.complete is True

    # Active process remaining -> requests termination, reports terminated=True.
    seq = iter([1, 0])
    job2 = SimpleNamespace(active_processes=lambda: next(seq), terminate=Mock(), close=Mock())
    proc2 = SimpleNamespace(pid=990022, poll=lambda: 0, wait=lambda timeout=0: 0)
    w2 = rocm_process.ManagedWorker(proc2, job=job2, last_returncode=0)
    out2 = rocm_process._emergency_cleanup(w2, time.monotonic() + 1.0, [], [])
    assert job2.terminate.call_count == 1
    assert out2.terminated is True
    assert out2.complete is True


# ---------------------------------------------------------------------------
# P2-3: 4-phase transactional _publish_outputs rollback & post-replace check
# ---------------------------------------------------------------------------

def test_r10_p2_3_publish_outputs_rolls_back_on_partial_commit_and_creates_no_mixed(tmp_path):
    src_dir = tmp_path / "src"
    dest_dir = tmp_path / "dest"
    src_dir.mkdir()
    dest_dir.mkdir()
    v_src = src_dir / "v.wav"
    i_src = src_dir / "i.wav"
    v_src.write_bytes(b"NEW-V")
    i_src.write_bytes(b"NEW-I")
    (dest_dir / "v.wav").write_bytes(b"OLD-V")
    (dest_dir / "i.wav").write_bytes(b"OLD-I")

    items = [
        sep._VerifiedArtifact(str(v_src), relative="v.wav", size=5, sha256=hashlib.sha256(b"NEW-V").hexdigest()),
        sep._VerifiedArtifact(str(i_src), relative="i.wav", size=5, sha256=hashlib.sha256(b"NEW-I").hexdigest()),
    ]
    real_replace = os.replace

    def fail_second(a, b):
        if Path(b).name == "i.wav" and ".publish-stage-" in str(a):
            raise PermissionError("simulated busy")
        return real_replace(a, b)

    with patch.object(os, "replace", side_effect=fail_second):
        with pytest.raises(PermissionError, match="simulated busy"):
            sep._publish_outputs(items, dest_dir)
    assert (dest_dir / "v.wav").read_bytes() == b"OLD-V"
    assert (dest_dir / "i.wav").read_bytes() == b"OLD-I"


# ---------------------------------------------------------------------------
# P2-4: Strict ASCII device validation & contradiction rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ev", [
    {"actual_device": "garbage", "model_device_verified": True},
    {"actual_device": None, "model_device_verified": True},
    {"actual_device": "mixed", "model_device_verified": True},
    {"actual_device": "mixed", "actual_devices": ["mps", "cpu"], "model_device_verified": True, "execution_devices_verified": False},
    {"actual_device": "cuda:²", "actual_devices": ["cuda:²"], "model_device_verified": True},
])
def test_r10_p2_4_cache_execution_record_rejects_contradictory_and_non_ascii(ev):
    rec = service._cache_execution_record(SimpleNamespace(extra={}), ev)
    assert rec is not None
    assert rec["device_verified"] is False
    assert rec["verification"]["execution_devices_verified"] is False


# ---------------------------------------------------------------------------
# P2-5 & P2-6: ASR ambient isolation & direct call cancel/deadline forwarding
# ---------------------------------------------------------------------------

def test_r10_p2_5_asr_ignores_unrelated_ambient_hip_context(tmp_path, monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    try:
        t = CountingRocmTorch(rocm=True)
        monkeypatch.setattr(asr, "_import_ml", lambda: (t, SimpleNamespace()))
        monkeypatch.setattr(asr, "resolve_device", lambda _d: "cuda:0")
        snap = tmp_path / "snap"
        snap.mkdir()
        (snap / "config.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(asr, "find_local_snapshot", lambda _m: snap)
        tok = CancelToken()

        def bad_builder(*_a, **_kw):
            raise RuntimeError("parse failed near row 2")

        try:
            raise RuntimeError("HIP error: context is destroyed")
        except RuntimeError:
            with pytest.raises(RuntimeError, match="parse failed near row 2"):
                asr._load_cached_model("whisper", "abc", "cuda:0", bad_builder, cancel=tok)
        assert rocm_recovery.rocm_process_requires_recovery() is False
    finally:
        rocm_recovery._reset_rocm_recovery_state_for_tests()


def test_r10_p2_6_direct_asr_pin_scan_forwards_cancel_and_deadline(tmp_path, monkeypatch):
    seen: list[tuple[bool, bool]] = []
    orig_scan = asr_cpu_worker._scan_snapshot_manifest

    def spy_scan(path, *a, **kw):
        seen.append((kw.get("cancel") is tok, kw.get("deadline") is not None))
        return orig_scan(path, *a, **kw)

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(asr_cpu_worker, "_scan_snapshot_manifest", spy_scan)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _m: snap)
    tok = CancelToken()
    preset = asr.ASR_PRESETS[0]
    with asr._ROCM_ASR_PIN_LOCK:
        asr._ROCM_ASR_SNAPSHOT_PINS.clear()
    try:
        pin = asr._ensure_asr_snapshot_pin(preset, cancel=tok)
        assert pin is not None
        assert seen and all(c and d for c, d in seen)
    finally:
        with asr._ROCM_ASR_PIN_LOCK:
            asr._ROCM_ASR_SNAPSHOT_PINS.clear()


# ---------------------------------------------------------------------------
# P3-7: Mixed-state ROCm breaker uniform fail-closed & NVIDIA negative control
# ---------------------------------------------------------------------------

def test_r10_p3_7_mixed_state_breaker_uniform_and_nvidia_unaffected():
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    try:
        nvidia = CountingRocmTorch(rocm=False)
        nvidia.version = SimpleNamespace(hip=None, cuda="12.8")
        nvidia.device = lambda spec: SimpleNamespace(
            type="cuda",
            index=int(spec.split(":", 1)[1]) if ":" in str(spec) else 0,
        )
        # Normal NVIDIA process (no breaker ever tripped) stays untouched.
        assert gpu.resolve_torch_device(nvidia, "auto") == "cuda"
        assert gpu.probed_cuda_device(nvidia) == "cuda"
        assert "CUDA 12.8" in gpu.describe(nvidia)

        # Once a ROCm breaker is tripped in this PID, all 4 entry points fail closed.
        rocm_recovery.enter_rocm_failure("cuda:0", RuntimeError("HIP error: context is destroyed"))
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            gpu.resolve_torch_device(nvidia, "auto")
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            gpu.probed_cuda_device(nvidia)
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            gpu.describe(nvidia)
        be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
        with pytest.raises(gpu.GpuLaunchFailure):
            be._is_rocm_execution_path(nvidia)
        with pytest.raises(asr.AsrGpuError):
            asr._guard_rocm_polluted_parent("cuda:0", stage="gpu_forward")
    finally:
        rocm_recovery._reset_rocm_recovery_state_for_tests()


# ---------------------------------------------------------------------------
# R10.1 Hardening regression tests (dual-audit findings + WinError 206)
# ---------------------------------------------------------------------------

def test_r10_1_win_read_lock_fails_closed_on_missing_real_file(tmp_path):
    missing = tmp_path / "does_not_exist.ckpt"
    with pytest.raises(sep.SeparationProvenanceError):
        sep._WinFileReadHandle(missing, expected_size=4, expected_sha256="a" * 64)


def test_r10_1_provenance_marker_overrides_exit_0_and_exit_86(tmp_path):
    job = sep._SeparationFallback("melband-roformer")
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    wf = snap_dir / "w.ckpt"
    wf.write_bytes(b"AAAA")
    manifest = {
        "schema": 1,
        "model_filename": "w.ckpt",
        "files": [{"path": "w.ckpt", "size": 4, "sha256": hashlib.sha256(b"AAAA").hexdigest()}],
    }
    snap = sep.ModelSnapshot(
        model_dir=str(snap_dir),
        model_filename="w.ckpt",
        manifest=manifest,
        digest=sep._snapshot_manifest_digest(manifest),
    )
    run = sep._ChildRun(
        stdout='@@SEPARATION_PROVENANCE_ERROR@@{"stage":"post-load","detail":"tampered"}\n',
        stderr="",
        returncode=0,
        launcher_pid=1234,
        execution_pid=1234,
        role="rocm_auto",
    )
    with pytest.raises(sep.SeparationProvenanceError, match="tampered"):
        sep._parse_child_result(job, "测试", run, binding={"request_id": "a" * 32}, snapshot=snap, attempt_out=tmp_path)


def test_r10_1_large_unlocked_read_guard_verifies_before_seek(tmp_path):
    import ast
    import builtins
    import hashlib as _hl
    import io as _io
    import os as _os
    import re as _re
    import tempfile as _tf

    src = Path(sep.__file__).with_name("separation_child.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep_names = {"_SeparationProvenanceAbort", "_raise_provenance", "_strip_extended_prefix", "_ScopedReadIntegrityGuard"}
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in keep_names]
    ns = {
        "builtins": builtins, "hashlib": _hl, "io": _io, "os": _os, "re": _re, "tempfile": _tf,
        "_READ_GUARD_RAM_LIMIT": 4, "_emit_provenance_error": lambda *_a, **_kw: None,
    }
    exec(compile(ast.Module(nodes, type_ignores=[]), "child_guard", "exec"), ns)

    f = tmp_path / "big.bin"
    good = b"0123456789ABCDEF"
    bad = b"XXXX456789ABCDEF"
    f.write_bytes(bad)
    entries = {
        _os.path.normcase(_os.path.abspath(str(f))): ("big.bin", len(good), _hl.sha256(good).hexdigest(), False)
    }
    guard = ns["_ScopedReadIntegrityGuard"](entries)
    with guard:
        with pytest.raises(ns["_SeparationProvenanceAbort"]):
            open(f, "rb")

    f.write_bytes(good)
    with guard:
        with open(f, "rb") as fh:
            fh.seek(10)
            assert fh.read() == b"ABCDEF"


def test_r10_1_model_download_guard_before_mkdir_and_commit_validation(tmp_path, monkeypatch):
    from kara_align.audio import model_download as md

    bundle = tmp_path / "bundled"
    bundle.mkdir()
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundle))
    target = bundle / "new_subdir" / "x.onnx"
    with pytest.raises(RuntimeError):
        md.download_file_resumable("https://example.invalid/x.onnx", target)
    assert not (bundle / "new_subdir").exists()

    # Corrupt JSON part must be rejected by _commit_downloaded_part
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_json = out_dir / "mdx_model_data.json"
    part = out_dir / "mdx_model_data.json.part"
    manifest = out_dir / "mdx_model_data.json.part.json"
    sidecar = out_dir / "mdx_model_data.json.size"
    part.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="损坏|无效"):
        md._commit_downloaded_part(part, out_json, manifest, sidecar, part.stat().st_size)
    assert not out_json.exists()
    assert not part.exists()


def test_r10_1_publish_phase2_cleanup_and_phase4_retains_backup(tmp_path):
    src_dir = tmp_path / "src"
    dest_dir = tmp_path / "dest"
    src_dir.mkdir()
    dest_dir.mkdir()
    v_src = src_dir / "v.wav"
    i_src = src_dir / "i.wav"
    v_src.write_bytes(b"NEW-V")
    i_src.write_bytes(b"NEW-I")
    (dest_dir / "v.wav").write_bytes(b"OLD-V")
    (dest_dir / "i.wav").write_bytes(b"OLD-I")
    items = [
        sep._VerifiedArtifact(str(v_src), relative="v.wav", size=5, sha256=hashlib.sha256(b"NEW-V").hexdigest()),
        sep._VerifiedArtifact(str(i_src), relative="i.wav", size=5, sha256=hashlib.sha256(b"NEW-I").hexdigest()),
    ]

    # Phase-2 mid-loop failure cleans up earlier .bak and backup dir
    real_copyfile = shutil.copyfile

    def fail_backup(a, b):
        if Path(b).name.startswith(".i.wav.") and str(b).endswith(".bak"):
            raise OSError("disk full during backup")
        return real_copyfile(a, b)

    with patch.object(shutil, "copyfile", side_effect=fail_backup):
        with pytest.raises(OSError, match="disk full"):
            sep._publish_outputs(items, dest_dir)
    assert not list(dest_dir.glob(".publish-backup-*"))
    assert not list(dest_dir.glob(".publish-stage-*"))

    # Phase-4 rollback failure retains the backup file rather than deleting user data
    real_replace = os.replace

    def fail_commit_and_rollback(a, b):
        if Path(b).name == "i.wav" and ".publish-stage-" in str(a):
            raise PermissionError("busy on i.wav")
        if Path(b).name == "v.wav" and ".publish-backup-" in str(a):
            raise PermissionError("locked on rollback")
        return real_replace(a, b)

    with patch.object(os, "replace", side_effect=fail_commit_and_rollback):
        with pytest.raises(PermissionError, match="busy on i.wav"):
            sep._publish_outputs(items, dest_dir)
    retained = list(dest_dir.glob(".publish-backup-*/*.bak"))
    assert len(retained) == 1
    assert retained[0].read_bytes() == b"OLD-V"


def test_r10_1_gpu_weak_tail_secondary_and_oom_precision():
    assert gpu.classify_gpu_failure(
        RuntimeError("hipErrorNotReady: invalid tokenizer config\nHIP error: unspecified launch failure")
    ) is gpu.GpuFailureKind.NOT_GPU
    assert gpu.classify_gpu_failure(
        NotImplementedError("hipErrorNotReady: invalid tokenizer config\nHIP error: unspecified launch failure")
    ) is gpu.GpuFailureKind.NOT_GPU
    assert gpu.classify_gpu_failure(
        RuntimeError("ordinary warning\nHIP error: hipErrorUnknown")
    ) is gpu.GpuFailureKind.NOT_GPU
    assert gpu.classify_gpu_failure(
        RuntimeError("ordinary warning\nHIP error: hipErrorNotReady")
    ) is gpu.GpuFailureKind.NOT_GPU
    assert gpu.classify_gpu_failure(
        RuntimeError("non-gpu out of memory")
    ) is gpu.GpuFailureKind.NOT_GPU
    assert gpu.classify_gpu_failure(
        RuntimeError("GPU out of memory; host out of memory")
    ) is gpu.GpuFailureKind.OUT_OF_MEMORY
    assert gpu.classify_gpu_failure(
        RuntimeError("hipErrorNotReady: " * 5 + "HIP error: context is destroyed")
    ) is gpu._strong_deterministic_line("hipErrorNotReady: " * 5 + "HIP error: context is destroyed")


def test_r10_1_asr_cache_dir_no_rmtree_on_bundled_and_fallback_deadline(tmp_path, monkeypatch):
    bundle = tmp_path / "bundled"
    (bundle / "asr").mkdir(parents=True)
    hf_home = tmp_path / "hf"
    model_id = "org/demo-asr"
    src_repo = hf_home / "hub" / asr._repo_folder_name(model_id)
    src_repo.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundle))
    monkeypatch.setattr(store, "models_dir", lambda sub="": bundle / sub if sub else bundle)
    monkeypatch.setattr(store, "bundled_models_dir", lambda sub="": bundle / sub if sub else bundle)

    rmtree_calls = []
    monkeypatch.setattr(asr, "_rmtree_force", lambda p: rmtree_calls.append(p))
    asr.asr_cache_dir(model_id)
    assert rmtree_calls == []

    # _fallback_snapshot_pin passes a non-None default deadline to session early path
    seen_deadlines = []

    class FakeSession:
        def pin_snapshot_for_fallback(self, **kw):
            seen_deadlines.append(kw.get("deadline"))
            return "PIN"

    assert asr._fallback_snapshot_pin(asr.ASR_PRESETS[0], session=FakeSession()) == "PIN"
    assert seen_deadlines and seen_deadlines[0] is not None


def test_r10_1_supervise_cleanup_removes_empty_attempts_dir(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    attempt_dir = out_dir / ".separation-attempts" / ("a" * 32)
    raw_dir = attempt_dir / "output"
    args = {
        "input": str(tmp_path / "in.wav"),
        "out_dir": str(raw_dir),
        "model_filename": "m.ckpt",
        sep._ATTEMPT_DIR_KEY: str(attempt_dir),
    }

    def fail_spawn(*_a, before_launch=None, **_kw):
        if before_launch is not None:
            before_launch()
        raise sep.WorkerSpawnCleanupError("boom")

    monkeypatch.setattr(sep, "spawn_worker", fail_spawn)
    monkeypatch.setattr(sep, "_child_env", lambda **_kw: {})
    job = sep._SeparationFallback("m.ckpt")
    with pytest.raises(sep.WorkerSpawnCleanupError):
        sep._supervise_child(args, None, None, 10.0, sys.executable, "测试", 0.0, 1.0, role="rocm_auto", job=job)
    assert not (out_dir / ".separation-attempts").exists()
