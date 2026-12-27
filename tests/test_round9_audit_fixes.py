"""Round 9 regression tests closing Astra R8 formal review findings (P1-1..7, P2-1..9, P3-2..3)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kara_align import cli, diagnostics, gpu
from kara_align.align.backends import rocm_process, rocm_recovery, wav2vec2_ctc
from kara_align.audio import separation as sep
from kara_align.project import store
from kara_align.project.jobs import Job, JobManager, progress_setter
from kara_align.reading import asr, asr_cpu_worker, audio_reading
from kara_align.runtime_notices import notice_scope
from kara_align import service
from kara_align.interfaces import CancelToken, Cancelled
from tests.test_gpu_round6_hip_diagnostics import CountingRocmTorch


def _write_min_roformer(directory: Path, filename: str, yaml_name: str, data: bytes = b"AAAA") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "download_checks.json").write_text("{}", encoding="utf-8")
    (directory / filename).write_bytes(data)
    (directory / yaml_name).write_text("fake: true\n", encoding="utf-8")


def _extract_snapshot_only_download():
    src = Path(sep.__file__).with_name("separation_child.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_snapshot_only_download")
    return fn


def test_p1_1_child_env_strips_audio_separator_model_dir(monkeypatch):
    monkeypatch.setenv("AUDIO_SEPARATOR_MODEL_DIR", r"C:\evil\override")
    env = sep._child_env(cpu_only=False)
    assert "AUDIO_SEPARATOR_MODEL_DIR" not in env
    env_cpu = sep._child_env(cpu_only=True)
    assert "AUDIO_SEPARATOR_MODEL_DIR" not in env_cpu
    assert env_cpu["HIP_VISIBLE_DEVICES"] == ""


def test_p1_1_snapshot_only_download_self_contained_and_rejects_outside_same_basename(tmp_path):
    bound_dir = tmp_path / "bound"
    other_dir = tmp_path / "other"
    bound_dir.mkdir()
    other_dir.mkdir()
    name = "Kim_Vocal_2.onnx"
    (bound_dir / name).write_bytes(b"AAAA")
    (other_dir / name).write_bytes(b"BBBB")

    fn = _extract_snapshot_only_download()
    ctx = {"os": os, "args": {"model_dir": str(bound_dir)}, "_BOUND_NAMES": {name}}
    exec(compile(ast.Module([fn], type_ignores=[]), "resolver", "exec"), ctx)
    resolver = ctx["_snapshot_only_download"]

    assert Path(resolver(None, "u", str(bound_dir / name))).resolve() == (bound_dir / name).resolve()
    with pytest.raises(RuntimeError, match="outside bound model_dir"):
        resolver(None, "u", str(other_dir / name))
    with pytest.raises(RuntimeError, match="missing required file"):
        resolver(None, "u", str(bound_dir / "vr_model_data.json"))


def test_p1_1_download_script_ignores_env_override_and_fetches_mdx_indexes():
    assert 'os.environ.pop("AUDIO_SEPARATOR_MODEL_DIR", None)' in sep._DOWNLOAD_SCRIPT
    assert "extra_index_downloads" in sep._DOWNLOAD_SCRIPT


def test_p1_2_required_model_files_cover_all_official_presets(tmp_path):
    presets = [
        "melband-roformer", "karaoke-roformer", "bs-roformer", "instvoc-duality-v2",
        "mdx23c-instvoc", "mdx-fast", "kim-vocal-2", "demucs-htdemucs",
    ]
    for name in presets:
        preset = sep.get_preset(name)
        req = sep.required_model_files(preset.model_filename)
        assert "download_checks.json" in req
        if preset.model_filename.endswith(".onnx"):
            assert "vr_model_data.json" in req
            assert "mdx_model_data.json" in req
        elif preset.model_filename.endswith(".ckpt"):
            assert any(r.endswith((".yaml", ".yml")) for r in req)

    # Missing vr_model_data.json makes _model_present_in return False.
    import hashlib as _hashlib
    mdx_dir = tmp_path / "mdx"
    mdx_dir.mkdir()
    checks = {sec: {} for sec in sep._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["mdx_download_list"]["Kim_Vocal_2"] = "Kim_Vocal_2.onnx"
    (mdx_dir / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (mdx_dir / "Kim_Vocal_2.onnx").write_bytes(b"weights")
    assert sep._model_present_in(mdx_dir, "Kim_Vocal_2.onnx") is False
    (mdx_dir / "vr_model_data.json").write_text("{}", encoding="utf-8")
    (mdx_dir / "mdx_model_data.json").write_text(json.dumps({
        _hashlib.md5(b"weights").hexdigest(): {
            "compensate": 1.035, "mdx_dim_f_set": 3072,
            "mdx_dim_t_set": 8, "mdx_n_fft_scale_set": 6144,
        }
    }), encoding="utf-8")
    assert sep._model_present_in(mdx_dir, "Kim_Vocal_2.onnx") is True


def test_p1_3_download_worker_reaps_on_cancel_and_callback_error(tmp_path, monkeypatch):
    from kara_align import pipeline

    for mode in ("cancel", "callback_error"):
        wd = tmp_path / f"dl-{mode}"
        wd.mkdir()
        (wd / "stderr.log").write_text("下载 test.onnx: 47% (34 MB/80 MB)\n", encoding="utf-8")
        j = Job("j1", "separate", None, status="running")
        fake_worker = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None), cleanup_confirmed=False, pid=9999911)
        reap_mock = MagicMock(return_value=SimpleNamespace(complete=False, error="still alive"))

        def fake_spawn(*args, **kwargs):
            if mode == "cancel":
                j.cancel_token.cancel()
            return fake_worker

        def bad_progress(_frac, _msg):
            raise RuntimeError("progress boom")

        monkeypatch.setattr(sep.tempfile, "mkdtemp", lambda prefix="": str(wd))
        monkeypatch.setattr(sep, "spawn_worker", fake_spawn)
        monkeypatch.setattr(sep, "terminate_and_reap", reap_mock)
        monkeypatch.setattr(sep, "_child_env", lambda cpu_only=False: {})

        with pytest.raises(sep.SeparationCleanupError) as exc_info:
            sep._download_model_files_managed(
                tmp_path / f"src-{mode}",
                "test.onnx",
                cancel=j.cancel_token,
                progress=progress_setter(j) if mode == "cancel" else bad_progress,
                stall_s=10.0,
            )
        assert reap_mock.call_count == 1
        assert pipeline._must_not_degrade(exc_info.value) is True


def test_p1_4_strong_hip_via_not_implemented_trips_breaker(monkeypatch):
    for text in (
        "HIP error: unspecified launch failure",
        "HIP error: hipErrorLaunchFailure",
        "HIP error: hipErrorLaunchTimeOut",
        "HIP error: context is destroyed",
    ):
        rocm_recovery._reset_rocm_recovery_state_for_tests()
        t = CountingRocmTorch()
        t.property_errors[0] = NotImplementedError(text)
        monkeypatch.setattr(gpu, "_card_runs", lambda i: True)
        monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, None))
        be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            be._ensure_device()
        assert t.property_calls == [0]
        assert rocm_recovery.rocm_process_requires_recovery() is True

    # Ordinary NotImplementedError still skips card 0 without breaker.
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    t = CountingRocmTorch()
    t.property_errors[0] = NotImplementedError("ordinary feature unavailable")
    monkeypatch.setattr(gpu, "_card_runs", lambda i: True)
    monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, None))
    be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
    assert be._ensure_device() == "cuda:1"
    assert rocm_recovery.rocm_process_requires_recovery() is False


def test_p1_5_card_runs_unlocked_across_entrypoints_and_single_flight(monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    seen_owned: list[tuple[str, bool]] = []
    current_label = "none"

    def spy_card_runs(index: int) -> bool:
        seen_owned.append((current_label, bool(rocm_recovery._ROCM_EXEC_LOCK._is_owned())))
        return True

    t = CountingRocmTorch()
    t.cards = {0: ("AMD", False, 10)}
    monkeypatch.setattr(gpu, "_card_runs", spy_card_runs)
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, None))
    monkeypatch.setattr(asr, "_import_ml", lambda: (t, None))
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _m: None)
    monkeypatch.setattr(asr, "_transcribe_whisper", lambda *a, **kw: "ok")

    current_label = "resolve"
    assert gpu.resolve_torch_device(t, "auto") == "cuda:0"
    current_label = "diagnostics"
    diagnostics._torch()
    current_label = "ctc"
    assert wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")._ensure_device() == "cuda:0"
    current_label = "asr"
    assert asr.transcribe_slice(np.ones(1600, dtype=np.float32), device="auto", preset="kana-whisper") == "ok"

    assert seen_owned == [
        ("resolve", False),
        ("diagnostics", False),
        ("ctc", False),
        ("asr", False),
    ]

    # Single-flight coalescing prevents slow failure from overwriting success.
    monkeypatch.undo()
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    t2 = CountingRocmTorch()
    t2.cards = {0: ("AMD", False, 10)}
    gpu._runs.clear()
    gpu._probe_inflight.clear()
    calls: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def fake_run(*a, **kw):
        name = threading.current_thread().name
        calls.append(name)
        started.set()
        release.wait(1.0)
        return SimpleNamespace(returncode=0, stderr=b"")

    results: list[str] = []
    with patch.object(rocm_process, "run_managed_process", fake_run):
        def worker():
            results.append(gpu.resolve_torch_device(t2))

        t_a = threading.Thread(target=worker, name="a")
        t_b = threading.Thread(target=worker, name="b")
        t_a.start()
        assert started.wait(1.0)
        t_b.start()
        time.sleep(0.05)
        release.set()
        t_a.join(2.0)
        t_b.join(2.0)
    assert len(calls) == 1
    assert results == ["cuda:0", "cuda:0"]
    assert gpu._runs.get(0) is True


def test_p1_6_ctc_and_separation_never_download_into_bundled(tmp_path, monkeypatch):
    bundled = tmp_path / "bundle"
    writable = tmp_path / "writable"
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(writable))
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundled))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    (bundled / "alignment/models--demo--test/snapshots/old").mkdir(parents=True)
    (bundled / "alignment/models--demo--test/snapshots/old/config.json").write_text("{}", encoding="utf-8")

    targets: list[tuple[str, str | None, str]] = []
    monkeypatch.setattr(wav2vec2_ctc, "_download_hub_snapshot", lambda m, r, c: targets.append((m, r, c)) or None)
    for fn in (wav2vec2_ctc._legacy_model_source_binding, wav2vec2_ctc._resolve_model_source):
        for rev in ("new", None):
            if fn is wav2vec2_ctc._resolve_model_source:
                fn("demo/test", rev, allow_download=True)
            else:
                fn("demo/test", rev)
    assert targets
    assert all(not store.is_bundled_models_path(c) for _, _, c in targets)

    # Separation refuses downloading into bundled directory directly.
    sep_bundled = bundled / "separation"
    sep_bundled.mkdir(parents=True)
    with pytest.raises(sep.SeparationProvenanceError, match="拒绝向只读内置模型目录"):
        sep._download_model_files_managed(sep_bundled, "Kim_Vocal_2.onnx")


def test_p1_7_asr_session_pins_once_across_four_slices_unlocked_with_cancel(tmp_path, monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    snap = tmp_path / "asr-snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}", encoding="utf-8")
    t = CountingRocmTorch()
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setattr(gpu, "_card_runs", lambda i: True)
    monkeypatch.setattr(wav2vec2_ctc, "_import_ml", lambda: (t, None))
    monkeypatch.setattr(asr, "_import_ml", lambda: (t, None))
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _m: snap)
    monkeypatch.setattr(asr, "_transcribe_whisper", lambda *a, **kw: "ok")

    real_verify = asr_cpu_worker.verify_snapshot_pin
    verify_calls: list[tuple[object, bool]] = []

    def spy_verify(*args, **kwargs):
        verify_calls.append((kwargs.get("cancel"), bool(rocm_recovery._ROCM_EXEC_LOCK._is_owned())))
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(asr_cpu_worker, "verify_snapshot_pin", spy_verify)
    ss = asr_cpu_worker.AsrCpuFallbackSession(preset_name="kana-whisper")
    for _ in range(4):
        tok = CancelToken()
        assert asr.transcribe_slice(
            np.ones(1600, dtype=np.float32), device="auto", preset="kana-whisper",
            fallback_session=ss, cancel=tok,
        ) == "ok"
    assert len(verify_calls) == 0


def test_p2_1_terminated_false_on_natural_exit_and_reap_lock_budget():
    if os.name != "nt":
        pytest.skip("Windows Job test")
    job = rocm_process._WindowsJob()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.05)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    job.assign(proc)
    worker = rocm_process.ManagedWorker(proc, job=job, job_status="windows-job-kill-on-close", launcher_pid=proc.pid)
    time.sleep(0.25)
    res = rocm_process.terminate_and_reap(worker, timeout_s=2.0)
    assert res.complete is True
    assert res.terminated is False

    # Concurrent terminate_and_reap respects timeout_s when reap_lock is held by another thread.
    worker2 = rocm_process.ManagedWorker(proc, job=None, job_status="none", launcher_pid=proc.pid)
    held = threading.Event()
    release = threading.Event()

    def hold_lock():
        with worker2.reap_lock:
            held.set()
            release.wait(2.0)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert held.wait(1.0)
    try:
        t0 = time.monotonic()
        res2 = rocm_process.terminate_and_reap(worker2, timeout_s=0.02)
        elapsed = time.monotonic() - t0
    finally:
        release.set()
        holder.join(2.0)
    assert res2.complete is False
    assert elapsed < 0.15


def test_p2_2_zero_writes_when_pre_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(sep, "ensure_available", lambda: "fake")
    rocm_process._set_unreaped(999998, "controlled test block")
    out_dir = tmp_path / "blocked-out"
    try:
        with pytest.raises(rocm_process.WorkerAdmissionBlocked):
            sep.separate(tmp_path / "missing.wav", out_dir, "melband-roformer", device="cpu")
        assert not out_dir.exists()
    finally:
        rocm_process._set_unreaped(999998, None)


def test_p2_3_publish_outputs_rejects_post_receipt_tampering(tmp_path):
    src = tmp_path / "attempt" / "output" / "vocals.wav"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"WAVAAAA")
    digest_a = hashlib.sha256(b"WAVAAAA").hexdigest()
    art = sep._VerifiedArtifact(str(src), relative="vocals.wav", size=7, sha256=digest_a)
    src.write_bytes(b"WAVBBBB")
    dest = tmp_path / "dest"
    with pytest.raises(sep.SeparationProvenanceError, match="原始回执摘要不一致"):
        sep._publish_outputs([art], dest)
    assert not (dest / "vocals.wav").exists()


def test_p2_4_spawn_cleanup_error_marks_cleanup_unconfirmed_false():
    job = sep._SeparationFallback("melband-roformer")
    job.record_rocm_failure(
        {"kind": "rocm_hip_runtime_failure", "stage": "gpu_forward",
         "cause_kind": "context_corruption", "reported_pid": 111, "parent_worker_pid": 111},
        111, "人声分离",
    )
    job.record_cleanup(111, "rocm_auto", True)
    err = rocm_process.WorkerSpawnCleanupError(
        RuntimeError("assign failed"), unreaped={222: "job busy"}, detail="job busy",
    )
    notices: list[dict] = []
    with notice_scope(notices.append):
        job.record_spawn_cleanup_error(err, role="cpu_fallback")
        job.finish(err)
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["meta"]["cleanup_confirmed"] is False
    assert notices[-1]["meta"]["terminal_reason"] == "worker_cleanup_unconfirmed"


def test_p2_4_run_child_spawn_cleanup_error_records_failed_cleanup(tmp_path):
    job = sep._SeparationFallback("melband-roformer")
    job.record_cleanup(111, "rocm_auto", True)
    job.record_rocm_failure(
        {"kind": "rocm_hip_runtime_failure", "stage": "gpu_forward",
         "cause_kind": "context_corruption", "reported_pid": 111, "parent_worker_pid": 111},
        111, "人声分离",
    )
    err = rocm_process.WorkerSpawnCleanupError(
        RuntimeError("assign failed"), unreaped={222: "job busy"}, detail="job busy",
    )
    snap = sep.ModelSnapshot("0" * 64, "model.ckpt", str(tmp_path), {"schema": 1, "model_filename": "model.ckpt", "files": []})
    inp = tmp_path / "in.wav"
    inp.write_bytes(b"RIFF")
    notices: list[dict] = []
    with notice_scope(notices.append):
        with patch.object(sep, "_snapshot_for_job", return_value=snap), \
             patch.object(sep, "_supervise_child", side_effect=err):
            with pytest.raises(rocm_process.WorkerSpawnCleanupError):
                sep._run_child({"input": str(inp), "out_dir": str(tmp_path / "out"), "model_filename": "model.ckpt"},
                               None, None, 1.0, None, "auto", "人声分离", 0.0, 1.0, job=job)
        job.finish(err)
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["meta"]["cleanup_confirmed"] is False
    assert notices[-1]["meta"]["terminal_reason"] == "worker_cleanup_unconfirmed"
    assert any(
        r.get("pid") == 222 and r.get("role") == "cpu_fallback" and r.get("confirmed") is False and r.get("stage") == "spawn"
        for r in notices[-1]["meta"]["worker_cleanups"]
    )


def test_p2_5_metadata_runtime_failure_publishes_terminal_notice():
    from tests import test_round6_ctc_remediation as ct

    rocm_recovery._reset_rocm_recovery_state_for_tests()
    be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
    err = gpu.GpuInferenceError("HIP error: context is destroyed")
    err.rocm_recoverable = True
    err.rocm_failure_kind = "context_corruption"
    err.stage = "gpu_load"
    be._pending_gpu_failure = err
    be._metadata_runtime_failure = err
    be._pending_gpu_stage = "gpu_load"
    notices: list[dict] = []
    with notice_scope(notices.append):
        service._publish_fallback_preparation_failure(be, err)
    assert [n["state"] for n in notices] == ["pending", "failed"]
    assert notices[-1]["meta"]["worker_spawned"] is False
    assert notices[-1]["meta"]["failure_class"] == "rocm_metadata_runtime_failure"


def test_p2_6_cache_execution_record_never_fabricates_verified():
    info = SimpleNamespace(extra={"device": "auto"})
    rec1 = service._cache_execution_record(info, {
        "actual_device": "cpu", "actual_devices": ["cpu"], "model_device_verified": False,
    })
    assert rec1 is not None
    assert rec1["device_verified"] is False
    assert rec1["verification"]["model_device_verified"] is False

    rec2 = service._cache_execution_record(info, {
        "actual_device": "mixed", "actual_devices": ["garbage", "cpu"], "model_device_verified": False,
    })
    assert rec2 is not None
    assert rec2["effective_device"] is None
    assert rec2["actual_devices"] == []
    assert rec2["device_verified"] is False


def test_p2_7_host_oom_weak_enum_and_cuda_import_do_not_trip_rocm_breaker(monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    assert gpu.classify_gpu_failure(RuntimeError("out of memory while allocating host buffer")) is gpu.GpuFailureKind.NOT_GPU
    assert gpu._strong_host_gpu_diagnosis(RuntimeError("out of memory while allocating host buffer")) is None
    assert gpu._strong_host_gpu_diagnosis(RuntimeError("HIP error: hipErrorNotReady")) is None
    assert gpu._strong_host_gpu_diagnosis(RuntimeError("GPU-backed normalizer unavailable")) is None
    assert gpu._has_rocm_diagnostic_identity(RuntimeError("CUDA error: out of memory")) is False
    assert gpu._has_rocm_diagnostic_identity(RuntimeError("HIP error: context is destroyed")) is True

    # Ambient __context__ from an outer except block does not pollute inner ordinary error.
    ambient = RuntimeError("HIP error: context is destroyed")
    inner = RuntimeError("parse failed near row 2")
    inner.__context__ = ambient
    saved = gpu._detach_ambient_context(inner, ambient)
    try:
        assert gpu.classify_gpu_failure(inner) is gpu.GpuFailureKind.NOT_GPU
    finally:
        gpu._restore_detached_context(saved)
    assert inner.__context__ is ambient


def test_p2_8_job_finish_and_to_dict_are_atomic():
    mgr = JobManager()
    j = Job("j-atomic", "separate", "p", status="running")
    j.notices.append({
        "id": "n1", "kind": "rocm_cpu_fallback", "state": "active",
        "stage": "cpu_worker", "message": "active", "revision": 1,
    })
    with mgr._lock:
        mgr._finish_locked(j, "succeeded", "done")
    snap = j.to_dict()
    assert snap["status"] == "succeeded"
    assert snap["notices"][0]["state"] != "active"


def test_p2_9_windows_bootstrap_forwards_interpreter_flags(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows bootstrap test")
    out = tmp_path / "stdout.log"
    err = tmp_path / "stderr.log"
    code = "import json, sys; print(json.dumps({'isolated': sys.flags.isolated, 'no_user_site': sys.flags.no_user_site, 'ignore_environment': sys.flags.ignore_environment, 'safe_path': sys.flags.safe_path}))"
    worker = rocm_process.spawn_worker(
        [sys.executable, "-I", "-s", "-E", "-B", "-P", "-c", code],
        env=dict(os.environ),
        stdout_path=out, stderr_path=err, handshake=True, handshake_timeout_s=20.0,
    )
    # The handshake confirms the execution PID, not that -c has run or
    # stdout has been flushed. Do not kill the probe before it reports.
    try:
        returncode = worker.proc.wait(timeout=10.0)
    finally:
        res = rocm_process.terminate_and_reap(worker, timeout_s=10.0)
    assert res.complete is True
    assert returncode == 0, err.read_text(encoding="utf-8", errors="replace")
    flags = json.loads(out.read_text(encoding="utf-8").strip())
    assert flags == {"isolated": 1, "no_user_site": 1, "ignore_environment": 1, "safe_path": 1}


def test_p3_2_store_prevents_bundled_overlap_and_diagnostics_notes_ttl(tmp_path, monkeypatch):
    bundled = tmp_path / "installed" / "models"
    bundled.mkdir(parents=True)
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundled))
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(bundled))
    monkeypatch.setenv("KARA_ALIGN_HOME", str(bundled / "home"))
    assert store.bundled_models_dir() is not None
    assert not store.is_bundled_models_path(store.models_dir("separation"))
    assert not store.is_bundled_models_path(store.cache_dir("separation"))

    text = diagnostics.report()
    assert "1 小时" in text


def test_cli_notice_scope_prints_notice_id_to_stderr(capsys):
    from kara_align.runtime_notices import publish_runtime_notice

    with cli._cli_notice_scope("sep-test"):
        publish_runtime_notice("rocm_cpu_fallback", notice_id="nid-42", stage="cpu_worker",
                               reason="hip_launch_failure", message="testing", state="active")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "#nid-42" in captured.err


def test_p1_1_separation_child_blocks_env_override_and_cwd_yaml_shadowing(tmp_path):
    child_src = Path(sep.__file__).with_name("separation_child.py").read_text(encoding="utf-8")
    snap_dir = tmp_path / "snap"
    ext_dir = tmp_path / "external"
    cwd_dir = tmp_path / "cwd"
    out_dir = tmp_path / "out"
    for d in (snap_dir, ext_dir, cwd_dir, out_dir):
        d.mkdir(parents=True)
    model_fn = "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"
    yaml_fn = "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml"
    checks = {sec: {} for sec in sep._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["roformer_download_list"]["melband"] = {model_fn: "x", yaml_fn: "y"}
    (snap_dir / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (snap_dir / model_fn).write_bytes(b"AAAA")
    (snap_dir / yaml_fn).write_text("yaml: snap-A\n", encoding="utf-8")
    (ext_dir / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (ext_dir / model_fn).write_bytes(b"BBBB")
    (ext_dir / yaml_fn).write_text("yaml: ext-B\n", encoding="utf-8")
    (cwd_dir / yaml_fn).write_text("yaml: evil-cwd\n", encoding="utf-8")

    # Verify via clean subprocess running the real child script with a fake Separator
    # that mimics audio-separator 0.30.2's env override and CWD YAML lookup.
    inp = tmp_path / "input.wav"
    inp.write_bytes(b"input")
    man = sep.snapshot_model_layout(snap_dir, model_fn)
    dg = sep._snapshot_manifest_digest(man)
    snap_root = tmp_path / dg / "files"
    snap_root.mkdir(parents=True)
    for rec in man["files"]:
        (snap_root / rec["path"]).write_bytes((snap_dir / rec["path"]).read_bytes())
    snap = sep.ModelSnapshot(dg, model_fn, str(snap_root), man)
    tok = "a" * 32
    binding = sep._make_binding(
        snap, request_id=tok, device="cpu",
        input_sha256=sep._path_sha256(inp), input_path=str(inp), out_dir=str(out_dir),
    )
    wire = {
        "device": "cpu", "model_filename": model_fn, "model_dir": str(snap_root),
        "input": str(inp), "out_dir": str(out_dir), "sample_rate": 44100,
        sep._CHILD_PROTOCOL_KEY: {"protocol": sep._ROCM_FAILURE_PROTOCOL, "request_id": tok},
        sep._BINDING_KEY: binding,
    }
    req_file = tmp_path / "req.json"
    req_file.write_text(json.dumps(wire), encoding="utf-8")
    fake_pkg = tmp_path / "fake_site" / "audio_separator" / "separator"
    fake_pkg.mkdir(parents=True)
    fake_torch = tmp_path / "fake_site" / "torch"
    fake_torch.mkdir(parents=True)
    (fake_torch / "__init__.py").write_text(
        "class cuda:\n    @staticmethod\n    def is_available(): return False\n"
        "class backends:\n    class mps:\n        @staticmethod\n        def is_available(): return False\n",
        encoding="utf-8",
    )
    (tmp_path / "fake_site" / "audio_separator" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "__init__.py").write_text(f"""
import os
from pathlib import Path

class Separator:
    def __init__(self, model_file_dir, output_dir, **kwargs):
        env_dir = os.environ.get("AUDIO_SEPARATOR_MODEL_DIR")
        self.model_file_dir = env_dir if env_dir else model_file_dir
        self.output_dir = output_dir

    def load_model_data_from_yaml(self, yaml_config_filename):
        p = yaml_config_filename if os.path.exists(yaml_config_filename) else os.path.join(self.model_file_dir, yaml_config_filename)
        self.loaded_yaml = Path(p).read_text(encoding="utf-8")
        return {{"source": p}}

    def load_model(self, model_filename):
        y = model_filename.replace(".ckpt", ".yaml")
        self.load_model_data_from_yaml(y)
        self.loaded_weight = (Path(self.model_file_dir) / model_filename).read_bytes()

    def separate(self, input_path):
        assert b"snap-A" in self.loaded_yaml.encode("utf-8"), self.loaded_yaml
        assert self.loaded_weight == b"AAAA", self.loaded_weight
        out = Path(self.output_dir) / "vocals.wav"
        out.write_bytes(b"WAV" + self.loaded_weight)
        return [out.name]
""", encoding="utf-8")
    env = dict(os.environ)
    env["AUDIO_SEPARATOR_MODEL_DIR"] = str(ext_dir)
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "fake_site"), str(Path(sep.__file__).resolve().parents[2])])
    proc = subprocess.run(
        [sys.executable, "-B", str(Path(sep.__file__).with_name("separation_child.py")), "@" + str(req_file)],
        cwd=str(cwd_dir), env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "@@SEPARATION_RESULT@@" in proc.stdout
    assert (out_dir / "vocals.wav").read_bytes() == b"WAVAAAA"


def test_p2_5_audio_reading_metadata_runtime_failure_publishes_terminal_notice():
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    be = wav2vec2_ctc.Wav2Vec2CTCBackend(model_id="x", device="auto")
    err = gpu.GpuInferenceError("HIP error: context is destroyed")
    err.rocm_recoverable = True
    err.rocm_failure_kind = "context_corruption"
    err.stage = "gpu_load"
    be._pending_gpu_failure = err
    be._metadata_runtime_failure = err
    be._pending_gpu_stage = "gpu_load"
    notices: list[dict] = []
    with notice_scope(notices.append):
        audio_reading._publish_fallback_preparation_failure(be, err)
    assert [n["state"] for n in notices] == ["pending", "failed"]
    assert notices[-1]["meta"]["worker_spawned"] is False
    assert notices[-1]["meta"]["failure_class"] == "rocm_metadata_runtime_failure"


def test_p3_2_milikara_bat_install_modes_via_cmd(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows batch test")
    bat_src = Path(sep.__file__).resolve().parents[2] / "packaging" / "windows" / "MiliKara.bat"
    for case in ("missing", "portable", "installed", "corrupt"):
        app = tmp_path / f"app-{case}"
        (app / "python").mkdir(parents=True)
        (app / "models").mkdir(parents=True)
        bat_copy = app / "MiliKara.bat"
        # Replace final python invocation with env dump so we execute the exact BAT logic.
        text = bat_src.read_text(encoding="ascii")
        text = text.replace(
            '"%PY%" -m kara_align.cli %*',
            'echo BUNDLED=[%KARA_ALIGN_BUNDLED_MODELS%]& echo MODELS=[%KARA_ALIGN_MODELS%]& echo SEPENV=[%AUDIO_SEPARATOR_MODEL_DIR%]',
        )
        bat_copy.write_text(text, encoding="ascii")
        if case == "portable":
            (app / "install-mode.json").write_text('{"install_mode": "portable"}', encoding="utf-8")
        elif case == "installed":
            (app / "install-mode.json").write_text('{"install_mode": "installed"}', encoding="utf-8")
        elif case == "corrupt":
            (app / "install-mode.json").write_text("{bad json", encoding="utf-8")
        env = dict(os.environ)
        env["AUDIO_SEPARATOR_MODEL_DIR"] = r"C:\evil\dir"
        env["KARA_ALIGN_MODELS"] = str(app / "models")
        proc = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bat_copy), "--help"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        out = proc.stdout
        assert "SEPENV=[]" in out, (case, out)
        if case in ("installed", "corrupt"):
            assert f"BUNDLED=[{app / 'models'}]" in out, (case, out)
            assert "MODELS=[]" in out, (case, out)
        else:
            assert "BUNDLED=[]" in out, (case, out)
            assert f"MODELS=[{app / 'models'}]" in out, (case, out)
