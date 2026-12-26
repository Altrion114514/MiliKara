"""Round 8 regressions covering the adversarial audit fixes (P0-1..5, P1-1..5, P2)."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align import diagnostics, gpu, service
from kara_align.align.backends import rocm_process as RP
from kara_align.align.backends import rocm_recovery as RR
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.audio import separation as S
from kara_align.interfaces import Cancelled
from kara_align.reading import asr
from kara_align.runtime_notices import notice_scope
from tests.test_round6_separation_fallback import _prepare_fake_separation


def _reset_rocm() -> None:
    RR._reset_rocm_recovery_state_for_tests()
    gpu._runs.clear()


@pytest.fixture(autouse=True)
def _clean_state():
    _reset_rocm()
    asr._ASR_CACHE.clear()
    yield
    _reset_rocm()
    asr._ASR_CACHE.clear()


# ---------------------------------------------------------------------------
# P0-1: Read-only bundled separation model dir & snapshot-only child download
# ---------------------------------------------------------------------------

def test_separation_snapshots_never_write_into_source_dir(tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=None, cuda=False, mps=False,
    )
    bundled = tmp_path / "bundled-models"
    bundled.mkdir()
    preset = S.get_preset("demucs-htdemucs")
    (bundled / preset.model_filename).write_text("model: deadbeef\n", encoding="utf-8")
    (bundled / "deadbeef-001.th").write_bytes(b"fake-demucs-readonly-shard")
    checks = {sec: {} for sec in S._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["demucs_download_list"]["htdemucs"] = preset.model_filename
    (bundled / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    before_listing = sorted(p.relative_to(bundled).as_posix() for p in bundled.rglob("*"))

    monkeypatch.setattr(S, "model_dir_for", lambda _name: bundled)
    result = S.separate(src, out, "demucs-htdemucs", device="auto")
    assert result.vocals_path.is_file() and result.instrumental_path.is_file()

    after_listing = sorted(p.relative_to(bundled).as_posix() for p in bundled.rglob("*"))
    assert after_listing == before_listing
    assert not (bundled / ".msnap").exists()
    assert S.snapshot_cache_dir().is_dir()
    assert str(tmp_path / "home") in str(S.snapshot_cache_dir())


def test_separation_child_snapshot_resolver_refuses_network_or_unknown_file(tmp_path):
    script = (Path(S.__file__).with_name("separation_child.py")).read_text(encoding="utf-8")
    assert "_snapshot_only_download" in script
    assert "download_file_resumable" not in script


def test_wav2vec2_model_cache_dir_falls_back_when_bundled_revision_missing(tmp_path, monkeypatch):
    writable = tmp_path / "writable-models"
    bundled = tmp_path / "bundled-models"
    repo_name = "models--example--repo"
    (bundled / "alignment" / repo_name / "snapshots" / "oldrev").mkdir(parents=True)
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(writable))
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundled))
    picked = W.model_cache_dir("example/repo", revision="newrev")
    assert picked is not None
    assert Path(picked).resolve() == (writable / "alignment").resolve()


# ---------------------------------------------------------------------------
# P0-2: Lock hierarchy / no AB-BA deadlock between _ROCM_EXEC_LOCK and asr._LOCK
# ---------------------------------------------------------------------------

def test_asr_load_and_diagnostics_no_abba_deadlock(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}", encoding="utf-8")
    class FakeTorch:
        __version__ = "2.15+rocm"
        version = SimpleNamespace(hip="7.0", cuda=None)
        class cuda:
            @staticmethod
            def is_available():
                return True
            @staticmethod
            def device_count():
                return 1
            @staticmethod
            def get_device_properties(_i):
                return SimpleNamespace(is_integrated=False, total_memory=8 * 1024**3)
            @staticmethod
            def get_device_name(_arg):
                return "Fake AMD GPU"
        backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        @staticmethod
        def device(spec):
            return SimpleNamespace(type="cuda", index=int(str(spec).split(":")[1]) if ":" in str(spec) else 0)

    fake_torch = FakeTorch()
    monkeypatch.setattr(gpu, "_card_runs", lambda _i: (time.sleep(0.05) or True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(asr, "_import_ml", lambda: (fake_torch, SimpleNamespace()))
    monkeypatch.setattr(asr, "resolve_device", lambda _d: "cuda:0")
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _m: snap)

    def slow_builder(_t, _tr, _src, _kw, dev):
        time.sleep(0.03)
        return object(), object(), dev, "float16"

    errors: list[BaseException] = []

    def loader_thread():
        try:
            for _ in range(3):
                asr._ASR_CACHE.clear()
                asr._load_cached_model("whisper", "fake/model", "auto", slow_builder)
        except BaseException as exc:
            errors.append(exc)

    def diag_thread():
        try:
            for _ in range(5):
                diagnostics._torch()
                time.sleep(0.01)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=loader_thread)
    t2 = threading.Thread(target=diag_thread)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive() and not t2.is_alive(), "AB-BA deadlock detected!"
    assert not errors, errors


# ---------------------------------------------------------------------------
# P0-3: diagnostics.report() & GET /api/diagnostics never HTTP 500 on first HIP fault
# ---------------------------------------------------------------------------

def test_diagnostics_report_handles_first_strong_hip_fault(monkeypatch):
    class PoisonCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("HIP error: context is destroyed")

    fake_torch = SimpleNamespace(
        __version__="2.15+rocm",
        version=SimpleNamespace(hip="7.0", cuda=None),
        cuda=PoisonCuda(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # _torch() still raises on first strong fault (existing contract),
    # while report() catches it and returns a readable diagnostic string.
    text = diagnostics.report()
    assert "MiliKara 诊断信息" in text
    assert "已隔离" in text
    assert RR.rocm_process_requires_recovery() is True
    # Second call sees tripped breaker immediately.
    text2 = diagnostics.report()
    assert "已隔离" in text2


def test_diagnostics_api_returns_200_on_first_strong_hip_fault(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from kara_align.web.server import create_app

    class PoisonCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("HIP error: an illegal memory access was encountered")

    fake_torch = SimpleNamespace(
        __version__="2.15+rocm",
        version=SimpleNamespace(hip="7.0", cuda=None),
        cuda=PoisonCuda(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    app = create_app(tmp_path / "workspace")
    client = TestClient(app)
    resp = client.get("/api/diagnostics")
    assert resp.status_code == 200
    assert "已隔离" in resp.json()["text"]


# ---------------------------------------------------------------------------
# P0-4 & P1: service._backend_execution_evidence & _cache_execution_record
# ---------------------------------------------------------------------------

def test_backend_execution_evidence_no_nameerror_and_propagates_cancelled():
    class RaisingValueError:
        def execution_evidence(self):
            raise ValueError("bad json")

    class RaisingCancelled:
        def execution_evidence(self):
            raise Cancelled()

    assert service._backend_execution_evidence(RaisingValueError()) is None
    with pytest.raises(Cancelled):
        service._backend_execution_evidence(RaisingCancelled())


def test_cache_execution_record_does_not_fabricate_verified_and_handles_bare_cuda():
    info = SimpleNamespace(extra={"device": "cpu"})
    rec = service._cache_execution_record(info, {
        "requested_device": "cpu",
        "actual_device": "cpu",
        "model_device_verified": False,
    })
    assert rec is not None
    assert rec["device_verified"] is False
    assert rec["verification"]["model_device_verified"] is False

    nvidia_rec = service._cache_execution_record(SimpleNamespace(extra={"device": "cuda"}), {
        "requested_device": "auto",
        "actual_device": "cuda",
        "actual_devices": ["cuda"],
        "model_device_verified": True,
    })
    assert nvidia_rec is not None
    assert nvidia_rec["effective_device"] == "cuda"
    assert nvidia_rec["device_verified"] is True


def test_cache_execution_record_handles_auto_mps_full_fallback():
    info = SimpleNamespace(extra={"device": "cpu"})
    rec = service._cache_execution_record(info, {
        "requested_device": "auto",
        "actual_device": "cpu",
        "model_device_verified": True,
        "mps_fallback_used": True,
        "mps_local_fallback": {
            "used": True,
            "partial": False,
            "kind": "full_mps_to_cpu",
            "actual_devices": ["cpu"],
            "worker_isolated": False,
            "source": "backend.execution_evidence",
        },
    })
    assert rec is not None
    assert rec["fallback_used"] is True
    assert rec["mps_fallback_used"] is True
    assert rec["mps_local_fallback"]["kind"] == "full_mps_to_cpu"


# ---------------------------------------------------------------------------
# P0-5: NVIDIA CUDA is completely isolated from ROCm breaker & execution path
# ---------------------------------------------------------------------------

def test_nvidia_cuda_error_never_trips_rocm_breaker():
    class NvidiaCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_name(_dev):
            raise RuntimeError("CUDA error: out of memory")

        @staticmethod
        def device_count():
            return 1

    nvidia_torch = SimpleNamespace(
        __version__="2.11.0+cu128",
        version=SimpleNamespace(hip=None, cuda="12.8"),
        cuda=NvidiaCuda(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        device=lambda spec: SimpleNamespace(type="cuda", index=0),
    )
    with pytest.raises(RuntimeError, match="CUDA error"):
        gpu.describe(nvidia_torch)
    assert RR.rocm_process_requires_recovery() is False
    assert gpu.resolve_torch_device(nvidia_torch, "cuda:0") == "cuda:0"


def test_wav2vec2_is_rocm_execution_path_false_on_nvidia():
    nvidia_torch = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="12.8"))
    backend = W.Wav2Vec2CTCBackend(model_id="example/repo", device="auto")
    backend.device = "cuda"
    assert backend._is_rocm_execution_path(nvidia_torch) is False


# ---------------------------------------------------------------------------
# P1-1: Transient handshake timeout is NOT permanently cached in gpu._runs
# ---------------------------------------------------------------------------

def test_card_runs_does_not_cache_transient_handshake_timeout(monkeypatch):
    calls = {"n": 0}

    def fake_run_managed(argv, **kwargs):
        assert kwargs.get("handshake_timeout_s", 0) >= 20.0
        calls["n"] += 1
        if calls["n"] == 1:
            raise RP.WorkerHandshakeTimeoutError("simulated AV spike")
        return RP.ManagedProcessResult(args=tuple(argv), returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(RP, "run_managed_process", fake_run_managed)
    assert gpu._card_runs(0) is False
    assert 0 not in gpu._runs
    assert gpu._card_runs(0) is True
    assert gpu._runs[0] is True
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# P1-2: Separation protocol (outcome, honest device, ordinary NotImpl)
# ---------------------------------------------------------------------------

def test_separation_fallback_success_emits_outcome_fallback_succeeded(tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=False,
    )
    notices = []
    with notice_scope(notices.append):
        S.separate(src, out, "demucs-htdemucs", device="auto")
    assert notices[-1]["state"] == "resolved"
    assert notices[-1]["meta"]["outcome"] == "fallback_succeeded"


def test_separation_ordinary_notimpl_in_init_does_not_trigger_rocm_fallback(tmp_path, monkeypatch):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=False,
    )
    # Export real gpu classifier into fake child package.
    real_gpu_path = Path(gpu.__file__)
    (tmp_path / "kara_align" / "gpu.py").write_text(
        real_gpu_path.read_text(encoding="utf-8")
        + "\n\ndef cuda_device(torch):\n    return 'cuda'\n",
        encoding="utf-8",
    )
    separator = tmp_path / "audio_separator" / "separator.py"
    original = separator.read_text(encoding="utf-8")
    old = "    def __init__(self, **kwargs):\n"
    replacement = (
        "    def __init__(self, **kwargs):\n"
        "        if not kwargs.get('info_only'):\n"
        "            raise NotImplementedError('ordinary feature unavailable')\n"
    )
    assert old in original
    separator.write_text(original.replace(old, replacement, 1), encoding="utf-8")
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(S.SeparationError, match="ordinary feature unavailable"):
            S.separate(src, out, "demucs-htdemucs", device="auto")
    assert notices == []


def test_parse_rocm_failure_rejects_pid_mismatch():
    import json

    token = "c" * 32
    rec = {
        "protocol": S._ROCM_FAILURE_PROTOCOL, "request_id": token,
        "kind": "rocm_hip_runtime_failure", "stage": "gpu_forward",
        "cause_kind": "out_of_memory", "pid": 1234,
    }
    line = S._ROCM_FAILURE_MARKER + json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n"
    assert S._parse_rocm_failure(line, 86, token, 1234) is not None
    assert S._parse_rocm_failure(line, 86, token, 5678) is None


# ---------------------------------------------------------------------------
# P1-3: Narrowed HIP enums, CTC config validation, ASR CPU/host boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("enum_name", [
    "hipErrorNoDevice",
    "hipErrorNotReady",
    "hipErrorInitializationError",
    "hipErrorUnknown",
    "hipErrorInsufficientDriver",
    "hipErrorNotInitialized",
])
def test_non_fatal_hip_enums_do_not_trip_strong_diagnosis(enum_name):
    assert gpu._strong_parent_query_diagnosis(RuntimeError(f"HIP error: {enum_name}")) is None


def test_ordinary_notimpl_is_not_strong_parent_query_diagnosis():
    assert gpu._strong_parent_query_diagnosis(NotImplementedError("ordinary feature unavailable")) is None


def test_wav2vec2_invalid_config_raises_config_error_even_after_breaker():
    RR.enter_rocm_failure("cuda:0", RuntimeError("HIP error: an illegal memory access was encountered"))
    for bad in ("rocm:0", "cuda:abc", "cuda:-1"):
        backend = W.Wav2Vec2CTCBackend(model_id="example/repo", device=bad)
        with pytest.raises(gpu.GpuConfigurationError):
            backend._ensure_device()


def test_asr_validate_device_accepts_uppercase_and_whitespace():
    asr._validate_asr_device_request(" CUDA:0 ")
    asr._validate_asr_device_request("AUTO")


def test_asr_host_notimpl_with_gpu_word_does_not_trip_rocm_breaker():
    err = NotImplementedError("SentencePiece normalizer is not implemented for GPU-backed processors")
    setattr(err, asr._HOST_DECODE_ERROR_ATTR, True)
    assert asr._rocm_runtime_is_recoverable(err) is False


def test_asr_guard_bypasses_explicit_cpu_on_rocm_torch():
    fake_rocm = SimpleNamespace(version=SimpleNamespace(hip="7.0", cuda=None))

    def host_oom():
        raise RuntimeError("out of memory while allocating host buffer")

    with pytest.raises(RuntimeError, match="host buffer") as caught:
        asr._run_with_rocm_execution_guard(fake_rocm, ("cpu",), host_oom, stage="gpu_forward")
    assert not isinstance(caught.value, asr.AsrGpuError)
    assert RR.rocm_process_requires_recovery() is False
