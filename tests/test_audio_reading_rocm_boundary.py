"""Regression tests for listening CPU overrides and ROCm ASR failure boundaries."""

from __future__ import annotations

import contextlib
import shutil
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from kara_align import service as S
from kara_align.align.backends import rocm_recovery as _rocm_recovery
from kara_align.align.backends.fake import ScriptedBackend
from kara_align.align.backends.rocm_process import WorkerAdmissionBlocked, WorkerSpawnCleanupError
from kara_align.gpu import GpuDeviceSelectionFailure, resolve_torch_device
from kara_align.interfaces import CancelToken
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker
from kara_align.reading.audio_reading import analyze_audio_readings


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def _isolated_rocm_process_breaker():
    """Keep a deliberately tripped HIP breaker inside each test."""
    _rocm_recovery._reset_rocm_recovery_state_for_tests()
    yield
    _rocm_recovery._reset_rocm_recovery_state_for_tests()


def _write_wav(path: Path, duration_s: float = 2.8, sr: int = 16000) -> Path:
    n = int(duration_s * sr)
    t = np.linspace(0, duration_s, n, endpoint=False)
    sig = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _project(tmp_path: Path, name: str = "proj"):
    root = tmp_path / name
    h = S.create_dir(root, "song", mode="lrc")
    wav = _write_wav(tmp_path / f"{name}.wav")
    S.add_media(h, wav, "original", filename=f"{name}.wav")
    pv = S.parse_lyrics(h, "[00:00.40]この運命を\n", mode="lrc")
    S.apply_lyrics(h, pv["preview_id"])
    S.calibration_op(h, "confirm-zero")
    return h, root


def _admission():
    return WorkerAdmissionBlocked({4321: "still running"})


def _spawn_cleanup():
    return WorkerSpawnCleanupError(RuntimeError("spawn failed"), unreaped={4321: "still running"})


def _wrapped_admission():
    try:
        raise WorkerAdmissionBlocked({4321: "still running"})
    except WorkerAdmissionBlocked as inner:
        outer = RuntimeError("wrapped")
        outer.__cause__ = inner
        return outer


def test_explicit_cpu_overrides_ctc_and_asr_without_persisting(tmp_path, monkeypatch):
    h, root = _project(tmp_path)
    h.project.config.device = "cuda:0"
    h.save()

    from kara_align.align import backends

    seen = {}

    def fake_get_backend(config):
        seen["config"] = config
        seen["device"] = config.device
        return ScriptedBackend([("konosadameo", 400, 2000)])

    monkeypatch.setattr(backends, "get_backend", fake_get_backend)
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _preset: True)
    asr_devices = []

    def fake_transcribe(audio_16k, *, preset, device, lyric_text="", cancel=None, evidence_out=None):
        asr_devices.append(device)
        return "このさだめを"

    monkeypatch.setattr(asr, "transcribe_slice", fake_transcribe)
    out = analyze_audio_readings(
        h, preset="kana-whisper", device="cpu", cancel=CancelToken(),
    )

    assert seen["device"] == "cpu"
    assert seen["config"] is not h.project.config
    assert asr_devices == ["cpu"]
    assert out["audio_meta"]["device"] == "cpu"
    assert out["audio_meta"]["requested_device"] == "cpu"
    assert h.project.config.device == "cuda:0"
    assert S.open_dir(root).project.config.device == "cuda:0"


def test_ordinary_optional_ctc_error_still_soft_degrades(tmp_path, monkeypatch):
    h, _root = _project(tmp_path)
    from kara_align.align import backends

    def unavailable(_config):
        raise RuntimeError("optional weights unavailable")

    monkeypatch.setattr(backends, "get_backend", unavailable)
    out = analyze_audio_readings(
        h,
        preset="kana-whisper",
        device="cpu",
        transcribe_fn=lambda _audio: "このさだめを",
        cancel=CancelToken(),
    )
    assert any("未能加载 CTC 声学验证模型" in w for w in out["audio_meta"]["warnings"])


def test_optional_ctc_plain_gpu_inference_error_still_soft_degrades(tmp_path, monkeypatch):
    """A non-recovery GpuInferenceError from optional CTC stays optional.

    ROCm isolation adds strict source pinning to the CTC backend.  An ordinary
    optional-model load failure (for example, no local snapshot while offline)
    must keep the historical warning-and-ASR-result behaviour instead of
    failing the entire reading job.
    """
    h, _root = _project(tmp_path)
    from kara_align.align import backends
    from kara_align.align.backends.rocm_recovery import GpuInferenceError

    def optional_ctc_unavailable(_config):
        raise GpuInferenceError("指定的模型来源没有本地完整快照")

    monkeypatch.setattr(backends, "get_backend", optional_ctc_unavailable)
    out = analyze_audio_readings(
        h,
        preset="kana-whisper",
        device="cpu",
        transcribe_fn=lambda _audio: "このさだめを",
        cancel=CancelToken(),
    )
    assert any("未能加载 CTC 声学验证模型" in w for w in out["audio_meta"]["warnings"])
    assert out["audio_meta"]["lines"], "ASR reading must still be returned when optional CTC is unavailable"


@pytest.mark.parametrize("exc_factory", [_admission, _spawn_cleanup, _wrapped_admission])
def test_ctc_setup_cleanup_errors_are_not_soft_degraded(tmp_path, monkeypatch, exc_factory):
    h, _root = _project(tmp_path)
    from kara_align.align import backends

    exc = exc_factory()

    def blocked(_config):
        raise exc

    monkeypatch.setattr(backends, "get_backend", blocked)
    with pytest.raises(type(exc)) as caught:
        analyze_audio_readings(
            h,
            preset="kana-whisper",
            device="cpu",
            transcribe_fn=lambda _audio: "このさだめを",
            cancel=CancelToken(),
        )
    assert caught.value is exc


@pytest.mark.parametrize("exc_factory", [_admission, _spawn_cleanup, _wrapped_admission])
def test_trial_fallback_cleanup_errors_escape_both_broad_excepts(tmp_path, monkeypatch, exc_factory):
    h, _root = _project(tmp_path)
    from kara_align.align import runner

    calls = []
    cleanup = exc_factory()

    def run_alignment(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("ordinary LRC trial alignment failure")
        raise cleanup

    monkeypatch.setattr(runner, "run_alignment", run_alignment)
    backend = ScriptedBackend([("konosadameo", 400, 2000)])
    with pytest.raises(type(cleanup)) as caught:
        analyze_audio_readings(
            h, preset="mms-dict", device="cpu", backend=backend, cancel=CancelToken(),
        )
    assert caught.value is cleanup
    assert len(calls) == 2


class _FakeTorch:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    class nn:
        class Module:
            pass

    def device(self, value):
        return str(value)

    def inference_mode(self):
        return contextlib.nullcontext()


class _Model(_FakeTorch.nn.Module):
    def __init__(self, device="cpu", fail=()):
        self.current_device = device
        self.fail = set(fail)
        self.calls = []
        self._params = [types.SimpleNamespace(device=device)]

    def eval(self):
        self.calls.append(("eval",))
        return self

    def to(self, *, device=None, dtype=None):
        self.calls.append(("to", device, dtype))
        if (device, dtype) in self.fail:
            raise RuntimeError(f"cannot move to {device}")
        self.current_device = device
        self._params = [types.SimpleNamespace(device=device)]
        return self

    def parameters(self):
        return tuple(self._params)


def _setup_asr_load(monkeypatch, tmp_path, *, rocm):
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: rocm)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: tmp_path)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: tmp_path / "snapshot")
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)


def test_rocm_asr_missing_pinned_source_is_typed_before_moving_model(tmp_path, monkeypatch):
    _setup_asr_load(monkeypatch, tmp_path, rocm=True)
    model = _Model("cpu", fail={("cuda:0", "float16")})

    def builder(torch_mod, _transformers, _source, _kwargs, dev):
        actual_dev, dtype = asr._move_model_with_fallback(
            model, torch_mod, dev, _FakeTorch.float16,
        )
        return model, "processor", actual_dev, dtype

    with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
        asr._load_cached_model("test-engine", "model-id", "cuda:0", builder)
    assert caught.value.stage == "cpu_setup"
    assert caught.value.reason_code == "cpu_source_unavailable"
    assert caught.value.source_failure is True
    assert caught.value.gpu_failure_confirmed is False
    # The missing fixed source is detected before any candidate is moved to
    # either GPU or a same-process CPU.
    assert model.calls == []
    assert asr._ASR_CACHE == {}


def test_non_rocm_cuda_load_keeps_legacy_in_process_cpu_fallback(tmp_path, monkeypatch):
    _setup_asr_load(monkeypatch, tmp_path, rocm=False)
    model = _Model("cpu", fail={("cuda:0", "float16")})

    def builder(torch_mod, _transformers, _source, _kwargs, dev):
        actual_dev, dtype = asr._move_model_with_fallback(
            model, torch_mod, dev, _FakeTorch.float16,
        )
        return model, "processor", actual_dev, dtype

    entry = asr._load_cached_model("test-engine", "model-id", "cuda:0", builder)
    assert entry["device"] == "cpu"
    assert entry["_asr_fallback_from"] == "cuda:0"
    assert model.calls == [
        ("eval",), ("to", "cuda:0", "float16"),
        ("eval",), ("to", "cpu", "float32"),
    ]
    assert set(asr._ASR_CACHE) == {
        ("test-engine", "model-id", "cpu"),
        ("test-engine", "model-id", "cuda:0"),
    }
    assert asr._ASR_CACHE[("test-engine", "model-id", "cuda:0")] is asr._ASR_CACHE[
        ("test-engine", "model-id", "cpu")
    ]


def test_rocm_asr_forward_failure_does_not_reload_cpu_or_pollute_cache(monkeypatch):
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    preset = asr.get_preset("kana-whisper")
    entry = {
        "model": _Model("cuda:0"), "processor": object(),
        "device": "cuda:0", "dtype": "float16",
    }
    loader_calls = []

    def loader(model_id, device):
        loader_calls.append((model_id, device))
        return {"model": _Model("cpu"), "processor": object(), "device": "cpu", "dtype": "float32"}

    def call_fn(cur):
        raise RuntimeError("HIP forward failed")

    evidence = {}
    with pytest.raises(asr.AsrGpuError) as caught:
        asr._run_with_cpu_fallback(
            preset, entry, "cuda:0", loader, call_fn, evidence=evidence,
        )
    assert caught.value.stage == "gpu_forward"
    assert loader_calls == []
    assert asr._ASR_CACHE == {}
    assert evidence["executed"] is False
    assert evidence["fallback_used"] is False


def test_non_rocm_cuda_forward_still_propagates_without_cpu_fallback(monkeypatch):
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    preset = asr.get_preset("kana-whisper")
    entry = {
        "model": _Model("cuda:0"), "processor": object(),
        "device": "cuda:0", "dtype": "float16",
    }
    loader_calls = []

    def loader(model_id, device):
        loader_calls.append((model_id, device))
        return {"model": _Model("cpu"), "processor": object(), "device": "cpu", "dtype": "float32"}

    def call_fn(_cur):
        raise RuntimeError("CUDA forward failed")

    with pytest.raises(RuntimeError, match="CUDA forward failed"):
        asr._run_with_cpu_fallback(preset, entry, "cuda:0", loader, call_fn)
    assert loader_calls == []
    assert asr._ASR_CACHE == {}


def test_non_rocm_mps_forward_keeps_legacy_cpu_fallback_cache(monkeypatch):
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(asr, "resolve_device", lambda device: device)
    preset = asr.get_preset("kana-whisper")
    gpu_entry = {
        "model": _Model("mps"), "processor": object(),
        "device": "mps", "dtype": "float16",
    }
    cpu_entry = {"model": _Model("cpu"), "processor": object(), "device": "cpu", "dtype": "float32"}
    loader_calls = []

    def loader(model_id, device):
        loader_calls.append((model_id, device))
        return cpu_entry

    def call_fn(cur):
        if cur is gpu_entry:
            raise RuntimeError("MPS unsupported op")
        return "cpu-result"

    evidence = {}
    result = asr._run_with_cpu_fallback(
        preset, gpu_entry, "mps", loader, call_fn, evidence=evidence,
    )
    assert result == "cpu-result"
    assert loader_calls == [(preset.model_id, "cpu")]
    assert asr._ASR_CACHE[(preset.engine, preset.model_id, "mps")] is cpu_entry
    assert evidence["fallback_used"] is True
    assert evidence["effective_device"] == "cpu"


class _MpsSemanticTorchDevice:
    """Real torch device rendering: bare requests omit the ordinal, actual
    parameter devices include it (``mps`` versus ``mps:0``)."""

    def __init__(self, spec: str):
        kind, sep, index = spec.partition(":")
        self.type = kind
        self.index = int(index) if sep else None

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


class _MpsSemanticModule:
    pass


class _MpsSemanticTorch:
    nn = types.SimpleNamespace(Module=_MpsSemanticModule)
    float16 = "float16"

    def __init__(self):
        self.device = _MpsSemanticTorchDevice

    @contextlib.contextmanager
    def inference_mode(self):
        yield


class _MpsSemanticModel(_MpsSemanticModule):
    def __init__(self, device: _MpsSemanticTorchDevice):
        self._parameters = [types.SimpleNamespace(device=device)]

    def parameters(self):
        return iter(self._parameters)


@pytest.mark.parametrize(
    ("expected", "actual", "verified"),
    [
        ("mps", "mps:0", True),
        ("mps", "mps", True),
        ("mps:0", "mps", True),
        ("mps:0", "mps:0", True),
        ("mps", "mps:1", False),
        ("mps:0", "mps:1", False),
        ("mps:1", "mps:0", False),
        ("cuda:0", "cuda:1", False),
    ],
)
def test_mps_placement_semantics_only_equate_bare_and_index_zero(expected, actual, verified):
    torch_mod = _MpsSemanticTorch()
    model = _MpsSemanticModel(_MpsSemanticTorchDevice(actual))
    ok, details = asr._verify_model_placement(
        {"device": expected, "model": model}, torch_mod,
    )
    assert ok is verified and details["supported"] is True
    assert details["parameter_devices"] == [actual]
    if expected.startswith("mps"):
        assert details["expected_device"] == (
            "mps" if expected in {"mps", "mps:0"} else expected
        )
    else:
        assert details["expected_device"] == "cuda:0"


def test_non_rocm_mps_bare_placement_accepts_indexed_parameter_before_first_forward(monkeypatch):
    torch_mod = _MpsSemanticTorch()
    model = _MpsSemanticModel(_MpsSemanticTorchDevice("mps:0"))
    preset = asr.get_preset("kana-whisper")
    entry = {"model": model, "device": "mps", "dtype": "float16"}
    calls = []

    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (torch_mod, object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    evidence = {}

    result = asr._run_with_cpu_fallback(
        preset, entry, "mps", lambda *_a: pytest.fail("MPS must not reload on CPU"),
        lambda cur: calls.append(cur["model"]) or "mps-result", evidence=evidence,
    )
    assert result == "mps-result" and calls == [model]
    assert evidence["executed"] is True and evidence["device_verified"] is True
    assert evidence["effective_device"] == "mps" and evidence["fallback_used"] is False
    assert evidence["attempts"][0]["parameter_devices"] == ["mps:0"]
    assert evidence["attempts"][0]["outcome"] == "succeeded"
    assert "failure" not in evidence


def test_non_rocm_mps_indexed_placement_then_forward_failure_keeps_cpu_fallback(monkeypatch):
    torch_mod = _MpsSemanticTorch()
    gpu_model = _MpsSemanticModel(_MpsSemanticTorchDevice("mps:0"))
    cpu_model = _MpsSemanticModel(_MpsSemanticTorchDevice("cpu"))
    preset = asr.get_preset("kana-whisper")
    gpu_entry = {"model": gpu_model, "device": "mps:0", "dtype": "float16"}
    cpu_entry = {"model": cpu_model, "device": "cpu", "dtype": "float32"}
    loader_calls, forward_calls = [], []

    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (torch_mod, object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "resolve_device", lambda device: device)

    def loader(model_id, device):
        loader_calls.append((model_id, device))
        return cpu_entry

    def call_fn(cur):
        forward_calls.append(cur["model"])
        if cur is gpu_entry:
            raise RuntimeError("MPS unsupported op")
        return "cpu-result"

    evidence = {}
    result = asr._run_with_cpu_fallback(
        preset, gpu_entry, "mps", loader, call_fn, evidence=evidence,
    )
    assert result == "cpu-result"
    assert loader_calls == [(preset.model_id, "cpu")]
    assert forward_calls == [gpu_model, cpu_model]
    assert asr._ASR_CACHE[(preset.engine, preset.model_id, "mps")] is cpu_entry
    assert evidence["fallback_used"] is True and evidence["effective_device"] == "cpu"
    assert evidence["fallback_from"] == "mps" and evidence["fallback_reason"] == "RuntimeError"
    assert [a["verified"] for a in evidence["attempts"]] == [True, True]
    assert [a["outcome"] for a in evidence["attempts"]] == ["failed:RuntimeError", "succeeded"]
    assert evidence["attempts"][0]["parameter_devices"] == ["mps:0"]
    assert evidence["attempts"][0]["device"] == "mps"
    assert "failure" not in evidence


def test_transcribe_slice_trips_breaker_and_routes_rocm_to_isolated_cpu_fallback(tmp_path, monkeypatch):
    state = {"failed": False}
    entered = []
    dispatch_devices = []
    fallback_calls = []
    snapshot = tmp_path / "rocm-fallback-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("pinned rocm fallback weights\n", encoding="utf-8")

    asr._reset_asr_snapshot_pins_for_tests()
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snapshot)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: state["failed"])
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(
        asr, "resolve_device",
        lambda device: {"auto": "cuda:0", "cuda:0": "cuda:0", "cpu": "cpu"}[device],
    )

    def record_failure(device, exc):
        entered.append((device, exc))
        state["failed"] = True

    monkeypatch.setattr(asr, "enter_rocm_failure", record_failure)
    cause = RuntimeError("HIP operation failed")
    from kara_align.reading import asr_cpu_worker

    def fake_fallback(**kwargs):
        fallback_calls.append(kwargs)
        kwargs["evidence"].update({"executed": True, "effective_device": "cpu", "fallback_used": True})
        return types.SimpleNamespace(text="かな", worker_pid=4242)

    monkeypatch.setattr(asr_cpu_worker, "run_asr_cpu_fallback", fake_fallback)

    def failing_transcribe(_preset, _audio, device, _cancel, evidence=None):
        dispatch_devices.append(device)
        raise asr.AsrGpuError(
            "ROCm ASR failed", stage="gpu_forward", requested_device="cuda:0",
            actual_device="cuda:0", cause_type="RuntimeError",
        ) from cause

    monkeypatch.setattr(asr, "_transcribe_whisper", failing_transcribe)
    audio = np.full(16000, 0.25, dtype=np.float32)
    evidence = {}
    try:
        assert asr.transcribe_slice(audio, preset="kana-whisper", device="auto", evidence_out=evidence) == "かな"
        assert state["failed"] is True
        assert entered == [("cuda:0", cause)]
        assert dispatch_devices == ["cuda:0"]
        assert len(fallback_calls) == 1
        assert fallback_calls[0]["failure_stage"] == "gpu_forward"
        assert fallback_calls[0]["failure_type"] == "AsrGpuError"
        assert evidence["fallback_used"] is True and evidence["effective_device"] == "cpu"

        for blocked in ("auto", "cuda:0"):
            blocked_evidence = {}
            assert asr.transcribe_slice(
                audio, preset="kana-whisper", device=blocked, evidence_out=blocked_evidence,
            ) == "かな"
            assert fallback_calls[-1]["failure_stage"] == "gpu_device_probe"
            assert fallback_calls[-1]["evidence"]["failure"]["type"] == "AsrGpuError"
        assert dispatch_devices == ["cuda:0"]
        assert len(fallback_calls) == 3

        def cpu_transcribe(_preset, _audio, device, _cancel, evidence=None):
            dispatch_devices.append(device)
            return "かな"

        monkeypatch.setattr(asr, "_transcribe_whisper", cpu_transcribe)
        assert asr.transcribe_slice(audio, preset="kana-whisper", device="cpu") == "かな"
        assert dispatch_devices[-1] == "cpu"
        assert len(fallback_calls) == 3
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


class _TorchDeviceSyntax:
    """The relevant ``torch.device`` string semantics without a torch install."""

    def __init__(self, value):
        text = str(value).strip()
        self._text = text

    def __str__(self):
        # Real torch keeps a bare CUDA device bare here; actual parameters
        # always stringify with the concrete index (``cuda:0``).
        return self._text


def _torch_device_type():
    try:
        import torch  # type: ignore
        return torch.device, True
    except ImportError:
        return _TorchDeviceSyntax, False


class _CudaSemantics:
    def is_available(self):
        return True

    def current_device(self):
        return 0

    def is_bf16_supported(self):
        return False


class _TorchSemantics(_FakeTorch):
    def __init__(self, device_type):
        self._device_type = device_type
        self.cuda = _CudaSemantics()
        self.version = types.SimpleNamespace(hip=None, cuda="12.4")

    def device(self, value):
        return self._device_type(value)


class _SemanticModel(_FakeTorch.nn.Module):
    def __init__(self, torch_mod, device="cpu"):
        self._torch = torch_mod
        self._params = [types.SimpleNamespace(device=torch_mod.device(device))]

    def eval(self):
        return self

    def to(self, *, device=None, dtype=None):
        self._params = [types.SimpleNamespace(device=self._torch.device(device))]
        return self

    def parameters(self):
        return tuple(self._params)


def _two_real_snapshots(tmp_path):
    first, second = tmp_path / "snapshot-v1", tmp_path / "snapshot-v2"
    for path, marker in ((first, "first weights\n"), (second, "updated weights\n")):
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
        (path / "weights.txt").write_text(marker, encoding="utf-8")
    return first, second


def test_non_rocm_auto_canonicalizes_real_torch_device_semantics(
    tmp_path, monkeypatch,
):
    """P1-A: raw ``cuda`` equals neither the model's ``cuda:0`` nor its parameters."""
    device_type, used_real_torch = _torch_device_type()
    torch_mod = _TorchSemantics(device_type)
    raw = resolve_torch_device(torch_mod, "auto")
    assert raw == "cuda"
    assert str(device_type("cuda")) == "cuda"
    assert str(device_type("cuda:0")) == "cuda:0"
    assert str(device_type("cuda")) != str(device_type("cuda:0"))

    asr._reset_asr_snapshot_pins_for_tests()
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (torch_mod, object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(asr, "resolve_device", lambda device: resolve_torch_device(torch_mod, device))
    # Real canonical_cuda_device, real placement verifier and real evidence path.
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: tmp_path)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: tmp_path / "absent-snapshot")
    seen_devices = []

    def builder(_torch, _transformers, _source, _kwargs, dev):
        seen_devices.append(dev)
        model = _SemanticModel(torch_mod, "cpu")
        actual, dtype = asr._move_model_with_fallback(
            model, torch_mod, dev, _FakeTorch.float16,
        )
        return model, object(), actual, dtype

    try:
        entry = asr._load_cached_model("whisper", "model-id", "auto", builder)
        # Non-ROCm CUDA keeps its historical device hand-off verbatim; only
        # PyTorch resolves the bare label while materializing the parameters.
        assert seen_devices == ["cuda"]
        assert entry["device"] == "cuda"
        assert entry["dtype"] == _FakeTorch.float16
        assert str(entry["model"].parameters()[0].device) == "cuda"
        assert set(asr._ASR_CACHE) == {("whisper", "model-id", "cuda")}
        assert "_asr_fallback_from" in entry and entry["_asr_fallback_from"] is None
        verified, details = asr._verify_model_placement(entry, torch_mod)
        assert verified is True
        assert details["expected_device"] == "cuda"
        assert details["parameter_devices"] == ["cuda"]

        evidence = {}
        result = asr._run_with_cpu_fallback(
            asr.get_preset("kana-whisper"), entry, "cuda:0",
            lambda *_args: pytest.fail("CPU model loader must not run on non-ROCm success"),
            lambda cur: "cuda-ok", evidence=evidence,
        )
        assert result == "cuda-ok"
        assert evidence["executed"] is True and evidence["device_verified"] is True
        assert evidence["effective_device"] == "cuda"
        assert evidence["fallback_used"] is False
        assert len(evidence["attempts"]) == 1
        assert evidence["attempts"][0]["expected_device"] == "cuda"
        assert evidence["attempts"][0]["parameter_devices"] == ["cuda"]
        assert "failure" not in evidence

        # The public entry point preserves non-ROCm CUDA's historical raw
        # device label without canonicalizing it via a device query or
        # entering the ROCm-only fallback/notice path.
        monkeypatch.setattr(
            asr, "_ensure_asr_snapshot_pin",
            lambda _preset: pytest.fail("non-ROCm CUDA must not pin a model snapshot"),
        )
        dispatched = []
        monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
        monkeypatch.setattr(
            asr, "_transcribe_whisper",
            lambda _preset, _audio, device, _cancel, evidence=None: dispatched.append(device) or "かな",
        )
        transcribe_evidence = {}
        assert asr.transcribe_slice(
            np.full(16000, 0.25, dtype=np.float32), preset="kana-whisper",
            device="auto", evidence_out=transcribe_evidence,
        ) == "かな"
        assert dispatched == ["cuda"]
        assert transcribe_evidence["resolved_device"] == "cuda"
        assert transcribe_evidence["fallback_used"] is False
        assert "failure" not in transcribe_evidence
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_rocm_bare_cuda_canonicalization_failure_is_typed_and_falls_back(
    tmp_path, monkeypatch,
):
    """P2-C: the probe normalization exception enters the typed fallback path."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, _second = _two_real_snapshots(tmp_path)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda")
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: first)

    def broken_bare_cuda(device, *, torch=None):
        assert device == "cuda"
        raise asr.GpuInferenceError("current ROCm CUDA device is unavailable")

    monkeypatch.setattr(asr, "canonical_cuda_device", broken_bare_cuda)
    calls = []

    def fake_fallback(**kwargs):
        calls.append(kwargs)
        kwargs["evidence"].update({"executed": True, "effective_device": "cpu", "fallback_used": True})
        return types.SimpleNamespace(text="かな", worker_pid=5151)

    monkeypatch.setattr(asr_cpu_worker, "run_asr_cpu_fallback", fake_fallback)
    try:
        evidence = {}
        result = asr.transcribe_slice(
            np.full(16000, 0.25, dtype=np.float32), preset="kana-whisper",
            device="cuda", evidence_out=evidence,
        )
        assert result == "かな"
        assert len(calls) == 1
        routed = calls[0]
        assert routed["failure_stage"] == "gpu_device_probe"
        assert routed["failure_type"] == "AsrGpuError"
        assert routed["snapshot_pin"] is not None
        assert routed["snapshot_pin"].path == str(first.resolve())
        assert routed["snapshot_pin"].fingerprint == evidence["model_snapshot_fingerprint"]
        assert evidence["fallback_used"] is True and evidence["effective_device"] == "cpu"
        assert evidence["failure"]["type"] == "AsrGpuError"
        assert evidence["failure"]["stage"] == "gpu_device_probe"
        assert evidence["failure"]["model_snapshot"] == str(first.resolve())
        assert evidence["failure"]["model_snapshot_fingerprint"] == evidence["model_snapshot_fingerprint"]
        assert "GpuInferenceError" not in evidence["failure"]["type"]
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_pinned_snapshot_survives_guard_refusal_and_auto_probe_failure(
    tmp_path, monkeypatch,
):
    """P2-A: both pre-forward failures pin once and never select a newer version."""
    first, second = _two_real_snapshots(tmp_path)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    audio = np.full(16000, 0.25, dtype=np.float32)
    lookups = []

    def changing_snapshot(_model_id):
        lookups.append(_model_id)
        return first if len(lookups) == 1 else second

    monkeypatch.setattr(asr, "find_local_snapshot", changing_snapshot)
    calls = []

    def fake_fallback(**kwargs):
        calls.append(kwargs)
        kwargs["evidence"].update({"executed": True, "effective_device": "cpu", "fallback_used": True})
        return types.SimpleNamespace(text="かな", worker_pid=6161)

    monkeypatch.setattr(asr_cpu_worker, "run_asr_cpu_fallback", fake_fallback)
    try:
        # Guard refusal before any parent GPU load / device probe.
        monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: True)
        guard_evidence = {}
        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="auto", evidence_out=guard_evidence,
        ) == "かな"
        assert lookups == ["sbintuitions/kana-whisper"]
        guard_pin = calls[-1]["snapshot_pin"]
        assert guard_pin.path == str(first.resolve())
        assert guard_evidence["failure"]["type"] == "AsrGpuError"
        assert guard_evidence["failure"]["stage"] == "gpu_device_probe"
        assert guard_evidence["failure"]["model_snapshot"] == guard_pin.path
        assert guard_evidence["failure"]["model_snapshot_fingerprint"] == guard_pin.fingerprint
        assert calls[-1]["snapshot_pin"].fingerprint == guard_pin.fingerprint

        # A second guarded line still verifies the first expected snapshot,
        # despite find_local_snapshot now pointing at the updated version.
        second_guard_evidence = {}
        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="cuda:0", evidence_out=second_guard_evidence,
        ) == "かな"
        assert len(lookups) == 1 and len(calls) == 2
        assert calls[-1]["snapshot_pin"].path == guard_pin.path
        assert calls[-1]["snapshot_pin"].fingerprint == guard_pin.fingerprint
        assert second_guard_evidence["model_snapshot_fingerprint"] == guard_pin.fingerprint
        assert second_guard_evidence["failure"]["model_snapshot_fingerprint"] == guard_pin.fingerprint

        # Auto-probe failure has no selected CUDA context yet; it still carries
        # the same expected snapshot/fingerprint selected before the probe.
        asr._reset_asr_snapshot_pins_for_tests()
        lookups.clear()
        calls.clear()
        monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)

        def failed_probe(_device):
            raise GpuDeviceSelectionFailure(
                "ROCm automatic device probe failed", stage="launch_probe", attempted=(0,),
            )

        monkeypatch.setattr(asr, "resolve_device", failed_probe)
        probe_evidence, later_evidence = {}, {}
        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="auto", evidence_out=probe_evidence,
        ) == "かな"
        probe_pin = calls[-1]["snapshot_pin"]
        assert probe_pin.path == str(first.resolve())
        assert calls[-1]["failure_type"] == "GpuDeviceSelectionFailure"
        assert calls[-1]["failure_stage"] == "launch_probe"
        assert probe_evidence["failure"]["type"] == "GpuDeviceSelectionFailure"
        assert probe_evidence["failure"]["model_snapshot"] == probe_pin.path
        assert probe_evidence["failure"]["model_snapshot_fingerprint"] == probe_pin.fingerprint
        assert probe_evidence["model_snapshot_fingerprint"] == probe_pin.fingerprint

        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="auto", evidence_out=later_evidence,
        ) == "かな"
        assert len(lookups) == 1 and len(calls) == 2
        assert calls[-1]["snapshot_pin"].fingerprint == probe_pin.fingerprint
        assert later_evidence["failure"]["model_snapshot_fingerprint"] == probe_pin.fingerprint
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_fallback_pin_failure_after_gpu_fault_is_typed_and_preserves_primary_evidence(
    tmp_path, monkeypatch,
):
    """A broken pinned snapshot during fallback never hides the GPU fault or spawns a worker."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, _second = _two_real_snapshots(tmp_path)
    audio = np.full(16000, 0.25, dtype=np.float32)
    preset = asr.get_preset("kana-whisper")
    monkeypatch.setattr(asr, "_prep_slice", lambda x, *, min_s=0.5: x)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, *, torch=None: device)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "enter_rocm_failure", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: first)
    fallback_calls = []

    def must_not_spawn(**kwargs):
        fallback_calls.append(kwargs)
        pytest.fail("CPU worker must not start after pinned snapshot verification fails")

    monkeypatch.setattr(asr_cpu_worker, "run_asr_cpu_fallback", must_not_spawn)
    evidence = {}

    def fails_after_pin_drift(_preset, _audio, _device, _cancel, evidence=None):
        pin = asr._existing_asr_snapshot_pin(preset)
        (first / "weights.txt").write_text("weights changed after the GPU pinned them\n", encoding="utf-8")
        if evidence is not None:
            evidence["failure"] = {
                "type": "AsrGpuError", "stage": "gpu_forward", "reason": "HIP kernel failed",
                "model_snapshot": pin.path, "model_snapshot_fingerprint": pin.fingerprint,
            }
        raise asr.AsrGpuError(
            "HIP kernel failed", stage="gpu_forward", requested_device="cuda:0",
            actual_device="cuda:0", cause_type="RuntimeError",
        )

    monkeypatch.setattr(asr, "_transcribe_whisper", fails_after_pin_drift)
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr.transcribe_slice(audio, preset="kana-whisper", device="auto", evidence_out=evidence)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()

    failure = caught.value
    assert failure.stage == "cpu_prepare" and failure.reason_code == "cpu_prepare_failed"
    assert failure.cleanup is False and isinstance(failure.__cause__, ValueError)
    assert fallback_calls == []
    primary = evidence["failure"]
    assert primary["type"] == "AsrGpuError" and primary["stage"] == "gpu_forward"
    assert primary["reason"] == "HIP kernel failed"
    assert primary["model_snapshot"] == str(first.resolve())
    assert primary["model_snapshot_fingerprint"]
    nested = primary["fallback_failure"]
    assert nested["type"] == "AsrCpuFallbackError"
    assert nested["stage"] == "cpu_prepare" and nested["reason_code"] == "cpu_prepare_failed"
    assert nested["cleanup"] is False and nested["cause_type"] == "ValueError"
    assert evidence["fallback_failure"]["reason_code"] == "cpu_prepare_failed"
    assert evidence["fallback_used"] is False and "fallback_worker_pid" not in evidence


@pytest.mark.parametrize("winner_kind", ["different_snapshot", "same_path_drift"])
def test_ensure_snapshot_pin_loser_rejects_different_concurrent_winner(
    tmp_path, monkeypatch, winner_kind,
):
    """A remember loser must compare the re-read winner with its own pin."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    candidate_pin = asr_cpu_worker.build_snapshot_pin(first)
    real_remember = asr._remember_asr_snapshot_pin

    def racing_remember(preset_arg, candidate):
        if winner_kind == "different_snapshot":
            winner = asr_cpu_worker.build_snapshot_pin(second)
        else:
            # Same canonical path, but the bytes changed after this caller
            # built its candidate pin.
            (first / "weights.txt").write_text(
                "changed by the concurrent snapshot update\n", encoding="utf-8",
            )
            winner = asr_cpu_worker.build_snapshot_pin(first)
        assert candidate.fingerprint == candidate_pin.fingerprint
        real_remember(preset_arg, winner)
        real_remember(preset_arg, candidate)

    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: first)
    monkeypatch.setattr(asr, "_remember_asr_snapshot_pin", racing_remember)
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr._ensure_asr_snapshot_pin(preset)
        winner = asr._existing_asr_snapshot_pin(preset)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()

    failure = caught.value
    assert failure.stage == "cpu_prepare"
    assert failure.reason_code == "cpu_prepare_failed"
    assert failure.cleanup is False
    assert isinstance(failure.__cause__, RuntimeError)
    assert winner.path == str((first if winner_kind == "same_path_drift" else second).resolve())
    assert winner.fingerprint != candidate_pin.fingerprint


@pytest.mark.parametrize("entrypoint", ["ensure", "fallback"])
def test_snapshot_pin_loser_accepts_verified_identical_concurrent_pin(
    tmp_path, monkeypatch, entrypoint,
):
    """An identical pin committed concurrently remains a successful race."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, _second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    expected = asr_cpu_worker.build_snapshot_pin(first)
    real_remember = asr._remember_asr_snapshot_pin

    def identical_racer(preset_arg, candidate):
        real_remember(preset_arg, candidate)
        # Force the caller down its loser branch even though the committed
        # pin came from an equivalent concurrent build.
        raise RuntimeError("concurrent first-use remember conflict")

    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: first)
    monkeypatch.setattr(asr, "_remember_asr_snapshot_pin", identical_racer)
    try:
        if entrypoint == "ensure":
            result = asr._ensure_asr_snapshot_pin(preset)
        else:
            result = asr._fallback_snapshot_pin(
                preset, snapshot_path=str(first), expected_fingerprint=expected.fingerprint,
            )
    finally:
        asr._reset_asr_snapshot_pins_for_tests()

    assert result == expected
    assert result.path == str(first.resolve())


def test_fallback_snapshot_pin_loser_rejects_different_concurrent_winner(
    tmp_path, monkeypatch,
):
    """The no-session fallback entry must reject a different stored winner."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    candidate_pin = asr_cpu_worker.build_snapshot_pin(first)
    winner_pin = asr_cpu_worker.build_snapshot_pin(second)
    real_remember = asr._remember_asr_snapshot_pin

    def racing_remember(preset_arg, candidate):
        assert candidate == candidate_pin
        real_remember(preset_arg, winner_pin)
        real_remember(preset_arg, candidate)

    monkeypatch.setattr(asr, "_remember_asr_snapshot_pin", racing_remember)
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr._fallback_snapshot_pin(
                preset, snapshot_path=str(first),
                expected_fingerprint=candidate_pin.fingerprint,
            )
        winner = asr._existing_asr_snapshot_pin(preset)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()

    failure = caught.value
    assert failure.stage == "cpu_prepare"
    assert failure.reason_code == "cpu_prepare_failed"
    assert failure.cleanup is False
    assert isinstance(failure.__cause__, RuntimeError)
    assert winner == winner_pin
    assert winner != candidate_pin


@pytest.mark.parametrize("explicit_input", ["snapshot_path", "expected_fingerprint"])
def test_fallback_snapshot_pin_loser_checks_explicit_expected_inputs(
    tmp_path, monkeypatch, explicit_input,
):
    """Even an identical winner/candidate must match the caller's request."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    first_pin = asr_cpu_worker.build_snapshot_pin(first)
    second_pin = asr_cpu_worker.build_snapshot_pin(second)
    real_remember = asr._remember_asr_snapshot_pin

    def inconsistent_candidate(_raw, *, expected_fingerprint=None):
        # Match the stored winner/candidate while violating the explicit input.
        return second_pin

    def racing_remember(preset_arg, candidate):
        assert candidate == second_pin
        real_remember(preset_arg, candidate)
        raise RuntimeError("concurrent first-use remember conflict")

    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: first)
    monkeypatch.setattr(asr_cpu_worker, "build_snapshot_pin", inconsistent_candidate)
    monkeypatch.setattr(asr, "_remember_asr_snapshot_pin", racing_remember)
    kwargs = (
        {"snapshot_path": str(first)}
        if explicit_input == "snapshot_path"
        else {"expected_fingerprint": first_pin.fingerprint}
    )
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr._fallback_snapshot_pin(preset, **kwargs)
        winner = asr._existing_asr_snapshot_pin(preset)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()

    failure = caught.value
    assert failure.stage == "cpu_prepare"
    assert failure.reason_code == "cpu_prepare_failed"
    assert failure.cleanup is False
    assert isinstance(failure.__cause__, RuntimeError)
    expected_word = "snapshot" if explicit_input == "snapshot_path" else "fingerprint"
    assert f"expected {expected_word}" in str(failure)
    assert winner == second_pin


def test_pipeline_audio_reading_stage_never_degrades_typed_cpu_fallback_failure(monkeypatch):
    """A typed snapshot/CPU preparation failure must fail the stage, not become SKIPPED_ON_ERROR."""
    from kara_align import pipeline as P

    error = asr_cpu_worker.AsrCpuFallbackError(
        "独立 CPU 回退使用的 ASR 模型快照校验失败（ValueError: changed）",
        stage="cpu_prepare", reason_code="cpu_prepare_failed", cleanup=False,
    )
    task = types.SimpleNamespace(
        name="audio-reading-check", media_filename=None, warnings=[],
        warning_stage={}, current_stage="audio_readings",
    )
    cfg = types.SimpleNamespace(simple=types.SimpleNamespace(
        audio_readings=True, asr_preset="kana-whisper", asr_device="auto",
    ))
    monkeypatch.setattr(P, "_handle", lambda _q, _task: types.SimpleNamespace(previews={}))
    monkeypatch.setattr(P, "run_heavy", lambda fn, *_args, **_kwargs: fn())
    monkeypatch.setattr(P.S, "run_audio_readings", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))

    with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
        P.stage_audio_readings(None, task, cfg, CancelToken(), lambda *_args: None)

    assert caught.value is error
    assert task.warnings == []
    assert caught.value.stage == "cpu_prepare" and caught.value.reason_code == "cpu_prepare_failed"


def test_audio_reading_non_rocm_auto_real_transcribe_never_creates_cpu_session(
    tmp_path, monkeypatch,
):
    """P1-A/P1-B integration: non-empty audio through transcribe_slice on CUDA."""
    from kara_align.runtime_notices import notice_scope

    h, _root = _project(tmp_path)
    device_type, _used_real_torch = _torch_device_type()
    torch_mod = _TorchSemantics(device_type)
    asr._reset_asr_snapshot_pins_for_tests()
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (torch_mod, object()))
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _preset: True)
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(
        asr, "resolve_device", lambda device: resolve_torch_device(torch_mod, device),
    )
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(
        asr, "find_local_snapshot",
        lambda _model_id: pytest.fail("non-ROCm auto must not pin a model snapshot"),
    )
    # No real torch load/inference is needed: transcribe_slice itself, its
    # canonical CUDA dispatch and the actual non-empty audio preprocessing run.
    seen = []

    def fake_transcribe(_preset, audio, device, _cancel, evidence=None):
        samples = np.asarray(audio, dtype=np.float32)
        assert samples.ndim == 1 and samples.size > 16000
        assert float(np.max(np.abs(samples))) > 0.05
        seen.append((device, int(samples.size)))
        return "このさだめを"

    monkeypatch.setattr(asr, "_transcribe_whisper", fake_transcribe)

    class _ForbiddenCpuSession:
        def __init__(self, *args, **kwargs):
            raise AssertionError("non-ROCm CUDA success must not create an ASR CPU session")

    monkeypatch.setattr(asr_cpu_worker, "AsrCpuFallbackSession", _ForbiddenCpuSession)
    notices = []
    try:
        with notice_scope(notices.append):
            out = analyze_audio_readings(
                h, preset="kana-whisper", device="auto",
                backend=ScriptedBackend([("konosadameo", 400, 2000)]),
                cancel=CancelToken(),
            )
        assert seen and all(device == "cuda" for device, _size in seen)
        assert out["audio_meta"]["device"] == "auto"
        assert out["audio_meta"]["requested_device"] == "auto"
        assert out["audio_meta"]["fallback_used"] is False
        assert not any(n.get("kind") == "rocm_cpu_fallback" for n in notices)
        assert not any("ROCm" in str(n.get("title", "")) for n in notices)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_audio_reading_no_torch_auto_failure_emits_no_rocm_notice_or_session(
    tmp_path, monkeypatch,
):
    from kara_align.runtime_notices import notice_scope

    h, _root = _project(tmp_path)
    asr._reset_asr_snapshot_pins_for_tests()
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _preset: True)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: None)

    def no_torch():
        raise RuntimeError("PyTorch 未安装，请安装带 CUDA 的 torch")

    def no_resolve(_device):
        raise RuntimeError("PyTorch 未安装，请安装带 CUDA 的 torch")

    monkeypatch.setattr(asr, "_import_ml", no_torch)
    monkeypatch.setattr(asr, "resolve_device", no_resolve)

    class _ForbiddenCpuSession:
        def __init__(self, *args, **kwargs):
            raise AssertionError("missing torch must not create an ASR CPU session")

    monkeypatch.setattr(asr_cpu_worker, "AsrCpuFallbackSession", _ForbiddenCpuSession)
    notices = []
    try:
        with notice_scope(notices.append):
            with pytest.raises(RuntimeError, match="PyTorch 未安装"):
                analyze_audio_readings(
                    h, preset="kana-whisper", device="auto",
                    backend=ScriptedBackend([("konosadameo", 400, 2000)]),
                    cancel=CancelToken(),
                )
        assert notices == []
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_audio_reading_missing_snapshot_is_typed_without_rocm_notice_or_session(
    tmp_path, monkeypatch,
):
    from kara_align.runtime_notices import notice_scope

    h, _root = _project(tmp_path)
    asr._reset_asr_snapshot_pins_for_tests()
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _preset: True)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)

    def missing_snapshot(_model_id):
        raise FileNotFoundError("snapshot directory is absent")

    monkeypatch.setattr(asr, "find_local_snapshot", missing_snapshot)

    class _ForbiddenCpuSession:
        def __init__(self, *args, **kwargs):
            raise AssertionError("missing snapshot must not create a reusable CPU session")

    monkeypatch.setattr(asr_cpu_worker, "AsrCpuFallbackSession", _ForbiddenCpuSession)
    notices = []
    try:
        with notice_scope(notices.append):
            with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
                analyze_audio_readings(
                    h, preset="kana-whisper", device="auto",
                    backend=ScriptedBackend([("konosadameo", 400, 2000)]),
                    cancel=CancelToken(),
                )
        assert notices == []
        assert caught.value.stage == "cpu_setup"
        assert caught.value.reason_code == "cpu_source_unavailable"
        assert isinstance(caught.value.__cause__, FileNotFoundError)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_explicit_cpu_mps_skip_strict_snapshot_pin_with_linked_directory(
    tmp_path, monkeypatch, device,
):
    """CPU/MPS legacy paths must not validate a new ROCm fallback pin at all."""
    asr._reset_asr_snapshot_pins_for_tests()
    snapshot = tmp_path / "snapshot-with-linked-directory"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("fixture weights\n", encoding="utf-8")
    linked_target = tmp_path / "linked-assets"
    linked_target.mkdir()
    (linked_target / "shared.bin").write_bytes(b"linked directory content")
    (snapshot / "linked-assets").symlink_to(linked_target, target_is_directory=True)
    with pytest.raises(ValueError, match="linked directories are not accepted"):
        asr_cpu_worker.build_snapshot_pin(snapshot)

    lookups = []
    monkeypatch.setattr(
        asr, "find_local_snapshot",
        lambda model_id: lookups.append(model_id) or snapshot,
    )
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "resolve_device", lambda value: value)
    monkeypatch.setattr(
        asr, "_import_ml", lambda: pytest.fail("explicit CPU/MPS must not probe torch"),
    )
    seen = []
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda _preset, _audio, resolved, _cancel, evidence=None:
            seen.append(resolved) or "かな",
    )
    try:
        evidence = {}
        result = asr.transcribe_slice(
            np.full(16000, 0.25, dtype=np.float32), preset="kana-whisper",
            device=device, evidence_out=evidence,
        )
        assert result == "かな" and seen == [device]
        assert lookups == []
        assert asr._existing_asr_snapshot_pin(asr.get_preset("kana-whisper")) is None
        assert evidence["resolved_device"] == device
        assert evidence["fallback_used"] is False and "failure" not in evidence
        assert "model_snapshot" not in evidence
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_non_rocm_load_accepts_linked_snapshot_without_rocm_pin_restriction(
    tmp_path, monkeypatch, device,
):
    """P2-2: full CPU/MPS model loading keeps pre-ROCm snapshot flexibility.

    Strict manifest validation belongs to the ROCm fallback boundary.  The
    actual loader path (not a patched ``_transcribe_whisper``) must still
    resolve and return the linked local snapshot for ordinary devices.
    """
    asr._reset_asr_snapshot_pins_for_tests()
    snapshot = tmp_path / f"snapshot-linked-{device}"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("fixture weights\n", encoding="utf-8")
    linked_target = tmp_path / "linked-assets"
    linked_target.mkdir(exist_ok=True)
    (linked_target / "shared.bin").write_bytes(b"linked directory content")
    (snapshot / "linked-assets").symlink_to(linked_target, target_is_directory=True)
    with pytest.raises(ValueError, match="linked directories are not accepted"):
        asr_cpu_worker.build_snapshot_pin(snapshot)

    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_WORKER_LOCAL_SOURCE", None)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "resolve_device", lambda value: value)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: tmp_path)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snapshot)
    seen = []

    def builder(_torch, _transformers, source, kwargs, dev):
        seen.append((source, kwargs, dev))
        return _Model(device), object(), device, _FakeTorch.float32

    try:
        entry = asr._load_cached_model("whisper", f"fixture-{device}", device, builder)
        assert seen == [(str(snapshot), {"local_files_only": True}, device)]
        assert entry["device"] == device
        assert entry["_source_snapshot"] == str(snapshot)
        assert entry["_source_snapshot_fingerprint"] is None
        assert asr._existing_asr_snapshot_pin(asr.get_preset("kana-whisper")) is None
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_evicting_imported_asr_model_invalidates_only_its_rocm_pin(tmp_path):
    """P3-1: replacing an imported model must not retain its process-wide pin."""
    asr._reset_asr_snapshot_pins_for_tests()
    preset = asr.get_preset("kana-whisper")
    other = asr.get_preset("qwen3-asr")
    old_pin = types.SimpleNamespace(path=str(tmp_path / "old"), fingerprint="old")
    other_pin = types.SimpleNamespace(path=str(tmp_path / "other"), fingerprint="other")
    try:
        with asr._ROCM_ASR_PIN_LOCK:
            asr._ROCM_ASR_SNAPSHOT_PINS[(preset.engine, preset.model_id)] = old_pin
            asr._ROCM_ASR_SNAPSHOT_PINS[(other.engine, other.model_id)] = other_pin
        asr._evict_asr_cache(preset.model_id)
        with asr._ROCM_ASR_PIN_LOCK:
            assert (preset.engine, preset.model_id) not in asr._ROCM_ASR_SNAPSHOT_PINS
            assert asr._ROCM_ASR_SNAPSHOT_PINS[(other.engine, other.model_id)] is other_pin
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_disappeared_real_snapshot_is_typed_without_repinning_newer_version(
    tmp_path, monkeypatch,
):
    """P2-A: the vanished first choice is terminal; fallback never re-resolves v2."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    lookups = []

    def disappearing_snapshot(model_id):
        lookups.append(model_id)
        if len(lookups) == 1:
            shutil.rmtree(first)
            return first
        return second

    monkeypatch.setattr(asr, "find_local_snapshot", disappearing_snapshot)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda *_args, **_kwargs: pytest.fail("pin failure must precede GPU forward"),
    )
    fallback_calls = []
    monkeypatch.setattr(
        asr_cpu_worker, "run_asr_cpu_fallback",
        lambda **kwargs: fallback_calls.append(kwargs),
    )
    evidence = {}
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr.transcribe_slice(
                np.full(16000, 0.25, dtype=np.float32), preset="kana-whisper",
                device="auto", evidence_out=evidence,
            )
        assert not first.exists() and second.exists()
        assert lookups == [preset.model_id]
        assert asr._existing_asr_snapshot_pin(preset) is None
        assert fallback_calls == []
        failure = caught.value
        assert failure.stage == "cpu_setup"
        assert failure.reason_code == "cpu_source_unavailable"
        assert isinstance(failure.__cause__, FileNotFoundError)
        assert evidence["fallback_used"] is False
        assert evidence["failure"]["stage"] == "cpu_setup"
        assert evidence["failure"]["reason_code"] == "cpu_source_unavailable"
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def test_pinned_snapshot_disappears_before_fallback_never_repins_newer_version(
    tmp_path, monkeypatch,
):
    """P2-A: a verified pin that disappears before fallback is not replaced by v2."""
    asr._reset_asr_snapshot_pins_for_tests()
    first, second = _two_real_snapshots(tmp_path)
    preset = asr.get_preset("kana-whisper")
    lookups = []

    def changing_snapshot(model_id):
        lookups.append(model_id)
        return first if len(lookups) == 1 else second

    monkeypatch.setattr(asr, "find_local_snapshot", changing_snapshot)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)

    def fails_and_removes_pinned_snapshot(_preset, _audio, _device, _cancel, evidence=None):
        pin = asr._existing_asr_snapshot_pin(preset)
        shutil.rmtree(first)
        if evidence is not None:
            evidence["failure"] = {
                "type": "AsrGpuError", "stage": "gpu_forward", "reason": "HIP kernel failed",
                "model_snapshot": pin.path, "model_snapshot_fingerprint": pin.fingerprint,
            }
        raise asr.AsrGpuError(
            "HIP kernel failed", stage="gpu_forward", requested_device="cuda:0",
            actual_device="cuda:0", cause_type="RuntimeError",
        )

    monkeypatch.setattr(asr, "_transcribe_whisper", fails_and_removes_pinned_snapshot)
    fallback_calls = []
    monkeypatch.setattr(
        asr_cpu_worker, "run_asr_cpu_fallback",
        lambda **kwargs: fallback_calls.append(kwargs),
    )
    evidence = {}
    try:
        with pytest.raises(asr_cpu_worker.AsrCpuFallbackError) as caught:
            asr.transcribe_slice(
                np.full(16000, 0.25, dtype=np.float32), preset="kana-whisper",
                device="auto", evidence_out=evidence,
            )
        assert not first.exists() and second.exists()
        assert lookups == [preset.model_id]
        assert fallback_calls == []
        assert caught.value.stage in {"cpu_prepare", "cpu_setup"}
        assert caught.value.reason_code in {"cpu_prepare_failed", "cpu_source_unavailable"}
        primary = evidence["failure"]
        assert primary["type"] == "AsrGpuError" and primary["stage"] == "gpu_forward"
        assert primary["fallback_failure"]["type"] == "AsrCpuFallbackError"
        assert evidence["fallback_used"] is False
    finally:
        asr._reset_asr_snapshot_pins_for_tests()
