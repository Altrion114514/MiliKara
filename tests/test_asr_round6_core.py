"""Round-6 ASR core regressions: current-exception loaders, ROCm guard, source faults."""

from __future__ import annotations

import contextlib
import types

import numpy as np
import pytest

from kara_align.align.backends import rocm_recovery
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.runtime_notices import notice_scope


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    asr._reset_asr_snapshot_pins_for_tests()
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    yield
    asr._reset_asr_snapshot_pins_for_tests()
    rocm_recovery._reset_rocm_recovery_state_for_tests()


def _snapshot(tmp_path):
    snap = tmp_path / "asr-round6-snapshot"
    snap.mkdir()
    (snap / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snap / "weights.txt").write_text("round6 weights\n", encoding="utf-8")
    return snap


class _FakeTensor:
    def __init__(self, shape=(1, 2)):
        self.shape = shape

    def to(self, *args, **kwargs):
        return self

    def __getitem__(self, item):
        return self


class _FakeTorch:
    Tensor = _FakeTensor

    def inference_mode(self):
        return contextlib.nullcontext()


def _rocm_env(monkeypatch, snap):
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snap)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: str(snap))


def test_second_loader_hip_fault_is_typed_with_current_cause_and_breaker(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path)
    _rocm_env(monkeypatch, snap)
    events = []
    ordinary = ValueError("Unrecognized model architecture for this fixture")
    hip = RuntimeError("HIP error: unspecified launch failure")

    class Primary:
        @staticmethod
        def from_pretrained(source, **kwargs):
            events.append("primary")
            raise ordinary

    class Compatible:
        @staticmethod
        def from_pretrained(source, **kwargs):
            events.append("fallback")
            raise hip

    transformers = types.SimpleNamespace(
        WhisperForConditionalGeneration=Primary,
        AutoModelForSpeechSeq2Seq=Compatible,
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *a, **k: object()),
    )
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), transformers))
    monkeypatch.setattr(asr, "_whisper_dtype", lambda _torch, _dev: "float16")

    with pytest.raises(asr.AsrGpuError) as caught:
        asr.load_whisper_asr("fixture-whisper", device="cuda:0")

    exc = caught.value
    assert events == ["primary", "fallback"]
    assert exc.__cause__ is hip
    assert exc.__context__ is not ordinary
    assert exc.stage == "model_load"
    assert exc.cause_type == "RuntimeError"
    assert asr._ASR_CACHE == {}
    state = rocm_recovery.rocm_failure_state()
    assert state is not None and state.device == "cuda:0"
    assert state.error_type == "RuntimeError"


def test_real_load_failure_trips_breaker_evicts_and_auto_falls_back_outside_lock(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path)
    _rocm_env(monkeypatch, snap)
    preset = asr.get_preset("kana-whisper")
    cache_key = ("whisper", preset.model_id, "cuda:0")
    asr._ASR_CACHE[cache_key] = {
        "model": object(), "processor": object(), "device": "cuda:0",
        "dtype": "float16", "_source_snapshot": str(snap),
        "_source_snapshot_fingerprint": None,
    }
    loader_calls = []
    fallback_calls = []

    def failing_loader(model_id, device="auto", *, cancel=None, snapshot_pin=None):
        loader_calls.append((model_id, device))

        def builder(_torch, _transformers, _source, _kwargs, _dev):
            raise RuntimeError("HIP error: unspecified launch failure")

        return asr._load_cached_model(
            "whisper", model_id, device, builder,
            cancel=cancel, snapshot_pin=snapshot_pin,
        )

    def fake_fallback(**kwargs):
        fallback_calls.append(kwargs)
        return types.SimpleNamespace(text="cpu-independent")

    monkeypatch.setattr(asr, "load_whisper_asr", failing_loader)
    monkeypatch.setattr(ACW, "run_asr_cpu_fallback", fake_fallback)
    audio = np.full(16000, 0.2, dtype=np.float32)
    first_evidence = {}

    assert asr.transcribe_slice(
        audio, preset="kana-whisper", device="cuda:0", evidence_out=first_evidence,
    ) == "cpu-independent"
    assert cache_key not in asr._ASR_CACHE
    assert len(loader_calls) == 1 and len(fallback_calls) == 1
    assert fallback_calls[0]["failure_type"] == "AsrGpuError"
    assert fallback_calls[0]["failure_stage"] == "model_load"
    state = rocm_recovery.rocm_failure_state()
    assert state is not None and state.device == "cuda:0"

    second_evidence = {}
    assert asr.transcribe_slice(
        audio, preset="kana-whisper", device="cuda:0", evidence_out=second_evidence,
    ) == "cpu-independent"
    assert len(loader_calls) == 1 and len(fallback_calls) == 2
    assert second_evidence["failure"]["stage"] == "gpu_device_probe"


def test_whisper_feature_prep_hip_is_guarded_typed_and_evicts_model(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path)
    _rocm_env(monkeypatch, snap)
    preset = asr.get_preset("kana-whisper")
    cache_key = ("whisper", preset.model_id, "cuda:0")
    model = types.SimpleNamespace(generation_config=None)

    class Processor:
        feature_extractor = staticmethod(
            lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("HIP error: unspecified launch failure")
            )
        )

    entry = {
        "model": model, "processor": Processor(), "device": "cuda:0",
        "dtype": "float16", "_source_snapshot": str(snap),
        "_source_snapshot_fingerprint": None,
    }
    asr._ASR_CACHE[cache_key] = entry
    transforms = types.SimpleNamespace(
        StoppingCriteria=object, StoppingCriteriaList=list,
    )
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), transforms))
    monkeypatch.setattr(asr, "load_whisper_asr", lambda *a, **k: entry)
    fallback_calls = []
    monkeypatch.setattr(
        ACW, "run_asr_cpu_fallback",
        lambda **kwargs: (fallback_calls.append(kwargs) or types.SimpleNamespace(text="cpu-ok")),
    )
    evidence = {}
    assert asr.transcribe_slice(
        np.full(16000, 0.2, dtype=np.float32),
        preset="kana-whisper", device="cuda:0", evidence_out=evidence,
    ) == "cpu-ok"
    assert cache_key not in asr._ASR_CACHE
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["failure_type"] == "AsrGpuError"
    assert fallback_calls[0]["failure_stage"] == "gpu_forward"
    assert rocm_recovery.rocm_failure_state() is not None


@pytest.mark.parametrize("engine", ["qwen2_5_omni", "qwen3_asr"])
def test_qwen_input_preparation_hip_is_guarded_typed_and_trips_breaker(monkeypatch, engine):
    preset_name = "qwen2.5-omni" if engine == "qwen2_5_omni" else "qwen3-asr"
    preset = asr.get_preset(preset_name)
    transforms = types.SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), transforms))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)

    class Processor:
        tokenizer = types.SimpleNamespace(eos_token_id=1, pad_token_id=0)

        def apply_chat_template(self, *args, **kwargs):
            if engine == "qwen3_asr":
                raise RuntimeError("HIP error: unspecified launch failure")
            return "prompt"

        def __call__(self, *args, **kwargs):
            raise RuntimeError("HIP error: unspecified launch failure")

    entry = {"model": object(), "processor": Processor(), "device": "cuda:0", "dtype": "float16"}
    if engine == "qwen2_5_omni":
        monkeypatch.setattr(asr, "load_qwen2_5_omni", lambda *a, **k: entry)
        invoke = lambda: asr._transcribe_qwen2_5_omni(
            preset, np.full(16000, 0.2, dtype=np.float32), "cuda:0", "", None,
        )
    else:
        monkeypatch.setattr(asr, "load_qwen3_asr", lambda *a, **k: entry)
        invoke = lambda: asr._transcribe_qwen3_asr(
            preset, np.full(16000, 0.2, dtype=np.float32), "cuda:0", None,
        )
    with pytest.raises(asr.AsrGpuError) as caught:
        invoke()
    assert caught.value.stage == "gpu_forward"
    assert caught.value.cause_type == "RuntimeError"
    state = rocm_recovery.rocm_failure_state()
    assert state is not None and state.device == "cuda:0"


def _fallback_entry():
    return {"model": object(), "processor": object(), "device": "cuda:0", "dtype": "float16"}


@pytest.mark.parametrize(
    ("error", "expected", "typed"),
    [
        (NotImplementedError("batch_decode is not implemented for this processor"), NotImplementedError, False),
        (RuntimeError("shape mismatch"), RuntimeError, False),
        (NotImplementedError("HIP error: unspecified launch failure"), asr.AsrGpuError, True),
        (RuntimeError("HIP error: unspecified launch failure"), asr.AsrGpuError, True),
    ],
)
def test_guarded_decode_keeps_ordinary_errors_and_captures_explicit_hip(
    monkeypatch, error, expected, typed,
):
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "_verify_model_placement", lambda entry, torch: (True, {
        "supported": True, "reason": "fixture", "expected_device": entry["device"],
        "parameter_devices": [entry["device"]], "parameter_count": 1,
    }))
    preset = asr.get_preset("kana-whisper")

    def decode():
        return asr._run_asr_host_decode(
            lambda: (_ for _ in ()).throw(error)
        )

    with pytest.raises(expected) as caught:
        asr._run_with_cpu_fallback(
            preset, _fallback_entry(), "cuda:0",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("ROCm retried loader")),
            lambda _cur: decode(),
        )
    state = rocm_recovery.rocm_failure_state()
    if typed:
        assert caught.value.__cause__ is error
        assert caught.value.stage == "gpu_forward"
        assert state is not None and state.device == "cuda:0"
    else:
        assert caught.value is error
        assert state is None


def test_pre_gpu_permission_failure_is_source_typed_without_breaker_fallback_or_notice(monkeypatch):
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)

    def denied(_model_id):
        raise PermissionError("snapshot directory is unavailable")

    monkeypatch.setattr(asr, "find_local_snapshot", denied)
    fallback_calls = []
    monkeypatch.setattr(
        ACW, "run_asr_cpu_fallback",
        lambda **kwargs: (fallback_calls.append(kwargs) or types.SimpleNamespace(text="bad")),
    )
    evidence = {}
    notices = []
    with notice_scope(notices.append), pytest.raises(ACW.AsrCpuFallbackError) as caught:
        asr.transcribe_slice(
            np.full(16000, 0.2, dtype=np.float32),
            preset="kana-whisper", device="cuda:0", evidence_out=evidence,
        )
    exc = caught.value
    assert getattr(exc, "source_failure", False) is True
    assert getattr(exc, "gpu_failure_confirmed", None) is False
    assert not isinstance(exc, asr.AsrGpuError)
    assert fallback_calls == []
    assert notices == []
    assert rocm_recovery.rocm_failure_state() is None
    assert evidence["failure"]["type"] == "AsrCpuFallbackError"
    assert "fallback_session_closed" not in evidence


def test_mid_load_snapshot_drift_is_source_typed_not_gpu_or_breaker(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path)
    pin = ACW.build_snapshot_pin(snap)
    _rocm_env(monkeypatch, snap)
    monkeypatch.setattr(asr, "_whisper_dtype", lambda _torch, _dev: "float16")

    def mutating_builder(_torch, _transformers, _source, _kwargs, dev):
        (snap / "weights.txt").write_text("replaced during load\n", encoding="utf-8")
        return types.SimpleNamespace(), object(), dev, "float16"

    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        asr._run_with_rocm_execution_guard(
            _FakeTorch(), ("cuda:0",),
            lambda: asr._load_cached_model(
                "whisper", "fixture-whisper", "cuda:0", mutating_builder,
                snapshot_pin=pin,
            ),
        )
    exc = caught.value
    assert getattr(exc, "source_failure", False) is True
    assert getattr(exc, "gpu_failure_confirmed", None) is False
    assert not isinstance(exc, asr.AsrGpuError)
    assert exc.__cause__ is not None and type(exc.__cause__).__name__ == "ValueError"
    assert ("whisper", "fixture-whisper", "cuda:0") not in asr._ASR_CACHE
    assert rocm_recovery.rocm_failure_state() is None
