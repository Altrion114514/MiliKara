"""Round-5 ASR core boundary regressions (pure fixtures, no GPU required)."""

from __future__ import annotations

import contextlib
import inspect
import types

import numpy as np
import pytest

from kara_align.align.backends import rocm_recovery
from kara_align.gpu import GpuConfigurationError, GpuInferenceError
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.runtime_notices import notice_scope


@pytest.fixture(autouse=True)
def _isolate_asr_process_state(monkeypatch):
    asr._reset_asr_snapshot_pins_for_tests()
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    yield
    asr._reset_asr_snapshot_pins_for_tests()
    rocm_recovery._reset_rocm_recovery_state_for_tests()


def _snapshot(tmp_path):
    snap = tmp_path / "asr-round5-snapshot"
    snap.mkdir()
    (snap / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snap / "weights.txt").write_text("round5 weights\n", encoding="utf-8")
    return snap


class _QueryForbiddenTorch:
    """Any device/runtime attribute access is a test failure."""

    def __getattr__(self, name):
        raise AssertionError(f"forbidden torch/HIP query: {name}")


class _FakeTensor:
    def __init__(self, shape=(1, 2)):
        self.shape = shape

    def to(self, *args, **kwargs):
        return self

    def __getitem__(self, item):
        return self

    def is_floating_point(self):
        return False


class _FakeTorch:
    Tensor = _FakeTensor

    def inference_mode(self):
        return contextlib.nullcontext()


def _placement_ok(entry, _torch_mod):
    device = str(entry.get("device"))
    return True, {
        "supported": True,
        "reason": "fixture-placement",
        "expected_device": device,
        "parameter_devices": [device],
        "parameter_count": 1,
    }


def test_tripped_breaker_runs_zero_cuda_queries_and_routes_to_cpu(monkeypatch):
    rocm_recovery.enter_rocm_failure("cuda:3", RuntimeError("already poisoned HIP"))
    queries = []
    fallback_calls = []

    monkeypatch.setattr(asr, "_ensure_asr_snapshot_pin", lambda _preset: None)
    monkeypatch.setattr(asr, "_fallback_snapshot_pin", lambda *a, **k: None)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_QueryForbiddenTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda device: queries.append(("resolve", device)))

    def forbidden_canonical(*args, **kwargs):
        queries.append(("canonical", args, kwargs))
        raise AssertionError("canonicalization queried the poisoned HIP context")

    monkeypatch.setattr(asr, "canonical_cuda_device", forbidden_canonical)
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("GPU forward entered")),
    )

    def fake_worker_fallback(**kwargs):
        fallback_calls.append(kwargs)
        return types.SimpleNamespace(text="cpu-after-breaker")

    monkeypatch.setattr(ACW, "run_asr_cpu_fallback", fake_worker_fallback)
    evidence = {}
    audio = np.full(16000, 0.2, dtype=np.float32)
    assert asr.transcribe_slice(
        audio, preset="kana-whisper", device="cuda:0", evidence_out=evidence,
    ) == "cpu-after-breaker"
    assert queries == []
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["failure_stage"] == "gpu_device_probe"
    assert evidence["failure"]["type"] == "AsrGpuError"
    assert evidence["executed"] is False


def test_breaker_registration_uses_text_canonical_index_without_torch_query():
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
        monkeypatch.setattr(
            asr, "canonical_cuda_device",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("breaker registration used torch canonicalizer")
            ),
        )
        cause = RuntimeError("deferred HIP synchronisation failed")
        error = asr.AsrGpuError(
            "HIP failed", stage="gpu_forward",
            requested_device="cuda", actual_device=None,
            cause_type="RuntimeError",
        )
        error.__cause__ = cause

        def invoke():
            raise error

        with pytest.raises(asr.AsrGpuError) as caught:
            asr._run_with_rocm_execution_guard(
                _QueryForbiddenTorch(), ("cuda:0",), invoke,
            )
        assert caught.value is error
        state = rocm_recovery.rocm_failure_state()
        assert state is not None
        assert state.device == "cuda:0"
        assert state.error_type == "RuntimeError"
    finally:
        monkeypatch.undo()


def test_first_hip_normalization_failure_queries_once_and_records_real_index(monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    canonical_calls = []
    fallback_calls = []

    monkeypatch.setattr(asr, "_ensure_asr_snapshot_pin", lambda _preset: None)
    monkeypatch.setattr(asr, "_fallback_snapshot_pin", lambda *a, **k: None)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_QueryForbiddenTorch(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")

    def failing_canonical(device, torch=None):
        canonical_calls.append((device, torch is not None))
        raise GpuInferenceError("HIP initialization failed while querying device index")

    monkeypatch.setattr(asr, "canonical_cuda_device", failing_canonical)
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("GPU forward entered")),
    )
    monkeypatch.setattr(
        ACW, "run_asr_cpu_fallback",
        lambda **kwargs: (
            fallback_calls.append(kwargs)
            or types.SimpleNamespace(text="cpu-after-probe")
        ),
    )
    audio = np.full(16000, 0.2, dtype=np.float32)
    evidence = {}
    assert asr.transcribe_slice(
        audio, preset="kana-whisper", device="cuda:0", evidence_out=evidence,
    ) == "cpu-after-probe"
    assert canonical_calls == [("cuda:0", True)]
    state = rocm_recovery.rocm_failure_state()
    assert state is not None and state.device == "cuda:0"
    assert state.error_type == "GpuInferenceError"
    assert evidence["failure"]["stage"] == "gpu_device_probe"
    assert len(fallback_calls) == 1

    assert asr.transcribe_slice(audio, preset="kana-whisper", device="cuda:0") == "cpu-after-probe"
    assert canonical_calls == [("cuda:0", True)]
    assert len(fallback_calls) == 2


def test_malformed_cuda_config_rejects_before_worker_or_notice(monkeypatch):
    notices = []
    monkeypatch.setattr(
        asr, "_import_ml",
        lambda: (_ for _ in ()).throw(AssertionError("torch imported for bad config")),
    )
    monkeypatch.setattr(
        ACW, "run_asr_cpu_fallback",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("CPU worker reached")),
    )
    with notice_scope(notices.append), pytest.raises(GpuConfigurationError):
        asr.transcribe_slice(
            np.full(16000, 0.2, dtype=np.float32),
            preset="kana-whisper", device="cuda:bogus",
        )
    assert notices == []


class _WhisperLoaderTransformer:
    def __init__(self, first_error, events):
        self.events = events

        class _Primary:
            @staticmethod
            def from_pretrained(source, **kwargs):
                events.append(("primary", str(source), dict(kwargs)))
                if first_error is not None:
                    raise first_error
                return types.SimpleNamespace(generation_config=None)

        class _Fallback:
            @staticmethod
            def from_pretrained(source, **kwargs):
                events.append(("fallback", str(source), dict(kwargs)))
                return types.SimpleNamespace(generation_config=None)

        class _Processor:
            @staticmethod
            def from_pretrained(source, **kwargs):
                events.append(("processor", str(source), dict(kwargs)))
                return object()

        self.WhisperForConditionalGeneration = _Primary
        self.AutoModelForSpeechSeq2Seq = _Fallback
        self.AutoProcessor = _Processor


def _load_whisper_with(monkeypatch, first_error):
    events = []
    transformers = _WhisperLoaderTransformer(first_error, events)
    torch_mod = _FakeTorch()

    def fake_cached(engine, model_id, device, builder, *, cancel=None, snapshot_pin=None):
        return builder(torch_mod, transformers, "/fixture/whisper", {"local_files_only": True}, device)

    monkeypatch.setattr(asr, "_load_cached_model", fake_cached)
    monkeypatch.setattr(asr, "_whisper_dtype", lambda _torch, _dev: "float16")
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(
        asr, "_move_model_with_fallback",
        lambda model, _torch, dev, _dtype: (dev, "float16"),
    )
    return events


def test_whisper_loader_keeps_ordinary_architecture_fallback(monkeypatch):
    events = _load_whisper_with(
        monkeypatch,
        RuntimeError("Unrecognized model architecture for this fixture"),
    )
    model, _processor, device, _dtype = asr.load_whisper_asr(
        "fixture-whisper", device="cuda:0",
    )
    assert [event[0] for event in events] == ["primary", "fallback", "processor"]
    assert device == "cuda:0"
    assert model.generation_config is None


def test_whisper_loader_hip_failure_does_not_try_second_architecture(monkeypatch):
    cause = RuntimeError("HIP error: unspecified launch failure")
    events = _load_whisper_with(monkeypatch, cause)
    with pytest.raises(asr.AsrGpuError) as caught:
        asr.load_whisper_asr("fixture-whisper", device="cuda:0")
    assert [event[0] for event in events] == ["primary"]
    assert caught.value.__cause__ is cause
    assert caught.value.stage == "model_load"
    assert caught.value.requested_device == "cuda:0"


def test_whisper_loader_cancellation_is_not_swallowed(monkeypatch):
    cancelled = asr.Cancelled()
    events = _load_whisper_with(monkeypatch, cancelled)
    with pytest.raises(asr.Cancelled) as caught:
        asr.load_whisper_asr("fixture-whisper", device="cuda:0")
    assert caught.value is cancelled
    assert [event[0] for event in events] == ["primary"]


class _DecodeProcessor:
    def __init__(self, fail_text=None, good_text="かな"):
        self.fail_text = fail_text
        self.good_text = good_text
        self.decode_calls = 0
        self.feature_extractor = self._extract
        self.tokenizer = types.SimpleNamespace(eos_token_id=None, pad_token_id=None)

    def _extract(self, audio, **kwargs):
        return types.SimpleNamespace(
            input_features=_FakeTensor((1, 80, 3000)), attention_mask=None,
        )

    def __call__(self, *args, **kwargs):
        return {"input_ids": _FakeTensor((1, 3))}

    def apply_chat_template(self, *args, **kwargs):
        return "fixture prompt"

    def batch_decode(self, *args, **kwargs):
        self.decode_calls += 1
        if self.fail_text is not None and self.decode_calls == 1:
            raise RuntimeError(self.fail_text)
        return [self.good_text]


class _CountingModel:
    def __init__(self):
        self.generate_calls = 0
        self.generation_config = None

    def generate(self, *args, **kwargs):
        self.generate_calls += 1
        return _FakeTensor((1, 6))


def _run_engine_decode(monkeypatch, engine, fail_text):
    preset_name = {
        "whisper": "kana-whisper",
        "qwen2_5_omni": "qwen2.5-omni",
        "qwen3_asr": "qwen3-asr",
    }[engine]
    p = asr.get_preset(preset_name)
    good_text = "language Japanese<asr_text>かな" if engine == "qwen3_asr" else "かな"
    processor = _DecodeProcessor(fail_text=fail_text, good_text=good_text)
    gpu_model, cpu_model = _CountingModel(), _CountingModel()

    def make_entry(model, device, fp):
        return {
            "model": model, "processor": processor, "device": device, "dtype": None,
            "_source_snapshot": f"/fixture/{fp}", "_source_snapshot_fingerprint": fp,
            "_source_snapshot_verified_after_load": True,
        }

    gpu_entry = make_entry(gpu_model, "cuda:0", "fp-gpu")
    cpu_entry = make_entry(cpu_model, "cpu", "fp-cpu")
    loader_calls = []

    def loader(model_id, device="auto", **kwargs):
        loader_calls.append(str(device))
        return cpu_entry if str(device) == "cpu" else gpu_entry

    for name in ("load_whisper_asr", "load_qwen2_5_omni", "load_qwen3_asr"):
        monkeypatch.setattr(asr, name, loader)
    fake_torch = _FakeTorch()
    fake_torch.float16 = "float16"
    monkeypatch.setattr(asr, "_import_ml", lambda: (fake_torch, object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "_verify_model_placement", _placement_ok)

    x = np.full(16000, 0.2, dtype=np.float32)
    evidence = {}
    if engine == "whisper":
        call = lambda: asr._transcribe_whisper(p, x, "cuda:0", None, evidence=evidence)
    elif engine == "qwen2_5_omni":
        call = lambda: asr._transcribe_qwen2_5_omni(
            p, x, "cuda:0", "", None, evidence=evidence,
        )
    else:
        call = lambda: asr._transcribe_qwen3_asr(p, x, "cuda:0", None, evidence=evidence)
    return call, {
        "preset": p, "processor": processor, "gpu_model": gpu_model, "cpu_model": cpu_model,
        "gpu_entry": gpu_entry, "cpu_entry": cpu_entry, "loader_calls": loader_calls,
        "evidence": evidence,
    }


@pytest.mark.parametrize(
    "engine", ["whisper", "qwen2_5_omni", "qwen3_asr"],
)
def test_ordinary_decode_error_propagates_without_gpu_breaker_or_retry(monkeypatch, engine):
    call, fixture = _run_engine_decode(
        monkeypatch, engine, "invalid tokenizer config (fixture)",
    )
    p = fixture["preset"]
    cache_key = (p.engine, p.model_id, "cuda:0")
    sentinel = {"model": object(), "processor": object(), "device": "cuda:0"}
    asr._ASR_CACHE[cache_key] = sentinel
    with pytest.raises(RuntimeError, match="invalid tokenizer config") as caught:
        call()
    assert type(caught.value) is RuntimeError
    assert fixture["gpu_model"].generate_calls == 1
    assert fixture["cpu_model"].generate_calls == 0
    assert fixture["loader_calls"] == ["cuda:0"]
    assert fixture["processor"].decode_calls == 1
    assert asr._ASR_CACHE[cache_key] is sentinel
    assert (p.engine, p.model_id, "cpu") not in asr._ASR_CACHE
    assert rocm_recovery.rocm_failure_state() is None
    assert fixture["evidence"]["executed"] is False
    assert fixture["evidence"]["failure"]["type"] == "RuntimeError"
    assert fixture["evidence"]["attempts"][-1]["outcome"] == "failed:RuntimeError"


@pytest.mark.parametrize(
    "engine", ["whisper", "qwen2_5_omni", "qwen3_asr"],
)
def test_deferred_hip_decode_error_is_gpu_fault_for_all_engines(monkeypatch, engine):
    cause_text = "HIP error: unspecified launch failure"
    call, fixture = _run_engine_decode(monkeypatch, engine, cause_text)
    p = fixture["preset"]
    cache_key = (p.engine, p.model_id, "cuda:0")
    sentinel = {"model": object(), "processor": object(), "device": "cuda:0"}
    asr._ASR_CACHE[cache_key] = sentinel
    with pytest.raises(asr.AsrGpuError) as caught:
        call()
    error = caught.value
    assert error.stage == "gpu_forward"
    assert error.cause_type == "RuntimeError"
    assert error.__cause__ is not None and type(error.__cause__) is RuntimeError
    assert cause_text in str(error.__cause__)
    assert fixture["gpu_model"].generate_calls == 1
    assert fixture["cpu_model"].generate_calls == 0
    assert fixture["loader_calls"] == ["cuda:0"]
    assert fixture["processor"].decode_calls == 1
    assert asr._ASR_CACHE[cache_key] is sentinel
    assert (p.engine, p.model_id, "cpu") not in asr._ASR_CACHE
    state = rocm_recovery.rocm_failure_state()
    assert state is not None and state.device == "cuda:0"
    assert fixture["evidence"]["failure"]["type"] == "AsrGpuError"


def test_mps_ordinary_decode_error_does_not_retry_move_or_pollute_cache(monkeypatch):
    p = asr.get_preset("kana-whisper")
    processor = _DecodeProcessor(fail_text="invalid tokenizer config on host")
    model = _CountingModel()
    entry = {
        "model": model, "processor": processor, "device": "mps", "dtype": None,
        "_source_snapshot": "/fixture/mps", "_source_snapshot_fingerprint": "fp-mps",
    }
    loader_calls = []

    def loader(model_id, device="auto", **kwargs):
        loader_calls.append(str(device))
        return entry

    monkeypatch.setattr(asr, "load_whisper_asr", loader)
    fake_torch = _FakeTorch()
    monkeypatch.setattr(asr, "_import_ml", lambda: (fake_torch, object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
    monkeypatch.setattr(asr, "_verify_model_placement", _placement_ok)
    mps_key = ("whisper", p.model_id, "mps")
    cpu_key = ("whisper", p.model_id, "cpu")
    sentinel = {"device": "mps", "tag": "mps-cache-sentinel"}
    asr._ASR_CACHE[mps_key] = sentinel

    evidence = {}
    with pytest.raises(RuntimeError, match="invalid tokenizer config on host") as caught:
        asr._transcribe_whisper(
            p, np.full(16000, 0.2, dtype=np.float32), "mps", None, evidence=evidence,
        )
    assert type(caught.value) is RuntimeError
    assert loader_calls == ["mps"]
    assert model.generate_calls == 1
    assert processor.decode_calls == 1
    assert asr._ASR_CACHE[mps_key] is sentinel
    assert cpu_key not in asr._ASR_CACHE
    assert evidence["failure"]["type"] == "RuntimeError"
    assert evidence["attempts"][-1]["outcome"] == "failed:RuntimeError"


def test_non_rocm_cuda_keeps_original_success_and_error_without_device_probe(monkeypatch):
    p = asr.get_preset("kana-whisper")
    x = np.full(16000, 0.2, dtype=np.float32)
    for fail_text in (None, "ordinary CUDA host decode error"):
        asr._ASR_CACHE.clear()
        processor = _DecodeProcessor(fail_text=fail_text)
        model = _CountingModel()
        entry = {
            "model": model, "processor": processor, "device": "cuda:0", "dtype": None,
            "_source_snapshot": "/fixture/cuda", "_source_snapshot_fingerprint": "fp-cuda",
        }
        loader_calls = []
        monkeypatch.setattr(
            asr, "load_whisper_asr",
            lambda model_id, device="auto", **kw: (
                loader_calls.append(str(device)) or entry
            ),
        )
        fake_torch = _FakeTorch()

        def forbidden_cuda(*args, **kwargs):
            raise AssertionError("non-ROCm CUDA path queried torch.cuda.current_device")

        fake_torch.cuda = types.SimpleNamespace(current_device=forbidden_cuda)
        monkeypatch.setattr(asr, "_import_ml", lambda: (fake_torch, object()))
        monkeypatch.setattr(asr, "is_rocm", lambda _torch: False)
        monkeypatch.setattr(asr, "_verify_model_placement", _placement_ok)
        key = ("whisper", p.model_id, "cuda:0")
        sentinel = {"device": "cuda:0", "tag": "non-rocm-cache"}
        asr._ASR_CACHE[key] = sentinel
        if fail_text is None:
            assert asr._transcribe_whisper(p, x, "cuda:0", None) == "かな"
        else:
            with pytest.raises(RuntimeError, match=fail_text):
                asr._transcribe_whisper(p, x, "cuda:0", None)
        assert loader_calls == ["cuda:0"]
        assert model.generate_calls == 1
        assert processor.decode_calls == 1
        assert asr._ASR_CACHE[key] is sentinel
        assert ("whisper", p.model_id, "cpu") not in asr._ASR_CACHE
        assert rocm_recovery.rocm_failure_state() is None


def test_preprocessed_keyword_only_and_valid_audio_skips_preparation(monkeypatch):
    parameter = inspect.signature(asr.transcribe_slice).parameters["preprocessed"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is False

    p = asr.get_preset("kana-whisper")
    seen = []
    monkeypatch.setattr(
        asr, "_prep_slice",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("_prep_slice ran for preprocessed audio")),
    )
    monkeypatch.setattr(asr, "resolve_device", lambda device: device)
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda preset, audio, device, cancel, evidence=None: seen.append((preset, audio, device)) or "preprocessed-ok",
    )
    one_sample = np.array([0.25], dtype=np.float32)
    base = np.full(8, 0.25, dtype=np.float32)
    non_contiguous = base[::2]
    max_samples = int(asr.MAX_SLICE_SECONDS * 16000)
    maximum = np.zeros(max_samples, dtype=np.float32)
    for audio in (one_sample, non_contiguous, maximum):
        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="cpu", preprocessed=True,
        ) == "preprocessed-ok"
        assert seen[-1][1] is audio
        assert seen[-1][0] is p
        assert seen[-1][2] == "cpu"

    # Default/False external behavior still calls preparation, including its
    # silence filter, and returns an empty transcript without entering a model.
    prep_calls = []
    monkeypatch.setattr(
        asr, "_prep_slice",
        lambda audio, *, min_s=asr.MIN_SLICE_SECONDS: prep_calls.append((audio, min_s)) or None,
    )
    silent = np.zeros(16000, dtype=np.float32)
    seen_before = len(seen)
    for kwargs in ({}, {"preprocessed": False}):
        assert asr.transcribe_slice(
            silent, preset="kana-whisper", device="cpu", **kwargs,
        ) == ""
    assert len(seen) == seen_before
    assert [call[0] for call in prep_calls] == [silent, silent]
    assert [call[1] for call in prep_calls] == [asr.MIN_SLICE_SECONDS, asr.MIN_SLICE_SECONDS]


@pytest.mark.parametrize(
    ("audio", "error_type"),
    [
        ([0.1], TypeError),
        (np.zeros((2, 2), dtype=np.float32), ValueError),
        (np.zeros(4, dtype=np.float16), TypeError),
        (np.zeros(0, dtype=np.float32), ValueError),
        (np.zeros(int(asr.MAX_SLICE_SECONDS * 16000) + 1, dtype=np.float32), ValueError),
        (np.array([np.nan], dtype=np.float32), ValueError),
        (np.array([np.inf], dtype=np.float32), ValueError),
        (np.array([1.0001], dtype=np.float32), ValueError),
        (np.array([-1.0001], dtype=np.float32), ValueError),
    ],
)
def test_preprocessed_rejects_invalid_audio_without_model_work(monkeypatch, audio, error_type):
    model_entered = []
    monkeypatch.setattr(
        asr, "_transcribe_whisper",
        lambda *a, **k: model_entered.append(True) or "unexpected",
    )
    with pytest.raises(error_type):
        asr.transcribe_slice(
            audio, preset="kana-whisper", device="cpu", preprocessed=True,
        )
    assert model_entered == []


class _SnapshotSession:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.pin = None
        self.closed = False
        self.cpu_route_locked = False
        self.prepare_calls = []

    def prepare_before_gpu(self, snapshot_path=None, expected_fingerprint=None):
        self.prepare_calls.append((snapshot_path, expected_fingerprint))
        if self.pin is None:
            path = snapshot_path if snapshot_path is not None else self.snapshot
            self.pin = ACW.build_snapshot_pin(path, expected_fingerprint=expected_fingerprint)
        else:
            self.pin = ACW.verify_snapshot_pin(self.pin)
        return self.pin


def test_two_slices_reuse_verified_pin_and_only_hash_at_boundaries(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    session = _SnapshotSession(snapshot)
    manifest_calls = []
    real_manifest = ACW._snapshot_manifest

    def counted_manifest(path):
        manifest_calls.append(str(path))
        return real_manifest(path)

    monkeypatch.setattr(ACW, "_snapshot_manifest", counted_manifest)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snapshot)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    fake_torch = _FakeTorch()
    monkeypatch.setattr(asr, "_import_ml", lambda: (fake_torch, object()))
    monkeypatch.setattr(asr, "_verify_model_placement", _placement_ok)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: str(tmp_path))
    monkeypatch.setattr(
        ACW, "run_asr_cpu_fallback",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("success path spawned CPU worker")),
    )
    model_loads = []

    def fake_transcribe(preset, audio, device, cancel, evidence=None):
        assert device == "cuda:0"

        def builder(torch_mod, transformers, source, kwargs, target):
            model_loads.append(str(source))
            return types.SimpleNamespace(generation_config=None), object(), target, "float16"

        entry = asr._load_cached_model("whisper", preset.model_id, device, builder)
        return asr._run_with_cpu_fallback(
            preset, entry, device,
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("ROCm retried loader on CPU")),
            lambda cur: f"loaded:{cur['device']}",
            evidence=evidence,
        )

    monkeypatch.setattr(asr, "_transcribe_whisper", fake_transcribe)
    audio = np.full(16000, 0.2, dtype=np.float32)
    counts_per_call = []
    evidences = []
    for _ in range(2):
        before = len(manifest_calls)
        evidence = {}
        assert asr.transcribe_slice(
            audio, preset="kana-whisper", device="cuda:0",
            fallback_session=session, evidence_out=evidence,
        ) == "loaded:cuda:0"
        counts_per_call.append(len(manifest_calls) - before)
        evidences.append(evidence)

    assert counts_per_call == [2, 1]
    assert len(manifest_calls) == 3
    assert len(model_loads) == 1
    assert session.pin is not None
    pin = session.pin
    assert evidences[0]["model_cache_hit"] is False
    assert evidences[1]["model_cache_hit"] is True
    for evidence in evidences:
        assert evidence["model_snapshot"] == str(pin.path)
        assert evidence["model_snapshot_fingerprint"] == pin.fingerprint
        assert evidence["loaded_model_snapshot"] == str(pin.path)
        assert evidence["loaded_model_snapshot_fingerprint"] == pin.fingerprint
        assert evidence["effective_device"] == "cuda:0"


def test_model_load_post_verifies_bytes_and_rejects_mid_load_change(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    pin = ACW.build_snapshot_pin(snapshot)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: str(tmp_path))

    def mutating_builder(torch_mod, transformers, source, kwargs, target):
        (snapshot / "weights.txt").write_text("replaced during load\n", encoding="utf-8")
        return types.SimpleNamespace(), object(), target, "float16"

    # A changed local snapshot is a source-integrity failure, not evidence
    # that the ROCm runtime failed.  In particular, do not poison the GPU
    # breaker or report this as a GPU fallback failure.
    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        asr._load_cached_model(
            "whisper", "fixture-whisper", "cuda:0", mutating_builder,
            snapshot_pin=pin,
        )
    assert caught.value.stage == "cpu_prepare"
    assert caught.value.reason_code == "cpu_prepare_failed"
    assert caught.value.source_failure is True
    assert caught.value.gpu_failure_confirmed is False
    assert isinstance(caught.value.__cause__, ValueError)
    assert ("whisper", "fixture-whisper", "cuda:0") not in asr._ASR_CACHE


def test_cached_entry_and_evidence_carry_loaded_identity_not_request_copy(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    pin = ACW.build_snapshot_pin(snapshot)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: device)
    monkeypatch.setattr(asr, "_import_ml", lambda: (_FakeTorch(), object()))
    monkeypatch.setattr(asr, "_verify_model_placement", _placement_ok)
    monkeypatch.setattr(asr, "asr_cache_dir", lambda _model_id: str(tmp_path))

    def builder(torch_mod, transformers, source, kwargs, target):
        return types.SimpleNamespace(), object(), target, "float16"

    entry = asr._load_cached_model(
        "whisper", "fixture-whisper", "cuda:0", builder, snapshot_pin=pin,
    )
    assert entry["_source_snapshot"] == str(pin.path)
    assert entry["_source_snapshot_fingerprint"] == pin.fingerprint
    assert entry["_source_snapshot_verified_after_load"] is True
    cached = asr._ASR_CACHE[("whisper", "fixture-whisper", "cuda:0")]
    assert cached["_source_snapshot"] == str(pin.path)
    assert cached["_source_snapshot_fingerprint"] == pin.fingerprint

    p = asr.get_preset("kana-whisper")
    evidence = {
        "model_snapshot": "/stale-request-path",
        "model_snapshot_fingerprint": "stale-request-fingerprint",
        "loaded_model_snapshot": "/stale-request-path",
        "loaded_model_snapshot_fingerprint": "stale-request-fingerprint",
    }
    assert asr._run_with_cpu_fallback(
        p, entry, "cuda:0",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("loader retried")),
        lambda _cur: "ok", evidence=evidence,
    ) == "ok"
    assert evidence["model_snapshot"] == str(pin.path)
    assert evidence["model_snapshot_fingerprint"] == pin.fingerprint
    assert evidence["loaded_model_snapshot"] == str(pin.path)
    assert evidence["loaded_model_snapshot_fingerprint"] == pin.fingerprint
    assert evidence["loaded_model_snapshot_fingerprint"] != "stale-request-fingerprint"
