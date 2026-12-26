"""Round-6 remediation regressions for strict ROCm/CTC loading.

These tests are fully local: a tiny snapshot directory plus in-memory fake
``torch``/``transformers`` modules.  The real subprocess worker is exercised
with the existing round-5 fake ML fixture (no network, GPU, or real weights).
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align import gpu as GPU
from kara_align.align.backends import rocm_fallback as RF
from kara_align.align.backends import rocm_recovery as RR
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.interfaces import Cancelled, CancelToken

_r5_spec = importlib.util.spec_from_file_location(
    "_round5_cpu_fixture", Path(__file__).with_name("test_rocm_cpu_fallback.py"),
)
R5 = importlib.util.module_from_spec(_r5_spec)
_r5_spec.loader.exec_module(R5)

SNAP_ID = "fixture/mms-ctc-r6"


@pytest.fixture(autouse=True)
def _isolate():
    RR._reset_rocm_recovery_state_for_tests()
    W._MODEL_CACHE.clear()
    yield
    RR._reset_rocm_recovery_state_for_tests()
    W._MODEL_CACHE.clear()


def _snapshot(root: Path, weights: bytes = b"A" * 4096) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "wav2vec2",
        "conv_kernel": [10, 3, 3, 2],
        "conv_stride": [5, 2, 2, 2],
        "vocab_size": 4,
        "pad_token_id": 0,
    }), encoding="utf-8")
    (root / "vocab.json").write_text(json.dumps({
        "<pad>": 0, "a": 1, "|": 2, "<unk>": 3,
    }), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Wav2Vec2CTCTokenizer",
        "word_delimiter_token": "|",
    }), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps({
        "sampling_rate": 16000, "do_normalize": True,
    }), encoding="utf-8")
    (root / "pytorch_model.bin").write_bytes(weights)
    return root


def _swap_same_size(root: Path, replacement: bytes = b"B" * 4096) -> tuple[int, int]:
    """Replace the weight bytes while preserving size and mtime."""
    weights = root / "pytorch_model.bin"
    before = weights.stat()
    assert before.st_size == len(replacement)
    weights.write_bytes(replacement)
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = weights.stat()
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
    return after.st_size, after.st_mtime_ns


class _Controller:
    def __init__(self):
        self.events: list[object] = []
        self.model_hook = None
        self.feature_hook = None
        self.feature_failure: BaseException | None = None
        self.torch = self._make_torch()
        self.transformers = self._make_transformers()

    @staticmethod
    def _make_torch():
        class _Cuda:
            def is_available(self):
                raise AssertionError("explicit cuda device must not query torch.cuda")

            def current_device(self):
                raise AssertionError("explicit cuda device must not query torch.cuda")

            def device_count(self):
                raise AssertionError("explicit cuda device must not query torch.cuda")

        class _Mps:
            def is_available(self):
                return False

        return SimpleNamespace(
            version=SimpleNamespace(hip="6.4-fixture"),
            cuda=_Cuda(),
            backends=SimpleNamespace(mps=_Mps()),
        )

    def _make_transformers(self):
        ctrl = self

        class _Config:
            pad_token_id = 0
            vocab_size = 4
            conv_kernel = [10, 3, 3, 2]
            conv_stride = [5, 2, 2, 2]

        class _Model:
            def __init__(self):
                self.config = _Config()
                self.device = "cpu"

            def eval(self):
                ctrl.events.append("model_eval")
                return self

            def to(self, device):
                self.device = str(device)
                ctrl.events.append(("model_to", self.device))
                return self

            def parameters(self):
                return [SimpleNamespace(device=self.device)]

            def buffers(self):
                return []

            def __call__(self, *_args, **_kwargs):
                ctrl.events.append("model_forward")
                raise AssertionError("loading must never run a forward pass")

        class _Tokenizer:
            pad_token_id = 0
            word_delimiter_token = "|"
            all_special_tokens = ["<pad>", "<unk>"]

            def get_vocab(self):
                return {"<pad>": 0, "a": 1, "|": 2, "<unk>": 3}

        class _Feature:
            sampling_rate = 16000
            do_normalize = True

        class _AutoConfig:
            @classmethod
            def from_pretrained(cls, source, **_kwargs):
                ctrl.events.append(("config_load", str(source)))
                return _Config()

        class _AutoTokenizer:
            @classmethod
            def from_pretrained(cls, source, **_kwargs):
                ctrl.events.append(("tokenizer_load", str(source)))
                return _Tokenizer()

        class _AutoFeature:
            @classmethod
            def from_pretrained(cls, source, **_kwargs):
                ctrl.events.append(("feature_load", str(source)))
                if ctrl.feature_hook is not None:
                    ctrl.feature_hook(Path(source))
                if ctrl.feature_failure is not None:
                    raise ctrl.feature_failure
                return _Feature()

        class _Wav2Vec2:
            @classmethod
            def from_pretrained(cls, source, **_kwargs):
                ctrl.events.append(("model_load", str(source)))
                if ctrl.model_hook is not None:
                    ctrl.model_hook(Path(source))
                return _Model()

        return SimpleNamespace(
            AutoConfig=_AutoConfig,
            AutoTokenizer=_AutoTokenizer,
            AutoFeatureExtractor=_AutoFeature,
            Wav2Vec2ForCTC=_Wav2Vec2,
        )


def _install(monkeypatch, controller: _Controller) -> None:
    monkeypatch.setattr(W, "_import_ml", lambda: (controller.torch, controller.transformers))


def _backend(snapshot: Path, device: str = "cuda:0", **kwargs):
    return W.Wav2Vec2CTCBackend(
        model_id=SNAP_ID, revision=None, device=device, source_hint=str(snapshot), **kwargs,
    )


# ---------------------------------------------------------------------------
# P1-3: strict ROCm feature-config failures are never "missing defaults"
# ---------------------------------------------------------------------------

def test_strict_rocm_feature_hip_fault_is_typed_and_never_published(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    ctrl.feature_failure = RuntimeError(
        "HIP error: an illegal memory access was encountered",
    )
    _install(monkeypatch, ctrl)
    backend = _backend(snapshot)

    with pytest.raises(W.GpuInferenceError) as caught:
        backend._load_gpu_strict()

    err = caught.value
    assert getattr(err, "rocm_recoverable", False) is True
    assert RR.rocm_process_requires_recovery() is True
    assert backend._entry is None
    assert W._MODEL_CACHE == {}
    assert "model_forward" not in ctrl.events
    assert ("model_to", "cuda:0") in ctrl.events

    # The poisoned process cannot cache, probe, or reload on a later attempt.
    calls = len(ctrl.events)
    with pytest.raises(W.GpuInferenceError):
        backend._load()
    assert len(ctrl.events) == calls
    assert W._MODEL_CACHE == {}


def test_strict_metadata_hip_fault_quarantines_parent_and_blocks_property_reload(
    tmp_path, monkeypatch,
):
    """A HIP fault during the first metadata read is a parent-side GPU fault.

    It must create a typed pending failure and trip the PID breaker in the
    same guarded operation.  Reading sample_rate/info afterwards must not
    retry AutoFeatureExtractor or lazily load/publish GPU weights in the
    poisoned parent, even if the runtime would succeed on a later call.
    """
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    ctrl.feature_failure = RuntimeError(
        "HIP error: context is destroyed",
    )
    _install(monkeypatch, ctrl)
    monkeypatch.setattr(W, "resolve_torch_device", lambda _torch, _requested: "cuda:0")
    monkeypatch.setattr(W, "canonical_cuda_device", lambda value, **_kwargs: value)
    backend = _backend(snapshot)

    with pytest.raises(W.GpuExecutionFailure) as caught:
        backend.info()

    failure = caught.value
    assert getattr(failure, "rocm_recoverable", False) is True
    assert failure.rocm_must_trip_breaker is True
    assert failure.rocm_stage == "gpu_load"
    assert backend._pending_gpu_failure is failure
    assert backend._metadata_runtime_failure is failure
    assert RR.rocm_process_requires_recovery() is True
    assert RR.rocm_failure_state() is not None
    assert backend._entry is None
    assert backend._metadata_entry is None
    assert W._MODEL_CACHE == {}
    assert "model_load" not in ctrl.events
    assert "model_to" not in [event[0] for event in ctrl.events if isinstance(event, tuple)]
    assert "model_forward" not in ctrl.events
    assert backend._runtime_evidence["forward_calls"] == 0

    # Even if the transient fault disappears, this poisoned instance cannot
    # re-enter the runtime through a metadata property or another info call.
    ctrl.feature_failure = None
    calls = list(ctrl.events)
    with pytest.raises(W.GpuExecutionFailure) as again:
        _ = backend.sample_rate
    assert again.value is failure
    with pytest.raises(W.GpuExecutionFailure) as third:
        backend.info()
    assert third.value is failure
    assert ctrl.events == calls
    assert backend._entry is None
    assert backend._metadata_entry is None
    assert W._MODEL_CACHE == {}
    assert backend._runtime_evidence["forward_calls"] == 0


@pytest.mark.parametrize("exc_factory", [
    lambda: Cancelled("user cancelled during feature load"),
    lambda: RF.WorkerAdmissionBlocked(),
    lambda: RF.WorkerSpawnCleanupError(RuntimeError("spawn cleanup pending")),
])
def test_strict_rocm_feature_cancel_and_managed_faults_propagate_unchanged(
    tmp_path, monkeypatch, exc_factory,
):
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    planted = exc_factory()
    ctrl.feature_failure = planted
    _install(monkeypatch, ctrl)
    backend = _backend(snapshot)

    with pytest.raises(type(planted)) as caught:
        backend._load_gpu_strict()

    assert caught.value is planted
    assert backend._entry is None
    assert W._MODEL_CACHE == {}
    assert "model_forward" not in ctrl.events


def test_plain_feature_failures_keep_historical_16000hz_defaults(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    ctrl.feature_failure = OSError("preprocessor_config.json missing or incompatible")
    _install(monkeypatch, ctrl)

    torch, transformers = ctrl.torch, ctrl.transformers
    assert W._load_feature_extractor_config(
        transformers, str(snapshot), {}, SNAP_ID, strict=True,
    ) == (16000, True)
    assert W._load_feature_extractor_config(
        transformers, str(snapshot), {}, SNAP_ID, strict=False,
    ) == (16000, True)

    backend = _backend(snapshot)
    entry = backend._load_gpu_strict()
    assert entry["sample_rate"] == 16000
    assert entry["do_normalize"] is True
    assert backend._entry is entry
    assert RR.rocm_process_requires_recovery() is False
    assert "model_forward" not in ctrl.events


# ---------------------------------------------------------------------------
# P1-4: provenance is verified after the real artifacts were read
# ---------------------------------------------------------------------------

def test_gpu_load_rejects_same_size_a_to_b_swap_during_model_load(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    seen: dict[str, object] = {}

    def swap_while_loading(path: Path) -> None:
        seen["size_mtime"] = _swap_same_size(path)

    ctrl.model_hook = swap_while_loading
    _install(monkeypatch, ctrl)
    backend = _backend(snapshot)

    with pytest.raises(W.GpuInferenceError) as caught:
        backend._load_gpu_strict()

    assert "来源" in str(caught.value) or "指纹" in str(caught.value)
    assert getattr(caught.value, "rocm_recoverable", False) is False
    assert backend._entry is None
    assert W._MODEL_CACHE == {}
    assert "model_forward" not in ctrl.events
    assert "tokenizer_load" in [e[0] for e in ctrl.events]
    assert (snapshot / "pytorch_model.bin").read_bytes() == b"B" * 4096
    assert seen["size_mtime"] == (
        (snapshot / "pytorch_model.bin").stat().st_size,
        (snapshot / "pytorch_model.bin").stat().st_mtime_ns,
    )


def test_gpu_publication_boundary_detects_swap_after_first_rehash(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path / "model")
    ctrl = _Controller()
    _install(monkeypatch, ctrl)
    backend = _backend(snapshot)
    real_verify = W._verify_loaded_model_source
    verifications = 0

    def verify_then_swap(*args, **kwargs):
        nonlocal verifications
        verifications += 1
        if verifications == 1:
            fingerprint = real_verify(*args, **kwargs)
            # Simulate A -> B landing immediately after the loader rehashed A,
            # but before the worker publishes the fresh cached entry.
            _swap_same_size(snapshot)
            return fingerprint
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(W, "_verify_loaded_model_source", verify_then_swap)

    with pytest.raises(W.GpuInferenceError):
        backend._load_gpu_strict()

    assert verifications == 2
    assert backend._entry is None
    assert W._MODEL_CACHE == {}
    assert "model_forward" not in ctrl.events


def test_cpu_fallback_loader_accepts_real_a_and_rejects_same_size_b(tmp_path, monkeypatch):
    good = _snapshot(tmp_path / "good")
    ctrl = _Controller()
    _install(monkeypatch, ctrl)
    backend = _backend(good, device="cpu", cpu_fallback=False)
    backend._cpu_fallback_worker = True
    backend.device = "cpu"
    entry = backend._load_cpu_for_fallback()
    pinned = backend._pinned_source
    assert pinned is not None
    assert entry["source_fingerprint"] == pinned.fingerprint == W._source_fingerprint(str(good))
    assert entry["source_identity"] == pinned.identity
    assert entry["model_source"] == pinned
    assert backend._runtime_evidence["model_device_verified"] is True
    assert "model_forward" not in ctrl.events

    W._MODEL_CACHE.clear()
    bad = _snapshot(tmp_path / "bad")
    ctrl2 = _Controller()
    ctrl2.model_hook = lambda path: _swap_same_size(path)
    _install(monkeypatch, ctrl2)
    bad_backend = _backend(bad, device="cpu", cpu_fallback=False)
    bad_backend._cpu_fallback_worker = True
    bad_backend.device = "cpu"
    original_fp = W._source_fingerprint(str(bad))
    with pytest.raises(W.GpuInferenceError):
        bad_backend._load_cpu_for_fallback()
    assert bad_backend._entry is None
    assert W._MODEL_CACHE == {}
    assert W._source_fingerprint(str(bad)) != original_fp


def test_parent_reverification_rejects_b_weights_under_a_receipt(tmp_path):
    snapshot = _snapshot(tmp_path / "model")
    identity = os.path.normcase(str(snapshot.resolve()))
    fingerprint = W._source_fingerprint(str(snapshot))
    expected = {"source_identity": identity, "source_fingerprint": fingerprint}
    RF._verify_fallback_result_source(expected, str(snapshot))  # honest A passes

    _swap_same_size(snapshot)
    assert W._source_fingerprint(str(snapshot)) != fingerprint
    with pytest.raises(RF.CpuFallbackError) as caught:
        RF._verify_fallback_result_source(expected, str(snapshot))
    assert caught.value.reason_code == "cpu_source_mismatch"
    assert caught.value.stage == "cpu_validation"


# ---------------------------------------------------------------------------
# P1-5: one authoritative device normalization across strict paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    (" ", "auto"), ("\t", "auto"), ("\n\t ", "auto"),
    (" CUDA:0\t", "cuda:0"), ("\tcpu\n", "cpu"),
])
def test_whitespace_device_uses_shared_normalization(raw, expected):
    normalized = GPU.normalize_torch_device_request(raw)
    assert normalized == expected
    backend = W.Wav2Vec2CTCBackend(model_id=SNAP_ID, revision=None, device=raw)
    assert backend.requested_device == normalized


def test_breaker_active_whitespace_never_imports_torch_or_runs_cpu_parent():
    RR.enter_rocm_failure("cuda:0", RuntimeError("HIP error: an illegal memory access was encountered"))
    assert RR.rocm_process_requires_recovery() is True
    for raw in (" ", "\t", " auto\n"):
        backend = W.Wav2Vec2CTCBackend(model_id=SNAP_ID, revision=None, device=raw)
        assert backend.requested_device == "auto"
        with pytest.raises(W.GpuInferenceError) as caught:
            backend._load()
        assert getattr(caught.value, "rocm_recoverable", False) is True
        with pytest.raises(W.GpuInferenceError):
            backend._ensure_device()
        with pytest.raises(W.GpuInferenceError):
            backend._is_rocm_execution_path(object())
        assert backend._entry is None
        assert W._MODEL_CACHE == {}


def test_breaker_does_not_taint_explicit_real_cpu(monkeypatch):
    RR.enter_rocm_failure("cuda:0", RuntimeError("HIP error: an illegal memory access was encountered"))
    _install(monkeypatch, _Controller())
    for raw in ("cpu", " CPU\t"):
        backend = W.Wav2Vec2CTCBackend(model_id=SNAP_ID, revision=None, device=raw)
        assert backend._ensure_device() == "cpu"
        assert backend._is_rocm_execution_path(object()) is False
        assert backend._entry is None


def test_rocm_cuda_request_still_fails_closed_after_breaker_without_torch():
    RR.enter_rocm_failure("cuda:0", RuntimeError("HIP error: an illegal memory access was encountered"))
    backend = W.Wav2Vec2CTCBackend(model_id=SNAP_ID, revision=None, device=" CUDA:0\t")
    assert backend.requested_device == "cuda:0"
    with pytest.raises(W.GpuInferenceError):
        backend._ensure_device()
    with pytest.raises(W.GpuInferenceError):
        backend._is_rocm_execution_path(object())
    assert backend._entry is None


# ---------------------------------------------------------------------------
# Real subprocess CPU worker: receipt must contain the verified actual hash
# ---------------------------------------------------------------------------

@pytest.fixture
def subprocess_fake_ml(tmp_path, monkeypatch):
    fake_dir = tmp_path / "fake_ml"
    fake_dir.mkdir()
    (fake_dir / "_kara_fake_ml.py").write_text(R5._FAKE_ML, encoding="utf-8")
    (fake_dir / "torch.py").write_text(R5._TORCH, encoding="utf-8")
    (fake_dir / "transformers.py").write_text(R5._TRANSFORMERS, encoding="utf-8")
    log_path = tmp_path / "fake_ml_events.jsonl"
    monkeypatch.setenv("KARA_FAKE_ML_LOG", str(log_path))
    monkeypatch.setenv("KARA_FAKE_HIP", "6.2-test")
    monkeypatch.delenv("KARA_FAKE_MODE", raising=False)
    monkeypatch.delenv("KARA_FAKE_CPU_DELAY_S", raising=False)
    monkeypatch.delenv(RF.CPU_FALLBACK_ENV_FLAG, raising=False)
    saved = {name: sys.modules.get(name) for name in ("torch", "transformers", "_kara_fake_ml")}
    monkeypatch.syspath_prepend(str(fake_dir))
    for name in saved:
        sys.modules.pop(name, None)
    importlib.import_module("torch")
    importlib.import_module("transformers")
    original_worker_env = RF._worker_environment

    def worker_env_with_fakes():
        env = original_worker_env()
        env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + str(fake_dir)
        return env

    monkeypatch.setattr(RF, "_worker_environment", worker_env_with_fakes)

    def events():
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        yield SimpleNamespace(directory=fake_dir, log=log_path, events=events)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def test_real_cpu_worker_receipt_comes_from_verified_snapshot(tmp_path, monkeypatch, subprocess_fake_ml):
    snapshot = R5._write_snapshot(tmp_path / "model")
    fingerprint = W._source_fingerprint(str(snapshot))
    backend = R5._new_auto_backend(snapshot)
    R5._install_no_runnable_card_probe(monkeypatch)
    captured: dict[str, object] = {}
    receipts: list[str] = []
    real_spawn = RF.spawn_worker
    real_validate = RF._validate_result

    def spawn_spy(cmd, **kwargs):
        request = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        captured["request_fp"] = request["source_fingerprint"]
        captured["expected_fp"] = request["expected"]["source_fingerprint"]
        return real_spawn(cmd, **kwargs)

    def validate_spy(path, request_id, expected, pid):
        with np.load(path, allow_pickle=False) as archive:
            receipts.append(str(archive["source_fingerprint"].item()))
        return real_validate(path, request_id, expected, pid)

    monkeypatch.setattr(RF, "spawn_worker", spawn_spy)
    monkeypatch.setattr(RF, "_validate_result", validate_spy)

    wave = R5._audio()
    emission = backend.emissions(wave, origin_samples=4321, cancel=CancelToken())

    assert emission.logp.shape == (R5._frame_count(wave.size), R5.VOCAB_SIZE)
    assert captured["request_fp"] == captured["expected_fp"] == fingerprint
    assert receipts == [fingerprint]
    worker_events = [e for e in subprocess_fake_ml.events() if e.get("op") == "model_from_pretrained"]
    assert worker_events and worker_events[-1]["pid"] != os.getpid()
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1


def test_real_cpu_worker_parent_rejects_snapshot_replaced_after_worker_done(tmp_path, monkeypatch):
    """The parent's post-exit rehash is a real boundary, not a receipt echo."""
    snapshot = _snapshot(tmp_path / "model")
    identity = os.path.normcase(str(snapshot.resolve()))
    expected = {
        "source_identity": identity,
        "source_fingerprint": W._source_fingerprint(str(snapshot)),
    }
    # The worker honestly loaded A and wrote A's receipt.  Then A -> B landed
    # before the parent's validation finished; the receipt alone must not win.
    _swap_same_size(snapshot)
    with pytest.raises(RF.CpuFallbackError) as caught:
        RF._verify_fallback_result_source(expected, str(snapshot))
    assert caught.value.reason_code == "cpu_source_mismatch"
