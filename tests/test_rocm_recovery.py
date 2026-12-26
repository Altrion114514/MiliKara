"""Isolated contract tests for ROCm classification and CPU-fallback handoff.

No real accelerator, model weights, transformers install or network access is
used.  This module is a fast contract/regression suite: it injects fake
transport, torch, transform and subprocess boundaries.  Real GPU execution and
isolated CPU worker behaviour are exercised separately by
``test_rocm_cpu_fallback.py`` and the acceptance smoke scripts.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest

from kara_align.align.backends import rocm_fallback as FB
from kara_align.align.backends import rocm_process as RP
from kara_align.align.backends import rocm_recovery as R
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.backends.rocm_recovery import GpuExecutionFailure
from kara_align.align.backends.chunking import conv_output_length, receptive_field
from kara_align.gpu import GpuInferenceError, GpuLaunchFailure, is_transient_launch_failure
from kara_align.interfaces import Cancelled, CancelToken, Emission
from kara_align.timebase import FrameMap

SR = 16000
KERNELS = [4]
STRIDES = [2]
HOP = 2
RF = 4
VOCAB = {"<pad>": 0, "a": 1, "|": 2, "[UNK]": 3}
SPECIAL = {"<pad>", "[UNK]"}
BLANK = 0
DELIM = 2
DELIMITER = "|"
SOURCE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_rocm_process_breaker():
    W._reset_rocm_recovery_state_for_tests()
    for name in (
        "KARA_ALIGN_ROCM_RETRY_STARTUP_S",
        "KARA_ALIGN_ROCM_RETRY_LOAD_S",
        "KARA_ALIGN_ROCM_RETRY_INFERENCE_S",
        "KARA_ALIGN_ROCM_RETRY_CLEANUP_S",
        "KARA_ALIGN_ROCM_RETRY_COMMIT_S",
        "KARA_ALIGN_ROCM_RETRY_TIMEOUT_S",
    ):
        if name in os.environ:
            pytest.fail(f"test leaked environment variable {name}")
    yield
    W._reset_rocm_recovery_state_for_tests()


@pytest.fixture
def fake_sleep(monkeypatch):
    calls: list[float] = []
    now = [0.0]

    def sleep(seconds):
        calls.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(R, "time", types.SimpleNamespace(sleep=sleep, monotonic=lambda: now[0]))
    return calls


@pytest.fixture
def helper_env(monkeypatch, fake_sleep):
    monkeypatch.delenv(R._CHILD_FLAG, raising=False)
    return fake_sleep


# ---------------------------------------------------------------------------
# Synthetic torch / models / metadata


def _frame_logits(t: int) -> np.ndarray:
    base = np.array([0.2, 1.5, 0.7, -0.4], dtype=np.float32)
    offsets = (np.arange(max(0, t), dtype=np.float32) * 0.01)[:, None]
    return (base[None, :] + offsets).astype(np.float32)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    m = np.max(arr, axis=-1, keepdims=True)
    return (arr - m - np.log(np.sum(np.exp(arr - m), axis=-1, keepdims=True))).astype(np.float32)


def _expected_logp_for_length(n: int, *, delimiter_as_blank: bool = True) -> np.ndarray:
    t = conv_output_length(int(n), KERNELS, STRIDES)
    logp = _log_softmax_np(_frame_logits(t)).copy()
    if delimiter_as_blank:
        logp[:, BLANK] = np.logaddexp(logp[:, BLANK], logp[:, DELIM])
        logp[:, DELIM] = -1e4
    return logp.astype(np.float32)


class _Tensor:
    def __init__(self, array: Any, device: str | None = None, transfer_override: str | None = None):
        self.array = np.asarray(array)
        self.device = device
        self._transfer_override = transfer_override

    def unsqueeze(self, axis: int = 0) -> "_Tensor":
        return _Tensor(np.expand_dims(self.array, axis), self.device, self._transfer_override)

    def to(self, device: str) -> "_Tensor":
        return _Tensor(self.array, self._transfer_override or device, self._transfer_override)

    def float(self) -> "_Tensor":
        return _Tensor(self.array.astype(np.float32, copy=False), self.device, self._transfer_override)

    def cpu(self) -> "_Tensor":
        return _Tensor(self.array, "cpu", self._transfer_override)

    def numpy(self) -> np.ndarray:
        return self.array

    def __getitem__(self, key):
        return _Tensor(self.array[key], self.device, self._transfer_override)


class _FakeTorch:
    def __init__(
        self,
        *,
        hip: str | None = "6.2-test",
        available: bool = True,
        log_softmax_error: BaseException | None = None,
        log_softmax_out_device: str | None = None,
        log_softmax_mode: str = "normal",
        transfer_device: str | None = None,
    ):
        self.version = types.SimpleNamespace(hip=hip, cuda="12.8-test")
        self.cuda = types.SimpleNamespace(is_available=self._is_available)
        self._available = bool(available)
        self.is_available_calls = 0
        self.backends = types.SimpleNamespace(mps=None)
        self.from_numpy_calls: list[tuple[int, ...]] = []
        self.inference_mode_calls = 0
        self.log_softmax_calls = 0
        self.log_softmax_error = log_softmax_error
        self.log_softmax_out_device = log_softmax_out_device
        self.log_softmax_mode = log_softmax_mode
        self.transfer_device = transfer_device

    def _is_available(self) -> bool:
        self.is_available_calls += 1
        return self._available

    @contextlib.contextmanager
    def inference_mode(self):
        self.inference_mode_calls += 1
        yield

    def from_numpy(self, array: np.ndarray) -> _Tensor:
        assert isinstance(array, np.ndarray)
        assert array.dtype == np.float32
        assert array.flags.c_contiguous
        self.from_numpy_calls.append(tuple(array.shape))
        return _Tensor(array.copy(), "cpu", self.transfer_device)

    def log_softmax(self, tensor: _Tensor, dim: int = -1) -> _Tensor:
        self.log_softmax_calls += 1
        if self.log_softmax_error is not None:
            raise self.log_softmax_error
        arr = np.asarray(tensor.array, dtype=np.float32)
        if self.log_softmax_mode == "zeros":
            out = np.zeros_like(arr, dtype=np.float32)
        elif self.log_softmax_mode == "shifted":
            normal = _log_softmax_np(arr)
            out = (normal + 2.0).astype(np.float32)
        elif self.log_softmax_mode == "raw":
            out = arr.copy()
        else:
            out = _log_softmax_np(arr)
        device = self.log_softmax_out_device or tensor.device
        return _Tensor(out, device)


class _FakeModel:
    def __init__(
        self,
        *,
        error: BaseException | None = None,
        label: str = "model",
        parameter_devices: list[str] | tuple[str, ...] = ("cuda:1",),
        buffer_devices: list[str] | tuple[str, ...] = (),
        logits_device: str | None = None,
    ):
        self.error = error
        self.label = label
        self.parameter_devices = list(parameter_devices)
        self.buffer_devices = list(buffer_devices)
        self.logits_device = logits_device
        self.parameter_calls = 0
        self.buffer_calls = 0
        self.calls = 0
        self.devices: list[str | None] = []
        self.input_shapes: list[tuple[int, ...]] = []

    def parameters(self):
        self.parameter_calls += 1
        return [types.SimpleNamespace(device=device) for device in self.parameter_devices]

    def buffers(self):
        self.buffer_calls += 1
        return [types.SimpleNamespace(device=device) for device in self.buffer_devices]

    def __call__(self, inp: _Tensor):
        self.calls += 1
        self.devices.append(inp.device)
        self.input_shapes.append(tuple(inp.array.shape))
        if self.error is not None:
            raise self.error
        n = inp.array.shape[-1]
        t = conv_output_length(int(n), KERNELS, STRIDES)
        logits = _frame_logits(t)[None, :, :]
        return types.SimpleNamespace(logits=_Tensor(logits, self.logits_device or inp.device))


def _entry(model: Any = None, *, metadata: bool = False, **overrides) -> dict[str, Any]:
    d: dict[str, Any] = {
        "model": model,
        "vocab": dict(VOCAB),
        "blank_id": BLANK,
        "word_delimiter": DELIMITER,
        "special": set(SPECIAL),
        "sample_rate": SR,
        "do_normalize": False,
        "kernels": list(KERNELS),
        "strides": list(STRIDES),
        "vocab_size": len(VOCAB),
    }
    if metadata:
        d["model"] = None
        d["metadata_only"] = True
    d.update(overrides)
    return d


def _metadata_entry(**overrides) -> dict[str, Any]:
    return _entry(metadata=True, **overrides)


def _make_backend(
    *,
    device: str = "cuda:1",
    set_device: bool = True,
    entry: dict[str, Any] | None = None,
    chunk_s: float = 20.0,
    context_s: float = 3.0,
    delimiter_as_blank: bool = True,
    name: str | None = "recovery-test-backend",
    model_id: str = "org/fake-model",
    revision: str | None = "rev-test",
    strict_gpu_worker: bool = False,
    source_hint: str | None = None,
) -> W.Wav2Vec2CTCBackend:
    be = W.Wav2Vec2CTCBackend(
        model_id=model_id,
        revision=revision,
        device=device,
        chunk_s=chunk_s,
        context_s=context_s,
        delimiter_as_blank=delimiter_as_blank,
        name=name,
        strict_gpu_worker=strict_gpu_worker,
        source_hint=source_hint,
    )
    if set_device:
        be.device = device
    if entry is not None:
        be._entry = entry
    return be


def _install_fake_ml(monkeypatch, torch: _FakeTorch | None = None) -> _FakeTorch:
    torch = torch or _FakeTorch()
    monkeypatch.setattr(W, "_import_ml", lambda: (torch, types.SimpleNamespace()))
    return torch


def _local_model_snapshot(root: Path) -> Path:
    """Materialize the smallest complete, pinned local snapshot used by source binding."""
    snapshot = Path(root) / "local-model-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "vocab.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"test-weight-snapshot")
    return snapshot


def _bound_metadata(snapshot: Path) -> dict[str, Any]:
    binding, _where, _resolved = W._model_source_binding(
        "org/fake-model", "rev-test", allow_download=False, source_hint=str(snapshot),
    )
    return _metadata_entry(
        source=str(snapshot), model_source=binding,
        source_identity=binding.identity, source_fingerprint=binding.fingerprint,
    )


def _bound_entry(snapshot: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Attach the same real pre/post-load provenance a strict loader publishes."""
    binding, _where, _resolved = W._model_source_binding(
        "org/fake-model", "rev-test", allow_download=False, source_hint=str(snapshot),
    )
    return _entry(
        entry["model"],
        source=binding.source,
        snapshot=binding.snapshot,
        source_identity=binding.identity,
        source_fingerprint=binding.fingerprint,
        model_source=binding,
    )


def _install_cpu_fallback_spy(
    monkeypatch,
    *,
    result_factory: Callable[[types.SimpleNamespace], FB.CpuFallbackResult] | None = None,
    error: BaseException | None = None,
):
    calls: list[types.SimpleNamespace] = []

    def fake_fallback(backend, audio, *, origin_samples, cancel=None, progress=None):
        calls.append(
            types.SimpleNamespace(
                backend=backend,
                audio=audio,
                origin_samples=origin_samples,
                cancel=cancel,
                progress=progress,
            )
        )
        if error is not None:
            raise error
        if result_factory is not None:
            result = result_factory(calls[-1])
        else:
            result = FB.CpuFallbackResult(
                logp=_expected_logp_for_length(np.asarray(audio).size),
                sample_rate=SR,
                hop_samples=HOP,
                origin_samples=int(origin_samples),
                blank_id=BLANK,
                worker_pid=43210,
                forward_calls=1,
                metadata_digest="metadata-test",
                source_fingerprint="source-fingerprint-test",
            )
        # Mirror the real primitive's successful-result evidence side effect.
        evidence = getattr(backend, "_runtime_evidence", None)
        if isinstance(evidence, dict):
            evidence.update({
                "cpu_fallback_model_device_verified": True,
                "cpu_fallback_segments": int(evidence.get("cpu_fallback_segments", 0)) + 1,
                "cpu_fallback_child_forward_calls": int(evidence.get("cpu_fallback_child_forward_calls", 0)) + result.forward_calls,
                "cpu_fallback_workers_reaped": int(evidence.get("cpu_fallback_workers_reaped", 0)) + 1,
            })
        return result

    monkeypatch.setattr(FB, "run_cpu_fallback_in_fresh_process", fake_fallback)
    return calls


def _capture_rocm_transitions(monkeypatch):
    seen: list[BaseException] = []
    original = W.Wav2Vec2CTCBackend._enter_rocm_retry

    def record(self, error):
        seen.append(error)
        return original(self, error)

    monkeypatch.setattr(W.Wav2Vec2CTCBackend, "_enter_rocm_retry", record)
    return seen


def _audio(n: int = 64) -> np.ndarray:
    return np.linspace(-0.8, 0.7, n, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Narrow classification and canonical device/error contracts


def test_error_hierarchy_and_narrow_positive_markers():
    assert issubclass(GpuInferenceError, RuntimeError)
    assert issubclass(GpuLaunchFailure, GpuInferenceError)
    positives = [
        "CUDA error: unspecified launch failure",
        "HIP error: unspecified launch failure",
        "RuntimeError: hipErrorLaunchFailure",
        "UNSPECIFIED LAUNCH FAILURE (upper case)",
        "HIP error: launch failure",
        "torch.cuda.AcceleratorError: CUDA error: unspecified launch failure",
    ]
    for text in positives:
        err = RuntimeError(text)
        assert is_transient_launch_failure(err), text
        wrapped = W.Wav2Vec2CTCBackend._rocm_error("cuda:1", err)
        assert type(wrapped) is GpuExecutionFailure
        assert not isinstance(wrapped, GpuLaunchFailure)
        assert wrapped.stage == "gpu_forward" and wrapped.device == "cuda:1"
        assert wrapped.cause_type == "RuntimeError"
        assert wrapped.rocm_recoverable is True
        assert "cuda:1" in str(wrapped)
        assert text in str(wrapped)


@pytest.mark.parametrize(
    "text",
    [
        "CUDA out of memory. Tried to allocate 2 GiB",
        "HIP error: invalid device function",
        "hipErrorInvalidValue",
        "device-side assert triggered",
        "an illegal memory access was encountered",
    ],
)
def test_non_transient_rocm_markers_are_classified_for_isolated_cpu_fallback(text: str):
    err = RuntimeError(text)
    assert not is_transient_launch_failure(err)
    wrapped = W.Wav2Vec2CTCBackend._rocm_error("cuda:1", err)
    assert type(wrapped) is GpuExecutionFailure
    assert not isinstance(wrapped, GpuLaunchFailure)
    assert wrapped.stage == "gpu_forward" and wrapped.device == "cuda:1"
    assert wrapped.cause_type == "RuntimeError"
    assert wrapped.rocm_recoverable is True
    assert wrapped.rocm_must_trip_breaker is True
    assert "ROCm 设备 cuda:1 gpu_forward 失败" in str(wrapped)
    assert text in str(wrapped)


@pytest.mark.parametrize(
    "text",
    [
        "expected all tensors to be on the same device",
        "shape '[1, 0]' is invalid for input of size 0",
        "launch failure",
        "unspecified failure",
        "",
    ],
)
def test_unclassified_errors_are_preserved_as_original_exceptions(text: str):
    err = RuntimeError(text)
    assert not is_transient_launch_failure(err)
    with pytest.raises(RuntimeError) as caught:
        W.Wav2Vec2CTCBackend._rocm_error("cuda:1", err)
    assert caught.value is err
    assert not isinstance(caught.value, GpuInferenceError)


def test_classifier_requires_primary_line_and_deterministic_failure_wins_over_ambient_guidance():
    for text in (
        "CUDA error: unspecified launch failure\nCUDA error: device-side assert triggered",
        "some wrapper mentioned unspecified launch failure",
        "ordinary warning\nHIP error: unspecified launch failure\nCUDA out of memory",
        "pyTorch warning: unspecified launch failure is not the same as this error",
        "hint: hipErrorLaunchFailure",
    ):
        assert not is_transient_launch_failure(RuntimeError(text)), text
    # Device-side assertion *tracking* guidance is not itself a deterministic failure.
    text = (
        "RuntimeError: HIP error: unspecified launch failure\r\n"
        "device-side assertion tracking was not enabled"
    )
    assert is_transient_launch_failure(RuntimeError(text))
    # An extra prefix on the guidance line makes it an actual primary error,
    # not the footer emitted alongside a launch failure.
    assert not is_transient_launch_failure(RuntimeError(
        "HIP error: unspecified launch failure\nCUDA error: device-side assert tracking was not enabled"
    ))


@pytest.mark.parametrize("value", ["cuda:0", "cuda:1", "cuda:42", "cuda:001"])
def test_require_canonical_cuda_rejects_noncanonical_spellings(value: str):
    if value == "cuda:001":
        with pytest.raises(GpuInferenceError, match="cuda:N"):
            R.require_canonical_cuda(value)
    else:
        assert R.require_canonical_cuda(value) == value


@pytest.mark.parametrize(
    "value",
    ["cuda", "cpu", "mps", "auto", "CUDA:1", "cuda:-1", "cuda: 1", "cuda:1 ", " cuda:1", "", None, 1],
)
def test_require_canonical_cuda_rejects_invalid_devices(value: Any):
    with pytest.raises(GpuInferenceError, match="cuda:N"):
        R.require_canonical_cuda(value)


def test_canonical_cuda_device_normalizes_only_explicit_or_torch_current_device():
    assert R.canonical_cuda_device("cuda:1") == "cuda:1"
    assert R.canonical_cuda_device("cuda:000") == "cuda:0"
    with pytest.raises(GpuInferenceError, match="裸 cuda"):
        R.canonical_cuda_device("cuda")
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(current_device=lambda: 3))
    assert R.canonical_cuda_device("cuda", torch=torch) == "cuda:3"
    for bad in ("cpu", "mps", "auto", "cuda:-1", "cuda:", "cuda:1 ", 1, None):
        with pytest.raises(GpuInferenceError):
            R.canonical_cuda_device(bad)


def test_metadata_fingerprint_is_stable_and_covers_every_semantic_field():
    entry = _metadata_entry()
    base = R.metadata_fingerprint(entry)
    assert isinstance(base, str) and len(base) == 64 and base == base.lower()
    assert base == R.metadata_fingerprint(_metadata_entry())
    variants = [
        _metadata_entry(sample_rate=SR + 1),
        _metadata_entry(do_normalize=True),
        _metadata_entry(kernels=[5], strides=[2]),
        _metadata_entry(strides=[3]),
        _metadata_entry(vocab_size=5),
        _metadata_entry(blank_id=1),
        _metadata_entry(word_delimiter="_"),
        _metadata_entry(vocab={**VOCAB, "x": 9}),
        _metadata_entry(special=set(SPECIAL) | {"x"}),
    ]
    for variant in variants:
        assert R.metadata_fingerprint(variant) != base
    with pytest.raises(GpuInferenceError, match="元数据不完整"):
        R.metadata_fingerprint({"vocab": {}})


def test_process_breaker_state_is_sticky_and_keeps_only_scrubbed_string_evidence():
    exc = RuntimeError("HIP error: unspecified launch failure")
    state = R.enter_rocm_failure("cuda:1", exc)
    assert state.pid == os.getpid()
    assert state.device == "cuda:1"
    assert state.error_type == "RuntimeError"
    assert state.message == str(exc)
    assert R.rocm_process_requires_recovery()
    assert R.rocm_selected_device() == "cuda:1"
    # A second primary failure cannot rewrite the sticky first-failure evidence.
    state2 = R.enter_rocm_failure("cuda:2", OSError("later"))
    assert state2 is state
    assert R.rocm_failure_state() is state
    assert R.rocm_selected_device() == "cuda:1"
    assert not hasattr(state, "exception") and "exc" not in state.__dataclass_fields__
    R.remember_rocm_selection("cuda:3")
    assert R.rocm_selected_device() == "cuda:1"
    with pytest.raises(GpuInferenceError):
        R.enter_rocm_failure("cpu", exc)
    R._reset_rocm_recovery_state_for_tests()
    assert not R.rocm_process_requires_recovery()


# ---------------------------------------------------------------------------
# 2-8. Parent emissions: one-shot recovery, MPS/CPU behaviour, process breaker


def test_emissions_rocm_forward_transient_switches_once_to_cpu_fallback_and_scrubs_error(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    parent_error = RuntimeError("HIP error: unspecified launch failure")
    model = _FakeModel(error=parent_error)
    entry = _entry(model)
    be = _make_backend(device="cuda:1", entry=entry)
    load_calls: list[tuple[Any, ...]] = []

    def forbidden_load_model(*args, **kwargs):
        load_calls.append(args)
        raise AssertionError("CPU fallback must not reload GPU weights in the poisoned parent")

    monkeypatch.setattr(W, "load_model", forbidden_load_model)
    expected = FB.CpuFallbackResult(
        logp=_expected_logp_for_length(64), sample_rate=SR, hop_samples=HOP,
        origin_samples=4321, blank_id=BLANK, worker_pid=1234, forward_calls=3,
        metadata_digest="metadata-digest", source_fingerprint="source-fingerprint",
    )
    helper_calls = _install_cpu_fallback_spy(monkeypatch, result_factory=lambda _call: expected)
    transitions = _capture_rocm_transitions(monkeypatch)
    audio = _audio()
    token = CancelToken()
    progress_calls = []
    result = be.emissions(
        audio, origin_samples=4321, cancel=token,
        progress=lambda fraction: progress_calls.append(fraction),
    )

    assert type(result) is Emission
    assert result.logp.dtype == np.float32
    np.testing.assert_array_equal(result.logp, expected.logp)
    assert result.frame_map == FrameMap(SR, HOP, 0, 4321)
    assert result.blank_id == BLANK
    assert model.calls == 1 and model.devices == ["cuda:1"]
    assert torch.inference_mode_calls == 1 and torch.is_available_calls == 0
    assert len(helper_calls) == 1
    call = helper_calls[0]
    assert call.backend is be and call.audio is audio
    assert call.origin_samples == 4321 and call.cancel is token and callable(call.progress)
    assert progress_calls == []
    call.progress(0.1, "cpu phase")
    # The parent-facing chunk callback is progress(fraction); phase details
    # remain in the runtime notice instead of leaking through the chunk API.
    assert progress_calls == [0.1]
    assert len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure
    assert not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_forward" and first_error.device == "cuda:1"
    assert first_error.cause_type == "RuntimeError"
    assert "ROCm 设备 cuda:1 gpu_forward 失败" in str(first_error)
    assert "unspecified launch failure" in str(first_error)
    assert first_error.__cause__ is None
    assert first_error.__context__ is None
    assert first_error.__traceback__ is None
    assert be.device == "cuda:1" and be.requested_device == "cuda:1"
    assert be._entry is None
    assert be._rocm_retry_only is True
    assert len(be.notes) == 1
    assert "ROCm" in be.notes[0] and "CPU" in be.notes[0]
    assert load_calls == []
    assert R.rocm_failure_state().device == "cuda:1"
    assert not token.cancelled
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["cpu_fallback_attempts"] == 1
    assert be._runtime_evidence["cpu_fallback_segments"] == 1
    assert be._runtime_evidence["forward_calls"] == 1


def test_emissions_second_call_uses_cpu_fallback_without_parent_forward_or_gpu_retry(monkeypatch):
    _install_fake_ml(monkeypatch, _FakeTorch())
    model = _FakeModel(error=RuntimeError("HIP error: unspecified launch failure"))
    be = _make_backend(device="cuda:1", entry=_entry(model))
    helper_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)

    first_audio, second_audio = _audio(64), _audio(72)
    first_token, second_token = CancelToken(), CancelToken()
    first_progress, second_progress = object(), object()
    first = be.emissions(first_audio, origin_samples=111, cancel=first_token, progress=first_progress)
    second = be.emissions(second_audio, origin_samples=222, cancel=second_token, progress=second_progress)

    assert len(helper_calls) == 2
    assert model.calls == 1
    assert be.device == "cuda:1" and be._rocm_retry_only is True
    assert len(be.notes) == 1
    assert len(transitions) == 2
    assert type(transitions[0]) is GpuExecutionFailure
    assert transitions[0].stage == "gpu_forward" and transitions[0].device == "cuda:1"
    assert transitions[0].__cause__ is None and transitions[0].__traceback__ is None
    assert type(transitions[1]) is GpuExecutionFailure
    assert transitions[1].stage == "gpu_forward" and transitions[1].device == "cuda:1"
    assert transitions[1].__cause__ is None and transitions[1].__traceback__ is None
    assert helper_calls[0].audio is first_audio and helper_calls[0].origin_samples == 111
    assert helper_calls[0].cancel is first_token and callable(helper_calls[0].progress)
    assert helper_calls[1].backend is be
    assert helper_calls[1].audio is second_audio and helper_calls[1].origin_samples == 222
    assert helper_calls[1].cancel is second_token and callable(helper_calls[1].progress)
    assert first.frame_map == FrameMap(SR, HOP, 0, 111)
    assert second.frame_map == FrameMap(SR, HOP, 0, 222)
    assert first.logp.dtype == np.float32 and second.logp.dtype == np.float32
    np.testing.assert_array_equal(first.logp, _expected_logp_for_length(64))
    np.testing.assert_array_equal(second.logp, _expected_logp_for_length(72))
    assert be._cpu_fallback_attempts == 2 and be._cpu_fallback_segments == 2
    assert be._runtime_evidence["forward_calls"] == 1
    assert model.devices == ["cuda:1"]


def test_emissions_repeated_cpu_fallback_failures_propagate_without_gpu_retry(monkeypatch):
    _install_fake_ml(monkeypatch, _FakeTorch())
    model = _FakeModel(error=RuntimeError("HIP error: unspecified launch failure"))
    be = _make_backend(device="cuda:1", entry=_entry(model))
    calls: list[types.SimpleNamespace] = []
    errors = [FB.CpuFallbackError("CPU worker failed once"), FB.CpuFallbackError("CPU worker failed twice")]

    def failing_fallback(backend, audio, *, origin_samples, cancel=None, progress=None):
        calls.append(types.SimpleNamespace(backend=backend, origin_samples=origin_samples))
        raise errors[len(calls) - 1]

    monkeypatch.setattr(FB, "run_cpu_fallback_in_fresh_process", failing_fallback)
    with pytest.raises(FB.CpuFallbackError) as first:
        be.emissions(_audio(), origin_samples=1)
    assert first.value is errors[0]
    assert model.calls == 1 and len(calls) == 1
    assert calls[0].backend is be and calls[0].origin_samples == 1
    assert len(be.notes) == 1 and be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 0

    with pytest.raises(FB.CpuFallbackError) as second:
        be.emissions(_audio(), origin_samples=2)
    assert second.value is errors[1]
    assert model.calls == 1 and len(calls) == 2
    assert calls[1].backend is be and calls[1].origin_samples == 2
    assert len(be.notes) == 1 and be._rocm_retry_only is True and be.device == "cuda:1"
    assert be._cpu_fallback_attempts == 2 and be._cpu_fallback_segments == 0
    assert be._runtime_evidence["forward_calls"] == 1


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory. Tried to allocate 2 GiB",
        "HIP error: invalid device function",
        "an illegal memory access was encountered",
    ],
)
def test_emissions_rocm_nontransient_forward_errors_switch_to_cpu_fallback_without_retry(monkeypatch, message):
    torch = _install_fake_ml(monkeypatch, _FakeTorch())
    parent_error = RuntimeError(message)
    model = _FakeModel(error=parent_error)
    entry = _entry(model)
    be = _make_backend(device="cuda:1", entry=entry)

    def forbidden(*args, **kwargs):
        raise AssertionError("non-transient ROCm errors must not reload GPU weights")

    monkeypatch.setattr(W, "load_model", forbidden)
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=77)
    assert result.frame_map == FrameMap(SR, HOP, 0, 77)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and fallback_calls[0].backend is be
    assert len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure and not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_forward" and first_error.device == "cuda:1"
    assert first_error.cause_type == "RuntimeError" and first_error.worker_pid is None
    assert first_error.worker_reaped is False
    assert "ROCm 设备 cuda:1 gpu_forward 失败" in str(first_error) and message in str(first_error)
    assert first_error.__cause__ is None and first_error.__context__ is None and first_error.__traceback__ is None
    assert parent_error.__traceback__ is None
    assert model.calls == 1 and model.devices == ["cuda:1"]
    assert torch.inference_mode_calls == 1
    assert be.device == "cuda:1" and be._entry is None and be._rocm_retry_only is True
    assert len(be.notes) == 1 and "ROCm" in be.notes[0] and "CPU" in be.notes[0]
    assert R.rocm_process_requires_recovery() and R.rocm_failure_state().error_type == "RuntimeError"
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["forward_calls"] == 1
    assert be._runtime_evidence["cpu_fallback_attempts"] == 1


def test_emissions_async_deterministic_hip_error_from_log_softmax_uses_cpu_fallback_once(monkeypatch):
    async_error = RuntimeError("HIP error: illegal memory access during log_softmax")
    torch = _install_fake_ml(monkeypatch, _FakeTorch(log_softmax_error=async_error))
    model = _FakeModel()
    be = _make_backend(device="cuda:1", entry=_entry(model))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=8)
    assert result.frame_map == FrameMap(SR, HOP, 0, 8)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure
    assert first_error.stage == "gpu_forward" and first_error.device == "cuda:1"
    assert "ROCm 设备 cuda:1 gpu_forward 失败" in str(first_error) and "illegal memory access" in str(first_error)
    assert first_error.__cause__ is None and first_error.__context__ is None and first_error.__traceback__ is None
    assert async_error.__traceback__ is None and async_error.__cause__ is None and async_error.__context__ is None
    assert model.calls == 1 and torch.log_softmax_calls == 1
    assert be._rocm_retry_only is True and len(be.notes) == 1
    assert be._entry is None and R.rocm_process_requires_recovery()
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["forward_calls"] == 1


def test_emissions_async_transient_hip_error_from_log_softmax_uses_cpu_fallback_once(monkeypatch):
    async_error = RuntimeError("HIP error: unspecified launch failure")
    torch = _install_fake_ml(monkeypatch, _FakeTorch(log_softmax_error=async_error))
    model = _FakeModel()
    be = _make_backend(device="cuda:1", entry=_entry(model))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=9)
    assert result.frame_map == FrameMap(SR, HOP, 0, 9)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert model.calls == 1 and torch.log_softmax_calls == 1
    assert len(fallback_calls) == 1 and len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure and not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_forward" and first_error.device == "cuda:1"
    assert first_error.cause_type == "RuntimeError"
    assert "ROCm 设备 cuda:1 gpu_forward 失败" in str(first_error)
    assert first_error.__cause__ is None and first_error.__context__ is None and first_error.__traceback__ is None
    assert be._entry is None
    assert be._rocm_retry_only is True and be.device == "cuda:1" and len(be.notes) == 1
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["forward_calls"] == 1


def test_emissions_cpu_runtime_error_propagates_unchanged(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    cpu_error = RuntimeError("CPU model exploded")
    model = _FakeModel(error=cpu_error)
    entry = _entry(model)
    be = _make_backend(device="cpu", entry=entry)

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU errors must not enter ROCm recovery or load another model")

    monkeypatch.setattr(W, "load_model", forbidden)
    monkeypatch.setattr(R, "retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(R, "_diagnostic_retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(FB, "run_cpu_fallback_in_fresh_process", forbidden)
    with pytest.raises(RuntimeError) as caught:
        be.emissions(_audio(), origin_samples=12)
    assert caught.value is cpu_error
    assert type(caught.value) is RuntimeError and str(caught.value) == "CPU model exploded"
    assert model.calls == 1 and model.devices == ["cpu"]
    assert be.device == "cpu" and be._entry is entry
    assert be._rocm_retry_only is False and be.notes == []
    assert torch.is_available_calls == 0


def test_mps_failure_still_falls_back_to_cpu_and_never_uses_rocm_recovery(monkeypatch):
    _install_fake_ml(monkeypatch, _FakeTorch(hip=None))
    mps_error = RuntimeError("MPS op unsupported")
    mps_model = _FakeModel(error=mps_error, label="mps")
    cpu_model = _FakeModel(label="cpu")
    mps_entry, cpu_entry = _entry(mps_model), _entry(cpu_model)
    be = _make_backend(device="mps", entry=mps_entry)
    load_calls: list[tuple[Any, ...]] = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append((model_id, revision, device))
        if device == "cpu":
            return cpu_entry
        raise AssertionError(f"unexpected model load on {device!r}")

    monkeypatch.setattr(W, "load_model", fake_load_model)
    monkeypatch.setattr(
        R,
        "retry_emissions_in_fresh_process",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("MPS fallback must not invoke ROCm recovery")),
    )
    monkeypatch.setattr(
        R,
        "_diagnostic_retry_emissions_in_fresh_process",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("MPS fallback must not invoke ROCm diagnostics")),
    )
    monkeypatch.setattr(
        FB,
        "run_cpu_fallback_in_fresh_process",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("MPS fallback must not invoke ROCm CPU fallback")),
    )
    result = be.emissions(_audio(), origin_samples=55)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert result.logp.dtype == np.float32
    assert result.frame_map == FrameMap(SR, HOP, 0, 55) and result.blank_id == BLANK
    assert mps_model.calls == 1 and mps_model.devices == ["mps"]
    assert cpu_model.calls == 1
    assert cpu_model.devices in ([None], ["cpu"])
    assert load_calls == [("org/fake-model", "rev-test", "cpu")]
    assert be.device == "cpu" and be.requested_device == "mps" and be._entry is cpu_entry
    assert be._rocm_retry_only is False
    assert len(be.notes) == 1 and "MPS" in be.notes[0] and "CPU" in be.notes[0]


# ---------------------------------------------------------------------------
# 9. GPU placement / tensor-device / forward evidence checks


@pytest.mark.parametrize(
    "params,buffers,expected",
    [
        (["cuda:1"], [], "cuda:1"),
        (["cuda:1", "cuda:1"], ["cuda:1"], "cuda:1"),
        ([], [], "参数"),
        (["cpu"], [], "参数/缓冲区"),
        (["cuda:0"], [], "参数/缓冲区"),
        (["cuda:1"], ["cpu"], "参数/缓冲区"),
    ],
)
def test_verify_model_placement_covers_parameters_buffers_empty_and_wrong_devices(params, buffers, expected):
    model = _FakeModel(parameter_devices=params, buffer_devices=buffers)
    if expected == "cuda:1":
        W.Wav2Vec2CTCBackend._verify_model_placement(model, None, "cuda:1")
        assert model.parameter_calls == 1 and model.buffer_calls == 1
    else:
        with pytest.raises(GpuInferenceError, match=expected):
            W.Wav2Vec2CTCBackend._verify_model_placement(model, None, "cuda:1")


@pytest.mark.parametrize(
    "model,expected",
    [
        (None, "空模型"),
        (types.SimpleNamespace(buffers=lambda: []), "parameters"),
        (types.SimpleNamespace(parameters=[]), "parameters"),
    ],
)
def test_verify_model_placement_rejects_missing_or_noncallable_parameter_contract(model, expected):
    with pytest.raises(GpuInferenceError, match=expected):
        W.Wav2Vec2CTCBackend._verify_model_placement(model, None, "cuda:1")


def test_verify_model_placement_limits_device_contract_to_canonical_cuda():
    model = _FakeModel(parameter_devices=["cuda:1"])
    with pytest.raises(GpuInferenceError, match="cuda:N"):
        W.Wav2Vec2CTCBackend._verify_model_placement(model, None, "cuda")
    with pytest.raises(GpuInferenceError, match="cuda:N"):
        W.Wav2Vec2CTCBackend._verify_model_placement(model, None, "cpu")
    assert model.parameter_calls == 0


@pytest.mark.parametrize(
    "actual,expected,should_pass",
    [
        ("cuda:1", "cuda:1", True),
        ("cuda:0", "cuda:1", False),
        ("cpu", "cuda:1", False),
        (None, "cuda:1", False),
    ],
)
def test_verify_tensor_device_checks_input_logits_and_softmax_objects(actual, expected, should_pass):
    tensor = types.SimpleNamespace(device=actual)
    if should_pass:
        W.Wav2Vec2CTCBackend._verify_tensor_device(tensor, expected, "input")
    else:
        with pytest.raises(GpuInferenceError, match="input 张量"):
            W.Wav2Vec2CTCBackend._verify_tensor_device(tensor, expected, "input")
    with pytest.raises(GpuInferenceError, match="cuda:N"):
        W.Wav2Vec2CTCBackend._verify_tensor_device(tensor, "mps", "input")


def test_healthy_rocm_forward_records_placement_and_transfer_evidence(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch())
    model = _FakeModel(parameter_devices=["cuda:1"], buffer_devices=["cuda:1"])
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", source_hint=str(snapshot))
    monkeypatch.setattr(W, "load_model", lambda *a, **k: _bound_entry(snapshot, _entry(model)))
    result = be.emissions(_audio(), origin_samples=41)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    evidence = be._runtime_evidence
    assert evidence == {
        "model_device_verified": True,
        "placement_checks": 1,
        "input_transfer_checks": 1,
        "logits_device_checks": 1,
        "log_softmax_device_checks": 1,
        "forward_calls": 1,
        "host_transfers": 1,
        "actual_device": "cuda:1",
        "cpu_fallback_segments": 0,
        "cpu_fallback_attempts": 0,
        "cpu_fallback_child_forward_calls": 0,
        "cpu_fallback_workers_reaped": 0,
    }
    assert model.calls == 1 and model.devices == ["cuda:1"]
    assert torch.inference_mode_calls == 1
    assert torch.from_numpy_calls and all(len(shape) == 1 for shape in torch.from_numpy_calls)


def test_forward_input_device_fault_routes_to_cpu_fallback_without_model_or_log_softmax(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(transfer_device="cpu"))
    model = _FakeModel()
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", source_hint=str(snapshot))
    monkeypatch.setattr(W, "load_model", lambda *a, **k: _bound_entry(snapshot, _entry(model)))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=41)
    assert result.frame_map == FrameMap(SR, HOP, 0, 41)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and fallback_calls[0].backend is be
    assert len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure and not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_forward" and first_error.device == "cuda:1"
    assert "input 张量" in str(first_error) and "'cpu'" in str(first_error) and "cuda:1" in str(first_error)
    assert model.calls == 0 and torch.log_softmax_calls == 0
    ev = be._runtime_evidence
    # Verification is recorded by the successful CPU worker, never attributed
    # to the failed GPU placement check.
    assert ev["cpu_fallback_model_device_verified"] is True
    assert ev["model_device_verified"] is True
    assert ev["input_transfer_checks"] == 0
    assert ev["forward_calls"] == 0 and be._entry is None
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1


def test_forward_model_placement_fault_routes_to_cpu_fallback_before_kernel_call(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch())
    model = _FakeModel(parameter_devices=["cpu"])
    be = _make_backend(device="cuda:1", entry=_entry(model))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=42)
    assert result.frame_map == FrameMap(SR, HOP, 0, 42)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and fallback_calls[0].backend is be
    assert len(transitions) == 1 and type(transitions[0]) is GpuExecutionFailure
    assert transitions[0].stage == "gpu_load" and "参数/缓冲区" in str(transitions[0])
    assert model.calls == 0 and torch.log_softmax_calls == 0
    assert be._runtime_evidence["input_transfer_checks"] == 1
    assert be._runtime_evidence["placement_checks"] == 0
    assert be._runtime_evidence["forward_calls"] == 0 and be._entry is None
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1


def test_forward_logits_device_fault_routes_to_cpu_fallback_before_log_softmax(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch())
    model = _FakeModel(logits_device="cpu")
    be = _make_backend(device="cuda:1", entry=_entry(model))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=43)
    assert result.frame_map == FrameMap(SR, HOP, 0, 43)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and fallback_calls[0].backend is be
    assert len(transitions) == 1 and type(transitions[0]) is GpuExecutionFailure
    assert transitions[0].stage == "gpu_forward" and "logits 张量" in str(transitions[0])
    assert model.calls == 1 and torch.log_softmax_calls == 0
    assert be._runtime_evidence["placement_checks"] == 1 and be._runtime_evidence["forward_calls"] == 1
    assert be._runtime_evidence["logits_device_checks"] == 0
    assert be._runtime_evidence["host_transfers"] == 0 and be._entry is None
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1


def test_forward_log_softmax_device_fault_routes_to_cpu_fallback_before_host_transfer(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(log_softmax_out_device="cpu"))
    model = _FakeModel()
    be = _make_backend(device="cuda:1", entry=_entry(model))
    fallback_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=44)
    assert result.frame_map == FrameMap(SR, HOP, 0, 44)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(fallback_calls) == 1 and fallback_calls[0].backend is be
    assert len(transitions) == 1 and type(transitions[0]) is GpuExecutionFailure
    assert transitions[0].stage == "gpu_forward" and "log_softmax 张量" in str(transitions[0])
    assert model.calls == 1 and torch.log_softmax_calls == 1
    assert be._runtime_evidence["logits_device_checks"] == 1
    assert be._runtime_evidence["log_softmax_device_checks"] == 0
    assert be._runtime_evidence["host_transfers"] == 0
    assert be._entry is None
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1


def test_load_gpu_strict_rejects_freshly_loaded_model_on_wrong_device_before_forward(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch())
    bad_model = _FakeModel(parameter_devices=["cpu"])
    load_calls = []
    snapshot = _local_model_snapshot(tmp_path)

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append((model_id, revision, device))
        assert source_hint == str(snapshot)
        return _bound_entry(snapshot, _entry(bad_model))

    monkeypatch.setattr(W, "load_model", fake_load_model)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    with pytest.raises(GpuInferenceError, match="参数/缓冲区"):
        be._load_gpu_strict()
    assert load_calls == [("org/fake-model", "rev-test", "cuda:1")]
    assert be._entry is None and be._runtime_evidence["model_device_verified"] is False
    assert bad_model.calls == 0 and torch.inference_mode_calls == 0


def test_emissions_local_strict_worker_rejects_cpu_or_bare_cuda_before_loading(monkeypatch):
    _install_fake_ml(monkeypatch, _FakeTorch())
    forbidden = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must reject before load"))
    monkeypatch.setattr(W, "load_model", forbidden)
    for requested in ("cpu", "cuda"):
        be = _make_backend(device=requested, set_device=True, strict_gpu_worker=True)
        if requested == "cpu":
            with pytest.raises(GpuInferenceError, match="规范化 cuda:N"):
                be._emissions_local(_audio())
        else:
            with pytest.raises(GpuInferenceError, match="cuda:N"):
                be._emissions_local(_audio())
        assert be._entry is None


# ---------------------------------------------------------------------------
# 10. Load-time ROCm classification, metadata-only recovery and strict guards


def test_emissions_rocm_load_transient_switches_to_cpu_fallback_without_metadata_or_gpu_retry(
    monkeypatch, tmp_path,
):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    load_error = RuntimeError("HIP error: unspecified launch failure")
    load_model_calls: list[tuple[Any, ...]] = []
    metadata_calls: list[tuple[Any, ...]] = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_model_calls.append((model_id, revision, device, source_hint))
        raise load_error

    def forbidden_metadata(*args, **kwargs):
        metadata_calls.append((args, kwargs))
        raise AssertionError("a failed GPU load must go to the independent CPU worker, not metadata recovery")

    monkeypatch.setattr(W, "load_model", fake_load_model)
    monkeypatch.setattr(W, "load_metadata", forbidden_metadata)
    helper_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)

    first = be.emissions(_audio(64), origin_samples=480, cancel=CancelToken(), progress=object())
    assert len(helper_calls) == 1
    assert helper_calls[0].backend is be and helper_calls[0].origin_samples == 480
    assert len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure and not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_load" and first_error.device == "cuda:1"
    assert first_error.cause_type == "RuntimeError"
    assert "ROCm 设备 cuda:1 gpu_load 失败" in str(first_error)
    assert "unspecified launch failure" in str(first_error)
    assert first_error.__cause__ is None and first_error.__context__ is None and first_error.__traceback__ is None
    assert load_error.__traceback__ is None and load_error.__context__ is None and load_error.__cause__ is None
    assert first.frame_map == FrameMap(SR, HOP, 0, 480)
    np.testing.assert_array_equal(first.logp, _expected_logp_for_length(64))
    assert be._entry is None and be.device == "cuda:1" and be._rocm_retry_only is True
    assert len(be.notes) == 1 and "ROCm" in be.notes[0] and "CPU" in be.notes[0]
    assert load_model_calls == [("org/fake-model", "rev-test", "cuda:1", str(snapshot))]
    assert metadata_calls == []
    assert torch.inference_mode_calls == 0 and torch.from_numpy_calls == []
    assert R.rocm_process_requires_recovery() and R.rocm_failure_state().error_type == "RuntimeError"
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["forward_calls"] == 0
    assert be._runtime_evidence["cpu_fallback_attempts"] == 1
    assert be._runtime_evidence["cpu_fallback_segments"] == 1

    second = be.emissions(_audio(72), origin_samples=481, cancel=CancelToken(), progress=object())
    assert len(helper_calls) == 2 and len(transitions) == 2
    assert helper_calls[1].backend is be and helper_calls[1].origin_samples == 481
    assert type(transitions[1]) is GpuExecutionFailure and not isinstance(transitions[1], GpuLaunchFailure)
    assert transitions[1].stage == "gpu_load" and transitions[1].device == "cuda:1"
    assert "unspecified launch failure" in str(transitions[1])
    assert second.frame_map == FrameMap(SR, HOP, 0, 481)
    np.testing.assert_array_equal(second.logp, _expected_logp_for_length(72))
    assert load_model_calls == [("org/fake-model", "rev-test", "cuda:1", str(snapshot))]
    assert metadata_calls == []
    assert len(be.notes) == 1 and torch.inference_mode_calls == 0 and torch.from_numpy_calls == []
    assert be._cpu_fallback_attempts == 2 and be._cpu_fallback_segments == 2
    assert be._runtime_evidence["forward_calls"] == 0


@pytest.mark.parametrize(
    "message",
    ["CUDA out of memory. Tried to allocate 2 GiB", "HIP error: invalid device function"],
)
def test_emissions_rocm_load_nontransient_errors_switch_to_cpu_fallback_without_metadata(
    monkeypatch, tmp_path, message,
):
    _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    load_error = RuntimeError(message)
    load_calls: list[tuple[Any, ...]] = []
    metadata_calls: list[tuple[Any, ...]] = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append((model_id, revision, device, source_hint))
        raise load_error

    def forbidden_metadata(*args, **kwargs):
        metadata_calls.append((args, kwargs))
        raise AssertionError("non-transient load error must use the CPU fallback worker, not metadata recovery")

    monkeypatch.setattr(W, "load_model", fake_load_model)
    monkeypatch.setattr(W, "load_metadata", forbidden_metadata)
    helper_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    result = be.emissions(_audio(), origin_samples=77)
    assert result.frame_map == FrameMap(SR, HOP, 0, 77)
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert len(helper_calls) == 1 and helper_calls[0].backend is be
    assert len(transitions) == 1
    first_error = transitions[0]
    assert type(first_error) is GpuExecutionFailure and not isinstance(first_error, GpuLaunchFailure)
    assert first_error.stage == "gpu_load" and first_error.device == "cuda:1"
    assert first_error.cause_type == "RuntimeError"
    assert "ROCm 设备 cuda:1 gpu_load 失败" in str(first_error) and message in str(first_error)
    assert first_error.__cause__ is None and first_error.__context__ is None and first_error.__traceback__ is None
    assert load_error.__traceback__ is None and load_error.__context__ is None and load_error.__cause__ is None
    assert load_calls == [("org/fake-model", "rev-test", "cuda:1", str(snapshot))]
    assert metadata_calls == []
    assert be._entry is None and be.device == "cuda:1" and be._rocm_retry_only is True
    assert len(be.notes) == 1 and "ROCm" in be.notes[0] and "CPU" in be.notes[0]
    assert R.rocm_process_requires_recovery() and R.rocm_failure_state().error_type == "RuntimeError"
    assert be._cpu_fallback_attempts == 1 and be._cpu_fallback_segments == 1
    assert be._runtime_evidence["forward_calls"] == 0


def test_load_gpu_strict_transient_arms_breaker_scrubs_and_propagates_execution_failure(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    load_error = RuntimeError("HIP error: unspecified launch failure")

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        assert source_hint == str(snapshot)
        raise load_error

    monkeypatch.setattr(W, "load_model", fake_load_model)
    with pytest.raises(GpuExecutionFailure) as caught:
        be._load_gpu_strict()
    exc = caught.value
    assert type(exc) is GpuExecutionFailure and not isinstance(exc, GpuLaunchFailure)
    assert exc.stage == "gpu_load" and exc.device == "cuda:1" and exc.cause_type == "RuntimeError"
    assert "ROCm 设备 cuda:1 gpu_load 失败" in str(exc)
    assert exc.__cause__ is None and exc.__context__ is None
    assert R.rocm_process_requires_recovery() and R.rocm_failure_state().error_type == "RuntimeError"
    assert be._entry is None and be._rocm_retry_only is True
    # Process stays poisoned: local execution refuses before it can reuse an
    # already-provided model, so this cannot turn into a second GPU attempt.
    injected = _FakeModel()
    be._entry = _entry(injected)
    with pytest.raises(GpuExecutionFailure) as refused:
        be._emissions_local(_audio())
    assert refused.value is exc and injected.calls == 0
    assert torch.inference_mode_calls == 0


def test_rocm_load_success_runs_parent_forward_without_recovery_or_cpu(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    snapshot = _local_model_snapshot(tmp_path)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    model = _FakeModel()
    entry = _bound_entry(snapshot, _entry(model))
    load_calls: list[tuple[Any, ...]] = []
    source_hints: list[Any] = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append((model_id, revision, device))
        source_hints.append(source_hint)
        return entry

    def forbidden(*args, **kwargs):
        raise AssertionError("healthy ROCm load/forward must not use recovery or metadata loader")

    monkeypatch.setattr(W, "load_model", fake_load_model)
    monkeypatch.setattr(W, "load_metadata", forbidden)
    monkeypatch.setattr(R, "retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(R, "_diagnostic_retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(FB, "run_cpu_fallback_in_fresh_process", forbidden)
    assert be.sample_rate == SR and be.device == "cuda:1" and be._entry is entry
    assert be._rocm_retry_only is False and be.notes == []
    result = be.emissions(_audio(), origin_samples=33)
    assert result.frame_map == FrameMap(SR, HOP, 0, 33) and result.logp.dtype == np.float32
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert load_calls == [("org/fake-model", "rev-test", "cuda:1")]
    assert source_hints == [str(snapshot)]
    assert model.calls == 1 and model.devices == ["cuda:1"]
    assert torch.inference_mode_calls == 1 and torch.is_available_calls == 0
    assert R.rocm_process_requires_recovery() is False
    assert be._cpu_fallback_attempts == 0 and be._cpu_fallback_segments == 0


def test_recovery_metadata_reuses_metadata_entry_preserves_real_model_and_wraps_loader_failures(
    monkeypatch, tmp_path,
):
    snapshot = _local_model_snapshot(tmp_path)
    metadata = _bound_metadata(snapshot)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    be._metadata_entry = metadata
    monkeypatch.setattr(
        W, "load_metadata", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should reuse metadata-only entry"))
    )
    assert be._recovery_metadata() is metadata
    assert be._entry is None and be._metadata_entry is metadata

    model_entry = _entry(_FakeModel())
    be._entry = model_entry
    assert be._recovery_metadata() is model_entry
    assert be._entry is model_entry and be._metadata_entry is metadata

    be._entry = None
    be._metadata_entry = None
    calls = []

    def fake_load_metadata(model_id, revision, *, source_hint=None):
        calls.append((model_id, revision, source_hint))
        return metadata

    monkeypatch.setattr(W, "load_metadata", fake_load_metadata)
    assert be._recovery_metadata() is metadata
    assert calls == [("org/fake-model", "rev-test", str(snapshot))]
    assert be._entry is None and be._metadata_entry is metadata

    be._metadata_entry = None
    cause = OSError("snapshot missing")

    def fail_load_metadata(*args, **kwargs):
        raise cause

    monkeypatch.setattr(W, "load_metadata", fail_load_metadata)
    with pytest.raises(GpuInferenceError, match="元数据不可用") as caught:
        be._recovery_metadata()
    assert caught.value.__cause__ is cause and be._entry is None and be._metadata_entry is None


def test_recovery_metadata_uses_source_hint_when_configured(monkeypatch, tmp_path):
    snapshot = _local_model_snapshot(tmp_path)
    metadata = _bound_metadata(snapshot)
    calls = []

    def fake_load_metadata(model_id, revision, *, source_hint=None):
        calls.append((model_id, revision, source_hint))
        return metadata

    monkeypatch.setattr(W, "load_metadata", fake_load_metadata)
    be = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot), entry=None)
    assert be._recovery_metadata() is metadata
    assert calls == [("org/fake-model", "rev-test", str(snapshot))]
    assert be._entry is None and be._metadata_entry is metadata


def test_load_gpu_strict_rejects_weightless_model_cache_without_loading_weights(monkeypatch):
    _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    metadata_entry = _metadata_entry()
    be = _make_backend(device="cuda:1", entry=metadata_entry)
    monkeypatch.setattr(W, "load_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not load")))
    with pytest.raises(GpuInferenceError, match="真实模型缓存不包含权重") as caught:
        be._load_gpu_strict()
    assert type(caught.value) is GpuInferenceError and not isinstance(caught.value, GpuLaunchFailure)
    assert be._entry is metadata_entry and be._rocm_retry_only is False


def test_emissions_local_refuses_reusing_typed_failure_process_context(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    be = _make_backend(device="cuda:1", entry=_entry(_FakeModel()))
    pending = GpuExecutionFailure(
        "ROCm 设备 cuda:1 gpu_load 失败：RuntimeError: first failure",
        stage="gpu_load", device="cuda:1", cause_type="RuntimeError",
    )
    be._enter_rocm_retry(pending)
    monkeypatch.setattr(W, "load_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not load")))
    with pytest.raises(GpuExecutionFailure) as caught:
        be._emissions_local(_audio())
    assert caught.value is pending
    assert caught.value.stage == "gpu_load" and caught.value.device == "cuda:1"
    assert be._entry is None and be.device == "cuda:1"
    assert be._rocm_retry_only is True and R.rocm_process_requires_recovery()
    assert torch.inference_mode_calls == 0 and torch.from_numpy_calls == []


def test_emissions_local_rejects_weightless_model_cache_without_process_flag(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    metadata_entry = _metadata_entry()
    be = _make_backend(device="cuda:1", entry=metadata_entry)
    monkeypatch.setattr(W, "load_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not load")))
    with pytest.raises(GpuInferenceError, match="真实模型缓存不包含权重") as caught:
        be._emissions_local(_audio())
    assert type(caught.value) is GpuInferenceError and not isinstance(caught.value, GpuLaunchFailure)
    assert be._entry is metadata_entry and be._rocm_retry_only is False
    assert torch.inference_mode_calls == 0


def test_emissions_with_weightless_model_cache_is_error_not_child(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    metadata_entry = _metadata_entry()
    be = _make_backend(device="cuda:1", entry=metadata_entry)

    def forbidden(*args, **kwargs):
        raise AssertionError("metadata-only parent must neither load model nor invoke worker")

    monkeypatch.setattr(W, "load_model", forbidden)
    monkeypatch.setattr(R, "retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(R, "_diagnostic_retry_emissions_in_fresh_process", forbidden)
    monkeypatch.setattr(FB, "run_cpu_fallback_in_fresh_process", forbidden)
    with pytest.raises(GpuInferenceError, match="真实模型缓存不包含权重") as caught:
        be.emissions(_audio())
    exc = caught.value
    assert type(exc) is GpuInferenceError and not isinstance(exc, GpuLaunchFailure)
    assert be._rocm_retry_only is False and be._entry is metadata_entry and be.device == "cuda:1"
    assert torch.inference_mode_calls == 0 and torch.from_numpy_calls == []


def test_process_breaker_makes_new_backend_use_metadata_props_then_cpu_fallback(monkeypatch, tmp_path):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    snapshot = _local_model_snapshot(tmp_path)
    a_model = _FakeModel(error=RuntimeError("HIP error: unspecified launch failure"))
    a = _make_backend(device="cuda:1", entry=_entry(a_model), source_hint=str(snapshot))
    helper_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    first = a.emissions(_audio(64), origin_samples=10)
    assert first.frame_map == FrameMap(SR, HOP, 0, 10)
    assert a._rocm_retry_only is True and len(a.notes) == 1 and a._entry is None
    assert R.rocm_process_requires_recovery() is True and len(helper_calls) == 1
    assert len(transitions) == 1 and type(transitions[0]) is GpuExecutionFailure
    assert transitions[0].stage == "gpu_forward" and transitions[0].device == "cuda:1"

    b = _make_backend(device="cuda:1", set_device=False, source_hint=str(snapshot))
    assert b._rocm_retry_only is True and b.device is None and b._entry is None and b.notes == []
    assert b.requested_device == "cuda:1"
    load_model_calls: list[tuple[Any, ...]] = []
    metadata_calls: list[tuple[Any, ...]] = []
    metadata_entry = _bound_metadata(snapshot)

    def fake_load_model(*args, **kwargs):
        load_model_calls.append(args)
        raise AssertionError("new instance in poisoned process must not load weights")

    def fake_load_metadata(model_id, revision, *, source_hint=None):
        metadata_calls.append((model_id, revision, source_hint))
        return metadata_entry

    monkeypatch.setattr(W, "load_model", fake_load_model)
    monkeypatch.setattr(W, "load_metadata", fake_load_metadata)
    assert b.sample_rate == SR
    assert b.device is None and b._entry is None and b._metadata_entry is metadata_entry
    assert b._pending_gpu_failure is not None
    assert metadata_calls == [("org/fake-model", "rev-test", str(snapshot))] and load_model_calls == []

    second = b.emissions(_audio(72), origin_samples=20, cancel=CancelToken(), progress=object())
    assert second.frame_map == FrameMap(SR, HOP, 0, 20)
    assert len(helper_calls) == 2 and helper_calls[1].backend is b
    assert helper_calls[1].origin_samples == 20
    assert b.device == "cuda:1" and b._entry is None and len(b.notes) == 1
    assert b._metadata_entry is metadata_entry
    assert "ROCm" in b.notes[0] and "CPU" in b.notes[0]
    assert metadata_calls == [("org/fake-model", "rev-test", str(snapshot))] and load_model_calls == []
    assert torch.inference_mode_calls == 1 and a_model.calls == 1 and len(a.notes) == 1
    assert len(transitions) == 2 and type(transitions[1]) is GpuLaunchFailure
    assert "进程保护已触发" in str(transitions[1])
    assert b._cpu_fallback_attempts == 1 and b._cpu_fallback_segments == 1
    assert b._runtime_evidence["forward_calls"] == 0

    W._reset_rocm_recovery_state_for_tests()
    c = _make_backend(device="cuda:1", set_device=False)
    assert c._rocm_retry_only is False and c.device is None and c._entry is None


def test_precreated_backend_instance_uses_cpu_fallback_after_process_breaker(monkeypatch):
    torch = _install_fake_ml(monkeypatch, _FakeTorch(hip="6.2-test"))
    b_model = _FakeModel(label="b-parent-model")
    b = _make_backend(device="cuda:1", entry=_entry(b_model))
    assert b._rocm_retry_only is False
    a_model = _FakeModel(error=RuntimeError("HIP error: unspecified launch failure"))
    a = _make_backend(device="cuda:1", entry=_entry(a_model))
    helper_calls = _install_cpu_fallback_spy(monkeypatch)
    transitions = _capture_rocm_transitions(monkeypatch)
    a.emissions(_audio(64), origin_samples=1)
    assert R.rocm_process_requires_recovery() is True and len(helper_calls) == 1

    def forbidden(*args, **kwargs):
        raise AssertionError("pre-created instance must not run local forward/load after breaker armed")

    monkeypatch.setattr(W, "load_model", forbidden)
    monkeypatch.setattr(W, "load_metadata", forbidden)
    result = b.emissions(_audio(80), origin_samples=30, cancel=CancelToken(), progress=object())
    assert result.frame_map == FrameMap(SR, HOP, 0, 30) and result.logp.dtype == np.float32
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(80))
    assert len(helper_calls) == 2 and helper_calls[1].backend is b
    assert b._rocm_retry_only is True and len(b.notes) == 1 and b.device == "cuda:1"
    assert b._entry is None and b_model.calls == 0 and a_model.calls == 1
    assert torch.inference_mode_calls == 1
    assert len(transitions) == 2 and type(transitions[1]) is GpuLaunchFailure
    assert b._cpu_fallback_attempts == 1 and b._cpu_fallback_segments == 1
    assert b._runtime_evidence["forward_calls"] == 0
    assert "ROCm" in b.notes[0] and "CPU" in b.notes[0]


# ---------------------------------------------------------------------------
# 11. Budgets, bounded progress/error/result protocols


_BUDGET_ENV = {
    "startup_s": "KARA_ALIGN_ROCM_RETRY_STARTUP_S",
    "load_s": "KARA_ALIGN_ROCM_RETRY_LOAD_S",
    "inference_s": "KARA_ALIGN_ROCM_RETRY_INFERENCE_S",
    "cleanup_s": "KARA_ALIGN_ROCM_RETRY_CLEANUP_S",
    "commit_s": "KARA_ALIGN_ROCM_RETRY_COMMIT_S",
    "total_s": "KARA_ALIGN_ROCM_RETRY_TIMEOUT_S",
}


def _clear_budget_env(monkeypatch):
    for name in _BUDGET_ENV.values():
        monkeypatch.delenv(name, raising=False)


def test_recovery_budgets_default_total_validation_and_scaling():
    b = R.RecoveryBudgets()
    assert b.validated() == R.RecoveryBudgets(
        startup_s=20.0, load_s=150.0, inference_s=60.0, cleanup_s=5.0, commit_s=5.0, total_cap_s=None,
    )
    assert b.total_s == pytest.approx(235.0)
    varied = R.RecoveryBudgets(startup_s=2, load_s=3, inference_s=4, cleanup_s=6, commit_s=2)
    assert varied.total_s == pytest.approx(11.0)
    assert varied.validated().total_s == pytest.approx(11.0)
    assert R.RecoveryBudgets(startup_s=2, load_s=3, inference_s=4, commit_s=5, total_cap_s=9).total_s == 9.0
    assert R.RecoveryBudgets(startup_s=2, load_s=3, inference_s=4, commit_s=5, total_cap_s=99).total_s == 14.0
    cases = [
        (0.0, 1, 60.0),
        (10.0, 1, 95.0),
        (100.0, 1, 600.0 + 5.0 + 30.0),
        (360.0, 10, 1800.0),
        (0.0, 100, 500.0 + 30.0),
    ]
    for seconds, chunks, expected in cases:
        result = R.configured_recovery_budgets(audio_seconds=seconds, planned_chunks=chunks)
        assert result.inference_s == expected
        assert result.startup_s == 20.0 and result.load_s == 150.0 and result.cleanup_s == 5.0
        assert result.commit_s == 5.0 and result.total_cap_s is None
        assert result.total_s == pytest.approx(expected + 175.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"startup_s": True},
        {"startup_s": 0},
        {"startup_s": -1},
        {"load_s": float("nan")},
        {"inference_s": float("inf")},
        {"cleanup_s": -float("inf")},
        {"cleanup_s": 0},
        {"commit_s": True},
        {"commit_s": 0},
        {"commit_s": float("nan")},
        {"total_cap_s": True},
        {"total_cap_s": 0},
        {"total_cap_s": -1},
        {"total_cap_s": float("inf")},
        {"total_cap_s": "10"},
        {"startup_s": "2"},
        {"load_s": None},
    ],
)
def test_recovery_budgets_rejects_invalid_stage_values(kwargs):
    data = {"startup_s": 2, "load_s": 3, "inference_s": 4, "cleanup_s": 1, "commit_s": 2, **kwargs}
    with pytest.raises(ValueError):
        R.RecoveryBudgets(**data).validated()


@pytest.mark.parametrize("name", list(_BUDGET_ENV.values()))
@pytest.mark.parametrize("value", ["bad", "0", "-2", "nan", "inf", "true"])
def test_configured_recovery_budgets_rejects_bad_environment_overrides(monkeypatch, name, value):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        R.configured_recovery_budgets(audio_seconds=1.0, planned_chunks=2)


def test_configured_recovery_budgets_environment_overrides_and_hard_total_cap(monkeypatch):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv("KARA_ALIGN_ROCM_RETRY_LOAD_S", "7")
    monkeypatch.setenv("KARA_ALIGN_ROCM_RETRY_STARTUP_S", "3")
    monkeypatch.setenv("KARA_ALIGN_ROCM_RETRY_COMMIT_S", "11")
    result = R.configured_recovery_budgets(audio_seconds=100.0, planned_chunks=5)
    assert result.startup_s == 3.0 and result.load_s == 7.0 and result.commit_s == 11.0
    assert result.inference_s == pytest.approx(100.0 * 6.0 + 5 * 5.0 + 30.0)
    assert result.total_cap_s is None and result.total_s == pytest.approx(3.0 + 7.0 + 655.0 + 11.0)
    monkeypatch.setenv("KARA_ALIGN_ROCM_RETRY_TIMEOUT_S", "15")
    overridden = R.configured_recovery_budgets(audio_seconds=100.0, planned_chunks=5)
    assert overridden.total_cap_s == 15.0 and overridden.total_s == 15.0
    assert overridden.inference_s == pytest.approx(655.0)
    assert overridden.commit_s == 11.0 and overridden.load_s == 7.0 and overridden.startup_s == 3.0
    monkeypatch.setenv("KARA_ALIGN_ROCM_RETRY_TIMEOUT_S", "2")
    tiny = R.configured_recovery_budgets(audio_seconds=100.0, planned_chunks=5)
    assert tiny.inference_s == pytest.approx(655.0)
    assert tiny.total_cap_s == 2.0 and tiny.total_s == 2.0


def test_configured_recovery_budgets_clamps_nonpositive_or_nonfinite_scaling_arguments(monkeypatch):
    _clear_budget_env(monkeypatch)
    for kwargs in (
        {"audio_seconds": -1.0, "planned_chunks": 1},
        {"audio_seconds": float("nan"), "planned_chunks": 1},
        {"audio_seconds": 1.0, "planned_chunks": 0},
        {"audio_seconds": 1.0, "planned_chunks": True},
    ):
        result = R.configured_recovery_budgets(**kwargs)
        assert result.validated() == result
        assert result.inference_s == pytest.approx(60.0)
        assert result.total_s == pytest.approx(235.0)
    huge = R.configured_recovery_budgets(audio_seconds=float("inf"), planned_chunks=1)
    assert huge.inference_s == pytest.approx(1800.0) and huge.total_s == pytest.approx(1975.0)


def test_progress_roundtrip_clamp_and_bounded_malformed_rejection(tmp_path):
    path = tmp_path / "progress.json"
    assert R._read_progress(path) is None
    R._write_progress(path, "inferencing", .25)
    assert R._read_progress(path) == {"phase": "inferencing", "fraction": .25}
    R._write_progress(path, "loading", 3.0)
    assert R._read_progress(path) == {"phase": "loading", "fraction": 1.0}
    R._write_progress(path, "starting", -3.0)
    assert R._read_progress(path) == {"phase": "starting", "fraction": 0.0}
    bad_payloads = [
        "not json",
        "[]",
        json.dumps({"protocol": "wrong", "phase": "loading", "fraction": 0.1}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "bogus", "fraction": 0.1}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "loading", "fraction": True}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "loading", "fraction": "0.1"}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "loading", "fraction": None}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "loading", "fraction": float("nan")}),
        json.dumps({"protocol": R.PROTOCOL, "phase": "loading", "fraction": float("inf")}),
        " " * (R._MAX_PROGRESS_BYTES + 1),
    ]
    for payload in bad_payloads:
        path.write_text(payload, encoding="utf-8")
        assert R._read_progress(path) is None, payload[:80]
    path.unlink()
    huge = tmp_path / "huge_progress.json"
    huge.write_bytes(b" " * (R._MAX_PROGRESS_BYTES + 20))
    assert R._read_progress(huge) is None


def _valid_request_data(directory: Path, *, device: str = "cuda:1", origin: int = 1234, audio_n: int = 64):
    audio = _audio(audio_n)
    entry = _metadata_entry()
    expected = R._expected_contract(entry, device, audio, origin)
    index = int(device.split(":", 1)[1])
    request = {
        "protocol": R.PROTOCOL,
        "request_id": "0123456789abcdef0123456789abcdef",
        "parent_pid": 123456,
        "audio": str(directory / "audio.npy"),
        "result": str(directory / "result.npz"),
        "error": str(directory / "error.json"),
        "progress": str(directory / "progress.json"),
        "model_id": "org/fake-model",
        "revision": "rev-test",
        "name": "recovery-test-backend",
        "snapshot": None,
        "device": device,
        "chunk_s": 20.0,
        "context_s": 3.0,
        "delimiter_as_blank": True,
        "origin_samples": origin,
        "expected": expected,
    }
    np.save(directory / "audio.npy", audio, allow_pickle=False)
    assert index >= 0
    return request


def _write_request_file(directory: Path, request: dict[str, Any], name: str = "request.json") -> Path:
    path = directory / name
    path.write_text(json.dumps(request), encoding="utf-8")
    return path


def test_parse_worker_request_accepts_and_materializes_full_protocol(tmp_path):
    raw = _valid_request_data(tmp_path, device="cuda:7", origin=4321, audio_n=72)
    raw["snapshot"] = str(tmp_path)
    request_path = _write_request_file(tmp_path, raw)
    parsed = R._parse_worker_request(raw, request_path)
    assert parsed.request_path == request_path.resolve()
    assert parsed.request_id == raw["request_id"]
    assert parsed.parent_pid == 123456
    assert parsed.audio_path == (tmp_path / "audio.npy").resolve()
    assert parsed.result_path == (tmp_path / "result.npz").resolve()
    assert parsed.error_path == (tmp_path / "error.json").resolve()
    assert parsed.progress_path == (tmp_path / "progress.json").resolve()
    assert parsed.model_id == "org/fake-model" and parsed.revision == "rev-test"
    assert parsed.model_name == "recovery-test-backend"
    assert parsed.source_snapshot == str(tmp_path)
    assert parsed.device == "cuda:7" and parsed.device_index == 7
    assert parsed.sample_rate == SR and parsed.hop_samples == HOP
    assert parsed.kernels == tuple(KERNELS) and parsed.strides == tuple(STRIDES)
    assert parsed.vocab_size == len(VOCAB) and parsed.blank_id == BLANK
    assert parsed.do_normalize is False and parsed.delimiter_as_blank is True
    assert parsed.origin_samples == 4321 and parsed.audio_samples == 72
    assert parsed.frames == conv_output_length(72, KERNELS, STRIDES)
    assert parsed.chunk_s == 20.0 and parsed.context_s == 3.0
    assert parsed.metadata_digest == raw["expected"]["metadata_digest"]
    assert parsed.result_max_bytes == parsed.frames * parsed.vocab_size * 4 + 65_536
    # Optional revision/name are allowed to be absent or None.
    raw["revision"] = None
    raw["name"] = None
    raw["snapshot"] = None
    parsed_optional = R._parse_worker_request(raw, request_path)
    assert parsed_optional.revision is None and parsed_optional.model_name is None
    assert parsed_optional.source_snapshot is None


def _del(key):
    return ("delete", key)


def _set(path, value):
    return ("set", path, value)


@pytest.mark.parametrize(
    "mutation",
    [
        _set(("protocol",), "milikara.rocm-recovery/1.0"),
        _set(("request_id",), ""),
        _set(("request_id",), "A" * 32),
        _set(("request_id",), "a" * 31),
        _set(("request_id",), "g" * 32),
        _set(("request_id",), 123),
        _set(("parent_pid",), True),
        _set(("parent_pid",), 0),
        _set(("parent_pid",), -10),
        _set(("parent_pid",), "123456"),
        _set(("parent_pid",), 1.5),
        _del("audio"),
        _set(("audio",), ""),
        _set(("audio",), 3),
        _set(("audio",), "audio.wav"),
        _set(("result",), "notresult.npz"),
        _set(("error",), "other.json"),
        _set(("progress",), "other-progress.json"),
        _del("progress"),
        _set(("model_id",), ""),
        _set(("model_id",), "   \t"),
        _set(("model_id",), None),
        _set(("revision",), ""),
        _set(("revision",), 7),
        _set(("name",), 9),
        _set(("device",), "cpu"),
        _set(("device",), "mps"),
        _set(("device",), "auto"),
        _set(("device",), "cuda"),
        _set(("device",), "cuda:01"),
        _set(("device",), "cuda:-1"),
        _set(("device",), "cuda:1 "),
        _set(("device",), None),
        _set(("origin_samples",), -1),
        _set(("origin_samples",), True),
        _set(("origin_samples",), "1234"),
        _set(("origin_samples",), 1234.0),
        _set(("chunk_s",), True),
        _set(("chunk_s",), 0),
        _set(("chunk_s",), -1),
        _set(("chunk_s",), float("nan")),
        _set(("chunk_s",), float("inf")),
        _set(("chunk_s",), "20"),
        _set(("context_s",), False),
        _set(("context_s",), -1),
        _set(("context_s",), float("nan")),
        _set(("context_s",), float("-inf")),
        _set(("context_s",), "3"),
        _set(("delimiter_as_blank",), 1),
        _set(("delimiter_as_blank",), "true"),
        _set(("delimiter_as_blank",), None),
        _set(("expected",), None),
        _set(("expected",), []),
        _set(("expected", "device"), "cuda:2"),
        _set(("expected", "device"), None),
        _set(("expected", "device_index"), 2),
        _set(("expected", "device_index"), True),
        _del(("expected", "device_index")),
        _set(("expected", "extra"), 1),
        _set(("expected", "sample_rate"), 0),
        _set(("expected", "sample_rate"), True),
        _set(("expected", "hop_samples"), 4),
        _set(("expected", "hop_samples"), 1),
        _set(("expected", "origin_samples"), 1235),
        _set(("expected", "origin_samples"), False),
        _set(("expected", "kernels"), []),
        _set(("expected", "kernels"), "4"),
        _set(("expected", "kernels"), [0]),
        _set(("expected", "kernels"), [-1]),
        _set(("expected", "kernels"), [True]),
        _set(("expected", "kernels"), [4, 4]),
        _set(("expected", "strides"), []),
        _set(("expected", "strides"), [0]),
        _set(("expected", "strides"), [-2]),
        _set(("expected", "strides"), [True]),
        _set(("expected", "vocab_size"), 1),
        _set(("expected", "vocab_size"), True),
        _set(("expected", "blank_id"), -1),
        _set(("expected", "blank_id"), 4),
        _set(("expected", "frames"), -1),
        _set(("expected", "frames"), 30),
        _set(("expected", "frames"), True),
        _set(("expected", "audio_samples"), -1),
        _set(("expected", "audio_samples"), 72),
        _set(("expected", "audio_samples"), True),
        _set(("expected", "result_max_bytes"), 0),
        _set(("expected", "result_max_bytes"), 10),
        _set(("expected", "result_max_bytes"), True),
        _set(("expected", "do_normalize"), 0),
        _set(("expected", "do_normalize"), "false"),
        _set(("expected", "metadata_digest"), "A" * 64),
        _set(("expected", "metadata_digest"), "a" * 63),
        _set(("expected", "metadata_digest"), "g" * 64),
        _set(("expected", "metadata_digest"), 123),
    ],
)
def test_parse_worker_request_rejects_malformed_fields(tmp_path, mutation):
    raw = _valid_request_data(tmp_path)
    kind = mutation[0]
    if kind == "set":
        target = raw
        for part in mutation[1][:-1]:
            target = target[part]
        target[mutation[1][-1]] = mutation[2]
    else:
        target = raw
        path = mutation[1] if isinstance(mutation[1], tuple) else (mutation[1],)
        for part in path[:-1]:
            target = target[part]
        del target[path[-1]]
    request_path = _write_request_file(tmp_path, raw)
    with pytest.raises((ValueError, GpuInferenceError)):
        R._parse_worker_request(raw, request_path)


@pytest.mark.parametrize("raw", [None, [], "string", 3, {}])
def test_parse_worker_request_rejects_non_dict_and_missing_protocol(tmp_path, raw):
    with pytest.raises(ValueError):
        R._parse_worker_request(raw, tmp_path / "request.json")


@pytest.mark.parametrize("key", ["audio", "result", "error", "progress"])
def test_parse_worker_request_confines_all_paths_to_exact_workspace_names(tmp_path, key):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    raw = _valid_request_data(workspace)
    for path in (
        outside / f"{key}.npy",
        outside / (raw[key].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]),
        workspace / "sub" / Path(raw[key]).name,
        workspace / ("renamed-" + Path(raw[key]).name),
    ):
        raw[key] = str(path)
        request_path = _write_request_file(workspace, raw)
        with pytest.raises(ValueError, match="outside"):
            R._parse_worker_request(raw, request_path)


def test_parse_worker_request_rejects_invalid_snapshot_directory(tmp_path):
    raw = _valid_request_data(tmp_path)
    request_path = _write_request_file(tmp_path, raw)
    raw["snapshot"] = str(tmp_path / "not-there")
    with pytest.raises(ValueError, match="snapshot"):
        R._parse_worker_request(raw, request_path)
    raw["snapshot"] = str(_write_request_file(tmp_path, raw, "plain.txt"))
    with pytest.raises(ValueError, match="snapshot"):
        R._parse_worker_request(raw, request_path)
    raw["snapshot"] = 99
    with pytest.raises(ValueError, match="snapshot"):
        R._parse_worker_request(raw, request_path)


def test_expected_contract_rejects_bad_model_metadata_and_bad_origin():
    audio = _audio()
    for bad in (
        {},
        _metadata_entry(sample_rate=True),
        _metadata_entry(sample_rate=0),
        _metadata_entry(kernels=[]),
        _metadata_entry(kernels=[4, 4]),
        _metadata_entry(kernels=[0]),
        _metadata_entry(kernels="4"),
        _metadata_entry(strides=[0]),
        _metadata_entry(strides="2"),
        _metadata_entry(vocab_size=1),
        _metadata_entry(blank_id=len(VOCAB)),
        _metadata_entry(do_normalize=1),
    ):
        with pytest.raises(GpuInferenceError):
            R._expected_contract(bad, "cuda:1", audio, 0)
    for origin in (-1, True, "0"):
        with pytest.raises((GpuInferenceError, ValueError)):
            R._expected_contract(_metadata_entry(), "cuda:1", audio, origin)
    with pytest.raises(GpuInferenceError):
        R._expected_contract(_metadata_entry(), "cpu", audio, 0)


# ---------------------------------------------------------------------------
# 12. Fake ManagedWorker transport for parent-side retry tests


_REQUIRED_RESULT_KEYS = (
    "logp", "protocol", "request_id", "worker_pid", "device", "device_index",
    "sample_rate", "hop_samples", "offset_samples", "origin_samples", "blank_id",
    "frames", "vocab_size", "metadata_digest", "model_device_verified", "forward_calls",
)


class _FakeJob:
    def __init__(self, proc: "_FakeWorkerProc"):
        self.proc = proc
        self.terminate_calls = 0
        self.close_calls = 0
        self.closed = False

    def terminate(self):
        self.terminate_calls += 1
        if self.proc.fail_terminate:
            raise OSError("fake job terminate failure")
        if not self.proc.ignore_job_termination:
            self.proc.done = True
            self.proc.returncode = 17

    def close(self):
        self.close_calls += 1
        if self.proc.fail_close:
            raise OSError("fake job close failure")
        self.closed = True


class _FakeWorkerProc:
    def __init__(self, argv, env, stdout_path, stderr_path, pid, *, cwd=None):
        self.argv = list(argv)
        self.env = dict(env)
        self.pid = int(pid)
        self.cwd = cwd
        self.cwd_path = None if cwd is None else Path(cwd)
        self.cwd_existed = self.cwd_path is not None and self.cwd_path.is_dir()
        self.cwd_entries = sorted(p.name for p in self.cwd_path.iterdir()) if self.cwd_existed else None
        self.returncode: int | None = None
        self.done = False
        self.poll_calls = 0
        self.wait_calls: list[float] = []
        self.kill_calls = 0
        self.on_poll: Callable[["_FakeWorkerProc", int], None] | None = None
        self.ignore_job_termination = False
        self.kill_works = True
        self.kill_raises: BaseException | None = None
        self.fail_close = False
        self.fail_terminate = False
        self.request_path = Path(argv[-1])
        self.workspace = self.request_path.parent
        raw = json.loads(self.request_path.read_text(encoding="utf-8"))
        self.request = raw
        self.progress_path = self.workspace / "progress.json"
        self.error_path = self.workspace / "error.json"
        self.result_path = self.workspace / "result.npz"
        self.stdout_path = Path(stdout_path)
        self.stderr_path = Path(stderr_path)
        self.fake_job: _FakeJob | None = None
        self.worker: Any = None

    def poll(self):
        self.poll_calls += 1
        result = self.returncode if self.done else None
        if self.on_poll is not None:
            self.on_poll(self, self.poll_calls)
        return result

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if not self.done:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        return self.returncode

    def kill(self):
        self.kill_calls += 1
        if self.kill_raises is not None:
            raise self.kill_raises
        if self.kill_works:
            self.done = True
            self.returncode = 9

    def write_progress(self, phase: str, fraction: float):
        R._write_progress(self.progress_path, phase, fraction)

    def write_error_json(self, payload: dict[str, Any]):
        self.error_path.write_text(json.dumps(payload), encoding="utf-8")

    def write_error(
        self,
        *,
        error_type: str = "GpuInferenceError",
        detail: str = "worker failed",
        launch_failure: bool = False,
        phase: str = "inferencing",
        **overrides,
    ):
        payload = {
            "protocol": R.PROTOCOL,
            "request_id": self.request["request_id"],
            "worker_pid": self.pid,
            "error_type": error_type,
            "detail": detail,
            "phase": phase,
            "launch_failure": launch_failure,
        }
        payload.update(overrides)
        self.write_error_json(payload)

    def write_stdout(self, data: bytes | str):
        if isinstance(data, str):
            data = data.encode("utf-8")
        with self.stdout_path.open("ab") as handle:
            handle.write(data)

    def write_stderr(self, data: bytes | str):
        if isinstance(data, str):
            data = data.encode("utf-8")
        with self.stderr_path.open("ab") as handle:
            handle.write(data)

    def result_payload(self, *, logp: np.ndarray | None = None, **overrides) -> dict[str, Any]:
        req, expected = self.request, self.request["expected"]
        payload: dict[str, Any] = {
            "logp": (_expected_logp_for_length(expected["audio_samples"]) if logp is None else logp),
            "protocol": np.array(R.PROTOCOL),
            "request_id": np.array(req["request_id"]),
            "worker_pid": np.array(self.pid, dtype=np.int64),
            "device": np.array(req["device"]),
            "device_index": np.array(expected["device_index"], dtype=np.int64),
            "sample_rate": np.array(expected["sample_rate"], dtype=np.int64),
            "hop_samples": np.array(expected["hop_samples"], dtype=np.int64),
            "offset_samples": np.array(0, dtype=np.int64),
            "origin_samples": np.array(expected["origin_samples"], dtype=np.int64),
            "blank_id": np.array(expected["blank_id"], dtype=np.int64),
            "frames": np.array(expected["frames"], dtype=np.int64),
            "vocab_size": np.array(expected["vocab_size"], dtype=np.int64),
            "metadata_digest": np.array(expected["metadata_digest"]),
            "model_device_verified": np.array(True),
            "forward_calls": np.array(3, dtype=np.int64),
        }
        payload.update(overrides)
        return payload

    def write_result(self, *, logp: np.ndarray | None = None, **overrides) -> None:
        payload = self.result_payload(logp=logp, **overrides)
        with self.result_path.open("wb") as handle:
            np.savez(handle, **payload)


def _install_fake_spawn(
    monkeypatch,
    behavior: Callable[[_FakeWorkerProc], None] | None = None,
    *,
    base_pid: int = 8200,
    **proc_options,
) -> list[Any]:
    workers: list[Any] = []
    pids = [base_pid]

    def fake_spawn(argv, *, env, stdout_path, stderr_path, cwd=None):
        pids[0] += 1
        proc = _FakeWorkerProc(argv, env, stdout_path, stderr_path, pids[0], cwd=cwd)
        for key, value in proc_options.items():
            setattr(proc, key, value)
        job = _FakeJob(proc)
        proc.fake_job = job
        worker = RP.ManagedWorker(proc, job, "fake-test-job")
        proc.worker = worker
        workers.append(worker)
        if behavior is not None:
            behavior(proc)
        return worker

    monkeypatch.setattr(R, "spawn_worker", fake_spawn)
    return workers


def _helper_backend(*, audio_n: int = 64, **overrides) -> W.Wav2Vec2CTCBackend:
    backend = _make_backend(
        device="cuda:1", set_device=False, entry=_metadata_entry(),
        name="recovery-test-backend", **overrides,
    )
    backend.device = "cuda:1"
    return backend


def _complete_proc(proc: _FakeWorkerProc, rc: int = 0):
    proc.done = True
    proc.returncode = rc


# ---------------------------------------------------------------------------
# 13. Result protocol: exact schema, scalar types, identity, budget and logp math


def _result_contract(*, device: str = "cuda:1", origin: int = 1234, audio_n: int = 64):
    return R._expected_contract(_metadata_entry(), device, _audio(audio_n), origin)


def _protocol_payload(
    request_id: str = "ab" * 16,
    pid: int = 9001,
    expected: dict[str, Any] | None = None,
    *,
    logp: np.ndarray | None = None,
    **overrides,
) -> dict[str, Any]:
    expected = expected if expected is not None else _result_contract()
    payload: dict[str, Any] = {
        "logp": (_expected_logp_for_length(expected["audio_samples"]) if logp is None else logp),
        "protocol": np.array(R.PROTOCOL),
        "request_id": np.array(request_id),
        "worker_pid": np.array(pid, dtype=np.int64),
        "device": np.array(expected["device"]),
        "device_index": np.array(expected["device_index"], dtype=np.int64),
        "sample_rate": np.array(expected["sample_rate"], dtype=np.int64),
        "hop_samples": np.array(expected["hop_samples"], dtype=np.int64),
        "offset_samples": np.array(0, dtype=np.int64),
        "origin_samples": np.array(expected["origin_samples"], dtype=np.int64),
        "blank_id": np.array(expected["blank_id"], dtype=np.int64),
        "frames": np.array(expected["frames"], dtype=np.int64),
        "vocab_size": np.array(expected["vocab_size"], dtype=np.int64),
        "metadata_digest": np.array(expected["metadata_digest"]),
        "model_device_verified": np.array(True),
        "forward_calls": np.array(3, dtype=np.int64),
    }
    payload.update(overrides)
    return payload


def _write_payload_zip(
    path: Path,
    payload: dict[str, Any],
    *,
    compression: int = zipfile.ZIP_STORED,
    raw_entries: dict[str, bytes] | None = None,
):
    path.unlink(missing_ok=True)
    with zipfile.ZipFile(path, "w", compression=compression, allowZip64=False) as archive:
        for name, value in payload.items():
            if raw_entries is not None and name in raw_entries:
                archive.writestr(name + ".npy", raw_entries[name])
                continue
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(value), allow_pickle=False)
            archive.writestr(name + ".npy", buffer.getvalue())
        if raw_entries is not None:
            for name, data in raw_entries.items():
                if name not in payload:
                    archive.writestr(name, data)
    return path


def _validate(path: Path, expected: dict[str, Any], request_id: str = "ab" * 16, pid: int = 9001, cancel=None):
    return R._load_and_validate_result(path, request_id, expected, pid, cancel)


@pytest.mark.parametrize("audio_n", [1, 2, 64, 80])
def test_result_validator_accepts_negotiated_float32_payload_and_returns_contiguous(tmp_path, audio_n):
    expected = _result_contract(origin=77, audio_n=audio_n)
    logp = _expected_logp_for_length(audio_n)
    path = tmp_path / "result.npz"
    payload = _protocol_payload(expected=expected, logp=logp, forward_calls=np.array(7, dtype=np.int64))
    _write_payload_zip(path, payload)
    validated, evidence = _validate(path, expected, cancel=CancelToken())
    assert validated.dtype == np.float32 and validated.flags.c_contiguous
    assert validated.shape == (expected["frames"], expected["vocab_size"])
    np.testing.assert_array_equal(validated, logp)
    assert evidence == {"device": "cuda:1", "device_index": 1, "forward_calls": 7}
    if expected["frames"]:
        assert np.max(np.abs(np.logaddexp.reduce(validated, axis=1))) <= R._LOGSUMF_EXP_TOLERANCE
        assert np.max(validated) <= R._LOGSUMF_EXP_TOLERANCE


@pytest.mark.parametrize("audio_n", [1, 2])
def test_result_validator_accepts_zero_frame_normalized_empty_logp(tmp_path, audio_n):
    expected = _result_contract(audio_n=audio_n)
    assert expected["frames"] == 0
    path = tmp_path / "result.npz"
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=np.empty((0, len(VOCAB)), dtype=np.float32)))
    validated, evidence = _validate(path, expected)
    assert validated.shape == (0, len(VOCAB)) and validated.dtype == np.float32
    assert evidence["forward_calls"] == 3


def test_result_validator_rejects_missing_archive_and_size_budget_before_zip(tmp_path):
    path = tmp_path / "result.npz"
    expected = _result_contract()
    with pytest.raises(FileNotFoundError):
        _validate(path, expected)
    path.write_bytes(b"anything")
    tight = dict(expected, result_max_bytes=4)
    with pytest.raises(ValueError, match="exceeds negotiated size"):
        _validate(path, tight)
    # Real result within shape budget but larger than a tighter negotiated cap.
    path.unlink()
    _write_payload_zip(path, _protocol_payload(expected=expected))
    assert path.stat().st_size > 4
    with pytest.raises(ValueError, match="exceeds negotiated size"):
        _validate(path, tight)


def test_result_validator_rejects_non_zip_and_empty_zip(tmp_path):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    path.write_bytes(b"PK-not-really-a-zip")
    with pytest.raises(zipfile.BadZipFile):
        _validate(path, expected)
    path.write_bytes(b"plain garbage")
    with pytest.raises(zipfile.BadZipFile):
        _validate(path, expected)
    path.unlink()
    with zipfile.ZipFile(path, "w") as archive:
        pass
    with pytest.raises(ValueError, match="number of result entries"):
        _validate(path, expected)


def test_result_validator_rejects_missing_extra_and_renamed_entries(tmp_path):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    base = _protocol_payload(expected=expected)
    missing = dict(base)
    missing.pop("forward_calls")
    _write_payload_zip(path, missing)
    with pytest.raises(ValueError, match="result entries|required set"):
        _validate(path, expected)
    extra = dict(base, extra=np.array(1))
    _write_payload_zip(path, extra)
    with pytest.raises(ValueError, match="number of result entries"):
        _validate(path, expected)
    renamed = dict(base)
    renamed["logits"] = renamed.pop("logp")
    _write_payload_zip(path, renamed)
    with pytest.raises(ValueError, match="result entries|required set"):
        _validate(path, expected)
    duplicate_like = dict(base)
    duplicate_like.pop("forward_calls")
    # 16 entries but one wrong name is still rejected by exact-name equality.
    duplicate_like["extra"] = np.array(1)
    _write_payload_zip(path, duplicate_like)
    with pytest.raises(ValueError, match="result entries|required set"):
        _validate(path, expected)


def test_result_validator_rejects_compressed_entries_and_non_stored_metadata(tmp_path):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    payload = _protocol_payload(expected=expected)
    _write_payload_zip(path, payload, compression=zipfile.ZIP_DEFLATED)
    with pytest.raises(ValueError, match="compressed"):
        _validate(path, expected)
    # Build a valid stored archive, then flip one entry's compression method.
    _write_payload_zip(path, payload)
    tampered = tmp_path / "tampered.npz"
    with zipfile.ZipFile(path, "r") as source, zipfile.ZipFile(tampered, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            compress = zipfile.ZIP_DEFLATED if info.filename == "frames.npy" else zipfile.ZIP_STORED
            target.writestr(info.filename, data, compress_type=compress)
    with pytest.raises(ValueError, match="compressed"):
        _validate(tampered, expected)


def test_result_validator_enforces_logp_archive_payload_budget(tmp_path):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    payload = _protocol_payload(expected=expected)
    too_many = expected["frames"] * expected["vocab_size"] * 4 + 257
    raw = {name: b"" for name in payload}
    raw["logp"] = b"x" * too_many
    _write_payload_zip(path, payload, raw_entries=raw)
    assert path.stat().st_size <= expected["result_max_bytes"]
    with pytest.raises(ValueError, match="logp payload exceeds"):
        _validate(path, expected)


@pytest.mark.parametrize(
    "logp",
    [
        _expected_logp_for_length(64).astype(np.float64),
        _expected_logp_for_length(64).astype(np.float16),
        _expected_logp_for_length(64)[:, :3],
        _expected_logp_for_length(64)[:-1],
        np.exp(_expected_logp_for_length(64)).astype(np.float32),
        np.ascontiguousarray(_expected_logp_for_length(64).T).reshape(31, 4).T,
    ],
)
def test_result_validator_strict_logp_dtype_shape_and_no_float64_cast(tmp_path, logp):
    expected = _result_contract()
    if logp.shape == (4, 31):
        # Keep this a representative 2-D array (the dtype/shape guard does not transpose).
        logp = np.ascontiguousarray(logp)
    path = tmp_path / "result.npz"
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=logp))
    with pytest.raises(ValueError, match="logp"):
        _validate(path, expected)


def _bad_logp_rows(kind: str) -> np.ndarray:
    good = _expected_logp_for_length(64)
    if kind == "nan":
        bad = good.copy()
        bad[3, 2] = np.nan
        return bad
    if kind == "inf":
        bad = good.copy()
        bad[3, 2] = np.inf
        return bad
    if kind == "ninf":
        bad = good.copy()
        bad[0, 0] = -np.inf
        bad[0, 1] = np.inf
        return bad
    if kind == "positive":
        bad = good.copy()
        bad[0] += np.float32(1.0)
        return bad
    if kind == "raw":
        return _frame_logits(31)
    if kind == "zeros":
        return np.zeros_like(good, dtype=np.float32)
    if kind == "one_row_unnormalized":
        bad = good.copy()
        bad[5, 0] += 0.5
        return bad
    if kind == "mixed_tail":
        bad = good.copy()
        bad[-1, :] += 0.001
        return bad
    if kind == "huge_decay":
        bad = good.copy()
        bad[0] = np.array([-5.0, -123.0, -123.0, -123.0], dtype=np.float32)
        return bad
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind,match",
    [
        ("nan", "non-finite"),
        ("inf", "non-finite"),
        ("ninf", "non-finite"),
        ("positive", "positive log-probability"),
        ("raw", "positive log-probability"),
        ("zeros", "not normalized"),
        ("one_row_unnormalized", "not normalized"),
        ("mixed_tail", "not normalized"),
        ("huge_decay", "not normalized"),
    ],
)
def test_result_validator_rejects_nonfinite_and_unnormalized_logp(tmp_path, kind, match):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=_bad_logp_rows(kind)))
    with pytest.raises(ValueError, match=match):
        _validate(path, expected)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"protocol": np.array("milikara.rocm-recovery/1.0")}, "protocol/request"),
        ({"protocol": np.array(2)}, "string scalar"),
        ({"protocol": np.array([R.PROTOCOL])}, "scalar"),
        ({"request_id": np.array("cd" * 16)}, "protocol/request"),
        ({"request_id": np.array(["ab" * 16])}, "scalar"),
        ({"worker_pid": np.array(9002, dtype=np.int64)}, "identity"),
        ({"worker_pid": np.array(True)}, "integer"),
        ({"worker_pid": np.array([9001], dtype=np.int64)}, "scalar"),
        ({"worker_pid": np.array(9001.0, dtype=np.float64)}, "integer"),
        ({"device": np.array("cuda:0")}, "identity"),
        ({"device": np.array(["cuda:1"])}, "scalar"),
        ({"device_index": np.array(0, dtype=np.int64)}, "identity"),
        ({"device_index": np.array(True)}, "integer"),
        ({"device_index": np.array(1.0)}, "integer"),
        ({"sample_rate": np.array(8000, dtype=np.int64)}, "sample_rate mismatch"),
        ({"sample_rate": np.array(True)}, "integer"),
        ({"hop_samples": np.array(1, dtype=np.int64)}, "hop_samples mismatch"),
        ({"origin_samples": np.array(1235, dtype=np.int64)}, "origin_samples mismatch"),
        ({"blank_id": np.array(1, dtype=np.int64)}, "blank_id mismatch"),
        ({"frames": np.array(30, dtype=np.int64)}, "frames mismatch"),
        ({"vocab_size": np.array(5, dtype=np.int64)}, "vocab_size mismatch"),
        ({"offset_samples": np.array(1, dtype=np.int64)}, "zero-offset"),
        ({"offset_samples": np.array(False)}, "integer"),
        ({"metadata_digest": np.array("f" * 64)}, "metadata fingerprint"),
        ({"metadata_digest": np.array(["f" * 64])}, "scalar"),
        ({"model_device_verified": np.array(False)}, "scalar|placement"),
        ({"model_device_verified": np.array(1)}, "scalar|placement"),
        ({"model_device_verified": np.array("true")}, "scalar|placement"),
        ({"model_device_verified": np.array([True])}, "scalar|placement"),
        ({"forward_calls": np.array(0, dtype=np.int64)}, "without a GPU forward"),
        ({"forward_calls": np.array(-1, dtype=np.int64)}, "without a GPU forward"),
        ({"forward_calls": np.array(True)}, "integer"),
        ({"forward_calls": np.array(3.0)}, "integer"),
        ({"forward_calls": np.array([3], dtype=np.int64)}, "scalar"),
    ],
)
def test_result_validator_rejects_protocol_identity_and_attestation_mismatches(tmp_path, overrides, match):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    _write_payload_zip(path, _protocol_payload(expected=expected, **overrides))
    with pytest.raises(ValueError, match=match):
        _validate(path, expected)


def test_result_validator_enforces_tolerance_boundary_and_accepts_forgiving_tiny_error(tmp_path):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    good = _expected_logp_for_length(64)
    # Row 0 has mass on blank and normal tokens; perturb the lone blank entry
    # within the finite tolerance (sum changes by ~exp(delta)-1).
    tolerated = good.copy()
    tolerated[0, 0] += 5e-5
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=tolerated))
    validated, _ = _validate(path, expected)
    np.testing.assert_array_equal(validated, tolerated)

    beyond = good.copy()
    # Increase row sum of logits by > tolerance while staying finite/negative.
    beyond[0] += 0.01
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=beyond))
    with pytest.raises(ValueError, match="not normalized"):
        _validate(path, expected)

    tiny_positive = good.copy()
    tiny_positive[0] = np.array(
        [R._LOGSUMF_EXP_TOLERANCE + 1e-3, -1e4, -1e4, -1e4], dtype=np.float32,
    )
    # A row with a positive log-probability beyond tolerance is rejected by
    # the positivity guard (which runs before the log-sum-exp check).
    _write_payload_zip(path, _protocol_payload(expected=expected, logp=tiny_positive))
    with pytest.raises(ValueError, match="positive log-probability"):
        _validate(path, expected)


def test_result_validator_cancellation_checkpoints(tmp_path, monkeypatch):
    expected = _result_contract()
    path = tmp_path / "result.npz"
    _write_payload_zip(path, _protocol_payload(expected=expected))
    already = CancelToken()
    already.cancel()
    with pytest.raises(Cancelled):
        _validate(path, expected, cancel=already)

    during = CancelToken()
    real_load = R.np.load

    def cancel_at_load(*args, **kwargs):
        during.cancel()
        return real_load(*args, **kwargs)

    monkeypatch.setattr(R.np, "load", cancel_at_load)
    with pytest.raises(Cancelled):
        _validate(path, expected, cancel=during)
    after = CancelToken()
    monkeypatch.setattr(R.np, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must check before load")))
    after.cancel()
    with pytest.raises(Cancelled):
        _validate(path, expected, cancel=after)


# ---------------------------------------------------------------------------
# 14. Private legacy diagnostic harness: protocol/workspace/typed failures only.
# The retired public entry is covered by test_rocm_recovery_legacy_contract.py;
# none of these tests establishes a supported product recovery API.


def test_helper_success_runs_once_supervises_progress_validates_and_records_evidence(monkeypatch, helper_env):
    backend = _helper_backend()
    audio = _audio(64)
    wave_seen: list[np.ndarray] = []
    workspaces: list[Path] = []

    def behavior(proc: _FakeWorkerProc):
        workspaces.append(proc.workspace)
        wave_seen.append(np.load(proc.workspace / "audio.npy", allow_pickle=False))
        proc.write_progress("loading", 0.0)
        proc.write_progress("inferencing", 0.5)

        def on_poll(p, count):
            if count == 2:
                p.write_result(logp=_expected_logp_for_length(64))
                _complete_proc(p, 0)

        proc.on_poll = on_poll

    workers = _install_fake_spawn(monkeypatch, behavior)
    progress: list[tuple[float, str]] = []
    token = CancelToken()
    result = R._diagnostic_retry_emissions_in_fresh_process(
        backend, audio, origin_samples=1234, cancel=token, progress=lambda f, m: progress.append((f, m)),
    )
    assert len(workers) == 1
    proc = workers[0].proc
    assert [round(f, 3) for f, _ in progress] == [0.0, 0.5]
    assert all(isinstance(message, str) and message for _, message in progress)
    assert "仅一次" in progress[0][1] and "不回退 CPU" in progress[0][1]
    assert "新进程" in progress[1][1]
    assert len(wave_seen) == 1 and wave_seen[0].dtype == np.float32
    np.testing.assert_array_equal(wave_seen[0], audio)
    assert not workspaces[0].exists()
    assert result.logp.dtype == np.float32 and result.logp.flags.c_contiguous
    np.testing.assert_array_equal(result.logp, _expected_logp_for_length(64))
    assert result.frame_map == FrameMap(SR, HOP, 0, 1234) and result.blank_id == BLANK
    assert backend.device == "cuda:1" and backend._rocm_retry_only is False and backend.notes == []
    assert backend._runtime_evidence == {
        "model_device_verified": True,
        "placement_checks": 0,
        "input_transfer_checks": 0,
        "logits_device_checks": 0,
        "log_softmax_device_checks": 0,
        "forward_calls": 3,
        "host_transfers": 0,
        "recovery_worker_pid": proc.pid,
        "recovery_forward_calls": 3,
        "recovery_used": 1,
        "cpu_fallback_segments": 0,
        "cpu_fallback_attempts": 0,
        "cpu_fallback_child_forward_calls": 0,
        "cpu_fallback_workers_reaped": 0,
    }
    request = proc.request
    assert request["protocol"] == R.PROTOCOL
    assert len(request["request_id"]) == 32 and request["request_id"] == request["request_id"].lower()
    assert request["parent_pid"] == os.getpid()
    assert request["model_id"] == "org/fake-model" and request["revision"] == "rev-test"
    assert request["name"] == "recovery-test-backend" and request["snapshot"] is None
    assert request["device"] == "cuda:1" and request["origin_samples"] == 1234
    assert request["chunk_s"] == 20.0 and request["context_s"] == 3.0 and request["delimiter_as_blank"] is True
    assert request["expected"] == R._expected_contract(_metadata_entry(), "cuda:1", audio, 1234)
    assert request["audio"] == str((workspaces[0] / "audio.npy").resolve())
    assert request["result"] == str((workspaces[0] / "result.npz").resolve())
    assert request["error"] == str((workspaces[0] / "error.json").resolve())
    assert request["progress"] == str((workspaces[0] / "progress.json").resolve())
    assert Path(proc.argv[0]) == R._worker_python()
    assert proc.argv[1:4] == ["-m", "kara_align.align.backends.rocm_recovery", str(workspaces[0] / "request.json")]
    assert proc.env[R._CHILD_FLAG] == "1" and proc.env["PYTHONIOENCODING"] == "utf-8"
    package_root = str(Path(R.__file__).resolve().parents[3])
    assert proc.env["PYTHONPATH"].split(os.pathsep)[0] == package_root
    assert isinstance(proc.cwd, str) and proc.cwd_existed
    assert Path(proc.cwd).is_absolute() and Path(proc.cwd).resolve() == workspaces[0].resolve()
    assert proc.fake_job.terminate_calls == 0 and proc.fake_job.close_calls == 1 and proc.kill_calls == 0


def test_helper_records_forward_evidence_across_repeated_successful_workers(monkeypatch, helper_env):
    backend = _helper_backend()
    backend._runtime_evidence.update({"forward_calls": 2, "recovery_used": 4, "custom": "keep"})
    pids: list[int] = []

    def behavior(proc):
        proc.write_result(forward_calls=np.array(1, dtype=np.int64))
        _complete_proc(proc, 0)
        pids.append(proc.pid)

    _install_fake_spawn(monkeypatch, behavior)
    first = R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(64), origin_samples=1)
    second = R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(72), origin_samples=2)
    ev = backend._runtime_evidence
    assert first.frame_map == FrameMap(SR, HOP, 0, 1) and second.frame_map == FrameMap(SR, HOP, 0, 2)
    assert ev["forward_calls"] == 4 and ev["recovery_used"] == 6
    assert ev["recovery_worker_pid"] == pids[-1] and ev["recovery_forward_calls"] == 1
    assert ev["custom"] == "keep" and ev["model_device_verified"] is True


def test_helper_success_with_incomplete_reap_returns_recovery_error_with_recorded_reap(monkeypatch, helper_env):
    backend = _helper_backend()

    def behavior(proc):
        proc.fail_close = True
        proc.write_result()
        _complete_proc(proc, 0)

    workers = _install_fake_spawn(monkeypatch, behavior)
    with pytest.raises(R.RecoveryError) as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    exc = caught.value
    assert type(exc) is R.RecoveryError and not isinstance(exc, R.RecoveryTimeout)
    assert exc.phase == "cleanup" and exc.pid == workers[0].proc.pid
    assert exc.reap is not None and exc.reap.complete is False
    assert "close failure" in exc.reap.error and exc.reap.returncode == 0
    assert "回收未确认" in str(exc)
    # The primary reap failed and the unwind reap was also idempotently attempted.
    assert workers[0].proc.fake_job.close_calls == 2
    assert backend._runtime_evidence.get("recovery_used", 0) == 0


@pytest.mark.parametrize("error_type", ["GpuLaunchFailure", "Wav2Vec2ROCmLaunchFailure"])
def test_helper_maps_only_allowlisted_typed_launch_failures_to_gpu_launch_failure(monkeypatch, helper_env, error_type):
    backend = _helper_backend()

    def behavior(proc):
        proc.write_error(
            error_type=error_type, detail="HIP error: unspecified launch failure in worker",
            launch_failure=True, phase="inferencing",
        )
        _complete_proc(proc, 1)

    workers = _install_fake_spawn(monkeypatch, behavior)
    with pytest.raises(GpuLaunchFailure) as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    exc = caught.value
    assert type(exc) is GpuLaunchFailure
    assert "仍失败" in str(exc) and error_type in str(exc) and "unspecified launch failure" in str(exc)
    assert exc.__cause__ is None and exc.__context__ is None
    assert workers[0].proc.fake_job.close_calls == 1
    assert backend._runtime_evidence.get("recovery_used", 0) == 0


@pytest.mark.parametrize(
    "error_type,launch_failure",
    [
        ("RuntimeError", True),
        ("GpuLaunchFailure", False),
        ("Wav2Vec2ROCmLaunchFailure", False),
        ("RecoveryError", True),
        ("GpuInferenceError", False),
        ("CUDAOutOfMemoryError", True),
        ("OSError", False),
    ],
)
def test_helper_maps_typed_non_allowlisted_or_unflagged_errors_to_recovery_worker_error(
    monkeypatch, helper_env, error_type, launch_failure,
):
    backend = _helper_backend()

    def behavior(proc):
        proc.write_error(
            error_type=error_type, detail="worker detail text", launch_failure=launch_failure, phase="loading",
        )
        _complete_proc(proc, 1)

    workers = _install_fake_spawn(monkeypatch, behavior)
    with pytest.raises(R.RecoveryWorkerError) as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    exc = caught.value
    assert type(exc) is R.RecoveryWorkerError and not isinstance(exc, GpuLaunchFailure)
    assert exc.phase == "loading" and exc.pid == workers[0].proc.pid and exc.returncode == 1
    assert exc.error_type == error_type and exc.detail == "worker detail text"
    assert error_type in str(exc) and "worker detail text" in str(exc)
    assert exc.__cause__ is None and exc.__context__ is None


def _write_invalid_error_contract(proc: _FakeWorkerProc, kind: str):
    valid = {
        "protocol": R.PROTOCOL, "request_id": proc.request["request_id"], "worker_pid": proc.pid,
        "error_type": "GpuInferenceError", "detail": "fallback detail", "phase": "inferencing",
        "launch_failure": False,
    }
    if kind == "truncated-json":
        proc.error_path.write_text('{"protocol":', encoding="utf-8")
    elif kind == "non-dict":
        proc.error_path.write_text("[]", encoding="utf-8")
    elif kind == "wrong-protocol":
        proc.write_error_json({**valid, "protocol": "wrong"})
    elif kind == "wrong-request-id":
        proc.write_error_json({**valid, "request_id": "cd" * 16})
    elif kind == "pid-mismatch":
        proc.write_error_json({**valid, "worker_pid": proc.pid + 1})
    elif kind == "pid-bool":
        proc.write_error_json({**valid, "worker_pid": True})
    elif kind == "pid-string":
        proc.write_error_json({**valid, "worker_pid": str(proc.pid)})
    elif kind == "missing-error-type":
        proc.write_error_json({key: value for key, value in valid.items() if key != "error_type"})
    elif kind == "nonstring-detail":
        proc.write_error_json({**valid, "detail": ["x"]})
    elif kind == "missing-phase":
        proc.write_error_json({key: value for key, value in valid.items() if key != "phase"})
    elif kind == "too-large":
        proc.error_path.write_bytes(b"x" * (R._MAX_ERROR_BYTES + 1))
    else:
        raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "truncated-json", "non-dict", "wrong-protocol", "wrong-request-id", "pid-mismatch",
        "pid-bool", "pid-string", "missing-error-type", "nonstring-detail", "missing-phase", "too-large",
    ],
)
def test_helper_rejects_malformed_error_contract_and_uses_bounded_stderr_fallback(monkeypatch, helper_env, kind):
    backend = _helper_backend()

    def behavior(proc):
        _write_invalid_error_contract(proc, kind)
        proc.write_stderr("STDERR-FALLBACK marker")
        proc.write_stdout("stdout should not win")
        _complete_proc(proc, 7)

    _install_fake_spawn(monkeypatch, behavior)
    with pytest.raises(R.RecoveryWorkerError) as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    exc = caught.value
    assert type(exc) is R.RecoveryWorkerError and exc.phase == "worker"
    assert exc.returncode == 7 and exc.error_type == "" and exc.detail == ""
    assert "7" in str(exc) and "STDERR-FALLBACK marker" in str(exc)
    assert "stdout should not win" not in str(exc)


def test_helper_nonzero_fallback_prefers_stderr_then_stdout_then_returncode_only(monkeypatch, helper_env):
    backend = _helper_backend()
    mode = {"value": "stderr"}

    def behavior(proc):
        if mode["value"] == "stderr":
            proc.write_stdout("stdout text")
            proc.write_stderr("stderr text")
        elif mode["value"] == "stdout":
            proc.write_stdout("stdout only")
        elif mode["value"] == "tail":
            proc.write_stderr("HEAD-OUTSIDE-TAIL" + "x" * 9000 + "TAIL-PRESERVED")
        _complete_proc(proc, 5)

    _install_fake_spawn(monkeypatch, behavior)
    for selected, expected, absent in (
        ("stderr", "stderr text", "stdout text"),
        ("stdout", "stdout only", None),
        ("tail", "TAIL-PRESERVED", "HEAD-OUTSIDE-TAIL"),
    ):
        mode["value"] = selected
        with pytest.raises(R.RecoveryWorkerError) as caught:
            R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
        exc = caught.value
        assert exc.phase == "worker" and exc.returncode == 5 and exc.error_type == "" and exc.detail == ""
        assert expected in str(exc) and "5" in str(exc)
        if absent:
            assert absent not in str(exc)
        assert len(str(exc)) < 6500
    mode["value"] = "empty"
    with pytest.raises(R.RecoveryWorkerError, match="子进程退出码 5") as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    assert caught.value.detail == "" and caught.value.error_type == ""


def _write_bad_result(proc: _FakeWorkerProc, kind: str):
    if kind == "missing":
        return
    if kind == "not-zip":
        proc.result_path.write_bytes(b"not a zip")
        return
    if kind == "missing-key":
        payload = proc.result_payload()
        payload.pop("forward_calls")
        with proc.result_path.open("wb") as handle:
            np.savez(handle, **payload)
        return
    if kind == "invalid-logp":
        proc.write_result(logp=np.zeros((proc.request["expected"]["frames"], 4), dtype=np.float32))
        return
    if kind == "oversized":
        proc.write_result()
        with proc.result_path.open("ab") as handle:
            handle.write(b"X" * (proc.request["expected"]["result_max_bytes"] + 1))
        return
    if kind == "wrong-protocol":
        proc.write_result(protocol=np.array("milikara.rocm-recovery/1.0"))
        return
    if kind == "zero-forward":
        proc.write_result(forward_calls=np.array(0, dtype=np.int64))
        return
    if kind == "wrong-pid":
        proc.write_result(worker_pid=np.array(proc.pid + 1, dtype=np.int64))
        return
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind,cause_type",
    [
        ("missing", FileNotFoundError),
        ("not-zip", zipfile.BadZipFile),
        ("missing-key", ValueError),
        ("oversized", ValueError),
        ("invalid-logp", ValueError),
        ("wrong-protocol", ValueError),
        ("zero-forward", ValueError),
        ("wrong-pid", ValueError),
    ],
)
def test_helper_wraps_invalid_or_missing_worker_result_as_validation_error(monkeypatch, helper_env, kind, cause_type):
    backend = _helper_backend()

    def behavior(proc):
        _write_bad_result(proc, kind)
        _complete_proc(proc, 0)

    workers = _install_fake_spawn(monkeypatch, behavior)
    with pytest.raises(R.RecoveryError) as caught:
        R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(), origin_samples=1)
    exc = caught.value
    assert type(exc) is R.RecoveryError and not isinstance(exc, R.RecoveryTimeout)
    assert exc.phase == "validation" and exc.pid == workers[0].proc.pid
    assert isinstance(exc.__cause__, cause_type)
    assert "结果/协议校验失败" in str(exc) and cause_type.__name__ in str(exc)
    assert exc.reap is None and workers[0].proc.fake_job.close_calls == 1
    assert backend._runtime_evidence.get("recovery_used", 0) == 0


# ---------------------------------------------------------------------------
# 15. Signed int64 boundaries, private worker cwd and exit-poll supervision

_INT64_MAX = (1 << 63) - 1
_ABOVE_INT64 = 1 << 63


@pytest.mark.parametrize(
    "device",
    [f"cuda:{_ABOVE_INT64}", f"cuda:{10 ** 40}", "cuda:" + "9" * 5000],
)
def test_cuda_device_indices_must_fit_signed_int64(device):
    with pytest.raises(GpuInferenceError):
        R.require_canonical_cuda(device)
    with pytest.raises(GpuInferenceError):
        R.canonical_cuda_device(device)


def test_cuda_device_index_accepts_exact_signed_int64_boundary():
    upper = f"cuda:{_INT64_MAX}"
    assert R.require_canonical_cuda(upper) == upper
    assert R.canonical_cuda_device(upper) == upper
    assert R.canonical_cuda_device("cuda:0") == "cuda:0"


@pytest.mark.parametrize(
    "field_path",
    [
        ("parent_pid",),
        ("origin_samples",),
        ("expected", "device_index"),
        ("expected", "sample_rate"),
        ("expected", "hop_samples"),
        ("expected", "origin_samples"),
        ("expected", "vocab_size"),
        ("expected", "blank_id"),
        ("expected", "frames"),
        ("expected", "audio_samples"),
        ("expected", "result_max_bytes"),
        ("expected", "kernels", 0),
        ("expected", "strides", 0),
    ],
)
def test_parse_worker_request_rejects_integers_beyond_signed_int64(tmp_path, field_path):
    raw = _valid_request_data(tmp_path)
    target = raw
    for part in field_path[:-1]:
        target = target[part]
    target[field_path[-1]] = _ABOVE_INT64
    request_path = _write_request_file(tmp_path, raw)
    with pytest.raises(ValueError, match="signed int64"):
        R._parse_worker_request(raw, request_path)


def test_parse_worker_request_keeps_float_time_fields_outside_int64_contract(tmp_path):
    raw = _valid_request_data(tmp_path)
    raw["chunk_s"] = float(_ABOVE_INT64)
    raw["context_s"] = 0.125
    parsed = R._parse_worker_request(raw, _write_request_file(tmp_path, raw))
    assert parsed.chunk_s == float(_ABOVE_INT64) and isinstance(parsed.chunk_s, float)
    assert parsed.context_s == 0.125


def test_expected_contract_rejects_out_of_range_metadata_and_origin():
    audio = _audio()
    with pytest.raises(GpuInferenceError, match="signed int64"):
        R._expected_contract(_metadata_entry(), "cuda:1", audio, _ABOVE_INT64)
    for field, value in [
        ("sample_rate", _ABOVE_INT64),
        ("kernels", [_ABOVE_INT64]),
        ("strides", [_ABOVE_INT64]),
        ("vocab_size", _ABOVE_INT64),
        ("blank_id", _ABOVE_INT64),
    ]:
        with pytest.raises(GpuInferenceError, match="signed int64"):
            R._expected_contract(_metadata_entry(**{field: value}), "cuda:1", audio, 0)


def test_expected_contract_rejects_unrepresentable_negotiated_results(monkeypatch):
    # Positive products that overflow only after negotiation / geometry.
    with pytest.raises(GpuInferenceError, match="signed int64"):
        R._expected_contract(_metadata_entry(kernels=[4, 4], strides=[_INT64_MAX, 2]), "cuda:1", _audio(), 0)
    with pytest.raises(GpuInferenceError, match="signed int64"):
        R._expected_contract(_metadata_entry(vocab_size=1 << 62, blank_id=0), "cuda:1", _audio(), 0)
    monkeypatch.setattr(R, "conv_output_length", lambda *args, **kwargs: _ABOVE_INT64)
    with pytest.raises(GpuInferenceError, match="signed int64"):
        R._expected_contract(_metadata_entry(), "cuda:1", _audio(), 0)


@pytest.mark.parametrize(
    "key",
    [
        "worker_pid", "device_index", "sample_rate", "hop_samples", "offset_samples",
        "origin_samples", "blank_id", "frames", "vocab_size", "forward_calls",
    ],
)
def test_result_validator_rejects_unsigned_integers_beyond_signed_int64(tmp_path, key):
    expected = _result_contract()
    payload = _protocol_payload(expected=expected)
    payload[key] = np.array(_ABOVE_INT64, dtype=np.uint64)
    path = _write_payload_zip(tmp_path / "result.npz", payload)
    with pytest.raises(ValueError, match="signed int64"):
        _validate(path, expected)


def test_result_validator_accepts_int64_max_forward_calls(tmp_path):
    expected = _result_contract()
    payload = _protocol_payload(expected=expected, forward_calls=np.array(_INT64_MAX, dtype=np.int64))
    _, evidence = _validate(_write_payload_zip(tmp_path / "result.npz", payload), expected)
    assert evidence["forward_calls"] == _INT64_MAX


def test_protocol_int64_normalizes_numpy_integers_and_rejects_bad_values():
    assert R._protocol_int64(np.int64(-7), "value") == -7
    assert R._protocol_int64(np.uint64(_INT64_MAX), "value") == _INT64_MAX
    for bad in (np.uint64(_ABOVE_INT64), _ABOVE_INT64, -(1 << 63) - 1, True, 1.0, "1"):
        with pytest.raises(ValueError):
            R._protocol_int64(bad, "value")


def _run_fake_worker_main(tmp_path, monkeypatch, *, before_first_forward=None, **runtime):
    raw = _valid_request_data(tmp_path)
    request_path = _write_request_file(tmp_path, raw)
    runtime_sample_rate = runtime.get("sample_rate", SR)
    runtime_hop = runtime.get("hop_samples", HOP)
    runtime_origin = runtime.get("origin_samples", 1234)
    runtime_blank = runtime.get("blank_id", BLANK)
    runtime_forward_calls = runtime.get("forward_calls", 3)

    class FakeWorkerBackend:
        def __init__(self, **kwargs):
            self.device = kwargs["device"]
            self._runtime_evidence = {
                "model_device_verified": True, "forward_calls": runtime_forward_calls,
            }

        def _load_gpu_strict(self):
            return _metadata_entry()

        def _emissions_local(self, audio, *, origin_samples, cancel=None, progress=None):
            if before_first_forward is not None:
                before_first_forward()
            if progress is not None:
                progress(0.75, "inference")
            return Emission(
                _expected_logp_for_length(64),
                FrameMap(runtime_sample_rate, runtime_hop, 0, runtime_origin),
                runtime_blank,
            )

    fake_torch = types.SimpleNamespace(
        version=types.SimpleNamespace(hip="6.2-test"),
        cuda=types.SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setenv(R._CHILD_FLAG, "1")
    monkeypatch.setattr(W, "Wav2Vec2CTCBackend", FakeWorkerBackend)
    monkeypatch.setattr(W, "_import_ml", lambda: (fake_torch, None))
    monkeypatch.setattr(R, "_start_parent_watchdog", lambda parent_pid: None)
    return R._worker_main(str(request_path)), raw, tmp_path / "result.npz"


def test_worker_main_commits_signed_int64_scalars_and_validates(tmp_path, monkeypatch, helper_env):
    rc, raw, result_path = _run_fake_worker_main(tmp_path, monkeypatch)
    assert rc == 0 and result_path.is_file() and not (tmp_path / "error.json").exists()
    with np.load(result_path, allow_pickle=False) as data:
        for key in (
            "worker_pid", "device_index", "sample_rate", "hop_samples", "offset_samples",
            "origin_samples", "blank_id", "frames", "vocab_size", "forward_calls",
        ):
            assert data[key].dtype == np.dtype(np.int64) and data[key].shape == ()
        assert int(data["worker_pid"]) == os.getpid() and int(data["forward_calls"]) == 3
        assert int(data["origin_samples"]) == 1234 and int(data["frames"]) == 31
    _, evidence = R._load_and_validate_result(result_path, raw["request_id"], raw["expected"], os.getpid(), None)
    assert evidence == {"device": "cuda:1", "device_index": 1, "forward_calls": 3}
    assert R._read_progress(tmp_path / "progress.json")["phase"] == "done"


def test_worker_main_publishes_inferencing_before_first_forward(tmp_path, monkeypatch, helper_env):
    phase_at_first_forward: list[Optional[dict[str, Any]]] = []

    def observe_before_first_forward() -> None:
        phase_at_first_forward.append(R._read_progress(tmp_path / "progress.json"))

    rc, _raw, _result_path = _run_fake_worker_main(
        tmp_path, monkeypatch, before_first_forward=observe_before_first_forward,
    )
    assert rc == 0
    assert phase_at_first_forward == [{"phase": "inferencing", "fraction": 0.0}]


@pytest.mark.parametrize(
    "runtime",
    [
        {"sample_rate": _ABOVE_INT64},
        {"hop_samples": _ABOVE_INT64},
        {"origin_samples": _ABOVE_INT64},
        {"blank_id": _ABOVE_INT64},
        {"forward_calls": _ABOVE_INT64},
    ],
)
def test_worker_main_reports_unrepresentable_runtime_integers_as_typed_error(
    tmp_path, monkeypatch, helper_env, runtime,
):
    rc, _, result_path = _run_fake_worker_main(tmp_path, monkeypatch, **runtime)
    assert rc == 1 and not result_path.exists()
    error = json.loads((tmp_path / "error.json").read_text(encoding="utf-8"))
    assert error["error_type"] == "GpuInferenceError" and error["phase"] == "inferencing"
    assert "signed int64" in error["detail"]
    assert R._read_progress(tmp_path / "progress.json")["phase"] == "inferencing"


def test_helper_spawn_uses_private_workspace_instead_of_hostile_caller_cwd(
    tmp_path, monkeypatch, helper_env,
):
    hostile = tmp_path / "hostile-cwd"
    hostile.mkdir()
    for name in ("torch.py", "transformers.py", "sitecustomize.py"):
        (hostile / name).write_text("raise RuntimeError('caller cwd was imported')\n", encoding="utf-8")
    (hostile / "kara_align").mkdir()
    (hostile / "kara_align" / "__init__.py").write_text("raise RuntimeError('shadow package')\n", encoding="utf-8")
    monkeypatch.chdir(hostile)
    backend = _helper_backend()
    workspaces: list[Path] = []

    def behavior(proc):
        workspaces.append(proc.workspace)
        proc.write_progress("done", 1.0)
        proc.write_result(logp=_expected_logp_for_length(64))
        _complete_proc(proc, 0)

    workers = _install_fake_spawn(monkeypatch, behavior)
    result = R._diagnostic_retry_emissions_in_fresh_process(backend, _audio(64), origin_samples=1234)
    proc = workers[0].proc
    assert isinstance(proc.cwd, str) and Path(proc.cwd).is_absolute()
    assert Path(proc.cwd).resolve() == workspaces[0].resolve()
    assert Path(proc.cwd).resolve() != hostile.resolve() and proc.cwd_existed
    assert set(proc.cwd_entries) <= {"audio.npy", "request.json"}
    assert proc.env["PYTHONPATH"].split(os.pathsep)[0] == str(Path(R.__file__).resolve().parents[3])
    assert result.frame_map == FrameMap(SR, HOP, 0, 1234) and not workspaces[0].exists()


@pytest.mark.skipif(os.name != "nt", reason="Win32 Job handle contract")
def test_failed_job_handle_close_is_sticky_and_never_reported_as_cleaned(monkeypatch):
    class FakeKernel:
        def __init__(self):
            self.close_calls = 0

        def CloseHandle(self, _handle):
            self.close_calls += 1
            return False

    job = object.__new__(RP._WindowsJob)
    job.handle = 271
    job._close_error = None
    job._k32 = FakeKernel()
    with pytest.raises(OSError) as first:
        job.close()
    assert job.handle is None and job._close_error is first.value
    # Even if a later call would succeed or the fake kernel changes, the
    # original failure remains sticky and no operation silently succeeds.
    job._k32.CloseHandle = lambda _handle: True
    for operation in (job.close, job.terminate, job.active_processes):
        with pytest.raises(OSError) as again:
            operation()
        assert again.value is first.value
    worker = RP.ManagedWorker(proc=None, job=job)  # type: ignore[arg-type]
    assert "关闭 Job 句柄失败" in worker.close_job()
    assert worker.job is job and worker.job_used


def _supervision_fixture(tmp_path):
    raw = _valid_request_data(tmp_path)
    request_path = _write_request_file(tmp_path, raw)
    proc = _FakeWorkerProc(
        ["python", str(request_path)], {}, tmp_path / "stdout.log", tmp_path / "stderr.log", 9001,
    )
    job = _FakeJob(proc)
    proc.fake_job = job
    worker = RP.ManagedWorker(proc, job, "fake-test-job")
    return worker, proc, raw["request_id"]


def _run_supervisor(tmp_path, worker, proc, request_id, *, budgets=None, progress=None):
    budgets = budgets or R.RecoveryBudgets(
        startup_s=1.0, load_s=1.0, inference_s=1.0, cleanup_s=1.0, commit_s=0.2, total_cap_s=None,
    )
    return R._supervise_worker(
        worker, request_id=request_id, progress_path=proc.progress_path, stdout_path=proc.stdout_path,
        stderr_path=proc.stderr_path, budgets=budgets, cancel=None, progress=progress,
        started=0.0, last_fraction=0.0,
    )


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_supervisor_enforces_log_limit_even_when_worker_already_exited(tmp_path, helper_env, stream):
    worker, proc, request_id = _supervision_fixture(tmp_path)
    getattr(proc, f"write_{stream}")(b"x" * (R._MAX_LOG_BYTES + 1))
    _complete_proc(proc, 0)
    with pytest.raises(R.RecoveryLogLimitError) as caught:
        _run_supervisor(tmp_path, worker, proc, request_id)
    assert caught.value.phase == "starting" and caught.value.pid == proc.pid
    assert proc.poll_calls == 1


def test_supervisor_accepts_log_at_exact_cap_and_immediate_success(tmp_path, helper_env):
    worker, proc, request_id = _supervision_fixture(tmp_path)
    proc.write_stdout(b"x" * R._MAX_LOG_BYTES)
    proc.write_stderr(b"y" * R._MAX_LOG_BYTES)
    _complete_proc(proc, 0)
    assert _run_supervisor(tmp_path, worker, proc, request_id) == (0, None)
    assert proc.poll_calls == 1


@pytest.mark.parametrize("terminal_state", [None, "done"])
def test_supervisor_rejects_already_exited_worker_after_deadline(tmp_path, helper_env, terminal_state):
    worker, proc, request_id = _supervision_fixture(tmp_path)
    if terminal_state is not None:
        proc.write_progress(terminal_state, 1.0)
    proc.write_result(logp=_expected_logp_for_length(64))
    _complete_proc(proc, 0)
    R.time.sleep(5.0)
    budgets = R.RecoveryBudgets(startup_s=1.0, load_s=1.0, inference_s=1.0, cleanup_s=1.0, commit_s=0.2, total_cap_s=3.5)
    with pytest.raises(R.RecoveryTimeout) as caught:
        _run_supervisor(tmp_path, worker, proc, request_id, budgets=budgets)
    assert caught.value.pid == proc.pid and caught.value.phase == "starting"
    assert proc.poll_calls == 1


def test_supervisor_does_not_launder_inference_overrun_into_done_budget(tmp_path, helper_env):
    worker, proc, request_id = _supervision_fixture(tmp_path)
    progress: list[tuple[float, str]] = []

    def on_poll(p, count):
        if count == 1:
            p.write_progress("inferencing", 0.5)
        elif count == 2:
            R.time.sleep(1.5)
            p.write_progress("done", 1.0)
            p.write_result(logp=_expected_logp_for_length(64))
            _complete_proc(p, 0)

    proc.on_poll = on_poll
    with pytest.raises(R.RecoveryTimeout) as caught:
        _run_supervisor(tmp_path, worker, proc, request_id, progress=lambda f, m: progress.append((f, m)))
    assert caught.value.phase == "inferencing" and caught.value.pid == proc.pid
    assert [round(f, 3) for f, _ in progress] == [0.5]
    assert proc.poll_calls == 2


def test_supervisor_accepts_result_written_and_observed_near_commit_boundary(tmp_path, helper_env):
    worker, proc, request_id = _supervision_fixture(tmp_path)
    progress: list[tuple[float, str]] = []

    def on_poll(p, count):
        if count == 1:
            p.write_progress("inferencing", 0.25)
        elif count == 2:
            # Poll #1 was at t=0, so this observes "done" at t=1.03: just past
            # the 1.0s inference deadline, inside the one-poll observation grace.
            R.time.sleep(0.98)
            p.write_progress("done", 1.0)
            p.write_result(logp=_expected_logp_for_length(64))
            _complete_proc(p, 0)

    proc.on_poll = on_poll
    assert _run_supervisor(
        tmp_path, worker, proc, request_id, progress=lambda f, m: progress.append((f, m)),
    ) == (0, None)
    assert [round(f, 3) for f, _ in progress] == [0.25, 1.0]
    assert proc.poll_calls == 3
