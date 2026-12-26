"""Round 6: parent-side HIP quarantine and one-pass device normalization.

These tests use a memory-only torch stand-in and the real per-PID ROCm breaker;
no accelerator or torch import is involved.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest

from kara_align import gpu
from kara_align.align.backends import rocm_recovery as recovery


@pytest.fixture(autouse=True)
def _real_breaker_isolated():
    recovery._reset_rocm_recovery_state_for_tests()
    gpu._runs.clear()
    try:
        yield
    finally:
        recovery._reset_rocm_recovery_state_for_tests()
        gpu._runs.clear()


class MemoryTorch:
    """A deliberately mutable fake whose observations are all countable."""

    def __init__(self, cards: dict[int, tuple[str, bool, int]] | None = None, *, rocm: bool = True):
        self.cards = cards or {0: ("AMD Radeon RX 7900 XTX", False, 24)}
        self.version = SimpleNamespace(hip="7.0.0" if rocm else None, cuda="12.8")
        self.availability_calls: list[None] = []
        self.count_calls: list[None] = []
        self.property_calls: list[int] = []
        self.name_calls: list[Any] = []
        self.availability_error: BaseException | None = None
        self.count_error: BaseException | None = None
        self.property_errors: dict[int, BaseException] = {}
        self.name_errors: dict[int, BaseException] = {}
        self.cuda = SimpleNamespace(
            is_available=self._is_available,
            device_count=self._device_count,
            get_device_properties=self._properties,
            get_device_name=self._name,
        )
        self.backends = SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: False),
        )

    def _is_available(self) -> bool:
        self.availability_calls.append(None)
        if self.availability_error is not None:
            raise self.availability_error
        return True

    def _device_count(self) -> int:
        self.count_calls.append(None)
        if self.count_error is not None:
            raise self.count_error
        return len(self.cards)

    def _properties(self, index: int) -> Any:
        self.property_calls.append(index)
        if index in self.property_errors:
            raise self.property_errors[index]
        _name, integrated, memory = self.cards[index]
        return SimpleNamespace(total_memory=memory, is_integrated=integrated)

    def _name(self, argument: Any) -> str:
        self.name_calls.append(argument)
        index = argument.index if getattr(argument, "type", None) == "cuda" else int(argument)
        if index in self.name_errors:
            raise self.name_errors[index]
        return self.cards[index][0]

    @staticmethod
    def device(spec: str) -> Any:
        return SimpleNamespace(type="cuda", index=int(spec.split(":", 1)[1]))

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"unexpected torch attribute access: {name}")


class UntouchableTorch:
    """Any runtime lookup is a failed explicit-path isolation test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"explicit request touched torch.{name}")


def _assert_quarantined(caught: pytest.ExceptionInfo[gpu.GpuDeviceSelectionFailure], *, device: str) -> None:
    err = caught.value
    assert isinstance(err, gpu.GpuInferenceError)
    assert err.cause_kind is not None
    state = recovery.rocm_failure_state()
    assert state is not None
    assert state.pid == os.getpid()
    assert state.device == device
    assert recovery.rocm_process_requires_recovery()
    assert "已停止后续 HIP 查询" in str(err)


# -------- normalization contract -------------------------------------------------------

@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        (" ", "auto"),
        ("\t", "auto"),
        (" \n\r\t ", "auto"),
        (" AUTO ", "auto"),
        ("\tAuto\n", "auto"),
        (" CPU ", "cpu"),
        ("\tMps\n", "mps"),
        (" CUDA ", "cuda"),
        (" CUDA:0007 ", "cuda:0007"),
        ("\tcUDA:0\r", "cuda:0"),
        (" ROCM:00 ", "rocm:00"),
        (" CUDA:not-an-index ", "cuda:not-an-index"),
    ],
)
def test_normalize_torch_device_request_is_text_only(requested: Any, expected: str) -> None:
    assert gpu.normalize_torch_device_request(requested) == expected
    # Every one of these remains safe without importing or inspecting torch.
    assert gpu.resolve_torch_device(UntouchableTorch(), " cpu ") == "cpu"
    assert gpu.resolve_torch_device(UntouchableTorch(), "\tMPS\n") == "mps"


@pytest.mark.parametrize("requested", [1, 1.5, True, ["cpu"], {"device": "cpu"}, object()])
def test_non_string_request_is_configuration_error_before_torch(requested: Any) -> None:
    with pytest.raises(gpu.GpuConfigurationError):
        gpu.normalize_torch_device_request(requested)
    with pytest.raises(gpu.GpuConfigurationError):
        gpu.resolve_torch_device(UntouchableTorch(), requested)


def test_normalization_strips_and_lowers_exactly_once() -> None:
    class CountingText(str):
        strip_calls = 0
        lower_calls = 0

        def strip(self, *args: Any, **kwargs: Any) -> "CountingText":
            type(self).strip_calls += 1
            return type(self)(super().strip(*args, **kwargs))

        def lower(self) -> "CountingText":
            type(self).lower_calls += 1
            return type(self)(super().lower())

    value = CountingText(" \tCUDA:0007\n")
    assert gpu.normalize_torch_device_request(value) == "cuda:0007"
    assert (CountingText.strip_calls, CountingText.lower_calls) == (1, 1)


# -------- strong parent diagnostics stop querying and trip the real breaker ----------

@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("HIP error: an illegal memory access was encountered", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
        ("CUDA error: device-side assert triggered", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
        ("HIP error: out of memory", gpu.GpuFailureKind.OUT_OF_MEMORY),
        ("HIP error: invalid argument", gpu.GpuFailureKind.GPU_INCOMPATIBLE),
        ("HIP error: unspecified launch failure", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ],
)
def test_strong_property_diagnosis_stops_before_second_card_and_quarantines(
    monkeypatch: pytest.MonkeyPatch, message: str, kind: gpu.GpuFailureKind,
) -> None:
    torch = MemoryTorch(
        {
            0: ("AMD Radeon RX 7900 XTX", False, 24),
            1: ("AMD Radeon RX 7600", False, 8),
        }
    )
    original = RuntimeError(message)
    torch.property_errors[0] = original

    def forbidden_probe(index: int) -> bool:
        raise AssertionError(f"must not probe card {index} after strong parent HIP diagnostic")

    monkeypatch.setattr(gpu, "_card_runs", forbidden_probe)
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch)
    err = caught.value
    assert err.stage == "device_properties"
    assert err.attempted == (0,)
    assert err.cause_kind is kind
    assert err.__cause__ is original
    assert torch.property_calls == [0]
    assert torch.count_calls == [None]
    assert torch.name_calls == []
    _assert_quarantined(caught, device="cuda:0")

    # All auto spellings and explicit GPU spellings now reject before torch.
    calls = (len(torch.availability_calls), len(torch.count_calls), len(torch.property_calls), len(torch.name_calls))
    for requested in (None, "auto", " AUTO ", "", " ", "\t", " \n\t\r"):
        with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
            gpu.resolve_torch_device(torch, requested)
        assert again.value.stage == "process_breaker"
    for requested in ("cuda", " CUDA ", "cuda:1", "\tCUDA:0007\n"):
        with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
            gpu.resolve_torch_device(torch, requested)
        assert again.value.stage == "process_breaker"
    for entry in (gpu.probed_cuda_device, gpu.cuda_device, gpu.describe):
        with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
            entry(torch)
        assert again.value.stage == "process_breaker"
    assert (len(torch.availability_calls), len(torch.count_calls), len(torch.property_calls), len(torch.name_calls)) == calls


def test_strong_second_property_stops_immediately_and_uses_its_device(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = MemoryTorch(
        {
            0: ("AMD Radeon RX 7900 XTX", False, 24),
            1: ("AMD Radeon RX 7600", False, 8),
        }
    )
    torch.property_errors[1] = RuntimeError("HIP error: invalid argument on cuda:1")
    monkeypatch.setattr(gpu, "_card_runs", lambda index: pytest.fail("must not launch a HIP probe"))
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch)
    assert caught.value.stage == "device_properties"
    assert caught.value.attempted == (0, 1)
    assert caught.value.cause_kind is gpu.GpuFailureKind.GPU_INCOMPATIBLE
    assert torch.property_calls == [0, 1]
    _assert_quarantined(caught, device="cuda:1")


def test_strong_availability_error_quarantines_and_blocks_future_whitespace_auto() -> None:
    torch = MemoryTorch()
    torch.availability_error = RuntimeError("HIP error: an illegal memory access was encountered")
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, " \t ")
    assert caught.value.stage == "availability"
    assert caught.value.cause_kind is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    assert torch.availability_calls == [None]
    assert torch.count_calls == []
    _assert_quarantined(caught, device="cuda:0")

    for requested in (" ", "\t", " auto ", " CUDA:0 "):
        with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
            gpu.resolve_torch_device(torch, requested)
        assert again.value.stage == "process_breaker"
    assert torch.availability_calls == [None]
    assert torch.count_calls == []


def test_strong_device_count_error_uses_remembered_selection_and_quarantines() -> None:
    recovery.remember_rocm_selection("cuda:1")
    torch = MemoryTorch()
    torch.count_error = RuntimeError("HIP error: invalid argument")
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.probed_cuda_device(torch)
    assert caught.value.stage == "device_count"
    assert caught.value.cause_kind is gpu.GpuFailureKind.GPU_INCOMPATIBLE
    _assert_quarantined(caught, device="cuda:1")
    assert torch.property_calls == []
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
        gpu.cuda_device(torch)
    assert again.value.stage == "process_breaker"
    assert torch.count_calls == [None]


def test_strong_device_name_diagnosis_in_parent_describe_quarantines(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = MemoryTorch()
    monkeypatch.setattr(gpu, "_card_runs", lambda index: index == 0)
    torch.name_errors[0] = RuntimeError("HIP error: an illegal memory access was encountered")
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.describe(torch)
    assert caught.value.stage == "device_name"
    assert caught.value.attempted == (0,)
    assert caught.value.cause_kind is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    assert len(torch.name_calls) == 1
    _assert_quarantined(caught, device="cuda:0")

    prior = (list(torch.availability_calls), list(torch.count_calls), list(torch.property_calls), list(torch.name_calls))
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as again:
        gpu.describe(torch)
    assert again.value.stage == "process_breaker"
    with pytest.raises(gpu.GpuDeviceSelectionFailure):
        gpu.resolve_torch_device(torch, " \tCUDA:0\n")
    assert (torch.availability_calls, torch.count_calls, torch.property_calls, torch.name_calls) == prior


def test_normal_missing_metadata_card_is_skipped_and_does_not_register_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = MemoryTorch(
        {
            0: ("AMD Radeon RX 7900 XTX", False, 24),
            1: ("AMD Radeon RX 7600", False, 8),
        }
    )
    torch.property_errors[0] = ValueError("missing total_memory metadata")
    torch.name_errors[0] = ValueError("missing name metadata")
    launched: list[int] = []

    def healthy_probe(index: int) -> bool:
        launched.append(index)
        return True

    monkeypatch.setattr(gpu, "_card_runs", healthy_probe)
    assert gpu.resolve_torch_device(torch, " \tAUTO\n") == "cuda:1"
    assert torch.property_calls == [0, 1]
    assert launched == [1]
    assert recovery.rocm_failure_state() is None

    # An ordinary metadata failure in a read-only description stays a plain error.
    torch.property_errors.clear()
    with pytest.raises(ValueError, match="missing name metadata"):
        gpu.describe(torch)
    assert recovery.rocm_failure_state() is None


def test_ordinary_weak_availability_failure_is_typed_but_not_quarantined(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = MemoryTorch()
    torch.availability_error = RuntimeError("HIP initialization error")
    launched: list[int] = []
    monkeypatch.setattr(gpu, "_card_runs", lambda index: launched.append(index) or True)
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch)
    assert caught.value.stage == "availability"
    assert caught.value.cause_kind is gpu.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert recovery.rocm_failure_state() is None
    # It can be queried again in the same process; no poison was installed.
    assert gpu.resolve_torch_device(MemoryTorch(), " auto ") == "cuda:0"


# -------- classifier precedence ------------------------------------------------------

def _raise_with_implicit_context(current: BaseException, context: BaseException) -> BaseException:
    try:
        raise context
    except BaseException:
        try:
            raise current
        except BaseException as caught:
            assert caught.__context__ is context
            assert caught.__cause__ is None
            return caught
    raise AssertionError("unreachable")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("HIP error: an illegal memory access was encountered", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
        ("CUDA error: device-side assert triggered", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
        ("HIP error: out of memory", gpu.GpuFailureKind.OUT_OF_MEMORY),
        ("HIP error: invalid argument", gpu.GpuFailureKind.GPU_INCOMPATIBLE),
        ("HIP error: unspecified launch failure", gpu.GpuFailureKind.TRANSIENT_LAUNCH),
    ],
)
def test_current_strong_diagnosis_beats_implicit_ordinary_context(message: str, expected: gpu.GpuFailureKind) -> None:
    caught = _raise_with_implicit_context(RuntimeError(message), ValueError("ordinary tokenizer metadata"))
    assert gpu.classify_gpu_failure(caught) is expected


def test_explicit_cause_precedence_is_not_broken_by_implicit_strong_context() -> None:
    outer = RuntimeError("ordinary wrapper")
    outer.__cause__ = ValueError("invalid tokenizer configuration")
    outer.__context__ = RuntimeError("HIP error: an illegal memory access was encountered")
    assert gpu.classify_gpu_failure(outer) is gpu.GpuFailureKind.NOT_GPU
    assert gpu._strong_parent_query_diagnosis(outer) is None

    explicit_strong = RuntimeError("ordinary wrapper")
    explicit_strong.__cause__ = RuntimeError("HIP error: an illegal memory access was encountered")
    explicit_strong.__context__ = ValueError("ordinary tokenizer metadata")
    assert gpu.classify_gpu_failure(explicit_strong) is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    assert gpu._strong_parent_query_diagnosis(explicit_strong) is gpu.GpuFailureKind.CONTEXT_CORRUPTION


def test_generic_hint_does_not_inherit_strength_from_implicit_or_explicit_context() -> None:
    caught = _raise_with_implicit_context(
        RuntimeError("ordinary batch decode failed near CUDA code"), ValueError("unsupported processor option")
    )
    assert gpu.classify_gpu_failure(caught) is gpu.GpuFailureKind.NOT_GPU
    assert gpu._strong_parent_query_diagnosis(caught) is None

    outer = RuntimeError("ordinary wrapper")
    outer.__cause__ = RuntimeError("ordinary decoder setup failed; generic GPU context hint")
    outer.__context__ = ValueError("not a device error")
    # The public classifier may still label a literal GPU hint as execution,
    # but a hint alone is not strong evidence and must not poison a parent PID.
    assert gpu.classify_gpu_failure(outer) is gpu.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert gpu._strong_parent_query_diagnosis(outer) is None
