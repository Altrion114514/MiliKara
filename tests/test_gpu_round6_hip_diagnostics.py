"""R6 P1-1: strong HIP parent-query faults quarantine before any fallback.

The real per-PID breaker is exercised with memory-only torch stand-ins.  The
injected text is the exact HIP error rendering observed in the R6 native
review; every stage must stop on the first strong fault instead of skipping
cards, reporting a generic diagnostic, or letting a backend re-enter HIP.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from kara_align import diagnostics, gpu
from kara_align.align.backends import rocm_recovery as recovery


# (id, exact HIP error suffix after "HIP error: ", expected public diagnosis)
STRONG_HIP_ERRORS = [
    ("context_destroyed", "context is destroyed", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
    ("launch_timeout", "the launch timed out and was terminated", gpu.GpuFailureKind.TRANSIENT_LAUNCH),
    ("ecc_uncorrectable", "uncorrectable ECC error encountered", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
    ("prior_launch_failure", "unspecified launch failure in prior launch", gpu.GpuFailureKind.TRANSIENT_LAUNCH),
    ("driver_shutting_down", "driver shutting down", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("too_many_resources", "too many resources requested for launch", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("cooperative_blocks", "too many blocks in cooperative launch", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("cluster_misconfiguration", "a kernel launch error has occurred due to cluster misconfiguration", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("kernel_image_invalid", "device kernel image is invalid", gpu.GpuFailureKind.GPU_INCOMPATIBLE),
    ("runtime_memory_call", "runtime memory call returned error", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("runtime_other_call", "runtime call other than memory returned error", gpu.GpuFailureKind.GPU_EXECUTION_FAILURE),
    ("enum_context_destroyed", "hipErrorContextIsDestroyed", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
    ("enum_launch_timeout", "hipErrorLaunchTimeOut", gpu.GpuFailureKind.TRANSIENT_LAUNCH),
    ("enum_ecc", "hipErrorECCNotCorrectable", gpu.GpuFailureKind.CONTEXT_CORRUPTION),
    ("enum_launch_failure", "hipErrorLaunchFailure", gpu.GpuFailureKind.TRANSIENT_LAUNCH),
]

EXPECTED_CAUSE = {
    gpu.GpuFailureKind.CONTEXT_CORRUPTION: gpu.GpuFailureKind.CONTEXT_CORRUPTION,
    gpu.GpuFailureKind.GPU_INCOMPATIBLE: gpu.GpuFailureKind.GPU_INCOMPATIBLE,
    gpu.GpuFailureKind.TRANSIENT_LAUNCH: gpu.GpuFailureKind.GPU_EXECUTION_FAILURE,
    gpu.GpuFailureKind.GPU_EXECUTION_FAILURE: gpu.GpuFailureKind.GPU_EXECUTION_FAILURE,
}

STAGES = ("availability", "device_count", "device_properties", "device_name")


@pytest.fixture(autouse=True)
def _isolated_real_breaker():
    recovery._reset_rocm_recovery_state_for_tests()
    gpu._runs.clear()
    try:
        yield
    finally:
        recovery._reset_rocm_recovery_state_for_tests()
        gpu._runs.clear()


class WorkerAdmissionBlocked(RuntimeError):
    reason_code = "unconfirmed worker cleanup"


class CountingRocmTorch:
    """Soft/torch stand-in: every runtime lookup is counted; no accelerator."""

    def __init__(self, *, rocm: bool = True, cards: dict[int, tuple[str, bool, int]] | None = None):
        self.cards = cards or {
            0: ("AMD Radeon RX 7900 XTX", False, 24),
            1: ("AMD Radeon integrated", True, 16),
        }
        self.version = SimpleNamespace(hip="7.0.0" if rocm else None, cuda="12.8")
        self.__version__ = "fake-rocm" if rocm else "fake-cuda"
        self.availability_calls: list[None] = []
        self.count_calls: list[None] = []
        self.property_calls: list[int] = []
        self.name_calls: list[Any] = []
        self.availability_error: BaseException | None = None
        self.count_error: BaseException | None = None
        self.property_errors: dict[int, BaseException] = {}
        self.name_errors: dict[int, BaseException] = {}
        self.forward_calls = 0
        self.cuda = SimpleNamespace(
            is_available=self._is_available,
            device_count=self._device_count,
            get_device_properties=self._properties,
            get_device_name=self._name,
        )
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    def _raise_if_configured(self, error: BaseException | None) -> None:
        if error is not None:
            raise error

    def _is_available(self) -> bool:
        self.availability_calls.append(None)
        self._raise_if_configured(self.availability_error)
        return True

    def _device_count(self) -> int:
        self.count_calls.append(None)
        self._raise_if_configured(self.count_error)
        return len(self.cards)

    def _properties(self, index: int) -> Any:
        self.property_calls.append(index)
        self._raise_if_configured(self.property_errors.get(index))
        _name, integrated, memory = self.cards[index]
        return SimpleNamespace(total_memory=memory, is_integrated=integrated)

    def _name(self, argument: Any) -> str:
        self.name_calls.append(argument)
        index = int(argument.index) if getattr(argument, "type", None) == "cuda" else int(argument)
        self._raise_if_configured(self.name_errors.get(index))
        return self.cards[index][0]

    @staticmethod
    def device(spec: str) -> Any:
        return SimpleNamespace(type="cuda", index=int(spec.split(":", 1)[1]))

    def counts(self) -> tuple[int, int, int, int]:
        return (
            len(self.availability_calls),
            len(self.count_calls),
            len(self.property_calls),
            len(self.name_calls),
        )

    def getattr_guard(self, name: str) -> Any:
        raise AssertionError(f"unexpected torch attribute access: {name}")


def _prefixed(suffix: str) -> RuntimeError:
    return RuntimeError(f"HIP error: {suffix}")


def _configure_error(torch: CountingRocmTorch, stage: str, error: BaseException) -> None:
    if stage == "availability":
        torch.availability_error = error
    elif stage == "device_count":
        torch.count_error = error
    elif stage == "device_properties":
        torch.property_errors[0] = error
    elif stage == "device_name":
        torch.name_errors[0] = error
    else:  # pragma: no cover - guards a typo in the test table
        raise AssertionError(stage)


def _invoke_stage(
    torch: CountingRocmTorch, stage: str, monkeypatch: pytest.MonkeyPatch,
    probe_calls: list[int],
) -> str:
    monkeypatch.setattr(gpu, "_card_runs", lambda index: probe_calls.append(index) or True)
    if stage == "device_name":
        # Selection has already succeeded; describe() is the parent name query.
        return gpu.describe(torch)
    return gpu.resolve_torch_device(torch, "auto")


@pytest.mark.parametrize(("suffix", "expected"), [(s, e) for _, s, e in STRONG_HIP_ERRORS],
                         ids=[i for i, _, _ in STRONG_HIP_ERRORS])
def test_every_strong_hip_error_is_classified_and_strongly_diagnosed(
    suffix: str, expected: gpu.GpuFailureKind,
) -> None:
    exc = _prefixed(suffix)
    assert gpu.classify_gpu_failure(exc) is expected
    assert gpu._strong_parent_query_diagnosis(exc) is expected


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(("suffix", "expected"), [(s, e) for _, s, e in STRONG_HIP_ERRORS],
                         ids=[i for i, _, _ in STRONG_HIP_ERRORS])
def test_strong_hip_error_at_every_parent_query_quarantines_before_more_queries(
    stage: str, suffix: str, expected: gpu.GpuFailureKind,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _prefixed(suffix)
    torch = CountingRocmTorch()
    probe_calls: list[int] = []
    _configure_error(torch, stage, error)

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        _invoke_stage(torch, stage, monkeypatch, probe_calls)

    failure = caught.value
    assert failure.stage == stage
    assert failure.cause_kind is EXPECTED_CAUSE[expected]
    assert "已停止后续 HIP 查询" in str(failure)
    assert failure.__cause__ is error
    assert torch.forward_calls == 0

    state = recovery.rocm_failure_state()
    assert state is not None
    assert state.pid == os.getpid()
    assert state.device == "cuda:0"
    assert recovery.rocm_process_requires_recovery()

    if stage == "availability":
        assert torch.counts() == (1, 0, 0, 0)
        assert probe_calls == []
    elif stage == "device_count":
        assert torch.counts() == (1, 1, 0, 0)
        assert probe_calls == []
    elif stage == "device_properties":
        # Card 1 must never be inspected nor probed after card 0's strong fault.
        assert torch.counts() == (1, 1, 1, 0)
        assert torch.property_calls == [0]
        assert probe_calls == []
    else:
        # The probe ranks both cards' properties before selecting card 0, then
        # card 0's parent device-name query faults before any model load.
        assert torch.counts() == (0, 1, 2, 1)
        assert probe_calls == [0]

    # A backend that catches the typed failure and tries any parent entry again
    # must be refused by the already-loaded breaker before touching the device.
    before_counts = torch.counts()
    before_probes = list(probe_calls)
    for retry in (
        lambda: gpu.resolve_torch_device(torch, "auto"),
        lambda: gpu.probed_cuda_device(torch),
    ):
        with pytest.raises(gpu.GpuDeviceSelectionFailure) as refused:
            retry()
        assert "ROCm 进程保护已触发" in str(refused.value)
    with pytest.raises(gpu.GpuDeviceSelectionFailure):
        gpu.describe(torch)
    # Explicit CUDA is also refused without validating via hardware queries.
    with pytest.raises(gpu.GpuDeviceSelectionFailure):
        gpu.resolve_torch_device(torch, "cuda:0")
    assert torch.counts() == before_counts
    assert probe_calls == before_probes
    assert torch.forward_calls == 0


@pytest.mark.parametrize("stage", STAGES)
def test_managed_worker_failure_is_never_swallowed_or_quarantined(
    stage: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = WorkerAdmissionBlocked("worker admission blocked")
    torch = CountingRocmTorch()
    probe_calls: list[int] = []
    _configure_error(torch, stage, error)

    with pytest.raises(WorkerAdmissionBlocked) as caught:
        _invoke_stage(torch, stage, monkeypatch, probe_calls)

    assert caught.value is error
    assert gpu.classify_gpu_failure(error) is gpu.GpuFailureKind.NOT_GPU
    assert gpu._strong_parent_query_diagnosis(error) is None
    assert recovery.rocm_failure_state() is None
    assert recovery.rocm_process_requires_recovery() is False


def test_unknown_hip_error_is_not_a_strong_breaker_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _prefixed("unknown error")
    assert gpu._strong_parent_query_diagnosis(error) is None
    torch = CountingRocmTorch()
    torch.availability_error = error
    monkeypatch.setattr(gpu, "_card_runs", lambda index: True)

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, "auto")

    assert caught.value.cause_kind is gpu.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert torch.availability_calls == [None]
    assert recovery.rocm_failure_state() is None
    # A weak, non-poisoning error must not disable a later healthy selection.
    healthy = CountingRocmTorch(cards={0: ("AMD Radeon RX 7900 XTX", False, 24)})
    assert gpu.resolve_torch_device(healthy, "auto") == "cuda:0"
    assert recovery.rocm_failure_state() is None


def test_weak_initialization_and_hint_diagnostics_do_not_quarantine_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu, "_card_runs", lambda index: True)
    weak = [
        RuntimeError("HIP initialization error"),
        RuntimeError("hint: hipErrorLaunchOutOfResources"),
        RuntimeError("note: hipErrorNotReady"),
        RuntimeError("note: rocblas_status_internal_error"),
    ]
    for error in weak:
        assert gpu._strong_parent_query_diagnosis(error) is None, error
    torch = CountingRocmTorch()
    torch.availability_error = weak[0]
    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, "auto")
    assert caught.value.stage == "availability"
    assert recovery.rocm_failure_state() is None
    assert gpu.resolve_torch_device(CountingRocmTorch(cards={0: ("good", False, 8)}), "auto") == "cuda:0"


def test_ordinary_bad_card_metadata_is_still_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    probe_calls: list[int] = []
    monkeypatch.setattr(gpu, "_card_runs", lambda index: probe_calls.append(index) or True)
    torch = CountingRocmTorch(cards={
        0: ("bad metadata", False, -1),
        1: ("healthy discrete", False, 16),
    })

    assert gpu.resolve_torch_device(torch, "auto") == "cuda:1"
    assert torch.property_calls == [0, 1]
    assert probe_calls == [1]
    assert recovery.rocm_failure_state() is None


def test_value_error_metadata_fault_skips_even_if_its_text_names_hip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe_calls: list[int] = []
    monkeypatch.setattr(gpu, "_card_runs", lambda index: probe_calls.append(index) or True)
    torch = CountingRocmTorch(cards={0: ("bad metadata", False, 16), 1: ("healthy", False, 8)})
    torch.property_errors[0] = ValueError("HIP error: context is destroyed")

    assert gpu.probed_cuda_device(torch) == "cuda:1"
    assert torch.property_calls == [0, 1]
    assert probe_calls == [1]
    assert recovery.rocm_failure_state() is None


def test_failed_launch_probe_skips_bad_card_and_selects_healthy_one() -> None:
    torch = CountingRocmTorch(cards={0: ("bad", False, 16), 1: ("healthy", False, 8)})
    orig_card_runs = gpu._card_runs
    gpu._runs[0] = False  # A pure probe failure only skips this card.
    gpu._runs[1] = True
    try:
        assert gpu.resolve_torch_device(torch, "auto") == "cuda:1"
    finally:
        gpu._runs.clear()
    assert recovery.rocm_failure_state() is None
    # The real helper still exists for normal future sessions.
    assert callable(orig_card_runs)


def test_original_illegal_memory_access_remains_context_corruption_and_trips() -> None:
    error = RuntimeError("HIP error: an illegal memory access was encountered")
    assert gpu.classify_gpu_failure(error) is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    torch = CountingRocmTorch()
    torch.availability_error = error

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, "auto")

    assert caught.value.cause_kind is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    assert recovery.rocm_process_requires_recovery()


def test_explicit_strong_cause_is_traced_and_trips() -> None:
    inner = RuntimeError("HIP error: context is destroyed")
    wrapper = RuntimeError("parent wrapper around a runtime failure")
    wrapper.__cause__ = inner
    assert gpu.classify_gpu_failure(wrapper) is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    torch = CountingRocmTorch()
    torch.availability_error = wrapper

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, "auto")

    assert caught.value.cause_kind is gpu.GpuFailureKind.CONTEXT_CORRUPTION
    assert recovery.rocm_process_requires_recovery()


def test_explicit_non_gpu_cause_stops_strong_implicit_diagnosis_from_tripping() -> None:
    outer = RuntimeError("ordinary wrapper")
    outer.__cause__ = ValueError("invalid tokenizer configuration")
    outer.__context__ = RuntimeError("HIP error: an illegal memory access was encountered")
    assert gpu.classify_gpu_failure(outer) is gpu.GpuFailureKind.NOT_GPU
    assert gpu._strong_parent_query_diagnosis(outer) is None
    torch = CountingRocmTorch()
    torch.availability_error = outer

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        gpu.resolve_torch_device(torch, "auto")

    assert caught.value.stage == "availability"
    assert recovery.rocm_failure_state() is None


# -------- diagnostics ---------------------------------------------------------------


def _use_fake_torch(monkeypatch: pytest.MonkeyPatch, torch: CountingRocmTorch) -> None:
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize(("suffix", "expected"), [(s, e) for _, s, e in STRONG_HIP_ERRORS],
                         ids=[i for i, _, _ in STRONG_HIP_ERRORS])
def test_diagnostics_availability_strong_fault_quarantines_instead_of_generic_text(
    suffix: str, expected: gpu.GpuFailureKind, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = CountingRocmTorch()
    torch.availability_error = _prefixed(suffix)
    _use_fake_torch(monkeypatch, torch)

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        diagnostics._torch()

    assert caught.value.stage == "availability"
    assert caught.value.cause_kind is EXPECTED_CAUSE[expected]
    assert torch.counts() == (1, 0, 0, 0)
    assert torch.forward_calls == 0
    assert recovery.rocm_failure_state() is not None
    assert "检测显卡出错" not in str(caught.value)

    before = torch.counts()
    for retry in (
        lambda: gpu.resolve_torch_device(torch, "auto"),
        lambda: gpu.probed_cuda_device(torch),
    ):
        with pytest.raises(gpu.GpuDeviceSelectionFailure):
            retry()
    # The diagnostics view now reports the already-loaded quarantine without
    # constructing torch or touching the HIP runtime again.
    isolated = diagnostics._torch()
    assert "已隔离" in isolated and "cuda:0" in isolated
    assert torch.counts() == before
    assert torch.forward_calls == 0


@pytest.mark.parametrize(
    ("stage", "expected_calls"),
    [
        ("device_count", (1, 1, 0, 0)),
        ("device_properties", (1, 1, 1, 0)),
        ("device_name", (1, 1, 2, 1)),
    ],
)
def test_diagnostics_later_parent_query_strong_fault_is_typed_and_stops(
    stage: str, expected_calls: tuple[int, int, int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = CountingRocmTorch()
    probe_calls: list[int] = []
    monkeypatch.setattr(gpu, "_card_runs", lambda index: probe_calls.append(index) or True)
    _configure_error(torch, stage, RuntimeError("HIP error: driver shutting down"))
    _use_fake_torch(monkeypatch, torch)

    with pytest.raises(gpu.GpuDeviceSelectionFailure) as caught:
        diagnostics._torch()

    assert caught.value.stage == stage
    assert torch.counts() == expected_calls
    assert probe_calls == ([0] if stage == "device_name" else [])
    assert recovery.rocm_failure_state() is not None

    before = torch.counts()
    before_probes = list(probe_calls)
    with pytest.raises(gpu.GpuDeviceSelectionFailure):
        gpu.resolve_torch_device(torch, "auto")
    isolated = diagnostics._torch()
    assert "已隔离" in isolated and "cuda:0" in isolated
    assert torch.counts() == before
    assert probe_calls == before_probes


def test_diagnostics_weak_availability_fault_keeps_best_effort_text_without_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = CountingRocmTorch()
    torch.availability_error = RuntimeError("HIP error: unknown error")
    _use_fake_torch(monkeypatch, torch)

    text = diagnostics._torch()

    assert text.startswith("fake-rocm · ")
    assert "检测显卡出错" in text
    assert recovery.rocm_failure_state() is None


def test_diagnostics_managed_worker_failure_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = CountingRocmTorch()
    error = WorkerAdmissionBlocked("worker admission blocked")
    torch.availability_error = error
    _use_fake_torch(monkeypatch, torch)

    with pytest.raises(WorkerAdmissionBlocked) as caught:
        diagnostics._torch()

    assert caught.value is error
    assert recovery.rocm_failure_state() is None


def test_diagnostics_healthy_cpu_still_reports_version_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = CountingRocmTorch(rocm=False)
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    _use_fake_torch(monkeypatch, torch)
    # A CUDA torch build, but no accelerator present: the normal CPU text.
    torch.__version__ = "2.6-cpu"
    assert diagnostics._torch() == "2.6-cpu · CPU"
