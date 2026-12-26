"""ROCm MIOpen/HIPBLAS/rocBLAS/HIP runtime diagnostic contracts.

These tests exercise pure classification before and at an entered ROCm
boundary.  They do not initialize an accelerator or inspect installed GPUs.
"""

from __future__ import annotations

import pytest

from kara_align import gpu as G
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.backends import rocm_recovery as R
from kara_align.align.backends.rocm_recovery import GpuExecutionFailure
from kara_align.interfaces import Cancelled


REQUIRED_EXECUTION_DIAGNOSTICS = (
    pytest.param("miopenStatusInternalError", id="miopen-internal"),
    pytest.param(
        "MIOpen Error: Unknown error",
        id="miopen-unknown",
    ),
    pytest.param(
        "MIOpen Unknown error",
        id="miopen-unknown-without-error-label",
    ),
    pytest.param(
        "HIPBLAS_STATUS_EXECUTION_FAILED when calling hipblasGemmEx(...)",
        id="hipblas-execution",
    ),
    pytest.param(
        "rocBLAS error: rocblas_status_internal_error",
        id="rocblas-internal",
    ),
)


class _CleanupUnconfirmedFailure(RuntimeError):
    reason_code = "cleanup_unconfirmed"


@pytest.mark.parametrize("diagnostic", REQUIRED_EXECUTION_DIAGNOSTICS)
def test_required_rocm_runtime_diagnostic_is_execution_failure_with_fallback(
    diagnostic: str,
) -> None:
    original = RuntimeError(diagnostic)

    assert G.classify_gpu_failure(original) is G.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert G.classify_gpu_failure(original) is not G.GpuFailureKind.NOT_GPU

    decision = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert decision.original is original
    assert decision.kind is G.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert decision.is_rocm_recoverable is True
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"

    policy = G.gpu_failure_policy(original)
    assert policy == decision.policy
    assert policy.cpu_fallback_allowed is True
    assert policy.notification_required is True
    assert G.cpu_fallback_allowed(original) is True
    assert G.user_notification_required(original) is True

    boundary = G.classify_rocm_boundary_failure(original)
    assert boundary == decision
    assert boundary is not None and boundary.original is original
    # Classification is pure: it preserves the original exception and object.
    assert type(original) is RuntimeError
    assert original.args == (diagnostic,)
    assert original.__cause__ is None


@pytest.mark.parametrize(
    "diagnostic",
    [
        pytest.param(
            "RuntimeError: MIOpen Error: Unknown error",
            id="rendered-miopen-unknown",
        ),
        pytest.param(
            "RuntimeError: MIOpen Unknown error",
            id="rendered-miopen-unknown-without-error-label",
        ),
        pytest.param(
            "MIOpen Error Unknown error",
            id="miopen-unknown-missing-colon",
        ),
        pytest.param(
            "miopen error: unknown error",
            id="miopen-unknown-lowercase",
        ),
        pytest.param(
            "torch.AcceleratorError: HIPBLAS_STATUS_EXECUTION_FAILED "
            "when calling hipblasSgemm(...)",
            id="rendered-hipblas-execution",
        ),
        pytest.param(
            "RuntimeError: rocBLAS error: rocblas_status_unknown_error",
            id="rocblas-unknown",
        ),
        pytest.param(
            "HIPBLAS_STATUS_INTERNAL_ERROR when calling hipblasSgemm(...)",
            id="hipblas-internal",
        ),
    ],
)
def test_prefixed_rocm_library_failures_are_execution_failures(diagnostic: str) -> None:
    decision = G.classify_rocm_runtime_failure(
        RuntimeError(diagnostic), in_gpu_operation=True,
    )
    assert decision.kind is G.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"


@pytest.mark.parametrize(
    "diagnostic",
    [
        "hipErrorIllegalAddress",
        "RuntimeError: hipErrorIllegalAddress",
        "HIP error: an illegal memory access was encountered",
        "RuntimeError: HIP error: illegal memory access was encountered",
    ],
)
def test_hip_illegal_memory_access_is_context_corruption(diagnostic: str) -> None:
    original = RuntimeError(diagnostic)
    decision = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert decision.kind is G.GpuFailureKind.CONTEXT_CORRUPTION
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"
    policy = G.gpu_failure_policy(original)
    assert policy.quarantine is True
    assert policy.cpu_fallback_allowed is True
    assert policy.notification_required is True
    boundary = G.classify_rocm_boundary_failure(original)
    assert boundary == decision


@pytest.mark.parametrize(
    "diagnostic",
    [
        pytest.param("hipErrorLaunchOutOfResources", id="hip-launch-resources"),
        pytest.param("hipErrorNotReady", id="hip-not-ready"),
        pytest.param("HIPBLAS_STATUS_INTERNAL_ERROR", id="hipblas-internal"),
        pytest.param("hipBLAS error: hipBLAS_STATUS_INTERNAL_ERROR", id="hipblas-error"),
        pytest.param("rocblas_status_execution_failed", id="rocblas-execution"),
        pytest.param("rocBLAS error: rocblas_status_runtime_error", id="rocblas-runtime"),
    ],
)
def test_other_named_rocm_runtime_failures_are_execution_failures(
    diagnostic: str,
) -> None:
    decision = G.classify_rocm_runtime_failure(
        RuntimeError(diagnostic), in_gpu_operation=True,
    )
    assert decision.kind is G.GpuFailureKind.GPU_EXECUTION_FAILURE
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"


@pytest.mark.parametrize(
    "diagnostic",
    [
        "miopenStatusAllocFailed",
        "MIOpen Error: miopenStatusAllocFailed",
        "MIOpen Alloc failed",
        "MIOpen Error Allocation failed",
        "MIOpen Error: insufficient resources",
        "MIOpen Error: Allocation failed",
        "MIOpen Error: Alloc failed",
        "HIPBLAS_STATUS_ALLOC_FAILED when calling hipblasGemmEx(...)",
        "hipBLAS error: hipBLAS_STATUS_INSUFFICIENT_RESOURCES",
        "rocblas_status_alloc_failed",
        "rocBLAS error: rocblas_status_alloc_failed",
        "rocBLAS error: rocblas_status_memory_error",
    ],
)
def test_rocm_library_allocation_statuses_are_out_of_memory(diagnostic: str) -> None:
    decision = G.classify_rocm_runtime_failure(
        RuntimeError(diagnostic), in_gpu_operation=True,
    )
    assert decision.kind is G.GpuFailureKind.OUT_OF_MEMORY
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"
    assert G.gpu_failure_policy(decision.original).quarantine is False


@pytest.mark.parametrize(
    "diagnostic",
    [
        "MIOpen Error: miopenStatusNotImplemented",
        "MIOpen not supported",
        "MIOpen Error: operation not implemented",
        "miopenStatusUnsupportedOp",
        "HIPBLAS_STATUS_NOT_SUPPORTED when calling hipblasGemmEx(...)",
        "rocBLAS error: rocblas_status_arch_mismatch",
        "RuntimeError: hipErrorInvalidDevicePointer",
        "RuntimeError: hipErrorInvalidValue",
    ],
)
def test_rocm_library_incompatibilities_are_gpu_incompatible(diagnostic: str) -> None:
    decision = G.classify_rocm_runtime_failure(
        RuntimeError(diagnostic), in_gpu_operation=True,
    )
    assert decision.kind is G.GpuFailureKind.GPU_INCOMPATIBLE
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"
    assert G.gpu_failure_policy(decision.original).quarantine is False


@pytest.mark.parametrize(
    "diagnostic",
    [
        "hipErrorLaunchFailure",
        "HIP error: unspecified launch failure",
        "HIP error: launch failure",
        "RuntimeError: unspecified launch failure",
    ],
)
def test_transient_launch_failure_product_type_tracks_entered_operation(
    diagnostic: str,
) -> None:
    original = RuntimeError(diagnostic)
    probe = G.classify_rocm_runtime_failure(original, in_gpu_operation=False)
    assert probe.kind is G.GpuFailureKind.TRANSIENT_LAUNCH
    assert probe.is_rocm_recoverable is True
    assert probe.is_rocm_probe_failure is False
    assert probe.must_trip_breaker is True
    assert probe.product_error_type == "GpuLaunchFailure"

    entered = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert entered.kind is G.GpuFailureKind.TRANSIENT_LAUNCH
    assert entered.is_rocm_recoverable is True
    assert entered.must_trip_breaker is True
    assert entered.product_error_type == "GpuExecutionFailure"
    assert G.classify_rocm_boundary_failure(original) == entered


def test_pure_probe_selection_failure_becomes_runtime_failure_if_in_operation() -> None:
    original = G.GpuDeviceSelectionFailure(
        "no runnable ROCm card", stage="properties", attempted=(0,),
    )
    probe = G.classify_rocm_runtime_failure(original, in_gpu_operation=False)
    assert probe.kind is G.GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    assert probe.is_rocm_probe_failure is True
    assert probe.is_rocm_recoverable is True
    assert probe.must_trip_breaker is False
    assert probe.product_error_type == "GpuDeviceSelectionFailure"

    entered = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert entered.kind is G.GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    assert entered.is_rocm_probe_failure is False
    assert entered.is_rocm_recoverable is True
    assert entered.must_trip_breaker is True
    assert entered.product_error_type == "GpuExecutionFailure"
    assert G.classify_rocm_boundary_failure(original) == entered


@pytest.mark.parametrize(
    "diagnostic",
    [
        "ordinary backend failure",
        "unexpected RuntimeError without a device diagnostic",
        "expected all tensors to be on the same device",
        "shape '[1, 0]' is invalid for input of size 0",
        "invalid tokenizer config",
        "invalid model configuration",
        "invalid tokenizer config\nMIOpen Error: Unknown error",
        "invalid tokenizer config: MIOpen Error: Unknown error",
        "MIOpen Error: miopenStatusBadParm",
        "MIOpen BadParm",
        "MIOpen not ready",
        "note: MIOpen Unknown error",
        "warning: MIOpen Unknown error",
        "some wrapper mentioned MIOpen Unknown error",
        "HIPBLAS_STATUS_INVALID_VALUE when calling hipblasGemmEx(...)",
        "rocBLAS error: rocblas_status_invalid_handle",
        "warning: miopenStatusInternalError",
        "warning: MIOpen Error: Unknown error",
        "warning: rocBLAS error: rocblas_status_internal_error",
        "some wrapper mentioned miopenStatusInternalError",
        "hint: hipErrorLaunchOutOfResources",
        "note: hipErrorNotReady",
        "note: rocblas_status_internal_error",
    ],
)
def test_non_gpu_errors_stay_not_gpu_and_outside_fallback(diagnostic: str) -> None:
    original = RuntimeError(diagnostic)
    assert G.classify_gpu_failure(original) is G.GpuFailureKind.NOT_GPU
    decision = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert decision.kind is G.GpuFailureKind.NOT_GPU
    assert decision.is_rocm_recoverable is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None
    assert decision.policy.cpu_fallback_allowed is False
    assert decision.policy.notification_required is False
    assert G.cpu_fallback_allowed(original) is False
    assert G.classify_rocm_boundary_failure(original) is None
    assert original.args == (diagnostic,)


@pytest.mark.parametrize(
    "original",
    [
        pytest.param(
            G.GpuConfigurationError("MIOpen Error: Unknown error"),
            id="gpu-config-error",
        ),
        pytest.param(ValueError("MIOPENSTATUSINTERNALERROR"), id="value-error"),
        pytest.param(MemoryError("rocblas_status_internal_error"), id="memory-error"),
        pytest.param(AssertionError("hipErrorLaunchOutOfResources"), id="assertion"),
        pytest.param(KeyboardInterrupt("hipErrorIllegalAddress"), id="keyboard"),
        pytest.param(SystemExit("miopenStatusInternalError"), id="system-exit"),
        pytest.param(Cancelled("HIPBLAS_STATUS_EXECUTION_FAILED"), id="cancelled"),
        pytest.param(
            _CleanupUnconfirmedFailure("MIOpen Error: Unknown error"),
            id="managed-worker-cleanup",
        ),
    ],
)
def test_non_rocm_runtime_types_and_management_faults_are_never_fallback(
    original: BaseException,
) -> None:
    assert G.classify_gpu_failure(original) is G.GpuFailureKind.NOT_GPU
    decision = G.classify_rocm_runtime_failure(original, in_gpu_operation=True)
    assert decision.kind is G.GpuFailureKind.NOT_GPU
    assert decision.is_rocm_recoverable is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None
    assert G.classify_rocm_boundary_failure(original) is None


def test_not_implemented_error_keeps_existing_strict_contract() -> None:
    input_error = NotImplementedError("invalid tokenizer config")
    assert G.classify_gpu_failure(input_error) is G.GpuFailureKind.NOT_GPU
    assert G.classify_rocm_boundary_failure(input_error) is None

    unsupported_op = NotImplementedError("aten::custom_op not implemented")
    assert G.classify_gpu_failure(unsupported_op) is G.GpuFailureKind.GPU_INCOMPATIBLE
    decision = G.classify_rocm_boundary_failure(unsupported_op)
    assert decision is not None
    assert decision.is_rocm_recoverable is True
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == "GpuExecutionFailure"


@pytest.mark.parametrize(
    "cause",
    [
        pytest.param(RuntimeError("invalid tokenizer config"), id="input-config"),
        pytest.param(
            _CleanupUnconfirmedFailure("worker cleanup was not confirmed"),
            id="managed-worker",
        ),
    ],
)
def test_explicit_non_gpu_cause_blocks_rocm_diagnostic_fallback(
    cause: BaseException,
) -> None:
    outer = RuntimeError("HIPBLAS_STATUS_EXECUTION_FAILED when calling hipblasGemmEx(...)")
    outer.__cause__ = cause
    assert G.classify_gpu_failure(outer) is G.GpuFailureKind.NOT_GPU
    decision = G.classify_rocm_runtime_failure(outer, in_gpu_operation=True)
    assert decision.kind is G.GpuFailureKind.NOT_GPU
    assert decision.is_rocm_recoverable is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None
    assert G.classify_rocm_boundary_failure(outer) is None


def test_boundary_helper_reports_policy_without_mutating_breaker_state() -> None:
    R._reset_rocm_recovery_state_for_tests()
    try:
        original = RuntimeError("MIOpen Error: Unknown error")
        decision = G.classify_rocm_boundary_failure(original)
        assert decision is not None
        assert decision.is_rocm_recoverable is True
        assert decision.must_trip_breaker is True
        assert decision.policy.cpu_fallback_allowed is True
        assert decision.policy.notification_required is True
        assert decision.product_error_type == "GpuExecutionFailure"
        # The caller registers under its execution guard; this helper does not.
        assert R.rocm_failure_state() is None
        assert G.classify_rocm_boundary_failure(RuntimeError("ordinary")) is None
        assert R.rocm_failure_state() is None
    finally:
        R._reset_rocm_recovery_state_for_tests()


@pytest.mark.parametrize(
    ("diagnostic", "kind"),
    [
        pytest.param(
            "miopenStatusInternalError",
            "gpu_execution_failure",
            id="miopen-internal",
        ),
        pytest.param(
            "MIOpen Error: Unknown error",
            "gpu_execution_failure",
            id="miopen-unknown",
        ),
        pytest.param(
            "MIOpen Unknown error",
            "gpu_execution_failure",
            id="miopen-unknown-without-error-label",
        ),
        pytest.param(
            "HIPBLAS_STATUS_EXECUTION_FAILED when calling hipblasGemmEx(...)",
            "gpu_execution_failure",
            id="hipblas-execution",
        ),
        pytest.param(
            "rocBLAS error: rocblas_status_internal_error",
            "gpu_execution_failure",
            id="rocblas-internal",
        ),
        pytest.param(
            "hipErrorIllegalAddress",
            "context_corruption",
            id="hip-illegal-address",
        ),
        pytest.param(
            "HIP error: an illegal memory access was encountered",
            "context_corruption",
            id="hip-illegal-memory-access",
        ),
    ],
)
def test_ctc_product_conversion_lifts_rocm_runtime_failures(
    diagnostic: str, kind: str,
) -> None:
    original = RuntimeError(diagnostic)
    product = W.Wav2Vec2CTCBackend._rocm_error(
        "cuda:1", original, stage="gpu_load",
    )
    assert type(product) is GpuExecutionFailure
    assert isinstance(product, G.GpuInferenceError)
    assert not isinstance(product, G.GpuLaunchFailure)
    assert product.device == "cuda:1"
    assert product.stage == "gpu_load"
    assert product.rocm_stage == "gpu_load"
    assert product.cause_type == "RuntimeError"
    assert product.rocm_failure_kind == kind
    assert product.rocm_recoverable is True
    assert product.rocm_must_trip_breaker is True
    assert G.gpu_failure_policy(product).cpu_fallback_allowed is True
    assert G.gpu_failure_policy(product).notification_required is True
    assert diagnostic in str(product)
