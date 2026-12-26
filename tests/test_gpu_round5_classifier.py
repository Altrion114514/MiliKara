"""Round-5 contracts for distinguishing GPU runtime faults from ordinary errors.

The reported false positives are plain RuntimeError messages about tokenizer
configuration or an input argument.  They must not acquire GPU fallback,
notification or breaker policy.  Conversely, explicit HIP/CUDA/ROCm library
diagnostics and the deterministic GPU failure categories must keep their
classification and recoverable product policy.
"""

from __future__ import annotations

import pytest

from kara_align import gpu as G
from kara_align.align.backends import rocm_recovery as R
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.backends.rocm_recovery import GpuExecutionFailure


NOT_GPU_POLICY = G.GpuFailurePolicy(False, False, False, False)
INCOMPATIBLE_POLICY = G.GpuFailurePolicy(False, False, True, True)
OOM_POLICY = G.GpuFailurePolicy(False, False, True, True)
CORRUPTION_POLICY = G.GpuFailurePolicy(False, True, True, True)
EXECUTION_POLICY = G.GpuFailurePolicy(False, True, True, True)
TRANSIENT_POLICY = G.GpuFailurePolicy(True, True, True, True)


ORDINARY_DIAGNOSTICS = [
    pytest.param(
        "invalid configuration file: tokenizer config.json",
        id="reported-tokenizer-config-file",
    ),
    pytest.param(
        "invalid argument: shape mismatch",
        id="reported-argument-shape-mismatch",
    ),
    pytest.param("invalid configuration argument", id="bare-configuration-argument"),
    pytest.param("invalid tokenizer config", id="tokenizer-config"),
    pytest.param("invalid model configuration", id="model-configuration"),
    pytest.param(
        "invalid input shape: expected [1, 80, 3000], got [1, 80, 2999]",
        id="input-shape",
    ),
    pytest.param("shape mismatch in encoder output", id="shape-mismatch"),
    pytest.param(
        "invalid tokenizer config\nHIP error: unspecified launch failure",
        id="tokenizer-before-gpu-mention",
    ),
    pytest.param(
        "invalid argument: shape mismatch\nCUDA error: out of memory",
        id="shape-before-gpu-mention",
    ),
    pytest.param(
        "GPU worker failed: invalid tokenizer config",
        id="gpu-prefixed-tokenizer-config",
    ),
]


@pytest.mark.parametrize("diagnostic", ORDINARY_DIAGNOSTICS)
@pytest.mark.parametrize("in_gpu_operation", [False, True])
def test_ordinary_configuration_and_argument_errors_stay_non_gpu(
    diagnostic: str, in_gpu_operation: bool,
) -> None:
    original = RuntimeError(diagnostic)

    assert G.classify_gpu_failure(original) is G.GpuFailureKind.NOT_GPU
    assert G.is_transient_launch_failure(original) is False
    assert G.gpu_failure_policy(original) == NOT_GPU_POLICY
    assert G.gpu_retry_allowed(original) is False
    assert G.quarantine_gpu_context(original) is False
    assert G.cpu_fallback_allowed(original) is False
    assert G.user_notification_required(original) is False

    decision = G.classify_rocm_runtime_failure(
        original, in_gpu_operation=in_gpu_operation,
    )
    assert decision.original is original
    assert decision.kind is G.GpuFailureKind.NOT_GPU
    assert decision.policy == NOT_GPU_POLICY
    assert decision.is_rocm_recoverable is False
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None
    assert G.classify_rocm_boundary_failure(original) is None
    assert original.args == (diagnostic,)
    assert original.__cause__ is None
    assert original.__context__ is None


@pytest.mark.parametrize(
    "diagnostic",
    [
        pytest.param(
            "invalid configuration file: tokenizer config.json",
            id="reported-tokenizer-config-file",
        ),
        pytest.param(
            "invalid argument: shape mismatch",
            id="reported-argument-shape-mismatch",
        ),
        pytest.param("invalid configuration argument", id="bare-configuration-argument"),
        pytest.param(
            "invalid tokenizer config\nHIP error: unspecified launch failure",
            id="tokenizer-before-gpu-mention",
        ),
    ],
)
def test_rocm_product_boundary_rethrows_ordinary_runtime_error_without_breaker(
    diagnostic: str,
) -> None:
    R._reset_rocm_recovery_state_for_tests()
    try:
        original = RuntimeError(diagnostic)
        with pytest.raises(RuntimeError) as caught:
            W.Wav2Vec2CTCBackend._rocm_error(
                "cuda:1", original, stage="gpu_forward",
            )
        assert caught.value is original
        assert original.args == (diagnostic,)
        assert R.rocm_failure_state() is None
    finally:
        R._reset_rocm_recovery_state_for_tests()


EXPLICIT_GPU_DIAGNOSTICS = [
    pytest.param(
        "HIP error: invalid argument",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="hip-invalid-argument",
    ),
    pytest.param(
        "CUDA error: invalid argument",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="cuda-invalid-argument",
    ),
    pytest.param(
        "GPU error: invalid argument",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="gpu-invalid-argument",
    ),
    pytest.param(
        "torch.AcceleratorError: CUDA error: invalid argument",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="typed-accelerator-cuda-invalid-argument",
    ),
    pytest.param(
        "torch.AcceleratorError: invalid configuration argument",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="typed-accelerator-invalid-configuration-argument",
    ),
    pytest.param(
        "HIP error: invalid device function",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="hip-invalid-device-function",
    ),
    pytest.param(
        "MIOpen Error: miopenStatusNotImplemented",
        G.GpuFailureKind.GPU_INCOMPATIBLE,
        INCOMPATIBLE_POLICY,
        id="miopen-not-implemented",
    ),
    pytest.param(
        "hipErrorIllegalAddress",
        G.GpuFailureKind.CONTEXT_CORRUPTION,
        CORRUPTION_POLICY,
        id="hip-illegal-address",
    ),
    pytest.param(
        "HIP error: an illegal memory access was encountered",
        G.GpuFailureKind.CONTEXT_CORRUPTION,
        CORRUPTION_POLICY,
        id="hip-illegal-memory-access",
    ),
    pytest.param(
        "CUDA error: device-side assert triggered",
        G.GpuFailureKind.CONTEXT_CORRUPTION,
        CORRUPTION_POLICY,
        id="cuda-device-assert",
    ),
    pytest.param(
        "CUDA error: out of memory",
        G.GpuFailureKind.OUT_OF_MEMORY,
        OOM_POLICY,
        id="cuda-out-of-memory",
    ),
    pytest.param(
        "MIOpen Error: miopenStatusAllocFailed",
        G.GpuFailureKind.OUT_OF_MEMORY,
        OOM_POLICY,
        id="miopen-allocation-failed",
    ),
    pytest.param(
        "MIOpen Error: Unknown error",
        G.GpuFailureKind.GPU_EXECUTION_FAILURE,
        EXECUTION_POLICY,
        id="miopen-unknown-error",
    ),
    pytest.param(
        "HIPBLAS_STATUS_EXECUTION_FAILED when calling hipblasGemmEx(...)",
        G.GpuFailureKind.GPU_EXECUTION_FAILURE,
        EXECUTION_POLICY,
        id="hipblas-execution-failed",
    ),
    pytest.param(
        "rocBLAS error: rocblas_status_internal_error",
        G.GpuFailureKind.GPU_EXECUTION_FAILURE,
        EXECUTION_POLICY,
        id="rocblas-internal-error",
    ),
    pytest.param(
        "GPU worker terminated while running the model",
        G.GpuFailureKind.GPU_EXECUTION_FAILURE,
        EXECUTION_POLICY,
        id="gpu-worker-terminated",
    ),
    pytest.param(
        "HIP error: launch failure",
        G.GpuFailureKind.TRANSIENT_LAUNCH,
        TRANSIENT_POLICY,
        id="hip-transient-launch",
    ),
]


@pytest.mark.parametrize(
    ("diagnostic", "expected_kind", "expected_policy"),
    EXPLICIT_GPU_DIAGNOSTICS,
)
@pytest.mark.parametrize("in_gpu_operation", [False, True])
def test_explicit_gpu_runtime_diagnostics_keep_kind_and_policy(
    diagnostic: str,
    expected_kind: G.GpuFailureKind,
    expected_policy: G.GpuFailurePolicy,
    in_gpu_operation: bool,
) -> None:
    original = RuntimeError(diagnostic)

    assert G.classify_gpu_failure(original) is expected_kind
    assert G.gpu_failure_policy(original) == expected_policy
    decision = G.classify_rocm_runtime_failure(
        original, in_gpu_operation=in_gpu_operation,
    )
    assert decision.original is original
    assert decision.kind is expected_kind
    assert decision.policy == expected_policy
    assert decision.is_rocm_recoverable is True
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is True
    expected_product = (
        "GpuLaunchFailure"
        if expected_kind is G.GpuFailureKind.TRANSIENT_LAUNCH
        and not in_gpu_operation
        else "GpuExecutionFailure"
    )
    assert decision.product_error_type == expected_product
    assert decision.policy.cpu_fallback_allowed is True
    assert decision.policy.notification_required is True

    boundary = G.classify_rocm_boundary_failure(original)
    assert boundary == G.classify_rocm_runtime_failure(
        original, in_gpu_operation=True,
    )
    assert boundary is not None
    assert boundary.original is original
    assert boundary.kind is expected_kind
    assert boundary.is_rocm_recoverable is True
    assert boundary.must_trip_breaker is True
    assert boundary.product_error_type == "GpuExecutionFailure"
    assert original.args == (diagnostic,)


@pytest.mark.parametrize(
    ("diagnostic", "expected_kind", "expected_policy"),
    EXPLICIT_GPU_DIAGNOSTICS,
)
def test_rocm_product_boundary_lifts_explicit_gpu_runtime_failures(
    diagnostic: str,
    expected_kind: G.GpuFailureKind,
    expected_policy: G.GpuFailurePolicy,
) -> None:
    original = RuntimeError(diagnostic)
    product = W.Wav2Vec2CTCBackend._rocm_error(
        "cuda:1", original, stage="gpu_forward",
    )

    assert type(product) is GpuExecutionFailure
    assert isinstance(product, G.GpuInferenceError)
    assert product.device == "cuda:1"
    assert product.stage == "gpu_forward"
    assert product.rocm_stage == "gpu_forward"
    assert product.cause_type == "RuntimeError"
    assert product.rocm_failure_kind == expected_kind.value
    assert product.rocm_recoverable is True
    assert product.rocm_must_trip_breaker is True
    assert expected_policy.cpu_fallback_allowed is True
    assert expected_policy.notification_required is True
    assert G.gpu_failure_policy(product).cpu_fallback_allowed is True
    assert G.gpu_failure_policy(product).notification_required is True
    assert diagnostic in str(product)
    assert original.args == (diagnostic,)
