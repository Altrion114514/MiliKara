"""Pure contracts for ROCm detection, primary-diagnostic classification and device identity.

These tests do not need a GPU or torch: every torch object is a deliberately small
duck-typed fixture.  In particular the device fixture makes a bare ``cuda`` mean
``current_device()``, which is the reinterpretation that must not happen after a
ROCm probe has selected index 0.
"""

import subprocess
from types import SimpleNamespace

import pytest

from kara_align import gpu
from kara_align.gpu import (
    GpuConfigurationError,
    GpuDeviceSelectionFailure,
    GpuFailureKind,
    GpuFailurePolicy,
    GpuLaunchFailure,
    RocmRuntimeFailureDecision,
    classify_gpu_failure,
    classify_rocm_runtime_failure,
    gpu_failure_policy,
    is_rocm,
    is_transient_launch_failure,
    normalize_cuda_device,
    probed_cuda_device,
    resolve_torch_device,
)


@pytest.fixture(autouse=True)
def _isolate_rocm_process_breaker():
    # Round-6 parent-side strong HIP diagnostics now register the real
    # process breaker.  Keep that real semantic isolated between legacy
    # selection cases, which otherwise intentionally reuse one test process.
    from kara_align.align.backends import rocm_recovery

    rocm_recovery._reset_rocm_recovery_state_for_tests()
    yield
    rocm_recovery._reset_rocm_recovery_state_for_tests()


# ---------------------------------------------------------------------------
# P1-06: is_rocm is total over missing/broken version metadata


def test_is_rocm_accepts_only_a_nonempty_hip_string():
    assert is_rocm(SimpleNamespace(version=SimpleNamespace(hip="7.16.26385"))) is True
    for hip in (None, "", "   ", 0, 1, object(), b"6.4", ["7.16"]):
        torch = SimpleNamespace(version=SimpleNamespace(hip=hip))
        assert is_rocm(torch) is False, repr(hip)


def test_is_rocm_handles_missing_or_broken_version_metadata_safely():
    class BrokenTorch:
        @property
        def version(self):
            raise RuntimeError("torch metadata is broken")

    class BrokenVersion:
        @property
        def hip(self):
            raise RuntimeError("hip metadata is broken")

    assert is_rocm(SimpleNamespace()) is False
    assert is_rocm(SimpleNamespace(version=None)) is False
    assert is_rocm(SimpleNamespace(version=SimpleNamespace())) is False
    assert is_rocm(BrokenTorch()) is False
    assert is_rocm(SimpleNamespace(version=BrokenVersion())) is False
    assert is_rocm(None) is False


# ---------------------------------------------------------------------------
# P2-01: primary-diagnostic classifier, conservative deterministic precedence


@pytest.mark.parametrize(
    "text",
    [
        "CUDA error: unspecified launch failure",
        "HIP error: unspecified launch failure",
        "RuntimeError: hipErrorLaunchFailure",
        "UNSPECIFIED LAUNCH FAILURE (upper case)",
        "HIP error: launch failure",
        "torch.cuda.AcceleratorError: CUDA error: unspecified launch failure",
        "torch.AcceleratorError: CUDA error: launch failure",
        "RuntimeError: HIP error: unspecified launch failure",
        "cuda error: unspecified launch failure",
        "hipErrorLaunchFailure: worker exited",
    ],
)
def test_primary_transient_diagnostics_keep_the_legacy_predicate(text):
    err = RuntimeError(text)
    assert classify_gpu_failure(err) is GpuFailureKind.TRANSIENT_LAUNCH
    assert is_transient_launch_failure(err) is True
    assert gpu_failure_policy(err) == GpuFailurePolicy(True, True, True, True)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (
            "invalid tokenizer config\nHIP error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "RuntimeError: invalid tokenizer configuration\nHIP error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "tokenizer config invalid\nCUDA error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "model config is invalid\nHIP error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "config is corrupt\nCUDA error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "分词器配置错误\nHIP error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "ordinary warning\nHIP error: unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "some wrapper mentioned unspecified launch failure",
            GpuFailureKind.NOT_GPU,
        ),
        (
            "pyTorch warning: unspecified launch failure is not the same as this error",
            GpuFailureKind.NOT_GPU,
        ),
        ("hint: hipErrorLaunchFailure", GpuFailureKind.NOT_GPU),
        ("launch failure", GpuFailureKind.NOT_GPU),
        ("unspecified failure", GpuFailureKind.NOT_GPU),
        ("", GpuFailureKind.NOT_GPU),
        (
            "CUDA error: out of memory\nHIP error: unspecified launch failure",
            GpuFailureKind.OUT_OF_MEMORY,
        ),
        (
            "CUDA error: device-side assert triggered\nHIP error: unspecified launch failure",
            GpuFailureKind.CONTEXT_CORRUPTION,
        ),
        (
            "CUDA error: an illegal memory access was encountered\n"
            "HIP error: unspecified launch failure",
            GpuFailureKind.CONTEXT_CORRUPTION,
        ),
        (
            "CUDA error: invalid argument\nHIP error: unspecified launch failure",
            GpuFailureKind.GPU_INCOMPATIBLE,
        ),
    ],
)
def test_primary_diagnostic_is_not_overridden_by_a_historical_launch_line(text, kind):
    err = RuntimeError(text)
    assert classify_gpu_failure(err) is kind
    assert is_transient_launch_failure(err) is False


@pytest.mark.parametrize(
    "text",
    [
        "CUDA error: unspecified launch failure\nCUDA error: device-side assert triggered",
        "CUDA error: unspecified launch failure\nCUDA out of memory",
        "CUDA error: unspecified launch failure\nCUDA error: invalid device function",
        "CUDA error: unspecified launch failure\nCUDA error: invalid argument",
        "CUDA error: unspecified launch failure\ninvalid tokenizer config",
        "HIP error: launch failure\ninvalid resource handle",
    ],
)
def test_later_deterministic_or_input_diagnostic_blocks_transient_retry(text):
    err = RuntimeError(text)
    assert not is_transient_launch_failure(err)
    assert classify_gpu_failure(err) is not GpuFailureKind.TRANSIENT_LAUNCH


@pytest.mark.parametrize(
    "text",
    [
        "CUDA warning: unspecified launch failure",
        "warning: HIP error: unspecified launch failure",
    ],
)
def test_warning_shaped_launch_text_never_permits_retry(text):
    err = RuntimeError(text)
    assert is_transient_launch_failure(err) is False
    assert gpu_failure_policy(err).gpu_retry is False


def test_assertion_tracking_guidance_is_a_footer_not_a_failure():
    transient = RuntimeError(
        "RuntimeError: HIP error: unspecified launch failure\r\n"
        "device-side assertion tracking was not enabled"
    )
    assert classify_gpu_failure(transient) is GpuFailureKind.TRANSIENT_LAUNCH
    with_user = RuntimeError(
        "CUDA error: unspecified launch failure\n"
        "Device-side assertion tracking was not enabled by user."
    )
    assert is_transient_launch_failure(with_user)

    # The guidance by itself is not an error line; a prefixed version is an
    # actual assertion-tracking error and must block launch-failure retry.
    guidance_only = RuntimeError("device-side assertion tracking was not enabled")
    assert classify_gpu_failure(guidance_only) is GpuFailureKind.NOT_GPU
    prefixed = RuntimeError(
        "HIP error: unspecified launch failure\n"
        "CUDA error: device-side assertion tracking was not enabled"
    )
    assert classify_gpu_failure(prefixed) is GpuFailureKind.CONTEXT_CORRUPTION


@pytest.mark.parametrize(
    "text",
    [
        "CUDA out of memory. Tried to allocate 2 GiB",
        "hipErrorOutOfMemory",
        "HIP error: out of memory",
        "torch.OutOfMemoryError: CUDA error: unspecified launch failure",
    ],
)
def test_oom_text_is_conservative_deterministic(text):
    assert classify_gpu_failure(RuntimeError(text)) is GpuFailureKind.OUT_OF_MEMORY
    assert not is_transient_launch_failure(RuntimeError(text))


def test_oom_exception_types_are_typed_not_message_guesses():
    class OutOfMemoryError(RuntimeError):
        pass

    assert classify_gpu_failure(OutOfMemoryError("opaque")) is GpuFailureKind.OUT_OF_MEMORY
    # Plain Python MemoryError is unrelated to a GPU allocation failure.
    assert classify_gpu_failure(MemoryError("CUDA out of memory")) is GpuFailureKind.NOT_GPU


@pytest.mark.parametrize(
    "text",
    [
        "device-side assert triggered",
        "CUDA error: device-side assert triggered",
        "an illegal memory access was encountered",
        "RuntimeError: hipErrorIllegalAddress",
        "CUDA error: an illegal address was encountered",
        "CUDA error: misaligned address",
        "HIP error: hardware stack error",
    ],
)
def test_context_corrupting_diagnostics_are_never_retryable(text):
    err = RuntimeError(text)
    assert classify_gpu_failure(err) is GpuFailureKind.CONTEXT_CORRUPTION
    assert is_transient_launch_failure(err) is False


@pytest.mark.parametrize(
    "text",
    [
        "HIP error: invalid device function",
        "hipErrorInvalidValue",
        "CUDA error: invalid argument",
        "CUDA error: no kernel image is available for execution on the device",
        "no kernel image",
        "hipErrorNoBinaryForGpu",
        "HIP error: invalid device ordinal",
        "CUDA error: invalid resource handle",
        "CUDA error: operation not supported",
        "CUDA error: the named symbol was not found",
        "hipErrorUnknown",
    ],
)
def test_incompatible_gpu_diagnostics_are_never_retryable(text):
    err = RuntimeError(text)
    assert classify_gpu_failure(err) is GpuFailureKind.GPU_INCOMPATIBLE
    assert is_transient_launch_failure(err) is False


@pytest.mark.parametrize(
    "text",
    [
        "invalid configuration argument",
        "invalid configuration file: tokenizer config.json",
        "invalid argument: shape mismatch",
    ],
)
def test_unattributed_invalid_argument_is_not_a_gpu_failure(text):
    err = RuntimeError(text)
    assert classify_gpu_failure(err) is GpuFailureKind.NOT_GPU
    assert is_transient_launch_failure(err) is False


def test_non_runtime_and_unsupported_categories_are_explicit():
    unsupported = NotImplementedError("aten::custom_op is not implemented for CUDA")
    assert classify_gpu_failure(unsupported) is GpuFailureKind.GPU_INCOMPATIBLE

    ordinary = [
        ValueError("CUDA error: unspecified launch failure"),
        AssertionError("CUDA error: unspecified launch failure"),
        OSError("CUDA error: unspecified launch failure"),
        KeyboardInterrupt("CUDA error: unspecified launch failure"),
        GpuConfigurationError("rocm:0"),
    ]
    for err in ordinary:
        assert classify_gpu_failure(err) is GpuFailureKind.NOT_GPU
        assert not is_transient_launch_failure(err)

    # A GPU execution error that has useful context but no transient proof is
    # failed closed for retry while still allowing the product to fall back.
    other = RuntimeError("GPU worker terminated while running the model")
    assert classify_gpu_failure(other) is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert gpu_failure_policy(other) == GpuFailurePolicy(False, True, True, True)

    with pytest.raises(TypeError):
        classify_gpu_failure("not an exception")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gpu_failure_policy("not an exception")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "policy"),
    [
        (GpuFailureKind.NOT_GPU, (False, False, False, False)),
        (GpuFailureKind.TRANSIENT_LAUNCH, (True, True, True, True)),
        (GpuFailureKind.OUT_OF_MEMORY, (False, False, True, True)),
        (GpuFailureKind.CONTEXT_CORRUPTION, (False, True, True, True)),
        (GpuFailureKind.GPU_INCOMPATIBLE, (False, False, True, True)),
        (GpuFailureKind.GPU_EXECUTION_FAILURE, (False, True, True, True)),
        (GpuFailureKind.ROCM_DEVICE_PROBE_FAILED, (False, True, True, True)),
    ],
)
def test_policy_table_and_predicates_are_pure_and_consistent(kind, policy):
    expected = GpuFailurePolicy(*policy)
    assert gpu_failure_policy(kind) == expected
    assert gpu.gpu_retry_allowed(kind) is expected.gpu_retry
    assert gpu.quarantine_gpu_context(kind) is expected.quarantine
    assert gpu.cpu_fallback_allowed(kind) is expected.cpu_fallback_allowed
    assert gpu.user_notification_required(kind) is expected.notification_required
    # Only a genuinely transient launch failure is retried; retry implies
    # isolation of the failed context rather than reuse of it.
    assert expected.gpu_retry == (kind is GpuFailureKind.TRANSIENT_LAUNCH)
    if expected.gpu_retry:
        assert expected.quarantine


def test_policy_does_not_mutate_and_exception_objects_are_not_the_policy_source():
    first = RuntimeError("CUDA out of memory")
    second = RuntimeError("CUDA out of memory")
    assert gpu_failure_policy(first) == gpu_failure_policy(second)
    first.args = ("HIP error: unspecified launch failure",)
    assert gpu_failure_policy(second).gpu_retry is False
    assert vars(gpu_failure_policy(second)) == {
        "gpu_retry": False,
        "quarantine": False,
        "cpu_fallback_allowed": True,
        "notification_required": True,
    }


# ---------------------------------------------------------------------------
# P2-01: explicit exception chains have bounded, fail-closed semantics


def _raised_explicit(outer_message, inner_message):
    try:
        try:
            raise RuntimeError(inner_message)
        except RuntimeError as inner:
            raise RuntimeError(outer_message) from inner
    except RuntimeError as outer:
        return outer


def _raised_implicit(outer_message, inner_message):
    try:
        try:
            raise RuntimeError(inner_message)
        except RuntimeError:
            raise RuntimeError(outer_message)
    except RuntimeError as outer:
        return outer


def test_explicit_and_implicit_causes_are_followed_with_typed_precedence():
    explicit = _raised_explicit(
        "preprocessing wrapper failed", "CUDA error: unspecified launch failure"
    )
    assert explicit.__cause__ is explicit.__context__
    assert classify_gpu_failure(explicit) is GpuFailureKind.TRANSIENT_LAUNCH

    implicit = _raised_implicit("ordinary wrapper", "HIP error: unspecified launch failure")
    assert classify_gpu_failure(implicit) is GpuFailureKind.TRANSIENT_LAUNCH

    oom = _raised_explicit(
        "CUDA error: unspecified launch failure", "CUDA error: out of memory"
    )
    assert classify_gpu_failure(oom) is GpuFailureKind.OUT_OF_MEMORY
    assert not is_transient_launch_failure(oom)

    assertion = _raised_explicit(
        "HIP error: unspecified launch failure", "CUDA error: device-side assert triggered"
    )
    assert classify_gpu_failure(assertion) is GpuFailureKind.CONTEXT_CORRUPTION

    model = _raised_explicit(
        "CUDA error: unspecified launch failure", "invalid tokenizer config"
    )
    assert classify_gpu_failure(model) is GpuFailureKind.NOT_GPU


def test_explicit_cause_is_preferred_over_implicit_context():
    try:
        try:
            raise RuntimeError("CUDA error: unspecified launch failure")
        except RuntimeError:
            outer = RuntimeError("ordinary wrapper")
            outer.__cause__ = RuntimeError("CUDA error: out of memory")
            raise outer
    except RuntimeError as raised:
        assert raised.__context__ is not raised.__cause__
        assert classify_gpu_failure(raised) is GpuFailureKind.OUT_OF_MEMORY


def test_suppressed_context_is_not_a_classification_input():
    try:
        try:
            raise RuntimeError("CUDA error: unspecified launch failure")
        except RuntimeError:
            try:
                raise RuntimeError("unrelated wrapper") from None
            except RuntimeError as outer:
                assert outer.__suppress_context__ is True
                assert outer.__cause__ is None
                assert classify_gpu_failure(outer) is GpuFailureKind.NOT_GPU
    except AssertionError:
        raise


def test_terminal_non_gpu_error_stops_a_walk_even_if_it_has_a_gpu_cause():
    outer = ValueError("bad tokenizer input")
    outer.__cause__ = RuntimeError("CUDA error: unspecified launch failure")
    assert classify_gpu_failure(outer) is GpuFailureKind.NOT_GPU


def test_explicit_execution_wrapper_refines_to_transient_cause():
    outer = RuntimeError("GPU worker aborted")
    outer.__cause__ = RuntimeError("HIP error: unspecified launch failure")
    assert classify_gpu_failure(outer) is GpuFailureKind.TRANSIENT_LAUNCH


def test_a_cycle_cannot_grant_retry_and_does_not_loop():
    transient = RuntimeError("CUDA error: unspecified launch failure")
    transient.__cause__ = transient
    assert classify_gpu_failure(transient) is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert not is_transient_launch_failure(transient)
    assert not gpu_failure_policy(transient).gpu_retry

    unknown = RuntimeError("ordinary wrapper")
    unknown.__cause__ = unknown
    assert classify_gpu_failure(unknown) is GpuFailureKind.NOT_GPU


def test_exception_chain_depth_is_bounded_and_truncation_is_conservative():
    # The nearest diagnostic is transient, but unverified deeper causes mean
    # retry is denied conservatively.
    head = RuntimeError("CUDA error: unspecified launch failure")
    tail = RuntimeError("ordinary wrapper")
    for _ in range(39):
        wrapper = RuntimeError("ordinary wrapper")
        wrapper.__cause__ = tail
        tail = wrapper
    head.__cause__ = tail
    assert classify_gpu_failure(head) is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert not is_transient_launch_failure(head)

    # A transient diagnostic beyond the bound is not observed.  The bounded
    # unknown chain defaults to NOT_GPU, never a retry.
    head = RuntimeError("CUDA error: unspecified launch failure")
    for _ in range(40):
        wrapper = RuntimeError("ordinary wrapper")
        wrapper.__cause__ = head
        head = wrapper
    assert classify_gpu_failure(head) is GpuFailureKind.NOT_GPU

    # A terminal OOM just beyond the traversal bound is likewise not guessed.
    head = RuntimeError("CUDA error: out of memory")
    for _ in range(40):
        wrapper = RuntimeError("ordinary wrapper")
        wrapper.__cause__ = head
        head = wrapper
    assert classify_gpu_failure(head) is GpuFailureKind.NOT_GPU


# ---------------------------------------------------------------------------
# P1-03 / P1-07C: converged ROCm decision and managed probe admission


@pytest.mark.parametrize(
    ("error", "expected_kind", "product_type", "quarantine"),
    [
        (
            RuntimeError("HIP error: unspecified launch failure"),
            GpuFailureKind.TRANSIENT_LAUNCH,
            "GpuLaunchFailure",
            True,
        ),
        (
            GpuLaunchFailure("ROCm 设备 cuda:0 推理失败：已包装的启动失败"),
            GpuFailureKind.TRANSIENT_LAUNCH,
            "GpuLaunchFailure",
            True,
        ),
        (
            RuntimeError("CUDA error: out of memory"),
            GpuFailureKind.OUT_OF_MEMORY,
            "GpuExecutionFailure",
            False,
        ),
        (
            RuntimeError("HIP error: an illegal memory access was encountered"),
            GpuFailureKind.CONTEXT_CORRUPTION,
            "GpuExecutionFailure",
            True,
        ),
        (
            RuntimeError("HIP error: invalid device function"),
            GpuFailureKind.GPU_INCOMPATIBLE,
            "GpuExecutionFailure",
            False,
        ),
        (
            RuntimeError("GPU worker terminated while running the model"),
            GpuFailureKind.GPU_EXECUTION_FAILURE,
            "GpuExecutionFailure",
            True,
        ),
        # The exact transaction-boundary violations raised by the backend
        # are ordinary GpuInferenceError wrappers, not transient messages.
        (
            gpu.GpuInferenceError(
                "logits 张量位于 cpu，不在所选 ROCm 设备 cuda:0 上"
            ),
            GpuFailureKind.GPU_EXECUTION_FAILURE,
            "GpuExecutionFailure",
            True,
        ),
        (
            gpu.GpuInferenceError(
                "模型参数/缓冲区实际位于 cpu，与所选 ROCm 设备 cuda:0 不符"
            ),
            GpuFailureKind.GPU_EXECUTION_FAILURE,
            "GpuExecutionFailure",
            True,
        ),
    ],
)
def test_rocm_runtime_decision_consumes_policy_and_marks_runtime_breaker(
    error, expected_kind, product_type, quarantine
):
    before_args = error.args
    decision = classify_rocm_runtime_failure(error)

    assert isinstance(decision, RocmRuntimeFailureDecision)
    assert decision.original is error
    assert error.args == before_args
    assert decision.kind is expected_kind
    assert decision.policy == gpu_failure_policy(error)
    assert decision.is_rocm_recoverable is True
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is True
    assert decision.product_error_type == product_type
    assert gpu_failure_policy(error).cpu_fallback_allowed is True
    assert gpu_failure_policy(error).notification_required is True
    # OOM and incompatibility do not prove context poisoning, but every real
    # runtime failure still forbids reusing this process's GPU objects.
    assert decision.policy.quarantine is quarantine


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("invalid tokenizer config"),
        RuntimeError("invalid tokenizer config\nHIP error: unspecified launch failure"),
        RuntimeError("CUDA error: unspecified launch failure\nbad model config"),
        GpuConfigurationError("rocm:0 是不受支持的新设备配置"),
        ValueError("bad tokenizer config"),
        FileNotFoundError("model.safetensors"),
        KeyboardInterrupt("CUDA error: unspecified launch failure"),
    ],
)
def test_rocm_runtime_decision_never_swallows_non_gpu_errors(error):
    decision = classify_rocm_runtime_failure(error)
    assert decision.original is error
    assert decision.kind is GpuFailureKind.NOT_GPU
    assert decision.policy == GpuFailurePolicy(False, False, False, False)
    assert decision.is_rocm_recoverable is False
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None


def test_rocm_runtime_decision_prefers_deterministic_cause_over_typed_launch():
    oom = RuntimeError("CUDA error: out of memory")
    wrapper = GpuLaunchFailure("ROCm 设备 cuda:0 推理失败")
    wrapper.__cause__ = oom
    decision = classify_rocm_runtime_failure(wrapper)
    assert decision.kind is GpuFailureKind.OUT_OF_MEMORY
    assert decision.product_error_type == "GpuExecutionFailure"
    assert decision.policy.quarantine is False
    assert decision.must_trip_breaker is True

    bad = RuntimeError("invalid tokenizer config")
    wrapper.__cause__ = bad
    decision = classify_rocm_runtime_failure(wrapper)
    assert decision.kind is GpuFailureKind.NOT_GPU
    assert decision.is_rocm_recoverable is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None


def test_typed_launch_failure_with_its_own_deterministic_message_fails_closed():
    oom_shaped = GpuLaunchFailure("ROCm wrapper: CUDA error: out of memory")
    assert classify_gpu_failure(oom_shaped) is GpuFailureKind.OUT_OF_MEMORY
    assert is_transient_launch_failure(oom_shaped) is False

    config_shaped = GpuLaunchFailure("ROCm wrapper: invalid tokenizer config")
    assert classify_gpu_failure(config_shaped) is GpuFailureKind.NOT_GPU
    assert is_transient_launch_failure(config_shaped) is False


def test_pure_auto_probe_decision_notifies_and_falls_back_without_a_selected_context():
    error = GpuDeviceSelectionFailure(
        "ROCm 自动探测未找到可运行显卡", stage="launch_probe", attempted=(0,)
    )
    decision = classify_rocm_runtime_failure(error)
    assert decision.original is error
    assert decision.kind is GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    assert decision.policy == GpuFailurePolicy(False, True, True, True)
    assert decision.is_rocm_recoverable is True
    assert decision.is_rocm_probe_failure is True
    assert decision.must_trip_breaker is False
    assert decision.product_error_type == "GpuDeviceSelectionFailure"

    # If the same typed exception surfaced only after entering GPU work, the
    # backend may already hold GPU objects: it is no longer a pure probe.
    inside = classify_rocm_runtime_failure(error, in_gpu_operation=True)
    assert inside.original is error
    assert inside.is_rocm_recoverable is True
    assert inside.is_rocm_probe_failure is False
    assert inside.must_trip_breaker is True
    assert inside.product_error_type == "GpuExecutionFailure"


def _managed_probe_setup(monkeypatch):
    from kara_align.align.backends import rocm_process

    monkeypatch.setattr(gpu, "_runs", {})
    return rocm_process


def test_managed_probe_uses_admission_api_and_caches_only_a_card_result(monkeypatch):
    rocm_process = _managed_probe_setup(monkeypatch)
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append((list(argv), timeout_s, kwargs))
        return SimpleNamespace(returncode=0 if argv[-1] == "0" else 3)

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    assert gpu._card_runs(0) is True
    assert gpu._card_runs(1) is False
    # A cached card result is not re-probed.
    assert gpu._card_runs(0) is True
    assert len(calls) == 2
    argv, timeout_s, _ = calls[0]
    assert argv == [gpu.sys.executable, "-c", gpu._PROBE, "0"]
    assert timeout_s == 120.0


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired(["probe"], 120.0),
        OSError("probe executable missing"),
    ],
)
def test_confirmed_timeout_and_launch_oserror_are_false_card_results(monkeypatch, failure):
    rocm_process = _managed_probe_setup(monkeypatch)
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append(timeout_s)
        raise failure

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    assert gpu._card_runs(0) is False
    assert gpu._card_runs(0) is False
    assert calls == [120.0]


def test_unconfirmed_cleanup_probe_error_propagates_and_is_not_cached(monkeypatch):
    rocm_process = _managed_probe_setup(monkeypatch)
    failure = rocm_process.WorkerSpawnCleanupError(RuntimeError("spawn failed"))
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append(argv[-1])
        if len(calls) == 1:
            raise failure
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    with pytest.raises(rocm_process.WorkerSpawnCleanupError) as caught:
        gpu._card_runs(0)
    assert caught.value is failure
    assert gpu._runs == {}
    assert gpu._card_runs(0) is True
    assert calls == ["0", "0"]


def test_admission_blocked_probe_is_never_bypassed_for_another_card(monkeypatch):
    rocm_process = _managed_probe_setup(monkeypatch)
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ]
    )
    blocked = rocm_process.WorkerAdmissionBlocked({1234: "cleanup not confirmed"})
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append(argv[-1])
        raise blocked

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    with pytest.raises(rocm_process.WorkerAdmissionBlocked) as caught:
        resolve_torch_device(torch, "auto")
    assert caught.value is blocked
    assert calls == ["0"]
    assert gpu._runs == {}
    assert state.property_calls == [0, 1]


@pytest.mark.parametrize("stage", ["create", "assign", "resume"])
def test_windows_job_unavailable_probe_error_propagates_uncached_at_every_stage(
    monkeypatch, stage
):
    rocm_process = _managed_probe_setup(monkeypatch)
    failure = rocm_process.WorkerJobUnavailable(
        "Windows Job Object 不可用，拒绝启动 worker", stage=stage
    )
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append(argv[-1])
        if len(calls) == 1:
            raise failure
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    with pytest.raises(rocm_process.WorkerJobUnavailable) as caught:
        gpu._card_runs(0)
    assert caught.value is failure
    assert failure.reason_code == "windows_job_unavailable"
    assert gpu._runs == {}
    assert gpu._card_runs(0) is True
    assert calls == ["0", "0"]


def test_windows_job_unavailable_probe_failure_aborts_before_another_card(monkeypatch):
    rocm_process = _managed_probe_setup(monkeypatch)
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ]
    )
    failure = rocm_process.WorkerJobUnavailable(
        "Windows Job Object 不可用，拒绝启动 worker", stage="create"
    )
    calls = []

    def run_managed_process(argv, *, timeout_s, **kwargs):
        calls.append(argv[-1])
        raise failure

    monkeypatch.setattr(rocm_process, "run_managed_process", run_managed_process)
    with pytest.raises(rocm_process.WorkerJobUnavailable) as caught:
        resolve_torch_device(torch, "auto")
    assert caught.value is failure
    assert not isinstance(caught.value, GpuDeviceSelectionFailure)
    assert calls == ["0"]
    assert gpu._runs == {}
    assert state.property_calls == [0, 1]


@pytest.mark.parametrize("kind", ["job_unavailable", "spawn_cleanup", "admission_blocked"])
@pytest.mark.parametrize("in_gpu_operation", [False, True])
def test_managed_worker_infrastructure_failures_never_get_gpu_policy(
    kind, in_gpu_operation
):
    from kara_align.align.backends import rocm_process

    failures = {
        "job_unavailable": rocm_process.WorkerJobUnavailable(
            "Windows Job Object 不可用：CUDA error: out of memory", stage="create"
        ),
        "spawn_cleanup": rocm_process.WorkerSpawnCleanupError(
            RuntimeError("HIP error: out of memory")
        ),
        "admission_blocked": rocm_process.WorkerAdmissionBlocked(
            {4321: "HIP error: unspecified launch failure; CUDA error: out of memory"}
        ),
    }
    failure = failures[kind]
    policy = GpuFailurePolicy(False, False, False, False)

    assert gpu._is_managed_worker_failure(failure) is True
    assert classify_gpu_failure(failure) is GpuFailureKind.NOT_GPU
    assert is_transient_launch_failure(failure) is False
    assert gpu_failure_policy(failure) == policy

    wrapped = GpuLaunchFailure("HIP error: unspecified launch failure")
    wrapped.__cause__ = failure
    assert classify_gpu_failure(wrapped) is GpuFailureKind.NOT_GPU

    decision = classify_rocm_runtime_failure(failure, in_gpu_operation=in_gpu_operation)
    assert decision.original is failure
    assert decision.kind is GpuFailureKind.NOT_GPU
    assert decision.policy == policy
    assert decision.is_rocm_recoverable is False
    assert decision.is_rocm_probe_failure is False
    assert decision.must_trip_breaker is False
    assert decision.product_error_type is None


@pytest.mark.parametrize(
    "bad_props",
    [
        SimpleNamespace(is_integrated=False, total_memory="24 GiB"),
        SimpleNamespace(is_integrated=False, total_memory=24.0),
        SimpleNamespace(is_integrated=False, total_memory=True),
        SimpleNamespace(is_integrated=False, total_memory=-1),
        SimpleNamespace(is_integrated=False),
        SimpleNamespace(is_integrated=False, total_memory=None),
    ],
)
def test_malformed_card_properties_are_observation_failures_not_raw_errors(
    runs, bad_props, monkeypatch
):
    monkeypatch.setattr(gpu, "_runs", {})
    torch, state = _resolution_fixture(
        [("bad card", False, 24), ("working card", False, 8)]
    )
    good = torch.cuda.get_device_properties(1)
    torch.cuda.get_device_properties = lambda index: bad_props if index == 0 else good
    runs.ok = {1}

    assert resolve_torch_device(torch, "auto") == "cuda:1"
    assert runs.tried == [1]

    torch.cuda.get_device_properties = lambda index: bad_props
    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch, "auto")
    assert caught.value.stage == "device_properties"
    assert caught.value.attempted == (0, 1)
    assert isinstance(caught.value.__cause__, Exception)


def test_property_getter_exception_is_a_managed_selection_failure(runs, monkeypatch):
    monkeypatch.setattr(gpu, "_runs", {})
    class BrokenProps:
        @property
        def is_integrated(self):
            raise RuntimeError("HIP initialization error in properties")

        total_memory = 24 << 30

    torch, state = _resolution_fixture(
        [("bad card", False, 24), ("working card", False, 8)]
    )
    good = torch.cuda.get_device_properties(1)
    torch.cuda.get_device_properties = lambda index: BrokenProps() if index == 0 else good
    assert resolve_torch_device(torch, "auto") == "cuda:1"
    assert runs.tried == [1]

    torch.cuda.get_device_properties = lambda index: BrokenProps()
    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch, "auto")
    assert caught.value.stage == "device_properties"
    assert "HIP initialization error in properties" in str(caught.value)


def test_selection_failure_preserves_deterministic_kind_from_nested_cause():
    inner = RuntimeError("HIP error: out of memory")
    outer = RuntimeError("HIP initialization error")
    outer.__cause__ = inner
    torch, state = _resolution_fixture(
        [("AMD Radeon RX 7900 XTX", False, 24)], availability_error=outer,
    )

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch, "auto")
    error = caught.value
    assert error.stage == "availability"
    assert error.__cause__ is outer
    assert error.cause_kind is GpuFailureKind.OUT_OF_MEMORY
    assert classify_rocm_runtime_failure(error).is_rocm_probe_failure is True
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 0


# ---------------------------------------------------------------------------
# P1-07: explicit probed index, legacy cuda_device spelling, pure normalizer


def _torch_fixture(devices, hip="7.16.26385", cuda=None, current=0):
    """Fake torch whose bare ``cuda`` resolves through ``current_device()``."""
    props = [
        SimpleNamespace(name=name, is_integrated=integrated, total_memory=gb << 30)
        for name, integrated, gb in devices
    ]
    state = SimpleNamespace(current=current, current_device_calls=[], device_requests=[])

    def make_device(spec):
        state.device_requests.append(spec)
        if ":" in spec:
            kind, raw = spec.split(":", 1)
            return SimpleNamespace(type=kind, index=int(raw))
        return SimpleNamespace(type=spec, index=None)

    def at_index(dev):
        if isinstance(dev, int):
            return dev
        index = getattr(dev, "index", None)
        return state.current if index is None else index

    def current_device():
        state.current_device_calls.append(state.current)
        return state.current

    torch = SimpleNamespace(
        version=SimpleNamespace(hip=hip, cuda=cuda),
        device=make_device,
        cuda=SimpleNamespace(
            device_count=lambda: len(props),
            current_device=current_device,
            get_device_properties=lambda dev: props[at_index(dev)],
            get_device_name=lambda dev: props[at_index(dev)].name,
        ),
    )
    return torch, state


@pytest.fixture
def runs(monkeypatch):
    state = SimpleNamespace(ok=None, tried=[])

    def card_runs(index):
        state.tried.append(index)
        return state.ok is None or index in state.ok

    monkeypatch.setattr(gpu, "_card_runs", card_runs)
    return state


def test_probed_rocm_index_zero_stays_explicit_when_current_device_would_disagree(runs):
    torch, state = _torch_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ],
        current=1,
    )
    runs.ok = {0}

    assert probed_cuda_device(torch) == "cuda:0"
    assert runs.tried == [0]
    assert state.current_device_calls == []

    # Keep the public compatibility spelling for existing callers.
    assert gpu.cuda_device(torch) == "cuda"

    # The description must name the probed card, not current_device() == 1.
    state.device_requests.clear()
    assert gpu.describe(torch) == "ROCm (HIP 7.16.26385) · AMD Radeon RX 7900 XTX"
    assert state.device_requests == ["cuda:0"]
    assert state.current_device_calls == []


def test_probed_rocm_index_zero_is_explicit_for_a_single_card_run(runs):
    torch, state = _torch_fixture([("AMD Radeon 780M", True, 8)], current=0)
    assert probed_cuda_device(torch) == "cuda:0"
    assert gpu.cuda_device(torch) == "cuda"
    assert gpu.describe(torch) == "ROCm (HIP 7.16.26385) · AMD Radeon 780M"
    assert state.current_device_calls == []


def test_nonzero_and_none_probed_selections_keep_their_meaning(runs):
    torch, _ = _torch_fixture(
        [("AMD Radeon RX 7600", False, 8), ("AMD Radeon RX 7900 XTX", False, 24)]
    )
    assert probed_cuda_device(torch) == "cuda:1"
    assert gpu.cuda_device(torch) == "cuda:1"

    runs.ok = set()
    assert probed_cuda_device(torch) is None
    assert gpu.cuda_device(torch) is None
    assert "使用 CPU" in gpu.describe(torch)


def test_non_rocm_cuda_keeps_its_bare_default_without_probing(runs):
    torch, state = _torch_fixture(
        [("NVIDIA GeForce RTX 3060", False, 12), ("NVIDIA GeForce RTX 4090", False, 24)],
        hip=None,
        cuda="12.8",
        current=1,
    )
    assert probed_cuda_device(torch) == "cuda"
    assert gpu.cuda_device(torch) == "cuda"
    assert gpu.describe(torch) == "CUDA 12.8 · NVIDIA GeForce RTX 4090"
    assert runs.tried == []
    assert all(":" not in request for request in state.device_requests)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("cuda:0", "cuda:0"),
        ("cuda:1", "cuda:1"),
        ("cuda:42", "cuda:42"),
        ("cuda:000", "cuda:0"),
        ("cuda:0007", "cuda:7"),
        ("cuda:9223372036854775807", "cuda:9223372036854775807"),
    ],
)
def test_normalize_preserves_an_explicit_cuda_index(value, expected):
    assert normalize_cuda_device(value) == expected
    assert normalize_cuda_device(value, allow_bare=True) == expected


def test_normalize_bare_cuda_is_only_allowed_for_an_explicit_original_request():
    with pytest.raises(GpuConfigurationError, match="cuda:N"):
        normalize_cuda_device("cuda")
    assert normalize_cuda_device("cuda", allow_bare=True) == "cuda:0"


@pytest.mark.parametrize(
    "value",
    [
        "CUDA:1",
        "Cuda:1",
        " cuda:1",
        "cuda:1 ",
        "cuda: 1",
        "cuda:-1",
        "cuda:+1",
        "cuda:",
        "cuda:1.0",
        "cuda:1\n",
        "cuda:１２",
        "cuda:0x1",
        "cuda:9223372036854775808",
        "cuda:999999999999999999999999",
        "cpu",
        "mps",
        "auto",
        "",
        None,
        1,
        ["cuda:0"],
    ],
)
def test_normalize_rejects_malformed_and_non_cuda_values(value):
    with pytest.raises(GpuConfigurationError):
        normalize_cuda_device(value)


@pytest.mark.parametrize("alias", ["rocm", "rocm:0", "rocm:1", "ROCM", "ROCm:2", " rocm:3 "])
def test_rocm_aliases_are_explicit_configuration_errors(alias):
    with pytest.raises(GpuConfigurationError, match="ROCm 设备别名"):
        normalize_cuda_device(alias)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (SimpleNamespace(type="cuda", index=0), "cuda:0"),
        (SimpleNamespace(type="cuda", index=12), "cuda:12"),
        (SimpleNamespace(type="cuda", index=(1 << 63) - 1), "cuda:9223372036854775807"),
    ],
)
def test_normalize_reads_pure_torch_device_attributes_and_keeps_index(value, expected):
    assert normalize_cuda_device(value) == expected
    assert normalize_cuda_device(value, allow_bare=True) == expected


def test_normalize_bare_device_object_follows_the_same_rule():
    bare = SimpleNamespace(type="cuda", index=None)
    with pytest.raises(GpuConfigurationError):
        normalize_cuda_device(bare)
    assert normalize_cuda_device(bare, allow_bare=True) == "cuda:0"


@pytest.mark.parametrize(
    "value",
    [
        SimpleNamespace(type="cuda", index=-1),
        SimpleNamespace(type="cuda", index=True),
        SimpleNamespace(type="cuda", index=False),
        SimpleNamespace(type="cuda", index=1.0),
        SimpleNamespace(type="cuda", index="1"),
        SimpleNamespace(type="cuda", index=1 << 63),
        SimpleNamespace(type="cpu", index=None),
        SimpleNamespace(type="mps", index=0),
        SimpleNamespace(type=None, index=0),
        object(),
    ],
)
def test_normalize_rejects_bad_device_objects(value):
    with pytest.raises(GpuConfigurationError):
        normalize_cuda_device(value)


@pytest.mark.parametrize(
    "value",
    [
        SimpleNamespace(type="rocm", index=0),
        SimpleNamespace(type="ROCm", index=None),
        SimpleNamespace(type="rocm:1", index=0),
    ],
)
def test_normalize_rejects_rocm_typed_aliases_as_configuration_errors(value):
    with pytest.raises(GpuConfigurationError, match="ROCm 设备别名"):
        normalize_cuda_device(value)


def test_normalize_wraps_broken_device_metadata_as_configuration_error():
    class BrokenDevice:
        @property
        def type(self):
            raise RuntimeError("broken device descriptor")

    with pytest.raises(GpuConfigurationError, match="无法读取"):
        normalize_cuda_device(BrokenDevice())


def test_configuration_error_is_an_ordinary_not_gpu_failure():
    err = GpuConfigurationError("rocm:1")
    assert isinstance(err, ValueError)
    assert classify_gpu_failure(err) is GpuFailureKind.NOT_GPU
    assert gpu_failure_policy(err) == GpuFailurePolicy(False, False, False, False)


# ---------------------------------------------------------------------------
# ROCm auto resolution: probe/availability failure is not "no GPU -> CPU"


def _resolution_fixture(
    devices,
    *,
    hip="7.16.26385",
    cuda=None,
    available=True,
    availability_error=None,
    count=None,
    count_error=None,
    property_errors=None,
    mps_available=False,
):
    props = [
        SimpleNamespace(name=name, is_integrated=integrated, total_memory=gb << 30)
        for name, integrated, gb in devices
    ]
    state = SimpleNamespace(
        availability_calls=0,
        count_calls=0,
        property_calls=[],
        mps_calls=0,
    )

    def is_available():
        state.availability_calls += 1
        if availability_error is not None:
            raise availability_error
        return available

    def device_count():
        state.count_calls += 1
        if count_error is not None:
            raise count_error
        return len(props) if count is None else count

    def get_device_properties(index):
        state.property_calls.append(index)
        if property_errors is not None and index in property_errors:
            raise property_errors[index]
        return props[index]

    def forbidden_current_device():
        raise AssertionError("auto resolution must not consult current_device()")

    def mps_is_available():
        state.mps_calls += 1
        return mps_available

    torch = SimpleNamespace(
        version=SimpleNamespace(hip=hip, cuda=cuda),
        cuda=SimpleNamespace(
            is_available=is_available,
            device_count=device_count,
            get_device_properties=get_device_properties,
            current_device=forbidden_current_device,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=mps_is_available)),
    )
    return torch, state


def test_rocm_auto_failed_probe_raises_instead_of_silently_returning_cpu(runs):
    torch, state = _resolution_fixture([("AMD Radeon RX 7900 XTX", False, 24)])
    runs.ok = set()

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch, "auto")

    err = caught.value
    assert err.stage == "launch_probe"
    assert err.cause_kind is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert err.attempted == (0,)
    assert "没有找到可运行" in str(err)
    assert err.__cause__ is None
    assert state.availability_calls == 1
    assert state.count_calls == 1
    assert state.property_calls == [0]
    assert state.mps_calls == 0
    assert runs.tried == [0]

    # The legacy inspection helper keeps its historical None answer; the
    # backend-facing resolver is the API that preserves the failure.
    runs.tried.clear()
    assert probed_cuda_device(torch) is None
    assert gpu.cuda_device(torch) is None
    assert runs.tried == [0, 0]


def test_rocm_auto_probe_exception_is_a_selection_failure_not_cpu(monkeypatch):
    torch, state = _resolution_fixture([("AMD Radeon RX 7900 XTX", False, 24)])
    probe_error = OSError("probe could not start")
    calls = []

    def failed_probe(index):
        calls.append(index)
        raise probe_error

    monkeypatch.setattr(gpu, "_card_runs", failed_probe)
    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "launch_probe"
    assert err.cause_kind is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert err.attempted == (0,)
    assert "OSError" in str(err)
    assert "probe could not start" in str(err)
    assert calls == [0]
    assert state.mps_calls == 0


@pytest.mark.parametrize(
    ("observation_error", "expected_cause_kind"),
    [
        (RuntimeError("HIP initialization error"), GpuFailureKind.GPU_EXECUTION_FAILURE),
        # A transient phrase in an availability query is not proof that a
        # selected GPU launch may be retried: there is no selected GPU.
        (
            RuntimeError("HIP error: unspecified launch failure"),
            GpuFailureKind.GPU_EXECUTION_FAILURE,
        ),
        (OSError("driver probe failed"), GpuFailureKind.GPU_EXECUTION_FAILURE),
        (RuntimeError("CUDA error: out of memory"), GpuFailureKind.OUT_OF_MEMORY),
        (RuntimeError("HIP error: invalid argument"), GpuFailureKind.GPU_INCOMPATIBLE),
    ],
)
def test_rocm_availability_errors_preserve_stage_cause_and_policy(
    runs, observation_error, expected_cause_kind
):
    torch, state = _resolution_fixture(
        [("AMD Radeon RX 7900 XTX", False, 24)],
        availability_error=observation_error,
    )

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "availability"
    assert err.attempted == ()
    assert err.cause_kind is expected_cause_kind
    assert err.__cause__ is observation_error
    assert observed_kind(err) == GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    assert gpu_failure_policy(err) == GpuFailurePolicy(False, True, True, True)
    assert state.availability_calls == 1
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 0
    assert runs.tried == []


def observed_kind(exc):
    """Indirection keeps the policy/classification assertions readable."""
    return classify_gpu_failure(exc)


@pytest.mark.parametrize("bad_count", [0, -1, True, False, 1.5, "2"])
def test_rocm_auto_invalid_device_count_is_a_selection_failure(runs, bad_count):
    torch, state = _resolution_fixture(
        [("AMD Radeon RX 7900 XTX", False, 24)], count=bad_count
    )

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "device_count"
    assert err.attempted == ()
    assert err.cause_kind is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert err.__cause__ is None
    assert state.count_calls == 1
    assert state.property_calls == []
    assert state.mps_calls == 0
    assert runs.tried == []


def test_rocm_auto_device_count_exception_is_wrapped_with_cause(runs):
    count_error = RuntimeError("HIP initialization error")
    torch, state = _resolution_fixture(
        [("AMD Radeon RX 7900 XTX", False, 24)], count_error=count_error
    )

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "device_count"
    assert err.attempted == ()
    assert err.cause_kind is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert err.__cause__ is count_error
    assert state.property_calls == []
    assert state.mps_calls == 0
    assert runs.tried == []


def test_rocm_auto_all_property_queries_failing_is_not_cpu_fallback_selection(runs):
    first_error = RuntimeError("HIP initialization error on cuda:0")
    second_error = RuntimeError("HIP error: invalid argument on cuda:1")
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ],
        property_errors={0: first_error, 1: second_error},
    )

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "device_properties"
    assert err.attempted == (0, 1)
    # cuda:1 carries an explicit strong HIP runtime diagnostic: the parent
    # stops there and quarantines this PID instead of reporting cuda:0's weak
    # property failure as the aggregate outcome.
    assert err.cause_kind is GpuFailureKind.GPU_INCOMPATIBLE
    assert err.__cause__ is second_error
    assert "强运行时故障" in str(err)
    assert "已停止后续 HIP 查询" in str(err)
    assert "HIP error: invalid argument on cuda:1" in str(err)
    assert state.property_calls == [0, 1]
    assert state.mps_calls == 0
    assert runs.tried == []


@pytest.mark.parametrize("requested", ["auto", "AUTO", ""])
def test_rocm_auto_returns_the_explicit_probed_index_zero(runs, requested):
    torch, state = _resolution_fixture([("AMD Radeon 780M", True, 8)], available=True)
    runs.ok = None

    assert resolve_torch_device(torch, requested) == "cuda:0"
    assert state.count_calls == 1
    assert state.property_calls == [0]
    assert state.mps_calls == 0
    assert runs.tried == [0]


def test_rocm_auto_one_bad_property_does_not_hide_another_working_card(runs):
    property_error = RuntimeError("HIP initialization error on cuda:0")
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ],
        property_errors={0: property_error},
    )
    runs.ok = {1}

    assert resolve_torch_device(torch) == "cuda:1"
    assert state.property_calls == [0, 1]
    assert state.mps_calls == 0
    assert runs.tried == [1]


def test_rocm_auto_failed_preferred_probe_still_selects_a_lower_ranked_working_card(runs):
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ]
    )
    runs.ok = {1}

    assert resolve_torch_device(torch) == "cuda:1"
    assert state.property_calls == [0, 1]
    assert state.mps_calls == 0
    assert runs.tried == [0, 1]


def test_rocm_auto_probe_exception_does_not_hide_another_working_card(monkeypatch):
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ]
    )
    calls = []

    def probe(index):
        calls.append(index)
        if index == 0:
            raise OSError("preferred card probe could not start")
        return True

    monkeypatch.setattr(gpu, "_card_runs", probe)
    assert resolve_torch_device(torch) == "cuda:1"
    assert calls == [0, 1]
    assert state.property_calls == [0, 1]
    assert state.mps_calls == 0


def test_rocm_auto_partial_property_failure_reports_all_attempted_cards(runs):
    property_error = RuntimeError("HIP initialization error on cuda:0")
    torch, state = _resolution_fixture(
        [
            ("AMD Radeon RX 7900 XTX", False, 24),
            ("AMD Radeon RX 7600", False, 8),
        ],
        property_errors={0: property_error},
    )
    runs.ok = set()

    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        resolve_torch_device(torch)

    err = caught.value
    assert err.stage == "launch_probe"
    assert err.attempted == (0, 1)
    assert err.cause_kind is GpuFailureKind.GPU_EXECUTION_FAILURE
    assert "另有 1 张卡属性读取失败" in str(err)
    assert "已探测 [1]" in str(err)
    assert state.property_calls == [0, 1]
    assert runs.tried == [1]


@pytest.mark.parametrize(("mps_available", "expected"), [(False, "cpu"), (True, "mps")])
def test_rocm_auto_unavailable_cuda_uses_normal_cpu_or_mps_route(
    runs, mps_available, expected
):
    torch, state = _resolution_fixture(
        [("AMD Radeon RX 7900 XTX", False, 24)],
        available=False,
        mps_available=mps_available,
    )

    assert resolve_torch_device(torch) == expected
    assert state.availability_calls == 1
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 1
    assert runs.tried == []


def test_non_rocm_cuda_auto_keeps_legacy_bare_cuda_without_rocm_probe(runs):
    torch, state = _resolution_fixture(
        [
            ("NVIDIA GeForce RTX 3060", False, 12),
            ("NVIDIA GeForce RTX 4090", False, 24),
        ],
        hip=None,
        cuda="12.8",
        available=True,
    )

    assert resolve_torch_device(torch) == "cuda"
    assert state.availability_calls == 1
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 0
    assert runs.tried == []


def test_non_rocm_availability_exception_propagates_without_rocm_classification(runs):
    observation_error = RuntimeError("CUDA initialization error")
    torch, state = _resolution_fixture(
        [("NVIDIA GeForce RTX 4090", False, 24)],
        hip=None,
        cuda="12.8",
        availability_error=observation_error,
    )

    with pytest.raises(RuntimeError) as caught:
        resolve_torch_device(torch)

    assert caught.value is observation_error
    assert not isinstance(caught.value, GpuDeviceSelectionFailure)
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 0
    assert runs.tried == []


@pytest.mark.parametrize(("mps_available", "expected"), [(False, "cpu"), (True, "mps")])
def test_non_rocm_unavailable_cuda_uses_normal_cpu_or_mps_route(
    runs, mps_available, expected
):
    torch, state = _resolution_fixture(
        [("NVIDIA GeForce RTX 4090", False, 24)],
        hip=None,
        cuda="12.8",
        available=False,
        mps_available=mps_available,
    )

    assert resolve_torch_device(torch) == expected
    assert state.count_calls == 0
    assert state.property_calls == []
    assert state.mps_calls == 1
    assert runs.tried == []


class _UntouchableTorch:
    def __getattribute__(self, name):
        raise AssertionError(f"explicit configuration consulted torch.{name}")


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("cpu", "cpu"),
        ("mps", "mps"),
        ("cuda", "cuda"),
        ("cuda:0", "cuda:0"),
        ("cuda:7", "cuda:7"),
        ("cuda:0007", "cuda:0007"),
    ],
)
def test_explicit_requests_never_inspect_torch_or_probe(requested, expected):
    assert resolve_torch_device(_UntouchableTorch(), requested) == expected


def test_explicit_requests_are_normalized_once_before_validation():
    assert resolve_torch_device(_UntouchableTorch(), " \tCUDA:0007 \n") == "cuda:0007"
    assert resolve_torch_device(_UntouchableTorch(), " CPU ") == "cpu"


@pytest.mark.parametrize(
    "requested",
    [
        "rocm",
        "rocm:0",
        "ROCm:2",
        "cuda:bad",
        "cuda:-1",
        "cuda:",
        "xpu",
    ],
)
def test_explicit_rocm_alias_or_malformed_cuda_is_still_a_configuration_error(requested):
    with pytest.raises(GpuConfigurationError) as caught:
        resolve_torch_device(_UntouchableTorch(), requested)
    assert not isinstance(caught.value, GpuDeviceSelectionFailure)



@pytest.mark.parametrize("requested", [1, ["cpu"]])
def test_non_string_device_request_is_a_configuration_error_without_torch_access(requested):
    with pytest.raises(GpuConfigurationError):
        resolve_torch_device(_UntouchableTorch(), requested)


def test_device_selection_failure_policy_notifies_and_allows_real_cpu_fallback_only():
    err = GpuDeviceSelectionFailure(
        "ROCm 报告 CUDA 可用，但自动探测没有找到可运行的显卡",
        stage="launch_probe",
        attempted=(0,),
        cause_kind=GpuFailureKind.GPU_EXECUTION_FAILURE,
    )

    assert isinstance(err, RuntimeError)
    assert classify_gpu_failure(err) is GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    assert is_transient_launch_failure(err) is False
    expected = GpuFailurePolicy(False, True, True, True)
    assert gpu_failure_policy(err) == expected
    assert gpu.gpu_retry_allowed(err) is False
    assert gpu.quarantine_gpu_context(err) is True
    assert gpu.cpu_fallback_allowed(err) is True
    assert gpu.user_notification_required(err) is True

    try:
        try:
            raise err
        except GpuDeviceSelectionFailure as inner:
            raise RuntimeError("outer cleanup wrapper") from inner
    except RuntimeError as wrapped:
        assert classify_gpu_failure(wrapped) is GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
        assert gpu_failure_policy(wrapped) == expected


# ---------------------------------------------------------------------------
# Backend integration contracts: metadata preflight and the real fallback boundary


def _fake_rocm_torch():
    """A ROCm torch that never touches a real HIP runtime."""
    return SimpleNamespace(
        version=SimpleNamespace(hip="6.2"),
        backends=SimpleNamespace(mps=None),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda index: SimpleNamespace(
                is_integrated=False, total_memory=16,
            ),
        ),
    )


def _metadata_only_entry():
    # Deliberately has no "model" key/value: this is the metadata plan only.
    return {
        "model": None,
        "sample_rate": 16000,
        "strides": (320,),
        "vocab": {"a": 1, "b": 2, "|": 0},
        "special": {"|"},
    }


def _fresh_backend(*, requested="auto"):
    from kara_align.align.backends import wav2vec2_ctc as wv

    wv._reset_rocm_recovery_state_for_tests()
    return wv.Wav2Vec2CTCBackend(model_id="metadata-fixture", device=requested)


def _patch_probe_failure(monkeypatch, torch):
    """Make only the automatic ROCm runtime probe fail deterministically."""
    from kara_align.align.backends import wav2vec2_ctc as wv

    monkeypatch.setattr(wv, "_import_ml", lambda: (torch, None))
    monkeypatch.setitem(gpu._runs, 0, False)


def test_info_preflight_reuses_metadata_only_entry_and_emissions_starts_fresh_worker(
    monkeypatch,
):
    import numpy as np

    from kara_align.align.backends import rocm_fallback as rf
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    torch = _fake_rocm_torch()
    _patch_probe_failure(monkeypatch, torch)
    backend = _fresh_backend()
    entry = _metadata_only_entry()
    recovery_download_flags = []

    def metadata_only(*, allow_download=False):
        recovery_download_flags.append(allow_download)
        backend._metadata_entry = entry
        return entry

    def forbidden_parent_load(*args, **kwargs):
        raise AssertionError("the parent must not load model weights during preflight/fallback")

    monkeypatch.setattr(backend, "_recovery_metadata", metadata_only)
    monkeypatch.setattr(wv, "load_model", forbidden_parent_load)
    monkeypatch.setattr(backend, "_load_gpu_strict", forbidden_parent_load)
    monkeypatch.setattr(backend, "_emissions_local", forbidden_parent_load)

    fallback_calls = []

    def fake_worker(owner, audio, *, origin_samples, cancel, progress):
        assert owner is backend
        assert owner._metadata_entry is entry
        assert owner._metadata_entry.get("model") is None
        assert owner._entry is None
        assert owner.device is None
        assert not hasattr(owner, "model")
        fallback_calls.append((audio.copy(), origin_samples))
        return SimpleNamespace(
            logp=np.zeros((3, 2), dtype=np.float32),
            sample_rate=16000,
            hop_samples=320,
            origin_samples=origin_samples,
            blank_id=0,
            forward_calls=1,
        )

    monkeypatch.setattr(rf, "run_cpu_fallback_in_fresh_process", fake_worker)
    events = []
    audio = np.zeros(1600, dtype=np.float32)
    try:
        with notice_scope(events.append):
            info = backend.info()
            assert info.extra["device"] == "cpu"
            assert info.sample_rate == 16000
            assert info.frame_hop_samples == 320
            assert backend.sample_rate == 16000
            assert backend.hop_samples == 320
            tokenized = backend.tokenize(["u1"], ["AB"])
            assert tokenized[0].token_ids == [1, 2]
            assert tokenized[0].unknown == []

            # Preflight only reads metadata.  It does not start a fallback or
            # claim that a CPU result has already been produced.
            assert events == []
            assert fallback_calls == []
            assert backend.device is None
            assert backend._metadata_entry is entry
            assert backend._entry is None
            assert backend._cpu_fallback_attempts == 0
            assert recovery_download_flags[0] is True
            assert all(flag is False for flag in recovery_download_flags[1:])
            flags_after_preflight = list(recovery_download_flags)

            first = backend.emissions(audio, origin_samples=1600)
            second = backend.emissions(audio, origin_samples=1600)

        assert first.logp.shape == (3, 2)
        assert second.logp.shape == (3, 2)
        assert len(fallback_calls) == 2
        assert backend.device is None
        assert backend._metadata_entry is entry
        assert backend._metadata_entry.get("model") is None
        assert backend._entry is None
        assert recovery_download_flags == flags_after_preflight
        assert backend._cpu_fallback_attempts == 2
        assert backend._cpu_fallback_segments == 2
        assert backend.notes.count(
            "ROCm 自动设备探测失败；已隔离本次 GPU 尝试，改用独立 CPU 回退进程继续任务"
        ) == 1

        assert [event["state"] for event in events] == [
            "pending", "resolved", "pending", "resolved",
        ]
        first_pending, first_resolved, second_pending, second_resolved = events
        assert len({first_pending["id"], second_pending["id"]}) == 2
        assert first_pending["id"] == first_resolved["id"]
        assert second_pending["id"] == second_resolved["id"]
        assert first_pending["stage"] == "gpu_device_probe"
        assert first_pending["reason"] == "rocm_device_probe_failed"
        assert first_pending["meta"] == {
            "device": "cpu",
            "attempt": 1,
            "completed_segments": 0,
            "probe_stage": "launch_probe",
        }
        assert second_pending["meta"]["attempt"] == 2
        assert second_pending["meta"]["completed_segments"] == 1
        for resolved in (first_resolved, second_resolved):
            assert resolved["state"] == "resolved"
            assert resolved["stage"] == "cpu_completed"
            assert resolved["meta"]["outcome"] == "fallback_succeeded"
            assert resolved["meta"]["cpu_forward_calls"] == 1
        assert first_resolved["meta"]["attempt"] == 1
        assert second_resolved["meta"]["attempt"] == 2
        assert second_resolved["meta"]["completed_segments"] == 2
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


def test_metadata_failure_during_info_is_observational_without_spawn_or_notice(monkeypatch):
    from kara_align.align.backends import rocm_fallback as rf
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    torch = _fake_rocm_torch()
    _patch_probe_failure(monkeypatch, torch)
    spawned = []
    monkeypatch.setattr(
        rf, "spawn_worker",
        lambda *args, **kwargs: spawned.append((args, kwargs)),
    )

    def fail_metadata(self, *, allow_download=False):
        raise wv.GpuInferenceError("metadata fixture unavailable")

    monkeypatch.setattr(wv.Wav2Vec2CTCBackend, "_recovery_metadata", fail_metadata)

    # info() is a read-only preflight.  Even with an active notice scope it
    # propagates the real metadata error without publishing a fallback attempt.
    outside = _fresh_backend()
    with pytest.raises(wv.GpuInferenceError, match="metadata fixture unavailable"):
        outside.info()
    assert outside._entry is None
    assert outside._metadata_entry is None
    assert outside.device is None
    assert outside._cpu_fallback_attempts == 0
    assert outside._cpu_fallback_segments == 0
    assert outside._cpu_fallback_notice_id is None
    assert outside._cpu_fallback_notice_state == "idle"
    assert outside._pending_gpu_failure is not None
    assert outside._pending_gpu_stage == "gpu_device_probe"
    evidence = outside.execution_evidence()
    assert evidence["gpu_recovery_pending"] is True
    assert evidence["cpu_fallback_attempts"] == 0
    assert evidence["cpu_fallback_completed_segments"] == 0
    assert evidence["last_notice_id"] is None
    assert evidence["last_notice_state"] == "idle"
    assert spawned == []

    scoped = _fresh_backend()
    events = []
    try:
        with notice_scope(events.append):
            with pytest.raises(wv.GpuInferenceError, match="metadata fixture unavailable"):
                scoped.info()
        assert events == []
        assert scoped._metadata_entry is None
        assert scoped._entry is None
        assert scoped.device is None
        assert scoped._cpu_fallback_attempts == 0
        assert scoped._cpu_fallback_segments == 0
        assert scoped._cpu_fallback_notice_id is None
        assert scoped._cpu_fallback_notice_state == "idle"
        assert scoped._pending_gpu_failure is not None
        assert scoped._pending_gpu_stage == "gpu_device_probe"
        assert spawned == []
        scoped_evidence = scoped.execution_evidence()
        assert scoped_evidence["gpu_recovery_pending"] is True
        assert scoped_evidence["last_notice_state"] == "idle"
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


def test_emissions_metadata_failure_publishes_pending_then_failed_without_resolved(
    monkeypatch,
):
    import numpy as np

    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    torch = _fake_rocm_torch()
    _patch_probe_failure(monkeypatch, torch)
    backend = _fresh_backend()

    def fail_metadata(allow_download=False):
        raise wv.GpuInferenceError("metadata fixture unavailable")

    monkeypatch.setattr(backend, "_recovery_metadata", fail_metadata)
    events = []
    try:
        with notice_scope(events.append):
            with pytest.raises(wv.GpuInferenceError, match="metadata fixture unavailable"):
                backend.emissions(np.zeros(1600, dtype=np.float32), origin_samples=1600)
        assert [event["state"] for event in events] == ["pending", "failed"]
        assert events[0]["id"] == events[1]["id"]
        assert events[0]["reason"] == "rocm_device_probe_failed"
        assert events[1]["reason"] == "cpu_fallback_failed"
        assert events[1]["stage"] == "cpu_failed"
        assert events[0]["meta"]["attempt"] == 1
        assert events[1]["meta"]["attempt"] == 1
        assert events[0]["meta"]["completed_segments"] == 0
        assert events[1]["meta"]["completed_segments"] == 0
        assert all(event["state"] != "resolved" for event in events)
        assert backend._cpu_fallback_attempts == 1
        assert backend._cpu_fallback_segments == 0
        assert backend._entry is None
        assert backend.device is None
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


@pytest.mark.parametrize(("requested", "expected"), [("cpu", "cpu"), ("mps", "mps")])
def test_explicit_cpu_mps_preflight_never_gets_rocm_probe_fallback_labels(
    monkeypatch, requested, expected,
):
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    # Even a torch build that identifies as ROCm must not turn an explicitly
    # requested CPU/MPS target into an automatic ROCm probe failure.
    monkeypatch.setattr(wv, "_import_ml", lambda: (_fake_rocm_torch(), None))
    monkeypatch.setitem(gpu._runs, 0, False)
    backend = _fresh_backend(requested=requested)
    events = []
    try:
        with notice_scope(events.append):
            info = backend.info()
        assert info.extra["device"] == expected
        assert backend.device == expected
        assert events == []
        assert backend._gpu_selection_failure is None
        assert backend._cpu_fallback_attempts == 0
        assert backend._rocm_retry_only is False
        assert backend.notes == []
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


def test_explicit_cuda_index_preflight_is_not_a_rocm_probe_fallback(monkeypatch):
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    # Explicit cuda:0 must not query availability, properties, or current_device.
    torch = SimpleNamespace(
        version=SimpleNamespace(hip="6.2"),
        backends=SimpleNamespace(mps=None),
    )
    monkeypatch.setattr(wv, "_import_ml", lambda: (torch, None))
    backend = _fresh_backend(requested="cuda:0")
    events = []
    try:
        with notice_scope(events.append):
            info = backend.info()
        assert info.extra["device"] == "cuda:0"
        assert backend.device == "cuda:0"
        assert events == []
        assert backend._gpu_selection_failure is None
        assert backend._cpu_fallback_attempts == 0
        assert backend._rocm_retry_only is False
        assert backend.notes == []
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


def test_explicit_bare_cuda_uses_logical_zero_without_querying_runtime(monkeypatch):
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    queried = []

    def hip_init_failure():
        queried.append("current_device")
        raise RuntimeError("HIP initialization error (explicit cuda fixture)")

    torch = SimpleNamespace(
        version=SimpleNamespace(hip="6.2"),
        backends=SimpleNamespace(mps=None),
        cuda=SimpleNamespace(current_device=hip_init_failure),
    )
    monkeypatch.setattr(wv, "_import_ml", lambda: (torch, None))
    monkeypatch.setitem(gpu._runs, 0, False)
    backend = _fresh_backend(requested="cuda")
    events = []
    try:
        with notice_scope(events.append):
            info = backend.info()
        assert queried == []
        assert info.extra["device"] == "cuda:0"
        assert backend.device == "cuda:0"
        assert not isinstance(backend._gpu_selection_failure, GpuDeviceSelectionFailure)
        assert events == []
        assert backend._cpu_fallback_attempts == 0
        assert backend._rocm_retry_only is False
        assert backend.notes == []
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()


def test_non_rocm_auto_preflight_never_gets_rocm_probe_fallback_labels(monkeypatch):
    from kara_align.align.backends import wav2vec2_ctc as wv
    from kara_align.runtime_notices import notice_scope

    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="12.8"),
        backends=SimpleNamespace(mps=None),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr(wv, "_import_ml", lambda: (torch, None))
    # The non-ROCm branch deliberately delegates to the legacy global resolver.
    monkeypatch.setattr(wv, "resolve_device", lambda requested: "cpu")
    backend = _fresh_backend()
    events = []
    try:
        with notice_scope(events.append):
            info = backend.info()
        assert info.extra["device"] == "cpu"
        assert backend.device == "cpu"
        assert events == []
        assert backend._gpu_selection_failure is None
        assert backend._cpu_fallback_attempts == 0
        assert backend._rocm_retry_only is False
        assert backend.notes == []
    finally:
        gpu._runs.pop(0, None)
        wv._reset_rocm_recovery_state_for_tests()
