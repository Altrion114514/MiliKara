"""Which GPU torch runs on.

NVIDIA (CUDA) and AMD (ROCm) builds of torch both answer through ``torch.cuda``, so ``"cuda"`` is the
device string for either.  On ROCm the first device is not always the right one: Ryzen processors
have an integrated GPU too, which is much slower and is often not covered by the installed torch
(its kernels are built per GPU family, chosen at install).  There the discrete card with the most
memory is used, if this torch runs on it: a card it has no kernels for can end the whole process
(ROCm's BLAS exits instead of raising an error), so each card is first tried in a process of its own.
CUDA keeps torch's own default (the first device, or ``CUDA_VISIBLE_DEVICES``).
"""

from __future__ import annotations

import enum
import operator
import os
import re
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

# a few kernels and a matrix product on cuda:N (argv[1]); exit code 0 when the result is right
_PROBE = ("import sys, torch; x = torch.ones(64, 64, device=torch.device('cuda', int(sys.argv[1])));"
          "sys.exit(float((x @ x).sum()) != 64 ** 3)")
_runs: dict[int, bool] = {}
_runs_lock = threading.Lock()


class _CardProbeFlight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: Optional[bool] = None
        self.error: Optional[BaseException] = None


_probe_inflight: dict[int, _CardProbeFlight] = {}


class GpuInferenceError(RuntimeError):
    """GPU inference failed; only an explicitly policy-approved selection failure may fall back."""


class GpuLaunchFailure(GpuInferenceError):
    """A transient ROCm launch failure that may recover in a brand-new GPU process."""


class GpuConfigurationError(ValueError):
    """An unsupported or malformed device configuration (not a GPU runtime fault)."""


class GpuFailureKind(str, enum.Enum):
    """Outcome classes with deliberately different retry/isolation/fallback semantics."""

    NOT_GPU = "not_gpu"
    TRANSIENT_LAUNCH = "transient_launch"
    OUT_OF_MEMORY = "out_of_memory"
    CONTEXT_CORRUPTION = "context_corruption"
    GPU_INCOMPATIBLE = "gpu_incompatible"
    GPU_EXECUTION_FAILURE = "gpu_execution_failure"
    ROCM_DEVICE_PROBE_FAILED = "rocm_device_probe_failed"


class GpuDeviceSelectionFailure(GpuInferenceError):
    """ROCm reports CUDA available, but automatic selection found no runnable card.

    This is distinct from a non-ROCm torch, an explicit CPU/MPS/CUDA request,
    and a malformed device configuration.  A backend that was asked for
    ``auto`` must treat this as a ROCm GPU failure (notify and use its real
    CPU fallback), rather than silently returning ``"cpu"`` as if no GPU
    existed.  ``stage`` says which observation failed; ``attempted`` lists
    the card indices whose properties/probe were attempted; ``cause_kind``
    preserves the ordinary classifier's diagnosis when an underlying
    exception was available.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        attempted: tuple[int, ...] = (),
        cause_kind: Optional[GpuFailureKind] = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.attempted = tuple(attempted)
        self.cause_kind = cause_kind


@dataclass(frozen=True)
class GpuFailurePolicy:
    """What a caller may do after a classified GPU failure.

    ``gpu_retry`` permits a retry in a fresh GPU process/context, never another
    operation in the failed context.  ``quarantine`` means that old context must
    not be reused even for a different operator.  CPU fallback is an explicit
    product action, not permission to keep using the failed GPU context.
    """

    gpu_retry: bool
    quarantine: bool
    cpu_fallback_allowed: bool
    notification_required: bool


# A primary/official error line, optionally prefixed by Python's exception
# rendering.  A warning, a hint, or a bare "launch failure" is not enough.
_HIP_ERROR_PREFIX = r"(?:hip|cuda)\s+error\s*:\s*"

_TRANSIENT_PRIMARY = re.compile(
    r"^(?:(?:torch(?:\.cuda)?\.)?(?:acceleratorerror|runtimeerror|error)\s*:\s*)*"
    r"(?:"
    + _HIP_ERROR_PREFIX
    + r"(?:(?:unspecified\s+)?launch\s+failure(?:\s+in\s+(?:a\s+)?prior\s+launch)?"
    r"|the\s+launch\s+timed\s+out\s+and\s+was\s+terminated"
    r"|hipError(?:LaunchFailure|LaunchTimeOut)\b)"
    r"|unspecified\s+launch\s+failure(?:\s+in\s+(?:a\s+)?prior\s+launch)?"
    r"|the\s+launch\s+timed\s+out\s+and\s+was\s+terminated"
    r"|hipError(?:LaunchFailure|LaunchTimeOut)\b"
    r"|(?:hip|cuda)errorlaunchfailure"
    r")"
    r"(?:\s*$|\s*[.;,(:])",
    re.IGNORECASE,
)

# PyTorch prints this guidance footer after several kinds of accelerator
# errors.  In particular, it appears after a real transient HIP launch
# failure.  It is not itself a device-side assertion and must not mask the
# primary diagnostic on another line.
_ASSERT_TRACKING_GUIDANCE = re.compile(
    r"^\s*device[- ]side\s+assertion\s+tracking\s+was\s+not\s+enabled"
    r"(?:\s+by\s+user)?[.!]?\s*$",
    re.IGNORECASE,
)

_OOM_DIAGNOSTIC = re.compile(
    r"(?:"
    r"(?<!-)\b(?:hip|cuda|rocm|gpu|accelerator|vram)(?!-)\b[^\n]*\bout\s+of\s+memory\b"
    r"|\bout\s+of\s+memory\b[^\n]*\b(?:(?<!-)(?:hip|cuda|rocm|gpu|accelerator|vram)(?!-)\b|(?:on|for)\s+(?:the\s+|this\s+)?(?:gpu\s+|cuda\s+|hip\s+|rocm\s+)?device\b)"
    r"|\b(?:torch(?:\.cuda)?\.)?(?:cuda|hip)?outofmemory(?:error)?\b"
    r"|\b(?:hip|cuda)error(?:outofmemory|memoryallocation)\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_GPU_OOM_DIAGNOSTIC = re.compile(
    r"(?:"
    + _HIP_ERROR_PREFIX
    + r"out\s+of\s+memory\b"
    r"|(?<!-)\b(?:gpu|vram|rocm|cuda|hip)\s+out\s+of\s+memory\b"
    r"|\b(?:torch(?:\.cuda)?\.)?(?:cuda|hip)?outofmemory(?:error)?\b"
    r"|\b(?:hip|cuda)error(?:outofmemory|memoryallocation)\b"
    r")",
    re.IGNORECASE,
)

_HOST_OOM_DIAGNOSTIC = re.compile(
    r"(?:"
    r"\b(?:host|cpu|system)\s+(?:ram\s+|memory\s+)?out\s+of\s+memory\b"
    r"|\bout\s+of\s+(?:host|cpu|system)\s+(?:memory|ram)\b"
    r"|\bout\s+of\s+memory\b[^\n]*\b(?:host|cpu|system)\s+(?:buffer|memory|ram)\b"
    r")",
    re.IGNORECASE,
)

_ROCM_IDENTITY_DIAGNOSTIC = re.compile(
    r"\b(?:rocm|hip|miopen|rocblas|hipblas(?:lt)?)\b|\bhipError[A-Z]\w*",
    re.IGNORECASE,
)

_CONTEXT_DIAGNOSTIC = re.compile(
    r"device[- ]side\s+assert(?:ion)?"
    r"|illegal\s+memory\s+access|illegal\s+address|misaligned\s+address"
    r"|hardware\s+stack\s+error"
    r"|\b(?:hip|cuda)error(?:illegaladdress|illegalmemoryaccess|misalignedaddress"
    r"|assert|hardwarestack(?:error)?)\b",
    re.IGNORECASE,
)

# Python's exception rendering prefix may precede a primary GPU diagnostic.
_ROCM_LIBRARY_PREFIX = (
    r"^(?:(?:torch(?:\.cuda)?\.)?(?:acceleratorerror|runtimeerror|error)\s*:\s*)*"
)

# Real HIP runtime diagnostics which establish a poisoned/corrupt context.
# They must be primary lines, not a hint/warning/input message that mentions
# HIP later.  The enum spellings are also produced with the "HIP error: "
# wrapper by torch, so that wrapper is accepted for both forms.
_HIP_CONTEXT_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    + _HIP_ERROR_PREFIX
    + r"(?:context\s+is\s+destroyed\b|uncorrectable\s+ECC\s+error(?:\s+encountered)?\b)"
    r"|(?:" + _HIP_ERROR_PREFIX + r")?hipError(?:ContextIsDestroyed|ECCNotCorrectable)\b"
    r")",
    re.IGNORECASE,
)

# Other primary HIP runtime diagnostics reported by torch/ROCm.  They are
# fatal process/runtime failures, not skippable per-card metadata errors.
_HIP_STRONG_RUNTIME_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + _HIP_ERROR_PREFIX
    + r"(?:"
    r"driver\s+shutting\s+down\b"
    r"|too\s+many\s+resources\s+requested\s+for\s+launch\b"
    r"|too\s+many\s+blocks\s+in\s+cooperative\s+launch\b"
    r"|(?:a\s+)?kernel\s+launch\s+error\s+has\s+occurred\s+due\s+to\s+cluster\s+misconfiguration\b"
    r"|runtime\s+memory\s+call\s+returned\s+error\b"
    r"|runtime\s+call\s+other\s+than\s+memory\s+returned\s+error\b"
    r")",
    re.IGNORECASE,
)

# The primary line must establish GPU runtime ownership before a generic
# incompatibility phrase is attributed to the GPU.  Without this qualifier,
# ordinary model/configuration/input failures such as
# "invalid configuration file: tokenizer config.json",
# "invalid argument: shape mismatch", "invalid handle" or
# "operation not supported" are not evidence of a failed accelerator.
_GPU_QUALIFIED_INCOMPATIBLE = (
    r"(?:"
    r"(?:hip|cuda|rocm|gpu|accelerator)\s+(?:runtime\s+)?error\s*:\s*"
    r"|(?:torch(?:\.cuda)?\.)?acceleratorerror\s*:\s*"
    r")"
    r"(?:"
    r"invalid\s+configuration(?:\s+argument)?\b"
    r"|invalid\s+argument\b"
    r"|invalid\s+device\s+(?:function|symbol|pointer|ordinal|context|handle)\b"
    r"|invalid\s+(?:resource\s+)?handle\b"
    r"|resource\s+already\s+in\s+use\b"
    r"|(?:the\s+)?(?:named\s+)?symbol\s+(?:was\s+)?not\s+found\b"
    r"|device\s+not\s+licensed\b"
    r"|unsupported\s+(?:rocm|cuda|hip|gpu|device|operator|operation|kernel|dtype|architecture)\b"
    r"|not\s+supported\s+(?:on|for)\s+(?:rocm|cuda|hip|gpu|this\s+gpu|this\s+device)\b"
    r"|(?:operation\s+)?not\s+(?:implemented|supported)\b"
    r"|no\s+kernel\s+image\b"
    r")"
)

_INCOMPATIBLE_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    + _GPU_QUALIFIED_INCOMPATIBLE
    + r"|" + _HIP_ERROR_PREFIX
    + r"(?:a\s+)?device\s+kernel\s+image\s+is\s+invalid\b"
    + r"|\b(?:hip|cuda)error(?:invalid(?:image|devicefunction|device|pointer|configuration"
    r"|value|context|ordinal|handle|resourcehandle)|invalidvalue|unsupported|notimplemented"
    r"|nobinaryforgpu|unknown|symbolnotfound)\b"
    r"|\b(?:hip|cuda)errorinvalid\w*\b"
    # These phrases name GPU-only runtime concepts even without a prefix.
    r"|invalid\s+device\s+(?:function|symbol|pointer|ordinal)\b"
    r"|no\s+kernel\s+image\b"
    r"|unsupported\s+(?:rocm|cuda|hip|gpu)\b"
    r"|not\s+supported\s+(?:on|for)\s+(?:rocm|cuda|hip|gpu|this\s+gpu)\b"
    r")",
    re.IGNORECASE,
)

# Ambiguous incompatibility text is ordinary evidence on its own.  When it
# appears next to an otherwise transient launch failure, however, it must still
# block an automatic retry (fail-closed) without assigning GPU fallback policy
# to the ordinary error.
_ORDINARY_INCOMPATIBLE_DIAGNOSTIC = re.compile(
    r"invalid\s+(?:configuration\s+)?argument\b"
    r"|invalid\s+configuration\b"
    r"|invalid\s+(?:resource\s+)?handle\b"
    r"|invalid\s+device\s+(?:context|handle)\b"
    r"|resource\s+already\s+in\s+use\b"
    r"|(?:the\s+)?(?:named\s+)?symbol\s+(?:was\s+)?not\s+found\b"
    r"|device\s+not\s+licensed\b"
    r"|unsupported\s+(?:device|operator|operation|kernel|dtype|architecture)\b"
    r"|not\s+supported\s+(?:on|for)\s+(?:this\s+)?device\b"
    r"|operation\s+not\s+(?:implemented|supported)\b",
    re.IGNORECASE,
)

# A primary line owned by a named GPU runtime/library diagnostic.  A model or
# input diagnostic that merely mentions a GPU later in the same line must not
# inherit GPU failure policy.
_GPU_OWNED_PRIMARY = re.compile(
    r"(?:"
    r"(?:torch(?:\.cuda)?\.)?acceleratorerror\s*:\s*"
    r"|"
    + _ROCM_LIBRARY_PREFIX
    + r"(?:"
    r"(?:hip|cuda|rocm|gpu|accelerator)\b"
    r"|(?:miopen|rocblas|hipblas(?:lt)?)\b"
    r"|(?:hip|cuda|miopen|rocblas|hipblas(?:lt)?|accelerator)(?:error|status)\w*"
    r"|(?:torch(?:\.cuda)?\.)?acceleratorerror\b"
    r")"
    r")",
    re.IGNORECASE,
)

# Explicit ROCm math/runtime library diagnostics.  These are primary error
# lines, optionally prefixed by Python's exception rendering: a hint, warning
# or an input/config message that merely mentions one of these names is not
# enough.  Invalid handles/values and not-initialized statuses are deliberately
# absent: those are caller/configuration errors, not evidence of a failed GPU.
_ROCM_LIBRARY_OOM_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    r"miopenstatus(?:allocfailed|allocationfailed)\b"
    r"|miopen\s+error\s*:[^\n]*(?:alloc(?:ation)?\s+failed\b"
    r"|miopenstatus(?:allocfailed|allocationfailed)\b)"
    r"|miopen\s+(?:error\s*:?\s*)?(?:alloc(?:ation)?[_\s]+failed\b"
    r"|insufficient[_\s]+resources\b|out[_\s]+of[_\s]+memory\b)"
    r"|hipblas(?:lt)?_status_(?:alloc_failed|insufficient_resources)\b"
    r"|hipblas(?:lt)?\s+error\s*:[^\n]*(?:alloc(?:ation)?[_\s]+failed\b"
    r"|insufficient[_\s]+resources\b|out[_\s]+of[_\s]+memory\b"
    r"|hipblas(?:lt)?_status_(?:alloc_failed|insufficient_resources)\b)"
    r"|rocblas_status_(?:alloc_failed|memory_error|insufficient_resources)\b"
    r"|rocblas\s+error\s*:[^\n]*rocblas_status_(?:alloc_failed|memory_error"
    r"|insufficient_resources)\b"
    r")",
    re.IGNORECASE,
)

_ROCM_LIBRARY_INCOMPATIBLE_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    r"miopenstatus(?:notimplemented|unsupportedop|archmismatch)\b"
    r"|miopen\s+error\s*:[^\n]*(?:not\s+implemented\b|unsupported\s+(?:op|operation)\b"
    r"|arch(?:itecture)?\s+mismatch\b"
    r"|miopenstatus(?:notimplemented|unsupportedop|archmismatch)\b)"
    r"|miopen\s+(?:error\s*:?\s*)?(?:not\s+(?:implemented|supported)\b"
    r"|unsupported\s+(?:op|operation)\b|arch(?:itecture)?\s+mismatch\b)"
    r"|hipblas(?:lt)?_status_(?:not_supported|arch_mismatch|not_implemented)\b"
    r"|hipblas(?:lt)?\s+error\s*:[^\n]*(?:not\s+supported\b"
    r"|arch(?:itecture)?\s+mismatch\b|not\s+implemented\b"
    r"|hipblas(?:lt)?_status_(?:not_supported|arch_mismatch|not_implemented)\b)"
    r"|rocblas_status_(?:not_supported|arch_mismatch|not_implemented)\b"
    r"|rocblas\s+error\s*:[^\n]*rocblas_status_(?:not_supported|arch_mismatch"
    r"|not_implemented)\b"
    r")",
    re.IGNORECASE,
)

_ROCM_LIBRARY_RUNTIME_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    r"miopenstatus(?:internalerror|unknownerror|unknown|executionfailed"
    r"|runtimeerror|deviceerror|hardwareerror)\b"
    r"|miopen\s+error\s*:[^\n]*(?:unknown\s+error\b|internal\s+error\b"
    r"|execution\s+failed\b|runtime\s+error\b|device\s+error\b"
    r"|miopenstatus(?:internalerror|unknownerror|executionfailed"
    r"|runtimeerror|deviceerror|hardwareerror)\b)"
    r"|miopen\s+(?:error\s*:?\s*)?(?:unknown\s+error\b|internal\s+error\b"
    r"|execution\s+failed\b|runtime\s+error\b|device\s+error\b"
    r"|hardware\s+error\b)"
    r"|hipblas(?:lt)?_status_(?:execution_failed|internal_error|unknown(?:_error)?"
    r"|mapping_error|runtime_error)\b"
    r"|hipblas(?:lt)?\s+error\s*:[^\n]*(?:unknown\s+error\b|internal\s+error\b"
    r"|execution\s+failed\b|mapping\s+error\b|runtime\s+error\b"
    r"|hipblas(?:lt)?_status_(?:execution_failed|internal_error|unknown(?:_error)?"
    r"|mapping_error|runtime_error)\b)"
    r"|rocblas_status_(?:internal_error|execution_failed|unknown(?:_error)?"
    r"|runtime_error|mapping_error)\b"
    r"|rocblas\s+error\s*:[^\n]*(?:unknown\s+error\b|internal\s+error\b"
    r"|execution\s+failed\b|runtime\s+error\b|mapping\s+error\b"
    r"|rocblas_status_(?:internal_error|execution_failed|unknown(?:_error)?"
    r"|runtime_error|mapping_error)\b|failed\s+to\s+initialize\b"
    r"|could\s+not\s+initialize\b)"
    r")",
    re.IGNORECASE,
)

_HIP_NAMED_RUNTIME_DIAGNOSTIC = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:" + _HIP_ERROR_PREFIX + r")?"
    + r"hipError(?!LaunchFailure\b|LaunchTimeOut\b)[A-Z][A-Za-z0-9]*\b",
    re.IGNORECASE,
)

# Valid HIP status enums that mean "not ready / unavailable / unknown" rather
# than a poisoned process context: the classifier still reports them as
# GPU_EXECUTION_FAILURE, while parent query guards do not trip the PID breaker.
_WEAK_HIP_ENUM_NAME = (
    r"hipError(?:NoDevice|NotReady|InitializationError|Unknown|InsufficientDriver|NotInitialized)\b"
)

_WEAK_PARENT_HIP_ENUM = re.compile(
    r"\b" + _WEAK_HIP_ENUM_NAME,
    re.IGNORECASE,
)

_WEAK_HIP_ONLY_LINE = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:" + _HIP_ERROR_PREFIX + r")?"
    + _WEAK_HIP_ENUM_NAME
    + r"\s*[.!]?\s*$",
    re.IGNORECASE,
)

_WEAK_HIP_PREFIX_SPLIT = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:" + _HIP_ERROR_PREFIX + r")?"
    + _WEAK_HIP_ENUM_NAME
    + r"(?:\s*[:;,\-]\s*|\s+)(.+)$",
    re.IGNORECASE,
)

_DEVICE_CALL_WRAPPER_LINE = re.compile(
    _ROCM_LIBRARY_PREFIX
    + r"(?:"
    r"(?:hip|cuda)(?:GetDevice(?:Properties|Count|Name)?|SetDevice|DeviceSynchronize"
    r"|StreamSynchronize|Init|DriverGetVersion|RuntimeGetVersion|Malloc|Free|LaunchKernel)\b"
    r"|(?:torch\.cuda\.)?(?:get_?device_?(?:properties|name|capability)|device_?count"
    r"|is_?available|current_?device|synchronize)\b"
    r"|(?:(?:rocm|hip|cuda|gpu|card|accelerator|driver|runtime)\s+)?"
    r"(?:device\s+(?:query|probe|properties|count|name|check|init(?:ialization)?|selection)|probe)"
    r"\s+(?:failed|error)\b"
    r")",
    re.IGNORECASE,
)

# Primary failures belonging to the model, tokenizer, feature extractor or
# input.  These are ordinary errors: they are neither retried on a GPU nor
# turned into a CPU-fallback notification.
_MODEL_INPUT_DIAGNOSTIC = re.compile(
    r"invalid\s+tokenizer\b"
    r"|\btokenizer\b.*\b(?:invalid|error|failed|missing|corrupt(?:ed)?)\b"
    r"|\b(?:invalid|bad|malformed|broken|corrupt(?:ed)?|missing)\s+"
    r"(?:model\s+)?(?:config(?:uration)?|weights?|checkpoint|audio|input)\b"
    r"|\b(?:config(?:uration)?|model)\b\s+(?:is\s+)?(?:invalid|error|failed|missing|corrupt(?:ed)?)\b"
    r"|\bconfig(?:uration)?\b\s+is\s+(?:invalid|missing|corrupt(?:ed)?)\b"
    r"|\b(?:config(?:uration)?|model|tokenizer|audio|input)\s+"
    r"(?:error|invalid|corrupt(?:ed)?|missing)\b"
    r"|expected\s+all\s+tensors"
    r"|shape\s+['\"].*?['\"]\s+is\s+invalid"
    r"|\bshape\s+mismatch\b"
    r"|\binvalid\s+argument\s*:\s*(?:shape|input|output|dtype|tensor|audio|token(?:izer)?|model)\b"
    r"|\binvalid\s+(?:input|output)\s+(?:shape|dtype|size|tensor)\b"
    r"|mono(?:phonic)?\s+audio|requires?\s+(?:a\s+)?(?:mono|1[- ]?d|one[- ]dimensional)"
    r"|分词器|配置错误|模型配置|单声道音频|输入音频|形状(?:.*无效|不匹配|不一致)",
    re.IGNORECASE,
)

_GPU_CONTEXT_HINT = re.compile(
    r"(?<!-)\b(?:rocm|hip|cuda|gpu|accelerator|kernel\s+image)(?!-)\b|显卡|加速器",
    re.IGNORECASE,
)

_MAX_EXCEPTION_CHAIN = 32


def _is_accelerator_oom_type(exc: BaseException) -> bool:
    """torch.OutOfMemoryError (and CUDA/HIP aliases), never Python MemoryError."""
    return isinstance(exc, RuntimeError) and type(exc).__name__ in {
        "OutOfMemoryError", "CUDAOutOfMemoryError", "HIPOutOfMemoryError",
    }


def _diagnostic_lines(exc: BaseException) -> list[str]:
    try:
        text = str(exc)
    except Exception:
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or _ASSERT_TRACKING_GUIDANCE.match(line):
            continue
        lines.append(line)
    return lines


def _is_host_oom_only(line: str) -> bool:
    if _EXPLICIT_GPU_OOM_DIAGNOSTIC.search(line) or _ROCM_LIBRARY_OOM_DIAGNOSTIC.search(line):
        return False
    return bool(_HOST_OOM_DIAGNOSTIC.search(line))


_MAX_WEAK_PREFIX_UNWRAP = 8


def _weak_hip_tail(line: str) -> str:
    cur = line.strip()
    for _ in range(_MAX_WEAK_PREFIX_UNWRAP):
        m = _WEAK_HIP_PREFIX_SPLIT.match(cur)
        if not m:
            return ""
        tail = m.group(1).strip()
        if not tail:
            return ""
        cur = tail
        if not _WEAK_HIP_PREFIX_SPLIT.match(cur):
            return cur
    return cur


def _is_transient_line(line: str) -> bool:
    cur = line.strip()
    for _ in range(_MAX_WEAK_PREFIX_UNWRAP):
        if _TRANSIENT_PRIMARY.match(cur):
            return True
        m = _WEAK_HIP_PREFIX_SPLIT.match(cur)
        if not m:
            return False
        cur = m.group(1).strip()
    return False


def _deterministic_diagnostic(line: str) -> Optional[GpuFailureKind]:
    """Hard runtime failures win over a transient phrase in the same event."""
    cur = line.strip()
    for _ in range(_MAX_WEAK_PREFIX_UNWRAP + 1):
        if (_EXPLICIT_GPU_OOM_DIAGNOSTIC.search(cur)
                or _ROCM_LIBRARY_OOM_DIAGNOSTIC.search(cur)):
            return GpuFailureKind.OUT_OF_MEMORY
        prefix_match = _WEAK_HIP_PREFIX_SPLIT.match(cur)
        if prefix_match:
            tail = prefix_match.group(1).strip()
            if tail:
                cur = tail
                continue
        break
    if _HOST_OOM_DIAGNOSTIC.search(cur):
        return None
    if _OOM_DIAGNOSTIC.search(cur):
        return GpuFailureKind.OUT_OF_MEMORY
    if _is_transient_line(cur):
        return None
    if (_CONTEXT_DIAGNOSTIC.search(cur)
            or _HIP_CONTEXT_DIAGNOSTIC.search(cur)):
        return GpuFailureKind.CONTEXT_CORRUPTION
    if (_INCOMPATIBLE_DIAGNOSTIC.search(cur)
            or _ROCM_LIBRARY_INCOMPATIBLE_DIAGNOSTIC.search(cur)):
        return GpuFailureKind.GPU_INCOMPATIBLE
    if (_ROCM_LIBRARY_RUNTIME_DIAGNOSTIC.search(cur)
            or _HIP_STRONG_RUNTIME_DIAGNOSTIC.search(cur)
            or _HIP_NAMED_RUNTIME_DIAGNOSTIC.search(cur)):
        return GpuFailureKind.GPU_EXECUTION_FAILURE
    return None


def _strong_deterministic_line(line: str) -> Optional[GpuFailureKind]:
    cur = line.strip()
    if not cur:
        return None
    for _ in range(_MAX_WEAK_PREFIX_UNWRAP):
        if _WEAK_HIP_ONLY_LINE.match(cur):
            return None
        m = _WEAK_HIP_PREFIX_SPLIT.match(cur)
        if m:
            cur = m.group(1).strip()
            if not cur:
                return None
            continue
        return _deterministic_diagnostic(cur)
    return None


def _is_weak_hip_line(line: str) -> bool:
    cur = line.strip()
    if not cur:
        return False
    if _WEAK_HIP_ONLY_LINE.match(cur):
        return True
    if _WEAK_HIP_PREFIX_SPLIT.match(cur):
        return _strong_deterministic_line(cur) is None and not _is_transient_line(cur)
    return False


_MANAGED_WORKER_FAILURE_REASON_CODES = frozenset({
    "cleanup_unconfirmed",
    "windows_job_unavailable",
})
_MANAGED_WORKER_FAILURE_TYPES = frozenset({
    "WorkerAdmissionBlocked",
    "WorkerSpawnCleanupError",
    "WorkerJobUnavailable",
})


def _is_managed_worker_failure(exc: BaseException) -> bool:
    """Whether an exception is a non-swallowable managed-worker fault.

    Admission refusal, unconfirmed cleanup and a refused Windows Job Object
    are process-infrastructure failures, not evidence that a GPU card is
    unusable or permission to try a GPU/CPU fallback path.  Matching by type
    name and reason code keeps this module free of an import cycle with
    ``rocm_process``.
    """
    return (
        getattr(exc, "reason_code", None) in _MANAGED_WORKER_FAILURE_REASON_CODES
        or type(exc).__name__ in _MANAGED_WORKER_FAILURE_TYPES
    )


def _typed_rocm_failure_kind(exc: BaseException) -> Optional[GpuFailureKind]:
    """Preserve classification already attached at the ROCm product boundary.

    A product GpuExecutionFailure wraps its originating diagnostic in a
    Chinese device/stage sentence.  Re-scanning that sentence as if it were a
    new untyped error lets an inner ordinary-looking phrase (for example an
    AcceleratorError about invalid configuration) hide the real GPU failure.
    Only product-attached, recoverable typed provenance is authoritative here;
    untyped callers still go through the strict primary-line rules.
    """
    if not isinstance(exc, GpuInferenceError):
        return None
    if getattr(exc, "rocm_recoverable", None) is not True:
        return None
    declared = getattr(exc, "rocm_failure_kind", None)
    if not isinstance(declared, str):
        return None
    try:
        kind = GpuFailureKind(declared)
    except ValueError:
        return None
    if kind is GpuFailureKind.NOT_GPU:
        return None
    if (kind is GpuFailureKind.TRANSIENT_LAUNCH
            and not isinstance(exc, GpuLaunchFailure)):
        # The product boundary consumed transient launch permission: it
        # raises GpuExecutionFailure, which may fall back but never retry the
        # failed GPU context in place.
        return GpuFailureKind.GPU_EXECUTION_FAILURE
    return kind


def _classify_single_exception(exc: BaseException) -> Optional[GpuFailureKind]:
    """Classify one exception's own primary diagnostic; None leaves it unknown."""
    if _is_managed_worker_failure(exc):
        # A worker/Job infrastructure error stays outside the GPU policy even
        # when its diagnostic mentions HIP, CUDA or memory exhaustion.
        return GpuFailureKind.NOT_GPU
    if isinstance(exc, GpuDeviceSelectionFailure):
        return GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    if _is_accelerator_oom_type(exc):
        return GpuFailureKind.OUT_OF_MEMORY
    if isinstance(exc, GpuConfigurationError):
        return GpuFailureKind.NOT_GPU

    typed_kind = _typed_rocm_failure_kind(exc)
    if typed_kind is not None:
        return typed_kind

    lines = _diagnostic_lines(exc)
    primary = lines[0] if lines else ""

    # NotImplementedError is a GPU-only unsupported operation when raised at
    # the ROCm operation boundary.  A model/tokenizer/config message still
    # belongs to that input, not to GPU capability.
    if isinstance(exc, NotImplementedError):
        if primary and _is_host_oom_only(primary):
            return GpuFailureKind.NOT_GPU
        if primary and _MODEL_INPUT_DIAGNOSTIC.search(primary) and not _GPU_OWNED_PRIMARY.match(primary):
            return GpuFailureKind.NOT_GPU
        if primary and _is_weak_hip_line(primary):
            tail = _weak_hip_tail(primary)
            if tail and (_is_host_oom_only(tail)
                         or _MODEL_INPUT_DIAGNOSTIC.search(tail)
                         or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(tail)):
                return GpuFailureKind.NOT_GPU
            weak_fallback = _deterministic_diagnostic(primary)
            saw_transient = False
            conflict = False
            for line in lines[1:]:
                strong = _strong_deterministic_line(line)
                if strong is not None:
                    return strong
                if _is_transient_line(line):
                    saw_transient = True
                elif (_MODEL_INPUT_DIAGNOSTIC.search(line)
                        or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                    conflict = True
            if saw_transient and not conflict:
                return GpuFailureKind.TRANSIENT_LAUNCH
            if weak_fallback is not None:
                return weak_fallback
        deterministic = _deterministic_diagnostic(primary) if primary else None
        if deterministic is not None:
            return deterministic
        if primary and _is_transient_line(primary):
            for line in lines[1:]:
                deterministic = _deterministic_diagnostic(line)
                if deterministic is not None:
                    return deterministic
                if (_MODEL_INPUT_DIAGNOSTIC.search(line)
                        or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                    return GpuFailureKind.NOT_GPU
            return GpuFailureKind.TRANSIENT_LAUNCH
        if primary and _DEVICE_CALL_WRAPPER_LINE.match(primary):
            saw_transient = False
            conflict = False
            for line in lines[1:]:
                deterministic = _deterministic_diagnostic(line)
                if deterministic is not None:
                    return deterministic
                if _is_transient_line(line):
                    saw_transient = True
                elif (_MODEL_INPUT_DIAGNOSTIC.search(line)
                        or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                    conflict = True
            if saw_transient and not conflict:
                return GpuFailureKind.TRANSIENT_LAUNCH
        for line in lines[1:]:
            deterministic = _strong_deterministic_line(line)
            if deterministic is not None:
                return deterministic
        return GpuFailureKind.GPU_INCOMPATIBLE

    # Only RuntimeError and its accelerator subclasses carry HIP/CUDA runtime
    # diagnostics.  A ValueError, AssertionError or built-in MemoryError with
    # similar words is ordinary application/model code.
    if not isinstance(exc, RuntimeError):
        return GpuFailureKind.NOT_GPU
    if not primary:
        # GpuLaunchFailure is a product-produced, typed transient diagnosis.
        # Its message may have been wrapped with device/stage context rather
        # than starting with the raw HIP diagnostic.
        return GpuFailureKind.TRANSIENT_LAUNCH if isinstance(exc, GpuLaunchFailure) else None

    if _is_host_oom_only(primary):
        return GpuFailureKind.NOT_GPU

    # A model/input primary diagnostic owns the message even when it later
    # mentions a GPU failure as ambient context.  Explicit GPU runtime errors
    # (for example "CUDA error: invalid configuration") keep their deterministic
    # diagnosis; ordinary prefixes do not inherit a later GPU token.
    if (_MODEL_INPUT_DIAGNOSTIC.search(primary)
            and not _GPU_OWNED_PRIMARY.match(primary)):
        return GpuFailureKind.NOT_GPU

    if _is_weak_hip_line(primary):
        tail = _weak_hip_tail(primary)
        if tail and (_is_host_oom_only(tail)
                     or _MODEL_INPUT_DIAGNOSTIC.search(tail)
                     or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(tail)):
            return GpuFailureKind.NOT_GPU
        weak_fallback = _deterministic_diagnostic(primary)
        saw_transient = False
        conflict = False
        for line in lines[1:]:
            strong = _strong_deterministic_line(line)
            if strong is not None:
                return strong
            if _is_transient_line(line):
                saw_transient = True
            elif (_MODEL_INPUT_DIAGNOSTIC.search(line)
                    or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                conflict = True
        if saw_transient and not conflict:
            return GpuFailureKind.TRANSIENT_LAUNCH
        if weak_fallback is not None:
            return weak_fallback

    deterministic = _deterministic_diagnostic(primary)
    if deterministic is not None:
        return deterministic

    if isinstance(exc, GpuLaunchFailure):
        # Typed transient provenance does not override an explicitly
        # deterministic/input failure elsewhere in this same message.
        if _MODEL_INPUT_DIAGNOSTIC.search(primary):
            return GpuFailureKind.NOT_GPU
        for line in lines[1:]:
            deterministic = _deterministic_diagnostic(line)
            if deterministic is not None:
                return deterministic
            if (_MODEL_INPUT_DIAGNOSTIC.search(line)
                    or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                return GpuFailureKind.NOT_GPU
        return GpuFailureKind.TRANSIENT_LAUNCH

    if _is_transient_line(primary):
        # Conflict with an explicitly deterministic diagnostic is fail-closed.
        # Never scan for a secondary transient phrase, however: historical
        # launch-failure lines after another primary error are not evidence.
        for line in lines[1:]:
            deterministic = _deterministic_diagnostic(line)
            if deterministic is not None:
                return deterministic
            if (_MODEL_INPUT_DIAGNOSTIC.search(line)
                    or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                return GpuFailureKind.NOT_GPU
        return GpuFailureKind.TRANSIENT_LAUNCH

    # The primary line owns the diagnosis.  In particular, "invalid tokenizer
    # config\nHIP error: unspecified launch failure" is not a GPU failure.
    if _MODEL_INPUT_DIAGNOSTIC.search(primary):
        return GpuFailureKind.NOT_GPU
    if _DEVICE_CALL_WRAPPER_LINE.match(primary):
        saw_transient = False
        conflict = False
        for line in lines[1:]:
            deterministic = _deterministic_diagnostic(line)
            if deterministic is not None:
                return deterministic
            if _is_transient_line(line):
                saw_transient = True
            elif (_MODEL_INPUT_DIAGNOSTIC.search(line)
                    or _ORDINARY_INCOMPATIBLE_DIAGNOSTIC.search(line)):
                conflict = True
        if saw_transient and not conflict:
            return GpuFailureKind.TRANSIENT_LAUNCH
    for line in lines[1:]:
        deterministic = _strong_deterministic_line(line)
        if deterministic is not None:
            return deterministic
        if _MODEL_INPUT_DIAGNOSTIC.search(line):
            return GpuFailureKind.NOT_GPU
    if _GPU_CONTEXT_HINT.search(primary):
        return GpuFailureKind.GPU_EXECUTION_FAILURE
    return None


def _next_exception(exc: BaseException) -> Optional[BaseException]:
    """Follow an explicit cause, else an unsuppressed implicit context, never both."""
    try:
        cause = exc.__cause__
    except Exception:
        cause = None
    if cause is not None:
        return cause if isinstance(cause, BaseException) else None
    try:
        suppressed = bool(exc.__suppress_context__)
        context = exc.__context__
    except Exception:
        return None
    if suppressed or not isinstance(context, BaseException):
        return None
    return context


def _has_explicit_cause(exc: BaseException) -> bool:
    """Whether the next traversal edge is an explicit cause rather than context."""
    try:
        return exc.__cause__ is not None
    except Exception:
        return False


def _strong_own_gpu_diagnosis(exc: BaseException) -> Optional[GpuFailureKind]:
    """Return a recoverable diagnosis stated by this exception itself.

    This is intentionally narrower than the public classifier's general
    classification: a broad wording such as "GPU worker aborted" without a
    runtime diagnostic is not proof that an implicit outer exception is merely
    context.  Typed product provenance and recognised HIP/MIOpen runtime lines
    are proof; model/input/config, managed-worker and ordinary Python errors
    are not.
    """
    local = _classify_single_exception(exc)
    if local in {
        GpuFailureKind.OUT_OF_MEMORY,
        GpuFailureKind.CONTEXT_CORRUPTION,
        GpuFailureKind.TRANSIENT_LAUNCH,
    }:
        return local
    if local is GpuFailureKind.GPU_INCOMPATIBLE:
        if _typed_rocm_failure_kind(exc) is not None:
            return local
        lines = _diagnostic_lines(exc)
        if any(_strong_deterministic_line(line) is not None for line in lines):
            return local
        if isinstance(exc, NotImplementedError):
            return None
        return None
    if local is not GpuFailureKind.GPU_EXECUTION_FAILURE:
        return None
    if _typed_rocm_failure_kind(exc) is not None:
        return local
    if isinstance(exc, GpuLaunchFailure):
        return local
    lines = _diagnostic_lines(exc)
    if any(_strong_deterministic_line(line) is GpuFailureKind.GPU_EXECUTION_FAILURE for line in lines):
        return local
    return None


def classify_gpu_failure(exc: BaseException) -> GpuFailureKind:
    """Classify a current exception plus only its explicitly linked cause chain.

    This pure function never reads torch, runtime state, tracebacks, logs or
    arbitrary history.  It follows ``__cause__`` when present; otherwise it
    follows unsuppressed ``__context__``.  A deliberate ``raise ... from None``
    therefore hides its old implicit context.  Traversal is depth-bounded and
    cycle-safe.  Deterministic GPU failures on the chain override a transient
    wrapper; an explicit model/input/configuration diagnosis stops the walk.

    The distinction between GPU-only unsupported operations and model errors is
    meaningful at an actual GPU operation boundary.  Managed worker/Job
    infrastructure faults are always ``NOT_GPU`` and stop the chain, so they
    never inherit GPU retry, CPU-fallback or notification policy.  Keyboard
    shortcuts and other non-runtime exception types are classified as
    ``NOT_GPU``.
    """
    if not isinstance(exc, BaseException):
        raise TypeError("classify_gpu_failure expects a BaseException")

    root_strong = _strong_own_gpu_diagnosis(exc)
    only_implicit = True
    seen: set[int] = set()
    transient = False
    execution = False
    incompatible = False
    current: Optional[BaseException] = exc
    for depth in range(_MAX_EXCEPTION_CHAIN + 1):
        if current is None or id(current) in seen:
            # A cycle makes the causal evidence unbounded/untrustworthy.  Do
            # not turn it into a retry permission.
            return (GpuFailureKind.GPU_EXECUTION_FAILURE
                    if transient or execution else (
                        GpuFailureKind.GPU_INCOMPATIBLE if incompatible else GpuFailureKind.NOT_GPU
                    ))
        seen.add(id(current))
        local = _classify_single_exception(current)
        if (local is GpuFailureKind.GPU_INCOMPATIBLE
                and isinstance(current, NotImplementedError)
                and _strong_own_gpu_diagnosis(current) is None
                and _has_explicit_cause(current)):
            incompatible = True
            only_implicit = False
            nxt = current.__cause__
            if isinstance(nxt, BaseException):
                if depth == _MAX_EXCEPTION_CHAIN:
                    return GpuFailureKind.GPU_INCOMPATIBLE
                current = nxt
                continue
            return GpuFailureKind.GPU_INCOMPATIBLE
        if local in {
            GpuFailureKind.NOT_GPU,
            GpuFailureKind.OUT_OF_MEMORY,
            GpuFailureKind.CONTEXT_CORRUPTION,
            GpuFailureKind.GPU_INCOMPATIBLE,
            GpuFailureKind.ROCM_DEVICE_PROBE_FAILED,
        }:
            # ``raise HIPRuntimeError(...)`` while handling an ordinary error
            # attaches that old error as Python's implicit __context__.  The
            # current, explicit HIP diagnostic is the failure here; the older
            # unrelated exception must not erase it.  Explicit __cause__ keeps
            # its established precedence, as do suppression and cycle guards.
            if (local is GpuFailureKind.NOT_GPU and only_implicit
                    and root_strong is not None):
                return root_strong
            return local
        if local is GpuFailureKind.TRANSIENT_LAUNCH:
            transient = True
        elif local is GpuFailureKind.GPU_EXECUTION_FAILURE:
            execution = True

        nxt = _next_exception(current)
        if nxt is None:
            break
        if _has_explicit_cause(current):
            only_implicit = False
        if depth == _MAX_EXCEPTION_CHAIN:
            # Truncation is conservative: a transient wrapper is not enough to
            # permit retry when the rest of the cause chain is unverified.
            return (GpuFailureKind.GPU_EXECUTION_FAILURE
                    if transient or execution else GpuFailureKind.NOT_GPU)
        current = nxt

    if transient:
        return GpuFailureKind.TRANSIENT_LAUNCH
    if execution:
        return GpuFailureKind.GPU_EXECUTION_FAILURE
    if incompatible:
        return GpuFailureKind.GPU_INCOMPATIBLE
    return GpuFailureKind.NOT_GPU


_GPU_FAILURE_POLICIES = {
    GpuFailureKind.NOT_GPU: GpuFailurePolicy(False, False, False, False),
    GpuFailureKind.TRANSIENT_LAUNCH: GpuFailurePolicy(True, True, True, True),
    GpuFailureKind.OUT_OF_MEMORY: GpuFailurePolicy(False, False, True, True),
    GpuFailureKind.CONTEXT_CORRUPTION: GpuFailurePolicy(False, True, True, True),
    GpuFailureKind.GPU_INCOMPATIBLE: GpuFailurePolicy(False, False, True, True),
    GpuFailureKind.GPU_EXECUTION_FAILURE: GpuFailurePolicy(False, True, True, True),
    GpuFailureKind.ROCM_DEVICE_PROBE_FAILED: GpuFailurePolicy(False, True, True, True),
}


def gpu_failure_policy(failure: BaseException | GpuFailureKind) -> GpuFailurePolicy:
    """Return the pure product policy for a failure or an already-known kind."""
    if not isinstance(failure, GpuFailureKind):
        failure = classify_gpu_failure(failure)
    return _GPU_FAILURE_POLICIES[failure]


def gpu_retry_allowed(failure: BaseException | GpuFailureKind) -> bool:
    return gpu_failure_policy(failure).gpu_retry


def quarantine_gpu_context(failure: BaseException | GpuFailureKind) -> bool:
    return gpu_failure_policy(failure).quarantine


def cpu_fallback_allowed(failure: BaseException | GpuFailureKind) -> bool:
    return gpu_failure_policy(failure).cpu_fallback_allowed


def user_notification_required(failure: BaseException | GpuFailureKind) -> bool:
    return gpu_failure_policy(failure).notification_required


@dataclass(frozen=True)
class RocmRuntimeFailureDecision:
    """Pure product hand-off for one exception observed on a ROCm path.

    ``original`` is retained unchanged: this function neither mutates it nor
    changes process-global breaker state.  ``kind`` and ``policy`` are the
    ordinary classifier/policy result.  ``is_rocm_recoverable`` means this
    invocation qualifies for the product's notified, isolated CPU fallback;
    it is not permission to reuse the failed GPU context and does not promise
    a GPU retry.

    ``must_trip_breaker`` is true for every recoverable runtime failure except
    a pure automatic-device probe failure.  This deliberately includes OOM,
    context corruption, incompatibility and GPU-device-contract violations:
    even where ``policy.quarantine`` is false (OOM/incompatibility), this
    backend may already have created/loaded GPU objects in the process, so it
    must not continue reusing a context of uncertain provenance.  A pure
    probe (``is_rocm_probe_failure=True``, ``in_gpu_operation=False``) has not
    selected or loaded a model, so it still notifies and falls back but has no
    concrete selected device whose breaker needs tripping.  If the same
    selection exception surfaced inside an already-entered GPU load/forward
    operation, pass ``in_gpu_operation=True``: it is then a runtime failure
    and ``must_trip_breaker`` is true.

    ``product_error_type`` names the product exception the caller should
    raise: ``"GpuLaunchFailure"``, ``"GpuDeviceSelectionFailure"`` (reuse the
    original pure-probe exception), or ``"GpuExecutionFailure"``.  For
    ``NOT_GPU`` it is None: re-raise the original ordinary/config error and
    never notify, fall back or trip the ROCm breaker.
    """

    original: BaseException
    kind: GpuFailureKind
    policy: GpuFailurePolicy
    is_rocm_recoverable: bool
    is_rocm_probe_failure: bool
    must_trip_breaker: bool
    product_error_type: Optional[str]


def classify_rocm_runtime_failure(
    exc: BaseException, *, in_gpu_operation: bool = False,
) -> RocmRuntimeFailureDecision:
    """Converge classification and policy for a ROCm-guarded exception.

    Call only after the caller has established that the guarded operation is
    actually on a ROCm execution/probe path.  Explicit CPU/MPS and non-ROCm
    execution must bypass this function entirely.  The function is pure and
    does not query torch, inspect global breaker state, register anything, or
    alter ``exc``.  The caller performs registration while still holding its
    execution guard when ``decision.must_trip_breaker`` is true.

    Tokenizer/model/config/input errors and ``GpuConfigurationError`` are
    ``NOT_GPU`` and stay untouched even when wrapped by a GPU error.  A
    transient wrapper with a deterministic cause is that deterministic kind,
    never a transient launch.  Recognized MIOpen, hipBLAS, rocBLAS and HIP
    runtime diagnostics are real GPU failures even without the literal word
    ``HIP`` or ``GPU`` in the message; ordinary RuntimeErrors, shape/dtype
    errors, cancellation and managed-worker failures remain ``NOT_GPU``.
    """
    if not isinstance(exc, BaseException):
        raise TypeError("classify_rocm_runtime_failure expects a BaseException")
    kind = classify_gpu_failure(exc)
    policy = gpu_failure_policy(kind)
    recoverable = kind is not GpuFailureKind.NOT_GPU and policy.cpu_fallback_allowed
    pure_probe = kind is GpuFailureKind.ROCM_DEVICE_PROBE_FAILED and not in_gpu_operation
    if not recoverable:
        product_error_type = None
    elif pure_probe:
        product_error_type = "GpuDeviceSelectionFailure"
    elif kind is GpuFailureKind.TRANSIENT_LAUNCH and not in_gpu_operation:
        product_error_type = "GpuLaunchFailure"
    else:
        product_error_type = "GpuExecutionFailure"
    return RocmRuntimeFailureDecision(
        original=exc,
        kind=kind,
        policy=policy,
        is_rocm_recoverable=recoverable,
        is_rocm_probe_failure=pure_probe,
        must_trip_breaker=recoverable and not pure_probe,
        product_error_type=product_error_type,
    )


def classify_rocm_boundary_failure(
    exc: BaseException,
) -> Optional[RocmRuntimeFailureDecision]:
    """Classify an exception raised inside an entered ROCm runtime boundary.

    Use for placement/device inspection (``parameters()``, ``buffers()`` and
    tensor ``device`` reads), transfers, forward execution and synchronization
    after the caller has established that the guarded operation is on ROCm.
    Equivalent to ``classify_rocm_runtime_failure(exc, in_gpu_operation=True)``
    but returns ``None`` for ordinary input/config, cancellation and managed
    worker errors so callers can simply re-raise the original exception.

    This helper is pure and only returns a decision: it does not construct or
    replace an exception, register a breaker, clear a cache or inspect torch.
    When a decision is returned, ``decision.product_error_type`` says whether
    to raise ``GpuLaunchFailure`` or the backend's ``GpuExecutionFailure`` and
    ``decision.must_trip_breaker`` says whether to register the failure while
    still holding the ROCm execution guard.
    """
    decision = classify_rocm_runtime_failure(exc, in_gpu_operation=True)
    return decision if decision.is_rocm_recoverable else None


def is_transient_launch_failure(exc: BaseException) -> bool:
    """Compatibility predicate: exactly the ``TRANSIENT_LAUNCH`` classification.

    See :func:`classify_gpu_failure` for the primary-diagnostic, explicit
    exception-chain and fail-closed deterministic rules.
    """
    return classify_gpu_failure(exc) is GpuFailureKind.TRANSIENT_LAUNCH


def is_rocm(torch: Any) -> bool:
    """Whether torch safely exposes a non-empty HIP version string.

    Missing, broken or oddly typed ``torch.version`` objects are simply "not
    ROCm".  Callers still route explicit CPU/MPS first so they do not need to
    inspect torch at all.
    """
    try:
        version = getattr(torch, "version", None)
        if version is None:
            return False
        hip = getattr(version, "hip", None)
        return isinstance(hip, str) and bool(hip.strip())
    except Exception:
        return False


def _probe_python_executable() -> str:
    try:
        from .align.backends.rocm_fallback import _resolve_python

        return str(_resolve_python())
    except Exception:
        return sys.executable


def _has_rocm_diagnostic_identity(exc: BaseException) -> bool:
    """True only when ``exc`` or an explicit ``__cause__`` names ROCm/HIP/MIOpen."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    for _ in range(_MAX_EXCEPTION_CHAIN + 1):
        if cur is None or id(cur) in seen:
            return False
        seen.add(id(cur))
        text = "\n".join(_diagnostic_lines(cur))
        if text and _ROCM_IDENTITY_DIAGNOSTIC.search(text):
            return True
        cur = getattr(cur, "__cause__", None)
    return False


def _detach_ambient_context(
    exc: BaseException, ambient: Optional[BaseException],
) -> list[tuple[BaseException, BaseException]]:
    """Temporarily detach implicit ``__context__`` links pointing to ``ambient``.

    Explicit ``__cause__`` links and genuine inner implicit chains are preserved.
    """
    if ambient is None:
        return []
    saved: list[tuple[BaseException, BaseException]] = []
    seen: set[int] = set()
    stack: list[Optional[BaseException]] = [exc]
    steps = 0
    while stack and steps <= _MAX_EXCEPTION_CHAIN * 2:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        steps += 1
        cause = getattr(cur, "__cause__", None)
        ctx = getattr(cur, "__context__", None)
        if ctx is ambient and cause is None:
            saved.append((cur, ctx))
            try:
                cur.__context__ = None
            except Exception:
                saved.pop()
        if cause is not None:
            stack.append(cause)
        elif ctx is not None and ctx is not ambient:
            stack.append(ctx)
    return saved


def _restore_detached_context(saved: list[tuple[BaseException, BaseException]]) -> None:
    for node, ctx in reversed(saved):
        try:
            node.__context__ = ctx
        except Exception:
            pass


def _strong_host_gpu_diagnosis(
    exc: BaseException, *, ambient_exc: Optional[BaseException] = None,
) -> Optional[GpuFailureKind]:
    """Return a strong GPU diagnosis from ``exc`` or explicit ``__cause__`` only.

    Implicit ``__context__``, weak HIP enums, bare ``NotImplementedError``,
    generic host ``GPU`` hints and host OOM are excluded.
    """
    saved = _detach_ambient_context(exc, ambient_exc)
    try:
        seen: set[int] = set()
        cur: Optional[BaseException] = exc
        for _ in range(_MAX_EXCEPTION_CHAIN + 1):
            if cur is None or id(cur) in seen:
                return None
            seen.add(id(cur))
            if _is_managed_worker_failure(cur):
                return None
            strong = _strong_own_gpu_diagnosis(cur)
            if strong is not None:
                return strong
            if _classify_single_exception(cur) in {
                GpuFailureKind.NOT_GPU,
                GpuFailureKind.ROCM_DEVICE_PROBE_FAILED,
            }:
                return None
            cur = getattr(cur, "__cause__", None)
        return None
    finally:
        _restore_detached_context(saved)


def _card_runs(index: int) -> bool:
    """Run the ROCm probe through the managed-worker admission boundary.

    Uses per-device single-flight coalescing so concurrent probes for the same
    device cannot overwrite a successful probe with a slower failing result.
    A transient bootstrap handshake timeout is logged and NOT cached so one
    startup spike cannot permanently blacklist the card.
    """
    import logging

    with _runs_lock:
        if index in _runs:
            return _runs[index]
        existing = _probe_inflight.get(index)
        if existing is None:
            flight = _CardProbeFlight()
            _probe_inflight[index] = flight
            leader = True
        else:
            flight = existing
            leader = False

    if not leader:
        flight.done.wait()
        if flight.error is not None:
            raise flight.error
        return bool(flight.result)

    log = logging.getLogger("kara_align")
    cache_result = False
    outcome_value: bool = False
    outcome_error: Optional[BaseException] = None
    try:
        # Lazy import avoids reversing the gpu -> recovery/process module
        # import order; both modules import gpu at import time.
        from .align.backends.rocm_process import (
            WorkerHandshakeTimeoutError,
            run_managed_process,
        )

        result = run_managed_process(
            [_probe_python_executable(), "-c", _PROBE, str(index)],
            timeout_s=120.0,
            handshake_timeout_s=30.0,
        )
        outcome_value = result.returncode == 0
        cache_result = True
        if not outcome_value:
            raw_err = getattr(result, "stderr", b"") or b""
            detail = (
                raw_err.decode("utf-8", errors="replace").strip()[-300:]
                if isinstance(raw_err, (bytes, bytearray))
                else str(raw_err).strip()[-300:]
            )
            log.warning(
                "ROCm card probe cuda:%s exited with code %s%s",
                index, result.returncode, f": {detail}" if detail else "",
            )
        return outcome_value
    except (OSError, subprocess.TimeoutExpired) as exc:
        if _is_managed_worker_failure(exc):
            outcome_error = exc
            raise
        is_handshake_timeout = (
            isinstance(exc, WorkerHandshakeTimeoutError)
            or type(exc).__name__ == "WorkerHandshakeTimeoutError"
        )
        log.warning(
            "ROCm card probe cuda:%s failed (%s: %s)%s",
            index, type(exc).__name__, exc,
            " [transient handshake timeout, not cached]" if is_handshake_timeout else "",
        )
        if is_handshake_timeout:
            cache_result = False
            outcome_value = False
            return False
        cache_result = True
        outcome_value = False
        return False
    except BaseException as exc:
        outcome_error = exc
        raise
    finally:
        with _runs_lock:
            if _probe_inflight.get(index) is flight:
                _probe_inflight.pop(index, None)
            flight.result = outcome_value
            flight.error = outcome_error
            if cache_result and outcome_error is None:
                _runs[index] = outcome_value
            flight.done.set()


def _failure_brief(exc: BaseException) -> str:
    """A short, safe description for a failed torch observation."""
    try:
        detail = str(exc)
    except Exception:
        detail = ""
    text = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return text if len(text) <= 300 else text[:297] + "..."


def _runtime_failure_kind(exc: BaseException) -> GpuFailureKind:
    """Keep specific deterministic diagnoses; otherwise fail closed as execution."""
    if isinstance(exc, GpuDeviceSelectionFailure):
        return GpuFailureKind.ROCM_DEVICE_PROBE_FAILED
    try:
        # Selection diagnostics may wrap a deeper HIP error.  Follow the same
        # bounded explicit chain as the public classifier so an OOM/assert/
        # mismatch cause is not erased by a generic outer wrapper.
        kind = classify_gpu_failure(exc)
    except Exception:
        kind = None
    if kind in {
        GpuFailureKind.OUT_OF_MEMORY,
        GpuFailureKind.CONTEXT_CORRUPTION,
        GpuFailureKind.GPU_INCOMPATIBLE,
    }:
        return kind
    # There is no selected device on which a transient launch could be
    # retried, and an unlabelled runtime query failure is still a GPU fault.
    return GpuFailureKind.GPU_EXECUTION_FAILURE


_ROCM_RECOVERY_MODULE = __package__ + ".align.backends.rocm_recovery"


def _loaded_rocm_failure_state() -> Any:
    """Read current-PID breaker state only if recovery is already imported.

    Selection must reject work in a quarantined parent process without
    importing torch, recovery, or any backend on ordinary CPU/explicit paths.
    The registry lookup is pure Python and is a no-op in a fresh process.
    """
    recovery = sys.modules.get(_ROCM_RECOVERY_MODULE)
    if recovery is None:
        return None
    state_reader = getattr(recovery, "rocm_failure_state", None)
    if not callable(state_reader):
        return None
    try:
        return state_reader()
    except Exception:
        return None


def _active_rocm_breaker_failure(stage: str) -> Optional[GpuDeviceSelectionFailure]:
    """Build a typed refusal when this PID already carries a ROCm breaker."""
    state = _loaded_rocm_failure_state()
    if state is None:
        return None
    try:
        message = getattr(state, "message", "")
        original = RuntimeError(message) if isinstance(message, str) else RuntimeError()
        cause_kind = _runtime_failure_kind(original)
        pid = getattr(state, "pid", os.getpid())
        device = getattr(state, "device", None)
    except Exception:
        cause_kind = GpuFailureKind.GPU_EXECUTION_FAILURE
        pid, device = os.getpid(), None
    return GpuDeviceSelectionFailure(
        f"ROCm 进程保护已触发：PID {pid} 的 GPU 上下文已隔离"
        f"（设备 {device!r}），拒绝继续查询、加载或选择 GPU 设备",
        stage=stage,
        cause_kind=cause_kind,
    )


def _reject_active_rocm_breaker(stage: str) -> None:
    failure = _active_rocm_breaker_failure(stage)
    if failure is not None:
        raise failure


def _strong_parent_query_diagnosis(exc: BaseException) -> Optional[GpuFailureKind]:
    """Find a strong diagnosis only when the public classifier surfaces it.

    Walking the same explicit-cause/implicit-context precedence as the public
    classifier keeps an unrelated implicit context from poisoning a PID when
    the current exception (or an explicit cause) was already classified as a
    non-GPU configuration error.
    """
    kind = classify_gpu_failure(exc)
    if kind not in {
        GpuFailureKind.OUT_OF_MEMORY,
        GpuFailureKind.CONTEXT_CORRUPTION,
        GpuFailureKind.GPU_INCOMPATIBLE,
        GpuFailureKind.TRANSIENT_LAUNCH,
        GpuFailureKind.GPU_EXECUTION_FAILURE,
    }:
        return None
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    for _ in range(_MAX_EXCEPTION_CHAIN + 1):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        if _is_managed_worker_failure(current):
            return None
        strong = _strong_own_gpu_diagnosis(current)
        if strong is not None:
            return strong
        if _classify_single_exception(current) in {
            GpuFailureKind.NOT_GPU,
            GpuFailureKind.ROCM_DEVICE_PROBE_FAILED,
        }:
            return None
        nxt = _next_exception(current)
        if nxt is None:
            return None
        current = nxt
    return None


@contextmanager
def _rocm_parent_query_guard() -> Iterator[None]:
    """Serialize a parent/diagnostic query with the shared ROCm execution lock.

    The breaker is checked only after acquiring that same lock: a concurrent
    failure may have quarantined this PID between an earlier look and the
    actual query.  ``RLock`` keeps nested parent helpers re-entrant.
    """
    from .align.backends import rocm_recovery

    with rocm_recovery.rocm_execution_guard():
        _reject_active_rocm_breaker("process_breaker")
        yield


def _trip_parent_rocm_breaker(device: str, exc: BaseException) -> str:
    """Quarantine this PID under the same execution lock as recovery."""
    from .align.backends import rocm_recovery

    with rocm_recovery.rocm_execution_guard():
        target = device
        if not target:
            target = rocm_recovery.rocm_selected_device() or "cuda:0"
        rocm_recovery.enter_rocm_failure(target, exc)
        return rocm_recovery.rocm_selected_device() or target


def _stop_for_parent_rocm_failure(
    exc: BaseException, *, stage: str, device: str,
    attempted: tuple[int, ...] = (),
    ambient_exc: Optional[BaseException] = None,
) -> None:
    """Stop HIP queries and raise a backend-catchable selection failure.

    Ordinary property/probe errors return without side effects and remain
    skippable.  Only an explicit strong runtime diagnosis on the current
    exception (or its explicit cause) reaches breaker registration.
    """
    from .align.backends import rocm_recovery

    with rocm_recovery.rocm_execution_guard():
        saved = _detach_ambient_context(exc, ambient_exc)
        try:
            diagnosis = _strong_parent_query_diagnosis(exc)
            if diagnosis is None:
                return
            target = _trip_parent_rocm_breaker(device, exc)
            cause_kind = _runtime_failure_kind(exc)
            raise GpuDeviceSelectionFailure(
                f"ROCm 父进程在 {stage} 查询显卡 {target} 时遇到强运行时故障"
                f"（{diagnosis.value}）：{_failure_brief(exc)}；"
                "已停止后续 HIP 查询并将当前 PID 登记为不可再使用 GPU",
                stage=stage,
                attempted=attempted,
                cause_kind=cause_kind,
            ) from exc
        finally:
            _restore_detached_context(saved)


def _collect_rocm_candidates_locked(
    torch: Any,
) -> tuple[int, list[tuple[bool, int, int]], list[tuple[int, BaseException]]]:
    """Query ROCm card count and properties while holding the parent-query guard."""
    _reject_active_rocm_breaker("process_breaker")
    ambient = sys.exc_info()[1]
    try:
        count = torch.cuda.device_count()
    except Exception as exc:
        if _is_managed_worker_failure(exc):
            raise
        _stop_for_parent_rocm_failure(
            exc, stage="device_count", device="", ambient_exc=ambient,
        )
        raise GpuDeviceSelectionFailure(
            f"ROCm 报告 CUDA 可用，但读取设备数量失败：{_failure_brief(exc)}",
            stage="device_count",
            cause_kind=_runtime_failure_kind(exc),
        ) from exc
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise GpuDeviceSelectionFailure(
            f"ROCm 报告 CUDA 可用，但设备数量无效：{count!r}",
            stage="device_count",
            cause_kind=GpuFailureKind.GPU_EXECUTION_FAILURE,
        )

    ranked: list[tuple[bool, int, int]] = []
    property_failures: list[tuple[int, BaseException]] = []
    queried: list[int] = []
    for i in range(count):
        queried.append(i)
        ambient = sys.exc_info()[1]
        try:
            props = torch.cuda.get_device_properties(i)
            integrated = bool(getattr(props, "is_integrated", False))
            raw_memory = props.total_memory
            memory = operator.index(raw_memory)
            if isinstance(raw_memory, bool) or memory < 0:
                raise ValueError(f"invalid total_memory: {raw_memory!r}")
            # discrete before integrated (which can report more, shared,
            # memory), then the most memory, then the original index.
            ranked.append((integrated, -memory, i))
        except Exception as exc:
            if _is_managed_worker_failure(exc):
                raise
            _stop_for_parent_rocm_failure(
                exc,
                stage="device_properties",
                device=f"cuda:{i}",
                attempted=tuple(queried),
                ambient_exc=ambient,
            )
            # An unusable card's metadata must not hide another usable card.
            property_failures.append((i, exc))
    ambient = sys.exc_info()[1]
    try:
        ranked.sort()
    except Exception as exc:
        if _is_managed_worker_failure(exc):
            raise
        _stop_for_parent_rocm_failure(
            exc,
            stage="device_properties",
            device="",
            attempted=tuple(queried),
            ambient_exc=ambient,
        )
        # Ranking contains only validated bool/int tuples, so this is a
        # defensive catch for unusual numeric/index overrides.
        raise GpuDeviceSelectionFailure(
            f"ROCm 报告 CUDA 可用，但显卡属性无法排序：{_failure_brief(exc)}",
            stage="device_properties",
            attempted=tuple(range(count)),
            cause_kind=_runtime_failure_kind(exc),
        ) from exc
    return count, ranked, property_failures


def _probe_rocm_cuda_device(torch: Any) -> str:
    """Select an explicit ``cuda:N`` without holding the ROCm lock across child probes."""
    with _rocm_parent_query_guard():
        count, ranked, property_failures = _collect_rocm_candidates_locked(torch)

    attempted: list[int] = []
    probe_error: Optional[BaseException] = None
    for _integrated, _neg_memory, i in ranked:
        attempted.append(i)
        try:
            runs = _card_runs(i)
        except Exception as exc:
            if _is_managed_worker_failure(exc):
                # Admission blocked or cleanup unconfirmed is a process
                # safety boundary, not evidence that this card is bad.  It
                # must reach the caller without being converted to CPU
                # selection or hidden while trying another card.
                raise
            if probe_error is None:
                probe_error = exc
            continue
        if runs:
            with _rocm_parent_query_guard():
                _reject_active_rocm_breaker("process_breaker")
            return f"cuda:{i}"

    if not ranked:
        first_i, first_exc = property_failures[0]
        raise GpuDeviceSelectionFailure(
            "ROCm 报告 CUDA 可用，但无法读取任何显卡属性"
            f"（首个 cuda:{first_i}：{_failure_brief(first_exc)}）",
            stage="device_properties",
            attempted=tuple(range(count)),
            cause_kind=_runtime_failure_kind(first_exc),
        ) from first_exc

    if property_failures:
        first_exc = property_failures[0][1]
        cause_kind = _runtime_failure_kind(first_exc)
        detail = (
            f"；另有 {len(property_failures)} 张卡属性读取失败"
            f"（首个 cuda:{property_failures[0][0]}：{_failure_brief(first_exc)}）"
        )
    elif probe_error is not None:
        cause_kind = _runtime_failure_kind(probe_error)
        detail = f"；探测异常：{_failure_brief(probe_error)}"
    else:
        cause_kind = GpuFailureKind.GPU_EXECUTION_FAILURE
        detail = ""
    raise GpuDeviceSelectionFailure(
        f"ROCm 报告 CUDA 可用，但自动探测没有找到可运行的显卡"
        f"（已探测 {attempted}）{detail}",
        stage="launch_probe",
        # Every card was observed, including one whose properties failed.
        attempted=tuple(range(count)),
        cause_kind=cause_kind,
    )


def _probe_rocm_cuda_device_locked(torch: Any) -> str:
    """Compatibility helper; delegates to candidate collection + unlocked probe."""
    return _probe_rocm_cuda_device(torch)


def probed_cuda_device(torch: Any) -> Optional[str]:
    """Explicit selected device for backend use: ``"cuda:N"`` on ROCm, legacy ``"cuda"`` on CUDA.

    In particular device 0 is returned as ``"cuda:0"`` so a later normalizer
    cannot reinterpret a bare ``"cuda"`` as ``torch.cuda.current_device()``.
    ``None`` means none of this ROCm torch's installed kernels runs on any card
    here.  Call when ``torch.cuda.is_available()``.
    """
    if _loaded_rocm_failure_state() is not None:
        with _rocm_parent_query_guard():
            _reject_active_rocm_breaker("process_breaker")
    if not is_rocm(torch):
        return "cuda"
    with _rocm_parent_query_guard():
        _reject_active_rocm_breaker("process_breaker")
    try:
        return _probe_rocm_cuda_device(torch)
    except GpuDeviceSelectionFailure:
        # A legacy None means "all cards were tried and none could run".
        # Once quarantine was registered, selecting None would invite a
        # caller to load/fallback while this process still owns the poisoned
        # HIP context; surface the typed failure instead.
        if _loaded_rocm_failure_state() is not None:
            raise
        return None


def cuda_device(torch: Any) -> Optional[str]:
    """Compatibility spelling: ``"cuda"`` for ROCm index 0, otherwise :func:`probed_cuda_device`.

    New backend/recovery code must use :func:`probed_cuda_device` and keep its
    explicit index.  Call when ``torch.cuda.is_available()``.
    """
    selected = probed_cuda_device(torch)
    return "cuda" if selected == "cuda:0" else selected


def normalize_torch_device_request(requested: Any) -> str:
    """Normalize a device request once, without torch or validation side effects.

    ``None`` and strings containing only whitespace mean ``"auto"``.  Every
    string is stripped and lower-cased exactly once; its spelling is otherwise
    preserved (``" CUDA:0007 "`` becomes ``"cuda:0007"``).  Callers must use
    this returned key both for routing/breaker checks and final resolution.
    Configuration validity is deliberately :func:`resolve_torch_device`'s job.
    """
    if requested is None:
        return "auto"
    if not isinstance(requested, str):
        raise GpuConfigurationError(f"无效的设备配置：{requested!r}")
    return requested.strip().lower() or "auto"


def resolve_torch_device(torch: Any, requested: Any = "auto") -> str:
    """Resolve an original device request while preserving failure semantics.

    Explicit ``cpu``/``mps``/``cuda``/``cuda:N`` requests are validated
    without touching torch and never probed here.  Unsupported ROCm aliases
    and malformed explicit CUDA requests retain their
    :class:`GpuConfigurationError` semantics.  For ``auto``:

    * non-ROCm keeps the historical CUDA/MPS/CPU route and is never reported
      as a ROCm selection failure;
    * ROCm with CUDA unavailable takes the normal MPS/CPU route;
    * ROCm with CUDA available returns the explicit probed ``cuda:N`` or
      raises :class:`GpuDeviceSelectionFailure` when no card is runnable or
      the availability/properties query itself fails.

    A backend must let that exception trigger its explicit GPU-failure
    notification/CPU-fallback path instead of turning it into ``"cpu"``.
    """
    key = normalize_torch_device_request(requested)
    if key in {"cpu", "mps"}:
        return key
    if key != "auto":
        # Explicit configuration is not an auto-probe failure.  Validate
        # only, then refuse a valid GPU request while this PID is quarantined
        # (ROCm only — never block NVIDIA CUDA).
        normalize_cuda_device(key, allow_bare=True)
        if _loaded_rocm_failure_state() is not None or is_rocm(torch):
            with _rocm_parent_query_guard():
                return key
        return key
    if _loaded_rocm_failure_state() is not None:
        with _rocm_parent_query_guard():
            _reject_active_rocm_breaker("process_breaker")
    if is_rocm(torch):
        with _rocm_parent_query_guard():
            ambient = sys.exc_info()[1]
            try:
                available = bool(torch.cuda.is_available())
            except Exception as exc:
                if _is_managed_worker_failure(exc):
                    raise
                _stop_for_parent_rocm_failure(
                    exc, stage="availability", device="", ambient_exc=ambient,
                )
                raise GpuDeviceSelectionFailure(
                    f"ROCm 可用性查询失败：{_failure_brief(exc)}",
                    stage="availability",
                    cause_kind=_runtime_failure_kind(exc),
                ) from exc
        if available:
            return _probe_rocm_cuda_device(torch)
    else:
        # Non-ROCm is deliberately passed through unchanged: any CUDA query
        # error belongs to that backend and must not be labelled as ROCm.
        if torch.cuda.is_available() and (selected := cuda_device(torch)):
            return selected
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


_MAX_DEVICE_INDEX = (1 << 63) - 1
_CUDA_DEVICE_TEXT = re.compile(r"cuda(?::([0-9]+))?", re.ASCII)
_ROCM_ALIAS_TEXT = re.compile(r"rocm(?::.*)?", re.ASCII | re.IGNORECASE)


def _unsupported_rocm_alias(value: object) -> GpuConfigurationError:
    return GpuConfigurationError(
        f"不受支持的 ROCm 设备别名 {value!r}；请配置为 cuda 或 cuda:N（rocm/rocm:N 别名不受支持）"
    )


def normalize_cuda_device(value: Any, *, allow_bare: bool = False) -> str:
    """Canonicalise a CUDA selection as ``cuda:N`` without consulting runtime state.

    Explicit ``"cuda:N"`` / ``torch.device("cuda", N)`` always retain ``N``.
    Leading decimal zeros are normalised.  Bare ``"cuda"`` is rejected by
    default; ``allow_bare=True`` is only for an original configuration request
    or an already-selected plan, where bare CUDA means logical index 0 without
    reading ``torch.cuda.current_device()``.  Never use this to infer the
    actual device of a bare-device tensor.

    The ROCm aliases ``rocm`` and ``rocm:N`` are deliberately rejected with
    :class:`GpuConfigurationError`; this module does not half-support them.
    Non-CUDA values are configuration errors as well.
    """
    if isinstance(value, str):
        alias = value.strip().lower()
        if _ROCM_ALIAS_TEXT.fullmatch(alias):
            raise _unsupported_rocm_alias(value)
        match = _CUDA_DEVICE_TEXT.fullmatch(value)
        if match is None:
            raise GpuConfigurationError(
                f"无效的 CUDA 设备配置 {value!r}；应为 cuda 或规范十进制 cuda:N"
            )
        raw_index = match.group(1)
        if raw_index is None:
            if not allow_bare:
                raise GpuConfigurationError(
                    f"需要显式 cuda:N 设备索引，收到裸 {value!r}；原始请求须显式允许 allow_bare=True"
                )
            index = 0
        else:
            digits = raw_index.lstrip("0") or "0"
            maximum = str(_MAX_DEVICE_INDEX)
            if len(digits) > len(maximum) or (
                len(digits) == len(maximum) and digits > maximum
            ):
                raise GpuConfigurationError(f"CUDA 设备索引超出范围：{value!r}")
            index = int(digits)
        return f"cuda:{index}"

    # torch.device duck type: only read its pure type/index attributes.
    try:
        kind = getattr(value, "type", None)
        index = getattr(value, "index", None)
    except Exception as exc:
        raise GpuConfigurationError(f"无法读取 CUDA 设备配置：{value!r}") from exc
    if not isinstance(kind, str):
        raise GpuConfigurationError(f"无效的 CUDA 设备配置：{value!r}")
    if kind.lower() == "rocm" or _ROCM_ALIAS_TEXT.fullmatch(kind.lower()):
        raise _unsupported_rocm_alias(f"{kind}:{index}" if index is not None else kind)
    if kind != "cuda":
        raise GpuConfigurationError(f"不是 CUDA 设备：{value!r}")
    if index is None:
        if not allow_bare:
            raise GpuConfigurationError(
                f"需要显式 cuda:N 设备索引，收到裸 {value!r}；原始请求须显式允许 allow_bare=True"
            )
        index = 0
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index <= _MAX_DEVICE_INDEX:
        raise GpuConfigurationError(f"无效的 CUDA 设备索引：{value!r}")
    return f"cuda:{index}"


def _parent_device_name(torch: Any, argument: Any, index: int) -> Any:
    """Read a parent-side device name, quarantining only on a strong ROCm fault."""
    if not is_rocm(torch):
        return torch.cuda.get_device_name(argument)
    with _rocm_parent_query_guard():
        ambient = sys.exc_info()[1]
        try:
            return torch.cuda.get_device_name(argument)
        except Exception as exc:
            if _is_managed_worker_failure(exc):
                raise
            _stop_for_parent_rocm_failure(
                exc,
                stage="device_name",
                device=f"cuda:{index}",
                attempted=(index,),
                ambient_exc=ambient,
            )
            raise


def _parent_device_count(torch: Any) -> int:
    """Read the parent-side device count for descriptions."""
    if not is_rocm(torch):
        return torch.cuda.device_count()
    with _rocm_parent_query_guard():
        ambient = sys.exc_info()[1]
        try:
            return torch.cuda.device_count()
        except Exception as exc:
            if _is_managed_worker_failure(exc):
                raise
            _stop_for_parent_rocm_failure(
                exc, stage="device_count", device="", ambient_exc=ambient,
            )
            raise


def describe(torch: Any) -> str:
    """``"CUDA 12.8 · NVIDIA GeForce RTX 4070"`` / ``"ROCm (HIP 7.16) · AMD Radeon RX 7900 XT"`` for
    the device :func:`cuda_device` picks (call when ``torch.cuda.is_available()``)."""
    if _loaded_rocm_failure_state() is not None:
        with _rocm_parent_query_guard():
            _reject_active_rocm_breaker("process_breaker")
    # Non-ROCm CUDA must never enter the ROCm breaker or quarantine path.
    if not is_rocm(torch):
        name = torch.cuda.get_device_name(torch.device("cuda"))
        return f"CUDA {torch.version.cuda} · {name}"
    # Keep the explicit probed index even on ROCm device 0: ``torch.device("cuda")``
    # would instead consult current_device and could describe another card.
    with _rocm_parent_query_guard():
        _reject_active_rocm_breaker("process_breaker")
    dev_failed_stage = ""
    try:
        dev: Optional[str] = _probe_rocm_cuda_device(torch)
    except GpuDeviceSelectionFailure as exc:
        if _loaded_rocm_failure_state() is not None:
            raise
        dev = None
        dev_failed_stage = exc.stage
    if dev is None:
        if dev_failed_stage == "device_count":
            return f"ROCm (HIP {torch.version.hip}) · 无法读取显卡数量，使用 CPU"
        names = "、".join(
            _parent_device_name(torch, i, i)
            for i in range(_parent_device_count(torch))
        )
        return f"ROCm (HIP {torch.version.hip}) · 安装的 torch 不支持这里的显卡（{names}），使用 CPU"
    index = int(normalize_cuda_device(dev, allow_bare=True).split(":")[1])
    name = _parent_device_name(torch, torch.device(dev), index)
    return f"ROCm (HIP {torch.version.hip}) · {name}"
