"""Local Japanese ASR engine for audio-grounded reading annotation.

Supports cross-platform (Windows + macOS) inference via Hugging Face
``transformers`` Whisper models (no extra pip dependencies beyond ``[ml]``),
plus a zero-download fallback using MiliKara's built-in ``mms-ja`` CTC model.

Important runtime constraints:
* Portable launchers (``MiliKara.command`` / ``MiliKara.bat``) set
  ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``.  Inference always loads
  strictly with ``local_files_only=True``.  On-demand downloading runs in a
  child subprocess (``kara_align.reading.asr_download``) with those offline env
  vars cleared.
* Portable bundles do not ship ``accelerate``, so ``from_pretrained`` must
  never be called with ``low_cpu_mem_usage=True`` or ``device_map=...``.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import json
import logging
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..align.backends.wav2vec2_ctc import DEFAULT_MODEL_ID as MMS_MODEL_ID
from ..align.backends.wav2vec2_ctc import ML_HINT, _import_ml, resolve_device
from ..align.backends.rocm_recovery import (
    canonical_cuda_device,
    enter_rocm_failure,
    rocm_process_requires_recovery,
)
from ..gpu import (
    GpuConfigurationError,
    GpuDeviceSelectionFailure,
    GpuFailureKind,
    GpuInferenceError,
    classify_rocm_runtime_failure,
    is_rocm,
    normalize_cuda_device,
    normalize_torch_device_request,
)
from ..interfaces import CancelToken, Cancelled
from ..procs import NEW_GROUP, command, kill_tree
from ..project import store
from .hf_sources import SOURCE_LABELS, validate_custom_endpoint
from .japanese import is_kana_text, is_kanji, rule_segments, to_hiragana

DEFAULT_ASR_PRESET = "mms-dict"
MAX_SLICE_SECONDS = 28.0
MIN_SLICE_SECONDS = 0.1
SILENCE_RMS_DB = -60.0
LEGACY_PRESET_ALIASES: dict[str, str] = {
    "mms-ctc": "mms-dict",
    "kana-anime-whisper": "mms-dict",
    "kotoba-whisper": "mms-dict",
}

_ASR_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_LOCK = threading.Lock()
_BENIGN_GEN_WARNINGS_FILTERED = False
_WORKER_LOCAL_SOURCE: Optional[Path] = None
_WORKER_PHASE_SINK: Optional[Callable[[str], None]] = None
_ROCM_ASR_SNAPSHOT_PINS: dict[tuple[str, str], Any] = {}
_ROCM_ASR_PIN_LOCK = threading.Lock()
_ACTIVE_CALL_SNAPSHOT_PIN: contextvars.ContextVar = contextvars.ContextVar(
    "milkara_asr_snapshot_pin", default=None,
)
_ACTIVE_CALL_VERIFIED_SNAPSHOT: contextvars.ContextVar = contextvars.ContextVar(
    "milkara_asr_verified_snapshot", default=None,
)
_HOST_DECODE_ERROR_ATTR = "_asr_host_decode_error"
_NON_FALLBACK_EXCEPTION_TYPES = frozenset({
    "Cancelled", "WorkerAdmissionBlocked", "WorkerJobUnavailable",
    "WorkerSpawnCleanupError",
})
_NON_FALLBACK_REASON_CODES = frozenset({"cleanup_unconfirmed", "windows_job_unavailable"})


def _asr_in_cpu_worker() -> bool:
    return os.environ.get("MILIKARA_ASR_CPU_FALLBACK_WORKER") == "1"


def _bind_worker_local_source_for_cpu_fallback(snapshot: Path) -> None:
    """Only an isolated ASR worker may pin the one local snapshot it loads."""
    if not _asr_in_cpu_worker():
        raise RuntimeError("only an isolated ASR CPU worker may pin its local model source")
    candidate = Path(snapshot).resolve(strict=True)
    global _WORKER_LOCAL_SOURCE
    _WORKER_LOCAL_SOURCE = candidate


def _set_asr_worker_phase_sink(callback: Optional[Callable[[str], None]]) -> None:
    if callback is not None and not _asr_in_cpu_worker():
        raise RuntimeError("ASR worker phase sink is restricted to the CPU worker")
    global _WORKER_PHASE_SINK
    _WORKER_PHASE_SINK = callback


class AsrGpuError(GpuInferenceError):
    """A GPU ASR load/run failed; the caller must not silently retry it on CPU."""

    def __init__(self, message: str, *, stage: str, requested_device: Optional[str],
                 actual_device: Optional[str], cause_type: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.requested_device = requested_device
        self.actual_device = actual_device
        self.cause_type = cause_type


def _validate_asr_device_request(device: Any) -> None:
    """Reject malformed device requests with pure-text checks only.

    This runs before preparation, guards, torch import, or any runtime device
    query.  It deliberately validates the original spelling (rather than
    rewriting it) so the legacy CPU/MPS/non-ROCm paths retain their inputs.
    """
    if not isinstance(device, str):
        raise GpuConfigurationError(f"无效的 ASR 设备配置：需要字符串，收到 {type(device).__name__}")
    key = normalize_torch_device_request(device)
    if key in {"auto", "cpu", "mps"}:
        return
    normalize_cuda_device(key, allow_bare=True)


def _must_preserve_exception(exc: BaseException) -> bool:
    """Cancellation and managed-worker faults are never GPU fallbacks."""
    if isinstance(exc, Cancelled) or type(exc).__name__ in _NON_FALLBACK_EXCEPTION_TYPES:
        return True
    return getattr(exc, "reason_code", None) in _NON_FALLBACK_REASON_CODES


def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    required_kwargs: dict[str, Any],
    optional_kwargs: dict[str, Any],
    *,
    required_args: tuple[Any, ...] = (),
) -> Any:
    """Call ``fn`` forwarding optional kwargs only when accepted by its signature."""
    filtered = {k: v for k, v in optional_kwargs.items() if v is not None}
    if filtered:
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            if not has_var_kw:
                filtered = {k: v for k, v in filtered.items() if k in params}
        except (TypeError, ValueError):
            filtered = {}
    return fn(*required_args, **required_kwargs, **filtered)


_AMBIENT_EXCEPTIONS: contextvars.ContextVar[tuple[BaseException, ...]] = contextvars.ContextVar(
    "kara_align_asr_ambient_exceptions",
    default=(),
)


@contextlib.contextmanager
def _capture_ambient_exception():
    """Capture any enclosing unrelated exception so inner/outer ASR classifiers ignore it."""
    ambient = sys.exc_info()[1]
    prev = _AMBIENT_EXCEPTIONS.get()
    if ambient is None or any(item is ambient for item in prev):
        yield
        return
    token = _AMBIENT_EXCEPTIONS.set((*prev, ambient))
    try:
        yield
    finally:
        _AMBIENT_EXCEPTIONS.reset(token)


def _snapshot_verify_deadline(budgets: Any = None) -> float:
    secs = getattr(budgets, "snapshot_verify_s", 300.0) if budgets is not None else 300.0
    try:
        secs_f = float(secs)
    except (TypeError, ValueError):
        secs_f = 300.0
    if not (secs_f > 0):
        secs_f = 300.0
    return time.monotonic() + secs_f


def _rocm_runtime_is_recoverable(
    exc: BaseException,
    *,
    ambient: Optional[BaseException] = None,
) -> bool:
    """Whether an exception raised on an entered ROCm operation is a GPU fault."""
    if _must_preserve_exception(exc):
        return False
    from ..gpu import _detach_ambient_context, _restore_detached_context, _strong_host_gpu_diagnosis

    ambients = list(_AMBIENT_EXCEPTIONS.get())
    if ambient is not None and not any(item is ambient for item in ambients):
        ambients.append(ambient)
    saved_links: list[Any] = []
    for amb in ambients:
        saved_links.append(_detach_ambient_context(exc, amb))
    try:
        is_host_decode = bool(getattr(exc, _HOST_DECODE_ERROR_ATTR, False))
        if is_host_decode:
            # Host tokenizer/text-processing code may raise ordinary errors (even
            # mentioning "GPU", "processor", or host "out of memory").  Only an
            # explicit strong GPU diagnosis (excluding weak HIP enums, host OOM,
            # and implicit ambient context) indicates a deferred accelerator fault.
            return _strong_host_gpu_diagnosis(exc) is not None
        decision = classify_rocm_runtime_failure(
            exc, in_gpu_operation=True,
        )
        if not decision.is_rocm_recoverable:
            return False
        return True
    finally:
        for saved in reversed(saved_links):
            _restore_detached_context(saved)


def _run_asr_host_decode(call: Callable[[], Any]) -> Any:
    """Run tokenizer/text processing, marking ordinary host-side failures.

    A deferred HIP synchronisation error can first appear while a tensor is
    materialised for decoding; callers therefore still classify recognized
    HIP diagnostics before honouring this marker.  Ordinary tokenizer or text
    errors keep their exact type/message and must not trigger a GPU fallback.
    """
    try:
        return call()
    except Exception as exc:
        try:
            setattr(exc, _HOST_DECODE_ERROR_ATTR, True)
        except (AttributeError, TypeError):
            pass
        raise


def _validate_preprocessed_slice(audio_16k: Any) -> np.ndarray:
    """Validate worker-prepared audio without changing it in any way."""
    if not isinstance(audio_16k, np.ndarray):
        raise TypeError("preprocessed ASR 音频必须是 numpy.ndarray")
    if audio_16k.ndim != 1:
        raise ValueError("preprocessed ASR 音频必须是一维单声道数组")
    if audio_16k.dtype != np.float32:
        raise TypeError("preprocessed ASR 音频必须是 float32")
    if audio_16k.size <= 0:
        raise ValueError("preprocessed ASR 音频不能为空")
    max_len = int(MAX_SLICE_SECONDS * 16000)
    if audio_16k.size > max_len:
        raise ValueError(
            f"preprocessed ASR 音频超过最长切片边界 {max_len} 个采样点"
        )
    if not bool(np.isfinite(audio_16k).all()):
        raise ValueError("preprocessed ASR 音频包含 NaN 或 Inf")
    if float(np.max(np.abs(audio_16k))) > 1.0:
        raise ValueError("preprocessed ASR 音频幅度超出 [-1, 1] 边界")
    return audio_16k


def _asr_gpu_error_from(
    exc: BaseException,
    message: str,
    *,
    stage: str,
    requested_device: Any,
    actual_device: Any,
) -> AsrGpuError:
    return AsrGpuError(
        f"{message}（{type(exc).__name__}）",
        stage=stage,
        requested_device=None if requested_device is None else str(requested_device),
        actual_device=None if actual_device is None else str(actual_device),
        cause_type=type(exc).__name__,
    )


def _rocm_gpu_candidate(requested: object) -> bool:
    try:
        key = normalize_torch_device_request(requested)
    except GpuConfigurationError:
        return False
    return key in {"auto", "cuda"} or key.startswith("cuda:")


def _is_asr_source_failure(exc: BaseException) -> bool:
    return (
        bool(getattr(exc, "source_failure", False))
        and getattr(exc, "gpu_failure_confirmed", None) is False
    )


def _asr_source_failure(
    message: str,
    exc: Optional[BaseException] = None,
    *,
    source_unavailable: Optional[bool] = None,
    snapshot_path: Any = None,
    fingerprint: Optional[str] = None,
):
    """Build a typed snapshot/host preparation error, never a GPU error.

    Missing/unreadable snapshots and on-disk drift are independent of the
    ROCm runtime.  They must not register the process breaker, evict a model
    as GPU-failed, notify as a ROCm failure, or bind a CPU fallback to a
    GPU fault that never happened.
    """
    from .asr_cpu_worker import _asr_pin_failure, _snapshot_error_is_unavailable

    unavailable = (
        _snapshot_error_is_unavailable(exc) if source_unavailable is None
        else bool(source_unavailable)
    )
    typed = _asr_pin_failure(
        message, exc if exc is not None else FileNotFoundError(message),
        source_unavailable=unavailable,
    )
    if snapshot_path:
        typed.model_snapshot = str(snapshot_path)
    if fingerprint:
        typed.model_snapshot_fingerprint = str(fingerprint)
    return typed


def _guard_rocm_polluted_parent(
    device: object, *, stage: str, requires_recovery: Optional[bool] = None,
) -> None:
    """Refuse new GPU work when this ROCm process's context is already failed.

    The process breaker is set only after a real ROCm failure.  Explicit
    CPU/MPS requests stay allowed, and non-ROCm processes never see the
    breaker.  This is an ASR-local safety gate, not worker isolation or the
    product-level GPU-failure notification path.
    """
    if requires_recovery is None:
        requires_recovery = rocm_process_requires_recovery()
    if not requires_recovery:
        return
    if not _rocm_gpu_candidate(device):
        return
    requested = str(device)
    raise AsrGpuError(
        f"ROCm 进程保护已触发；ASR 不会在已故障的父进程中对 {requested!r} 执行 GPU 操作",
        stage=stage, requested_device=requested, actual_device=None,
        cause_type="RocmProcessRequiresRecovery",
    )


def _record_rocm_process_failure(device: str, exc: BaseException) -> None:
    """Mark the PID unusable for further GPU work after an ASR ROCm failure."""
    try:
        enter_rocm_failure(device, exc)
    except GpuInferenceError:
        _log.exception("无法登记 ASR ROCm 故障进程状态（设备 %s）", device)


def _pin_error_snapshot(exc: BaseException, snapshot: Any, *, pin: Any = None,
                        fingerprint: Optional[str] = None) -> None:
    """Carry the exact GPU-loaded snapshot across the fallback boundary."""
    if not isinstance(exc, AsrGpuError):
        return
    if snapshot and not getattr(exc, "model_snapshot", None):
        exc.model_snapshot = str(pin.path if pin is not None else snapshot)
    if not getattr(exc, "model_snapshot_fingerprint", None):
        value = pin.fingerprint if pin is not None else fingerprint
        if value:
            exc.model_snapshot_fingerprint = str(value)


def _reset_asr_snapshot_pins_for_tests() -> None:
    with _ROCM_ASR_PIN_LOCK:
        _ROCM_ASR_SNAPSHOT_PINS.clear()


def _reset_cache() -> None:
    """Restore the parent ASR cache to a fresh-process state for tests."""
    with _LOCK:
        _ASR_CACHE.clear()
    _reset_asr_snapshot_pins_for_tests()


def _remember_asr_snapshot_pin(preset: AsrPreset, pin: Any) -> None:
    key = (preset.engine, preset.model_id)
    with _ROCM_ASR_PIN_LOCK:
        existing = _ROCM_ASR_SNAPSHOT_PINS.get(key)
        if existing is None:
            _ROCM_ASR_SNAPSHOT_PINS[key] = pin
        elif existing.fingerprint != pin.fingerprint or existing.path != pin.path:
            raise RuntimeError("ASR 进程已固定另一份模型快照，拒绝切换 expected snapshot")


def _has_remembered_asr_snapshot_pin(preset: AsrPreset) -> bool:
    with _ROCM_ASR_PIN_LOCK:
        return (preset.engine, preset.model_id) in _ROCM_ASR_SNAPSHOT_PINS


def _adopt_verified_session_pin(
    preset: AsrPreset,
    pin: Any,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> Any:
    """Remember a just-built/verified session pin without hashing it again."""
    try:
        _remember_asr_snapshot_pin(preset, pin)
        return pin
    except RuntimeError as race:
        return _verified_racing_asr_snapshot_pin(preset, pin, race, cancel=cancel, deadline=deadline)


def _existing_asr_snapshot_pin(
    preset: AsrPreset,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> Any:
    from .asr_cpu_worker import _asr_pin_failure, _snapshot_error_is_unavailable, verify_snapshot_pin

    with _ROCM_ASR_PIN_LOCK:
        pin = _ROCM_ASR_SNAPSHOT_PINS.get((preset.engine, preset.model_id))
    if pin is None:
        return None
    try:
        return _call_with_supported_kwargs(
            verify_snapshot_pin,
            {"pin": pin},
            {"cancel": cancel, "deadline": deadline},
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR 固定模型快照校验失败", exc,
            source_unavailable=_snapshot_error_is_unavailable(exc),
        ) from exc


def _verified_racing_asr_snapshot_pin(
    preset: AsrPreset,
    candidate: Any,
    conflict: BaseException,
    *,
    snapshot_path: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> Any:
    """Verify the pin that won a concurrent first-use race against this request.

    The winner being present is not sufficient: another caller may have chosen
    a different snapshot between our initial lookup and remember attempt.  The
    winner must still verify and match the candidate we just built as well as
    every explicit expected path/fingerprint supplied by the caller.
    """
    from .asr_cpu_worker import (
        AsrCpuFallbackError,
        _asr_pin_failure,
        verify_snapshot_pin,
    )

    try:
        winner = _existing_asr_snapshot_pin(preset, cancel=cancel, deadline=deadline)
    except AsrCpuFallbackError as exc:
        # The prepared race winner is validated as snapshot preparation, not
        # as an unavailable new source selected during setup.
        underlying = getattr(exc, "__cause__", None) or exc
        raise _asr_pin_failure(
            "ASR 无法校验并发固定的期望模型快照", underlying,
        ) from underlying
    if winner is None:
        raise _asr_pin_failure(
            "ASR 无法确认并发固定的唯一期望模型快照", conflict,
        ) from conflict
    try:
        winner = _call_with_supported_kwargs(
            verify_snapshot_pin,
            {"pin": winner},
            {"cancel": cancel, "deadline": deadline},
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR 无法校验并发固定的期望模型快照", exc,
        ) from exc
    if winner.path != candidate.path or winner.fingerprint != candidate.fingerprint:
        raise _asr_pin_failure(
            "ASR 并发固定了另一份模型快照，拒绝切换本次期望的 snapshot",
            conflict,
        ) from conflict
    if snapshot_path is not None:
        try:
            requested_path = str(Path(snapshot_path).resolve(strict=True))
        except (OSError, ValueError, RuntimeError) as exc:
            raise _asr_pin_failure(
                "ASR 并发回退无法解析本次请求的失败样本快照路径", exc,
            ) from exc
        if winner.path != requested_path or candidate.path != requested_path:
            raise _asr_pin_failure(
                "ASR 并发回退固定的快照与请求的 expected snapshot 不一致",
                conflict,
            ) from conflict
    if expected_fingerprint is not None and (
        winner.fingerprint != expected_fingerprint
        or candidate.fingerprint != expected_fingerprint
    ):
        raise _asr_pin_failure(
            "ASR 并发回退固定的快照与请求的 expected fingerprint 不一致",
            conflict,
        ) from conflict
    return winner


def _ensure_asr_snapshot_pin(
    preset: AsrPreset,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> Any:
    """Choose one complete snapshot on first use and verify it on every later use.

    This happens before the parent's GPU guard/device probe/load so a failure
    can never re-resolve a newer on-disk snapshot for its CPU fallback.
    """
    from .asr_cpu_worker import _asr_pin_failure, _snapshot_error_is_unavailable, build_snapshot_pin

    effective_deadline = _snapshot_verify_deadline() if deadline is None else deadline
    existing = _existing_asr_snapshot_pin(preset, cancel=cancel, deadline=effective_deadline)
    if existing is not None:
        return existing
    try:
        raw = find_local_snapshot(preset.model_id)
    except Cancelled:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR 无法定位可固定的本地完整模型快照", exc,
            source_unavailable=_snapshot_error_is_unavailable(exc),
        ) from exc
    if raw is None:
        return None
    try:
        pin = _call_with_supported_kwargs(
            build_snapshot_pin,
            {},
            {"cancel": cancel, "deadline": effective_deadline},
            required_args=(raw,),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR 无法固定完整模型快照", exc,
            source_unavailable=_snapshot_error_is_unavailable(exc),
        ) from exc
    try:
        _remember_asr_snapshot_pin(preset, pin)
    except RuntimeError as exc:
        # A concurrent first use won the race.  Only an identical, verified
        # pin is acceptable; a different snapshot stays a hard rejection.
        return _verified_racing_asr_snapshot_pin(
            preset, pin, exc, cancel=cancel, deadline=effective_deadline,
        )
    return pin


def _fallback_snapshot_pin(
    preset: AsrPreset,
    *,
    snapshot_path: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    session: Any = None,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> Any:
    """Resolve once, then require the same path + full manifest fingerprint."""
    from .asr_cpu_worker import (
        AsrSnapshotPin,
        _asr_pin_failure,
        _snapshot_error_is_unavailable,
        build_snapshot_pin,
        verify_snapshot_pin,
    )

    effective_deadline = _snapshot_verify_deadline() if deadline is None else deadline
    if session is not None:
        return _call_with_supported_kwargs(
            session.pin_snapshot_for_fallback,
            {"snapshot_path": snapshot_path, "expected_fingerprint": expected_fingerprint},
            {"cancel": cancel, "deadline": effective_deadline},
        )
    existing = _existing_asr_snapshot_pin(preset, cancel=cancel, deadline=effective_deadline)
    if existing is not None:
        if snapshot_path is not None:
            try:
                actual_path = str(Path(snapshot_path).resolve(strict=True))
            except OSError as exc:
                raise _asr_pin_failure(
                    "ASR 失败样本快照路径不可用", exc, source_unavailable=True,
                ) from exc
            if actual_path != existing.path:
                raise _asr_pin_failure(
                    "ASR 失败样本快照与进程已固定 expected snapshot 不一致",
                )
        if expected_fingerprint is not None and expected_fingerprint != existing.fingerprint:
            raise _asr_pin_failure(
                "ASR 失败样本指纹与进程已固定 expected fingerprint 不一致",
            )
        return existing
    try:
        raw = snapshot_path if snapshot_path is not None else find_local_snapshot(preset.model_id)
    except Cancelled:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR CPU 回退无法定位固定模型快照", exc,
            source_unavailable=_snapshot_error_is_unavailable(exc),
        ) from exc
    if raw is None:
        raise _asr_pin_failure(
            "ASR 模型没有可供 CPU 回退使用的本地完整快照",
            source_unavailable=True,
        )
    try:
        pin = _call_with_supported_kwargs(
            build_snapshot_pin,
            {"expected_fingerprint": expected_fingerprint},
            {"cancel": cancel, "deadline": effective_deadline},
            required_args=(raw,),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise _asr_pin_failure(
            "ASR CPU 回退无法固定完整模型快照", exc,
            source_unavailable=_snapshot_error_is_unavailable(exc),
        ) from exc
    try:
        _remember_asr_snapshot_pin(preset, pin)
    except RuntimeError as exc:
        return _verified_racing_asr_snapshot_pin(
            preset, pin, exc,
            snapshot_path=snapshot_path,
            expected_fingerprint=expected_fingerprint,
            cancel=cancel,
            deadline=effective_deadline,
        )
    return pin


class _WhisperGenWarningFilter(logging.Filter):
    """Suppress known harmless transformers 4.5x Whisper `.generate()` chatter."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING:
            return True
        msg = record.getMessage()
        if msg.startswith("`generation_config` default values have been modified"):
            return False
        if msg.startswith("A custom logits processor of type ") and "SuppressTokens" in msg:
            return False
        return True


def _install_whisper_warning_filter() -> None:
    global _BENIGN_GEN_WARNINGS_FILTERED
    if _BENIGN_GEN_WARNINGS_FILTERED:
        return
    logger = logging.getLogger("transformers.generation.utils")
    if not any(isinstance(f, _WhisperGenWarningFilter) for f in logger.filters):
        logger.addFilter(_WhisperGenWarningFilter())
    _BENIGN_GEN_WARNINGS_FILTERED = True


@dataclass(frozen=True)
class AsrPreset:
    name: str
    model_id: str
    label: str
    size_hint: str
    license: str
    output_script: str  # "mms_dict" | "kana" | "mixed"
    engine: str  # "mms_dict" | "whisper" | "qwen2_5_omni" | "qwen3_asr"
    requires_download: bool
    notes: str


ASR_PRESETS: tuple[AsrPreset, ...] = (
    AsrPreset(
        name="mms-dict",
        model_id=MMS_MODEL_ID,
        label="内置歌声词典优选（推荐 · 免额外下载）",
        size_hint="已内置",
        license="CC-BY-NC-SA-4.0",
        output_script="mms_dict",
        engine="mms_dict",
        requires_download=False,
        notes="先用自带日语歌声模型直接对词典多音字候选声学打分，零幻觉、免下载、速度快；极端异常词辅以音拍解码补救",
    ),
    AsrPreset(
        name="kana-whisper",
        model_id="sbintuitions/kana-whisper",
        label="Kana Whisper（假名直出 · 补抓当て字）",
        size_hint="约 3.2 GB",
        license="MIT",
        output_script="kana",
        engine="whisper",
        requires_download=True,
        notes="内置词典声学优选后，用假名直出 Whisper 补抓词典外当て字与特殊唱法",
    ),
    AsrPreset(
        name="qwen2.5-omni",
        model_id="Qwen/Qwen2.5-Omni-3B",
        label="Qwen2.5-Omni 3B（多模态 · 照歌词听读音）",
        size_hint="约 7 GB",
        license="Apache-2.0",
        output_script="mixed",
        engine="qwen2_5_omni",
        requires_download=True,
        notes="同时输入歌词原文与歌声，直接按实际唱音输出平假名，抓冷门当て字最强（仅加载 Thinker，建议 16 GB+ 内存）",
    ),
    AsrPreset(
        name="qwen3-asr",
        model_id="Qwen/Qwen3-ASR-1.7B",
        label="Qwen3-ASR 1.7B（歌声强抗噪 ASR）",
        size_hint="约 3.5 GB",
        license="Apache-2.0",
        output_script="mixed",
        engine="qwen3_asr",
        requires_download=True,
        notes="原生针对歌声与混响训练的新一代日语 ASR（内置 Apache-2.0 兼容层，离线开箱可用）",
    ),
)

_PRESETS_BY_NAME = {p.name: p for p in ASR_PRESETS}
ASR_PRESET_NAMES = tuple(p.name for p in ASR_PRESETS)


class AsrModelNotDownloadedError(RuntimeError):
    """Raised when a local ASR preset has not been downloaded to cache yet."""

    def __init__(self, preset: AsrPreset) -> None:
        super().__init__(f"本地语音识别模型「{preset.label}」尚未下载，请先点击“下载模型”")
        self.preset = preset


def normalize_preset_name(name: str) -> str:
    return LEGACY_PRESET_ALIASES.get(name, name)


def is_known_preset(name: str) -> bool:
    return normalize_preset_name(name) in _PRESETS_BY_NAME


def get_preset(name: str) -> AsrPreset:
    canon = normalize_preset_name(name)
    if canon not in _PRESETS_BY_NAME:
        raise ValueError(f"未知的语音识别预设 {name!r}（可选：{', '.join(ASR_PRESET_NAMES)}）")
    return _PRESETS_BY_NAME[canon]


def _repo_folder_name(model_id: str) -> str:
    return "models--" + model_id.replace("/", "--")


def _cache_targets_bundled(cache_dir: Path, model_id: str) -> bool:
    name = _repo_folder_name(model_id)
    if store.is_bundled_models_path(cache_dir) or store.is_bundled_models_path(cache_dir / name):
        return True
    try:
        return store.is_bundled_models_path((cache_dir / name).resolve(strict=False))
    except OSError:
        return True


def asr_cache_dir(model_id: str) -> Optional[Path]:
    """Return ``<models>/asr`` for HF repo IDs, copying an existing HF hub cache if present.

    Returns ``None`` if ``model_id`` is already an absolute local directory/file path.
    """
    p = Path(model_id).expanduser()
    if p.is_absolute():
        try:
            if p.exists():
                return None
        except OSError:
            return None
    d = store.models_dir("asr")
    name = _repo_folder_name(model_id)
    if (d / name).exists() and not _cache_targets_bundled(d, model_id):
        return d
    bundled = store.bundled_models_dir("asr")
    if bundled is not None:
        snaps = bundled / name / "snapshots"
        try:
            if snaps.is_dir() and any(s.is_dir() for s in snaps.iterdir()):
                return bundled
        except OSError:
            pass
    if not (d / name).exists():
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        src = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub")) / name
        if src.is_dir():
            tmp = d / (name + ".part")
            tmp_guarded = False
            try:
                store.assert_not_bundled_write_target(tmp, what="ASR 模型缓存临时目录")
                store.assert_not_bundled_write_target(d / name, what="ASR 模型缓存目录")
                tmp_guarded = True
                _rmtree_force(tmp)
                shutil.copytree(src, tmp, symlinks=os.name != "nt")
                os.replace(tmp, d / name)
            except (OSError, RuntimeError):
                if tmp_guarded:
                    _rmtree_force(tmp)
    return d


_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_ARCHIVE_SUFFIXES = (".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz")
_DRIVE_REL_RE = re.compile(r"^[A-Za-z]:(?![\\/])")


def _strip_path_quotes(raw: str) -> str:
    s = (raw or "").strip()
    while len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def validate_local_dir_path(raw: str | Path) -> tuple[Optional[Path], Optional[str]]:
    """Validate user-supplied local model path (reject empty, UNC, drive-relative, non-absolute)."""
    s = _strip_path_quotes(str(raw or ""))
    if not s:
        return None, "请先选择或输入本地模型文件夹路径"
    if "\x00" in s:
        return None, "路径包含非法字符"
    if s.startswith(("\\\\", "//")):
        return None, "不支持网络共享路径（UNC 路径），请使用本机磁盘目录"
    if _DRIVE_REL_RE.match(s):
        return None, "本地模型目录必须是完整的绝对路径（例如 C:\\models\\...）"
    p = Path(s).expanduser()
    if not p.is_absolute():
        return None, "本地模型目录必须是绝对路径"
    return p, None


def _is_safe_shard_name(shard: str) -> bool:
    if not isinstance(shard, str) or not shard or "\x00" in shard:
        return False
    if "/" in shard or "\\" in shard or ":" in shard or shard in (".", ".."):
        return False
    p = Path(shard)
    return p.name == shard and not p.is_absolute() and ".." not in p.parts


def _allowed_symlink_roots(resolved: Path) -> tuple[Path, ...]:
    res = resolved.resolve()
    if res.parent.name == "snapshots" and (res.parent.parent / "blobs").is_dir():
        return (res, (res.parent.parent / "blobs").resolve())
    return (res,)


def _is_contained_path(path: Path, allowed_roots: tuple[Path, ...]) -> bool:
    try:
        real = path.resolve(strict=True)
        return any(real.is_relative_to(root) for root in allowed_roots)
    except (OSError, RuntimeError):
        return False


def _rmtree_force(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return

    def _on_err(func, p, _exc):
        try:
            parent = os.path.dirname(p)
            if parent:
                os.chmod(parent, stat.S_IRWXU)
        except OSError:
            pass
        try:
            os.chmod(p, stat.S_IRWXU)
        except OSError:
            pass
        try:
            func(p)
        except OSError:
            pass

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_on_err)
        else:
            shutil.rmtree(path, onerror=_on_err)
    except OSError:
        pass


def cleanup_stale_import_dirs(max_age_s: float = 3600.0) -> None:
    """Remove leftover ``.<preset>.part-*`` or old ``.bak-*`` directories from interrupted imports."""
    try:
        root = store.models_dir("asr")
        if not root.is_dir():
            return
        now = time.time()
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            name = entry.name
            is_part = ".part-" in name and name.startswith(".")
            is_bak = ".bak-" in name and name.startswith(".")
            if not (is_part or is_bak):
                continue
            if max_age_s <= 0 and is_part:
                _rmtree_force(entry)
            elif max_age_s > 0:
                try:
                    if now - entry.stat().st_mtime >= max_age_s:
                        _rmtree_force(entry)
                except OSError:
                    pass
    except OSError:
        pass


def _is_git_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        return head.startswith(_LFS_POINTER_PREFIX)
    except OSError:
        return False


def _validate_safetensors_file(path: Path) -> Optional[str]:
    if _is_git_lfs_pointer(path):
        return f"权重文件 {path.name} 是 Git LFS 指针占位文件（未实际下载二进制权重），请使用 git lfs pull 或重新下载完整模型"
    try:
        size = path.stat().st_size
    except OSError as exc:
        return f"无法读取权重文件 {path.name}：{exc}"
    if size <= 0:
        return f"权重文件 {path.name} 为空（0 字节），文件可能损坏或复制不完整"
    if size < 8:
        return f"权重文件 {path.name} 大小异常（{size} 字节），文件已截断或损坏"
    try:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len <= 0 or hdr_len > 100 * 1024 * 1024 or 8 + hdr_len > size:
                return f"权重文件 {path.name} 文件头长度异常，文件可能已损坏或未完整复制"
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return f"权重文件 {path.name} 元数据损坏或格式无效"
    if not isinstance(meta, dict):
        return f"权重文件 {path.name} 元数据格式无效"
    max_end = 0
    for k, info in meta.items():
        if k == "__metadata__" or not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            return f"权重文件 {path.name} 张量索引格式无效"
        s0, s1 = offsets
        if not isinstance(s0, int) or not isinstance(s1, int) or s0 < 0 or s1 < s0:
            return f"权重文件 {path.name} 张量偏移量异常"
        if s1 > max_end:
            max_end = s1
    if 8 + hdr_len + max_end > size:
        return f"权重文件 {path.name} 数据不完整（文件被截断），请重新拷贝或下载"
    return None


def _validate_pytorch_bin_file(path: Path) -> Optional[str]:
    if _is_git_lfs_pointer(path):
        return f"权重文件 {path.name} 是 Git LFS 指针占位文件（未实际下载二进制权重）"
    try:
        size = path.stat().st_size
    except OSError as exc:
        return f"无法读取权重文件 {path.name}：{exc}"
    if size <= 0:
        return f"权重文件 {path.name} 为空（0 字节），文件可能损坏或复制不完整"
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError as exc:
        return f"无法读取权重文件 {path.name}：{exc}"
    if not (magic.startswith(b"PK") or magic[:1] == b"\x80"):
        return f"权重文件 {path.name} 不是有效的 PyTorch 权重文件"
    return None


def _weight_file_usable(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0 and not _is_git_lfs_pointer(path)
    except OSError:
        return False


def _snapshot_has_weights(snap: Path) -> bool:
    try:
        if not snap.is_dir() or not (snap / "config.json").is_file():
            return False
        if not ((snap / "tokenizer.json").is_file() or (snap / "vocab.json").is_file()):
            return False
        if not ((snap / "preprocessor_config.json").is_file() or (snap / "processor_config.json").is_file()):
            return False
        allowed = _allowed_symlink_roots(snap)
        for single in ("model.safetensors", "pytorch_model.bin"):
            wf = snap / single
            if _weight_file_usable(wf) and _is_contained_path(wf, allowed):
                return True
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_path = snap / index_name
            if not idx_path.is_file():
                continue
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            shards = {str(v) for v in weight_map.values() if v}
            if not shards or any(not _is_safe_shard_name(shard) for shard in shards):
                return False
            return all(_weight_file_usable(snap / shard) and _is_contained_path(snap / shard, allowed) for shard in shards)
    except OSError:
        return False
    return False


def _detect_preset_from_config(cfg: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Return ``(detected_asr_preset, detected_other_kind)`` from a parsed ``config.json``."""
    model_type = str(cfg.get("model_type") or "").strip().lower()
    archs = {str(a) for a in (cfg.get("architectures") or []) if a}
    thinker = cfg.get("thinker_config") if isinstance(cfg.get("thinker_config"), dict) else {}
    thinker_type = str(thinker.get("model_type") or "").strip().lower()

    if model_type == "qwen3_asr" or "Qwen3ASRForConditionalGeneration" in archs:
        return "qwen3-asr", None
    if (
        model_type == "qwen2_5_omni"
        or thinker_type == "qwen2_5_omni_thinker"
        or bool(archs & {"Qwen2_5OmniForConditionalGeneration", "Qwen2_5OmniThinkerForConditionalGeneration"})
    ):
        return "qwen2.5-omni", None
    if model_type == "whisper" or "WhisperForConditionalGeneration" in archs:
        return "kana-whisper", None
    if model_type == "wav2vec2" or "Wav2Vec2ForCTC" in archs:
        return None, "wav2vec2"
    return None, (model_type or (sorted(archs)[0] if archs else None))


def _config_compatible_with_preset(snap: Path, preset_name: str) -> bool:
    try:
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    detected, _other = _detect_preset_from_config(cfg)
    return detected == preset_name


def _linked_paths_map() -> dict[str, str]:
    try:
        from .. import settings as app_settings

        return dict(app_settings.load().simple.asr_local_paths)
    except Exception:
        return {}


def _resolve_candidate_dir(root: Path) -> Optional[Path]:
    """Resolve user-selected directory (including HF repo/snapshots or single wrapper folder) to config dir."""
    try:
        if (root / "config.json").is_file():
            return root
        snaps = root / "snapshots"
        if snaps.is_dir():
            cands = []
            for c in snaps.iterdir():
                try:
                    if c.is_dir() and (c / "config.json").is_file():
                        cands.append(c)
                except OSError:
                    continue
            if cands:
                cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                return cands[0]
        if root.is_dir():
            cands = []
            for c in root.iterdir():
                try:
                    if c.is_dir() and not c.name.startswith(".") and (c / "config.json").is_file():
                        cands.append(c)
                except OSError:
                    continue
            if len(cands) == 1:
                return cands[0]
    except OSError:
        return None
    return None


def _evict_asr_cache(model_id: str) -> None:
    with _LOCK:
        for k in [k for k in _ASR_CACHE if k[1] == model_id]:
            _ASR_CACHE.pop(k, None)
    # A newly imported model replaces the source a GPU fallback session was
    # pinned to.  Do not let that stale process-wide pin reject the next ROCm
    # attempt (or silently keep using a replaced snapshot).
    with _ROCM_ASR_PIN_LOCK:
        for k in [k for k in _ROCM_ASR_SNAPSHOT_PINS if k[1] == model_id]:
            _ROCM_ASR_SNAPSHOT_PINS.pop(k, None)


def _evict_failed_rocm_entry(engine: str, model_id: str, device: str) -> None:
    """A failed ROCm model object must not remain reachable through the cache."""
    with _LOCK:
        _ASR_CACHE.pop((engine, model_id, device), None)


def find_local_snapshot_with_source(model_id: str) -> tuple[Optional[Path], Optional[str]]:
    p = Path(model_id).expanduser()
    if p.is_absolute():
        try:
            if p.is_dir():
                return (p, "local") if _snapshot_has_weights(p) else (None, None)
        except OSError:
            return None, None

    preset = next((pr for pr in ASR_PRESETS if pr.model_id == model_id), None)
    linked_missing = False
    if preset is not None:
        linked_raw = _linked_paths_map().get(preset.name)
        if linked_raw:
            lp, path_err = validate_local_dir_path(linked_raw)
            if lp is not None and path_err is None:
                try:
                    resolved = _resolve_candidate_dir(lp) if lp.is_dir() else None
                    if resolved is not None and _snapshot_has_weights(resolved) and _config_compatible_with_preset(resolved, preset.name):
                        return resolved, "linked"
                except OSError:
                    pass
            linked_missing = True

    d = store.models_dir("asr")
    bundled = store.bundled_models_dir("asr")
    if preset is not None:
        short_name = model_id.rsplit("/", 1)[-1] if "/" in model_id else model_id
        for root_dir, src_tag in ((d, "local"), *(([(bundled, "bundled")] if bundled is not None else []))):
            for flat_name in (preset.name, short_name):
                cand_root = root_dir / flat_name
                try:
                    if cand_root.is_dir():
                        resolved = _resolve_candidate_dir(cand_root)
                        if resolved is not None and _snapshot_has_weights(resolved) and _config_compatible_with_preset(resolved, preset.name):
                            return resolved, src_tag
                except OSError:
                    continue

    repo = _repo_folder_name(model_id)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hf_hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    snap_roots: list[tuple[Path, str]] = [(d / repo / "snapshots", "hf_cache")]
    if bundled is not None:
        snap_roots.append((bundled / repo / "snapshots", "bundled"))
    snap_roots.append((hf_hub / repo / "snapshots", "hf_cache"))
    for snaps, src_tag in snap_roots:
        try:
            if not snaps.is_dir():
                continue
            for cand in sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if _snapshot_has_weights(cand):
                    return cand, src_tag
        except OSError:
            continue

    if "/" in model_id:
        org, repo_name = model_id.split("/", 1)
        ms_home = Path.home() / ".cache" / "modelscope" / "hub"
        for ms_dir in (ms_home / "models" / org / repo_name, ms_home / org / repo_name):
            try:
                if ms_dir.is_dir() and _snapshot_has_weights(ms_dir):
                    return ms_dir, "modelscope_cache"
            except OSError:
                continue
    return None, ("linked_missing" if linked_missing else None)


def find_local_snapshot(model_id: str) -> Optional[Path]:
    snap, _kind = find_local_snapshot_with_source(model_id)
    return snap


def is_preset_downloaded(name: str) -> bool:
    preset = get_preset(name)
    if not preset.requires_download:
        return True
    return find_local_snapshot(preset.model_id) is not None


def preset_dicts() -> list[dict[str, Any]]:
    models_root = store.models_dir("asr")
    linked = _linked_paths_map()
    out = []
    for p in ASR_PRESETS:
        snap, src_kind = find_local_snapshot_with_source(p.model_id) if p.requires_download else (None, "bundled")
        out.append({
            "name": p.name,
            "model_id": p.model_id,
            "label": p.label,
            "size_hint": p.size_hint,
            "license": p.license,
            "output_script": p.output_script,
            "engine": p.engine,
            "requires_download": p.requires_download,
            "downloaded": True if not p.requires_download else snap is not None,
            "local_path": str(snap) if snap is not None else None,
            "models_dir": str(models_root),
            "manual_dir": str(models_root / p.name),
            "linked_path": linked.get(p.name),
            "source_kind": "bundled" if not p.requires_download else src_kind,
            "notes": p.notes,
        })
    return out


_DOWNLOAD_NETWORK_MARKERS = (
    "localentrynotfounderror", "connectionerror", "connecttimeout", "readtimeout",
    "timeout", "maxretryerror", "proxyerror", "sslerror", "newconnectionerror",
    "name or service not known", "getaddrinfo failed", "failed to resolve",
)


def _download_failure_message(model_id: str, detail: str) -> str:
    low = detail.lower()
    if any(marker in low for marker in _DOWNLOAD_NETWORK_MARKERS):
        original = detail if len(detail) <= 240 else detail[:240] + "…"
        return (
            f"下载 {model_id} 失败：无法连接 Hugging Face。请检查网络或开启系统代理（如 Clash / Mihomo）后重试；"
            f"也可以在启动 MiliKara 前设置 HTTPS_PROXY 或 HF_ENDPOINT 环境变量。原始错误：{original}"
        )
    return f"下载 {model_id} 失败：{detail}"


def _dry_run_load_config_and_processor(resolved: Path, preset_name: str) -> None:
    """Lightweight offline deserialization check of config & processor (no weight loading)."""
    _, transformers = _import_ml()
    if preset_name == "qwen3-asr":
        from . import qwen3_asr_backend

        qwen3_asr_backend.ensure_registered()
        transformers.AutoConfig.from_pretrained(str(resolved), local_files_only=True)
        try:
            transformers.AutoProcessor.from_pretrained(str(resolved), fix_mistral_regex=True, local_files_only=True)
        except TypeError:
            transformers.AutoProcessor.from_pretrained(str(resolved), local_files_only=True)
    elif preset_name == "qwen2.5-omni":
        transformers.AutoConfig.from_pretrained(str(resolved), local_files_only=True)
        transformers.Qwen2_5OmniProcessor.from_pretrained(str(resolved), local_files_only=True)
    else:
        transformers.AutoConfig.from_pretrained(str(resolved), local_files_only=True)
        transformers.AutoProcessor.from_pretrained(str(resolved), local_files_only=True)


def _collect_filenames_bounded(root: Path, *, max_depth: int = 3, max_entries: int = 5000) -> list[str]:
    """Bounded ``os.walk(followlinks=False)`` for Layer 1 format diagnosis without hanging on huge trees."""
    names: list[str] = []
    seen = 0
    root_depth = len(root.parts)

    def _on_err(_err: OSError) -> None:
        return None

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_err):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_depth
        pruned: list[str] = []
        for dn in dirnames:
            seen += 1
            if seen > max_entries:
                break
            if dn in (".git", ".locks"):
                continue
            if depth < max_depth:
                try:
                    if not (cur / dn).is_symlink():
                        pruned.append(dn)
                except OSError:
                    pass
        dirnames[:] = pruned
        for fn in filenames:
            seen += 1
            names.append(fn.lower())
            if seen > max_entries:
                return names
        if seen > max_entries:
            return names
    return names


def inspect_local_model(path: str | Path, expected_preset: str) -> dict[str, Any]:
    """4-layer validation of a user-provided local ASR model directory."""
    canon = normalize_preset_name(expected_preset)
    preset = get_preset(canon)
    if not preset.requires_download:
        raise ValueError(f"{preset.label} 为内置模型，无需导入")

    def _fail(msg: str, *, detected: Optional[str] = None, resolved: Optional[Path] = None) -> dict[str, Any]:
        return {
            "valid": False,
            "preset": preset.name,
            "detected_preset": detected,
            "resolved_path": str(resolved) if resolved else None,
            "link_target": None,
            "file_count": 0,
            "total_bytes": 0,
            "warnings": [],
            "error": msg,
        }

    p, path_err = validate_local_dir_path(path)
    if path_err or p is None:
        return _fail(path_err or "本地模型目录无效")
    try:
        if not p.exists():
            return _fail(f"找不到路径：{p}")
        if p.is_file():
            if p.name.lower().endswith(_ARCHIVE_SUFFIXES):
                return _fail("请先将压缩包解压后再选择解压后的文件夹")
            return _fail("请选择模型所在的文件夹，而不是单个文件")
        resolved = _resolve_candidate_dir(p)
    except PermissionError:
        return _fail("无权限访问所选目录（macOS 请在“系统设置 → 隐私与安全性”中授予访问权限，Windows 请检查受控文件夹访问设置）")
    except OSError as exc:
        return _fail(f"无法访问所选目录：{exc}")

    # Layer 1: Locate config.json or diagnose unsupported formats (bounded walk, followlinks=False)
    if resolved is None:
        try:
            all_names = _collect_filenames_bounded(p)
        except PermissionError:
            return _fail("无权限访问所选目录（macOS 请在“系统设置 → 隐私与安全性”中授予访问权限，Windows 请检查受控文件夹访问设置）")
        except OSError as exc:
            return _fail(f"无法读取所选目录：{exc}")
        if any(n.endswith(".gguf") for n in all_names):
            return _fail("检测到 GGUF 格式模型，本项目听音识别仅支持 Hugging Face Transformers 格式目录")
        if "model.bin" in all_names and any(n.startswith("vocabulary") for n in all_names):
            return _fail("检测到 faster-whisper (CTranslate2) 格式，请提供 Hugging Face Transformers 格式的完整目录")
        if any(n.endswith(".ckpt") for n in all_names):
            return _fail("检测到人声分离等非语音识别权重文件（.ckpt），本项目语音识别仅支持 Hugging Face Transformers 格式目录")
        if any(n.endswith(".onnx") for n in all_names):
            return _fail("检测到 ONNX 格式权重文件（.onnx），本项目语音识别仅支持 Hugging Face Transformers 格式目录")
        if any(n.endswith(_ARCHIVE_SUFFIXES) for n in all_names):
            return _fail("目录内是未解压的压缩包，请先解压后再选择模型文件夹")
        return _fail("所选目录中未找到 config.json，请确认选择了包含模型文件的完整目录")

    # Layer 2: Architecture fingerprint & preset match
    try:
        cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
    except PermissionError:
        return _fail("无权限读取模型配置文件（config.json）", resolved=resolved)
    except (OSError, ValueError) as exc:
        return _fail(f"config.json 无法解析为有效 JSON：{exc}", resolved=resolved)
    if not isinstance(cfg, dict):
        return _fail("config.json 格式无效", resolved=resolved)

    detected, other_kind = _detect_preset_from_config(cfg)
    if other_kind == "wav2vec2":
        return _fail("这是内置对齐模型（Wav2Vec2 CTC），不需要导入为语音识别（ASR）模型", resolved=resolved)
    if detected is None:
        kind_hint = other_kind or "未知"
        return _fail(
            f"不支持的模型架构（{kind_hint}），本项目仅支持 Kana Whisper、Qwen2.5-Omni 3B 和 Qwen3-ASR 1.7B",
            resolved=resolved,
        )
    if detected != preset.name:
        det_label = get_preset(detected).label
        return _fail(
            f"检测到这是「{det_label}」模型，与当前选择的「{preset.label}」不匹配，请先切换到对应模型后再导入",
            detected=detected,
            resolved=resolved,
        )

    if detected == "qwen3-asr":
        thinker = cfg.get("thinker_config")
        if not isinstance(thinker, dict) or not isinstance(thinker.get("audio_config"), dict) or not isinstance(thinker.get("text_config"), dict):
            return _fail("Qwen3-ASR 的 config.json 缺少 thinker_config 音频/文本结构配置", detected=detected, resolved=resolved)

    warnings: list[str] = []
    if cfg.get("auto_map"):
        warnings.append("该模型配置包含自定义代码映射（auto_map），出于安全考虑本项目不会执行其中的自定义代码，仅使用内置架构加载。")
    if detected == "kana-whisper":
        is_exact_kana_shape = (
            cfg.get("d_model") == 1280
            and cfg.get("encoder_layers") == 32
            and cfg.get("decoder_layers") == 4
            and cfg.get("num_mel_bins") == 128
        )
        name_hint = str(cfg.get("_name_or_path") or "").lower()
        looks_other_whisper = bool(name_hint) and "whisper" in name_hint and "kana-whisper" not in name_hint
        if not is_exact_kana_shape or looks_other_whisper:
            warnings.append(
                "检测到其他规格的 Whisper 模型（非原版 sbintuitions/kana-whisper），仍允许导入使用，但日语假名直出准确率可能有所差异。"
            )

    # Layer 3: Weights completeness, path safety, symlink containment & integrity
    allowed_roots = _allowed_symlink_roots(resolved)
    incompletes: list[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        dirnames[:] = [dn for dn in dirnames if dn not in (".git", ".locks") and not (Path(dirpath) / dn).is_symlink()]
        for fn in filenames:
            if fn.endswith(".incomplete"):
                incompletes.append(fn)
                break
        if incompletes:
            break
    if not incompletes and resolved.parent.name == "snapshots":
        blobs_dir = resolved.parent.parent / "blobs"
        try:
            if blobs_dir.is_dir():
                for bf in blobs_dir.iterdir():
                    if bf.name.endswith(".incomplete") and bf.is_file():
                        incompletes.append(bf.name)
                        break
        except OSError:
            pass
    if incompletes:
        return _fail(f"目录中存在未下载完成的临时文件（{incompletes[0]}），请重新获取完整模型", detected=detected, resolved=resolved)

    weight_files: list[Path] = []
    single_st = resolved / "model.safetensors"
    single_bin = resolved / "pytorch_model.bin"
    if single_st.is_file():
        if not _is_contained_path(single_st, allowed_roots):
            return _fail("权重文件 model.safetensors 的符号链接指向模型目录之外或无效", detected=detected, resolved=resolved)
        weight_files = [single_st]
    elif single_bin.is_file():
        if not _is_contained_path(single_bin, allowed_roots):
            return _fail("权重文件 pytorch_model.bin 的符号链接指向模型目录之外或无效", detected=detected, resolved=resolved)
        weight_files = [single_bin]
    else:
        found_index = False
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_path = resolved / index_name
            if not idx_path.is_file():
                continue
            found_index = True
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return _fail(f"分片索引 {index_name} 损坏：{exc}", detected=detected, resolved=resolved)
            wmap = idx_data.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                return _fail(f"分片索引 {index_name} 缺少有效的 weight_map", detected=detected, resolved=resolved)
            shards = sorted({str(v) for v in wmap.values() if v})
            unsafe = [s for s in shards if not _is_safe_shard_name(s)]
            if unsafe:
                return _fail(f"分片索引包含非法文件名（{unsafe[0]}）", detected=detected, resolved=resolved)
            missing = [s for s in shards if not (resolved / s).is_file()]
            if missing:
                return _fail(
                    f"模型权重分片不完整，缺少 {len(missing)} 个文件（例如 {missing[0]}）",
                    detected=detected,
                    resolved=resolved,
                )
            for s in shards:
                sp = resolved / s
                if not _is_contained_path(sp, allowed_roots):
                    return _fail(f"分片文件 {s} 的符号链接指向模型目录之外或无效", detected=detected, resolved=resolved)
            weight_files = [resolved / s for s in shards]
            break
        if not found_index:
            return _fail(
                "未找到模型权重文件（需要 model.safetensors、pytorch_model.bin 或完整的分片文件）",
                detected=detected,
                resolved=resolved,
            )

    for wf in weight_files:
        err = _validate_safetensors_file(wf) if wf.name.endswith(".safetensors") else _validate_pytorch_bin_file(wf)
        if err:
            return _fail(err, detected=detected, resolved=resolved)
    if weight_files and all(wf.name.endswith(".bin") for wf in weight_files):
        warnings.append("该模型使用 PyTorch .bin（pickle）格式权重而非 .safetensors，请仅导入来自可信来源的模型目录。")

    # Layer 4: Tokenizer + processor files + lightweight transformers check
    tok_candidates = [resolved / "tokenizer.json", resolved / "vocab.json"]
    existing_tok = [tp for tp in tok_candidates if tp.is_file()]
    if not existing_tok:
        return _fail("缺少分词器文件（tokenizer.json 或 vocab.json）", detected=detected, resolved=resolved)
    for tp in existing_tok:
        try:
            if not isinstance(json.loads(tp.read_text(encoding="utf-8")), dict):
                return _fail(f"分词器文件 {tp.name} 格式无效", detected=detected, resolved=resolved)
        except (OSError, ValueError) as exc:
            return _fail(f"分词器文件 {tp.name} 损坏：{exc}", detected=detected, resolved=resolved)
    if detected == "qwen3-asr" and not ((resolved / "tokenizer.json").is_file() or (resolved / "merges.txt").is_file()):
        return _fail("Qwen3-ASR 缺少分词器文件（merges.txt 或 tokenizer.json）", detected=detected, resolved=resolved)

    proc_candidates = [resolved / "preprocessor_config.json", resolved / "processor_config.json"]
    existing_proc = [pp for pp in proc_candidates if pp.is_file()]
    if not existing_proc:
        return _fail("缺少音频预处理器配置（preprocessor_config.json 或 processor_config.json）", detected=detected, resolved=resolved)
    for pp in existing_proc:
        try:
            if not isinstance(json.loads(pp.read_text(encoding="utf-8")), dict):
                return _fail(f"配置文件 {pp.name} 格式无效", detected=detected, resolved=resolved)
        except (OSError, ValueError) as exc:
            return _fail(f"配置文件 {pp.name} 损坏：{exc}", detected=detected, resolved=resolved)

    try:
        _dry_run_load_config_and_processor(resolved, detected)
    except RuntimeError as exc:
        if isinstance(exc.__cause__, ImportError) or "torch 和 transformers" in str(exc):
            warnings.append("当前环境未安装 torch/transformers，已跳过模型深度预加载检查（目录结构与权重完整性已通过）")
        else:
            return _fail(f"模型配置或分词器校验失败：{exc}", detected=detected, resolved=resolved)
    except Exception as exc:
        return _fail(f"模型配置或分词器校验失败：{exc}", detected=detected, resolved=resolved)

    file_count = 0
    total_bytes = 0
    skipped_ext_links = 0
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [
            dn for dn in sorted(dirnames)
            if dn not in (".git", ".locks") and not (cur / dn).is_symlink()
        ]
        for fn in sorted(filenames):
            fp = cur / fn
            try:
                if fp.is_symlink() and not _is_contained_path(fp, allowed_roots):
                    skipped_ext_links += 1
                    continue
                if fp.is_file():
                    file_count += 1
                    total_bytes += fp.resolve(strict=True).stat().st_size
            except OSError:
                continue
    if skipped_ext_links > 0:
        warnings.append(f"目录中存在 {skipped_ext_links} 个指向外部路径的符号链接，导入复制时将自动跳过")

    link_target = (
        resolved.parent.parent.resolve()
        if resolved.parent.name == "snapshots" and resolved.parent.parent.name.startswith("models--")
        else resolved.resolve()
    )
    return {
        "valid": True,
        "preset": preset.name,
        "detected_preset": detected,
        "resolved_path": str(resolved),
        "link_target": str(link_target),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "warnings": warnings,
        "error": None,
    }


def _copy_file_chunked(src: Path, dst: Path, cancel: Optional[CancelToken], on_bytes: Callable[[int], None]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as rf, open(dst, "wb") as wf:
        while True:
            if cancel is not None:
                cancel.check()
            buf = rf.read(4 * 1024 * 1024)
            if not buf:
                break
            wf.write(buf)
            on_bytes(len(buf))
    try:
        st = os.stat(src, follow_symlinks=True)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    except OSError:
        pass


def _paths_same_or_nested(a: Path, b: Path) -> tuple[bool, bool]:
    """Return ``(is_same, is_nested)`` handling case-insensitive filesystems via ``samefile``."""
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True, False
    except OSError:
        pass
    if a == b:
        return True, False
    if a.is_relative_to(b) or b.is_relative_to(a):
        return False, True
    if a.exists() and b.exists():
        try:
            for parent in a.parents:
                if os.path.samefile(parent, b):
                    return False, True
            for parent in b.parents:
                if os.path.samefile(parent, a):
                    return False, True
        except OSError:
            pass
    return False, False


def import_local_model(
    preset_name: str,
    source_path: str | Path,
    *,
    mode: str = "copy",
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    prevalidated: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Validate and import a local ASR model directory (default: copy into ``models/asr/<preset>/``)."""
    from .. import settings as app_settings

    if cancel is not None:
        cancel.check()
    prog = progress or (lambda f, m="": None)
    preset = get_preset(preset_name)
    if prevalidated is not None and prevalidated.get("valid") and prevalidated.get("preset") == preset.name and prevalidated.get("resolved_path"):
        chk_p, chk_err = validate_local_dir_path(prevalidated["resolved_path"])
        if chk_err or chk_p is None or not chk_p.is_dir():
            info = inspect_local_model(source_path, preset_name)
        else:
            info = prevalidated
    else:
        prog(0.02, "正在校验本地模型文件…")
        info = inspect_local_model(source_path, preset_name)
    if not info["valid"]:
        raise ValueError(info["error"] or "本地模型校验失败")

    resolved = Path(info["resolved_path"]).resolve()
    link_target = Path(info.get("link_target") or resolved).resolve()
    warnings = list(info["warnings"])

    if mode == "link":
        app_settings.update({"simple": {"asr_local_paths": {preset.name: str(link_target)}}})
        _evict_asr_cache(preset.model_id)
        prog(1.0, "已关联本地模型")
        return {
            "preset": preset.name,
            "mode": "link",
            "downloaded": True,
            "local_path": str(resolved),
            "warnings": warnings,
        }
    if mode != "copy":
        raise ValueError(f"不支持的导入模式：{mode}")

    models_root = store.models_dir("asr").resolve()
    dst = (models_root / preset.name).resolve()
    is_same, is_nested = _paths_same_or_nested(resolved, dst)
    if is_same:
        app_settings.update({"simple": {"asr_local_paths": {preset.name: ""}}})
        _evict_asr_cache(preset.model_id)
        prog(1.0, "模型已在目标目录中")
        return {
            "preset": preset.name,
            "mode": "copy",
            "downloaded": True,
            "local_path": str(dst),
            "warnings": warnings,
        }
    if is_nested:
        raise ValueError("源目录与目标模型目录存在包含关系，无法直接复制，请将模型放在独立文件夹后再导入")

    allowed_roots = _allowed_symlink_roots(resolved)
    files_to_copy: list[tuple[Path, Path, int]] = []
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [
            dn for dn in sorted(dirnames)
            if dn not in (".git", ".locks") and not (cur / dn).is_symlink()
        ]
        for fn in sorted(filenames):
            fp = cur / fn
            try:
                if fp.is_symlink() and not _is_contained_path(fp, allowed_roots):
                    continue
                if fp.is_file():
                    real_item = fp.resolve(strict=True)
                    sz = real_item.stat().st_size
                    files_to_copy.append((real_item, fp.relative_to(resolved), sz))
                    total_bytes += sz
            except OSError:
                continue

    needed_bytes = int(total_bytes * 1.05)
    try:
        free_bytes = shutil.disk_usage(models_root).free
    except OSError:
        free_bytes = needed_bytes
    if free_bytes < needed_bytes:
        raise ValueError(
            f"目标磁盘空间不足：导入需要约 {needed_bytes / 1e9:.2f} GB，当前可用 {free_bytes / 1e9:.2f} GB（请清理磁盘空间或改用“仅关联路径”）"
        )

    part = models_root / f".{preset.name}.part-{os.getpid()}-{int(time.monotonic() * 1000)}"
    backup: Optional[Path] = None
    copied_bytes = 0
    try:
        part.mkdir(parents=True, exist_ok=True)
        for src_file, rel_path, _sz in files_to_copy:
            if cancel is not None:
                cancel.check()

            def _bump(n: int) -> None:
                nonlocal copied_bytes
                copied_bytes += n
                frac = 0.05 + 0.90 * (copied_bytes / max(1, total_bytes))
                prog(frac, f"正在复制模型文件（{copied_bytes / 1e9:.2f} / {max(total_bytes, 1) / 1e9:.2f} GB）…")

            _copy_file_chunked(src_file, part / rel_path, cancel, _bump)

        if cancel is not None:
            cancel.check()
        prog(0.97, "正在完成模型目录替换…")
        if dst.exists():
            backup = models_root / f".{preset.name}.bak-{os.getpid()}-{int(time.monotonic() * 1000)}"
            os.replace(dst, backup)
        os.replace(part, dst)
        if backup is not None and backup.exists():
            _rmtree_force(backup)
            backup = None
    except Exception:
        _rmtree_force(part)
        if backup is not None and backup.exists() and not dst.exists():
            try:
                os.replace(backup, dst)
            except OSError:
                pass
        raise

    app_settings.update({"simple": {"asr_local_paths": {preset.name: ""}}})
    _evict_asr_cache(preset.model_id)
    prog(1.0, "本地模型导入完成")
    return {
        "preset": preset.name,
        "mode": "copy",
        "downloaded": True,
        "local_path": str(dst),
        "warnings": warnings,
    }


def download_preset(
    name: str,
    *,
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    source: Optional[str] = None,
    custom_endpoint: Optional[str] = None,
) -> dict[str, Any]:
    """Download a Whisper ASR preset into ``<models>/asr`` via a subprocess."""
    from .. import settings as app_settings

    if cancel is not None:
        cancel.check()
    preset = get_preset(name)
    prog = progress or (lambda f, m="": None)
    if not preset.requires_download:
        prog(1.0, "内置模型无需额外下载")
        return {"preset": preset.name, "downloaded": True, "local_path": None}
    existing, src_kind = find_local_snapshot_with_source(preset.model_id)
    if existing is not None:
        if src_kind == "hf_cache":
            asr_cache_dir(preset.model_id)
        prog(1.0, "模型已存在")
        return {"preset": preset.name, "downloaded": True, "local_path": str(find_local_snapshot(preset.model_id) or existing)}

    if cancel is not None:
        cancel.check()
    if source is None or custom_endpoint is None:
        s = app_settings.load().simple
        if source is None:
            source = s.asr_download_source
        if custom_endpoint is None:
            custom_endpoint = s.asr_custom_endpoint
    if source == "custom":
        custom_endpoint = validate_custom_endpoint(custom_endpoint or "")
        if not custom_endpoint:
            raise ValueError("选择自定义镜像时请填写镜像地址")

    cache_dir = store.models_dir("asr")
    store.assert_not_bundled_write_target(cache_dir, what="ASR 模型下载目录")
    store.assert_not_bundled_write_target(cache_dir / _repo_folder_name(preset.model_id), what="ASR 模型仓库目录")
    env = dict(os.environ)
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    env["PYTHONUNBUFFERED"] = "1"
    argv = [
        sys.executable,
        "-m",
        "kara_align.reading.asr_download",
        "--model-id",
        preset.model_id,
        "--cache-dir",
        str(cache_dir),
        "--source",
        source or "auto",
    ]
    if custom_endpoint:
        argv.extend(["--custom-endpoint", custom_endpoint])
    prog(0.05, f"正在准备下载 {preset.label}（{preset.size_hint}）…")
    try:
        proc = subprocess.Popen(
            command(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **NEW_GROUP,
        )
    except OSError as exc:
        raise RuntimeError(f"无法启动模型下载进程：{exc}") from exc

    lines: list[str] = []
    last_err = ""
    status_lock = threading.Lock()
    status_state = {"msg": "", "source_label": ""}

    def reader() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            s = raw.strip()
            if not s:
                continue
            lines.append(s)
            try:
                obj = json.loads(s)
                ev = obj.get("event")
                with status_lock:
                    if ev == "error":
                        nonlocal last_err
                        last_err = str(obj.get("message") or "")
                    elif ev in ("status", "fallback") and obj.get("message"):
                        status_state["msg"] = str(obj["message"])
                    elif ev == "source":
                        lbl = str(obj.get("label") or SOURCE_LABELS.get(str(obj.get("source") or ""), ""))
                        status_state["source_label"] = lbl
                        status_state["msg"] = ""
            except ValueError:
                pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t0 = time.monotonic()
    done = False
    try:
        while t.is_alive():
            t.join(0.3)
            if cancel is not None and cancel.cancelled:
                raise Cancelled()
            elapsed = time.monotonic() - t0
            frac = min(0.92, 0.08 + elapsed / 180.0 * 0.84)
            with status_lock:
                cur_msg = status_state["msg"]
                src_lbl = status_state["source_label"]
            if cur_msg:
                prog(frac, cur_msg)
            elif src_lbl:
                prog(frac, f"正在从 {src_lbl} 下载 {preset.label}（{preset.size_hint} · 已用 {int(elapsed)}s）")
            else:
                prog(frac, f"正在下载 {preset.label}（{preset.size_hint} · 已用 {int(elapsed)}s）")
        done = True
    finally:
        if not done or proc.poll() is None:
            kill_tree(proc)
            t.join(5)

    if proc.returncode != 0:
        detail = last_err or (lines[-1] if lines else f"退出码 {proc.returncode}")
        if detail.startswith("下载模型 "):
            raise RuntimeError(detail)
        raise RuntimeError(_download_failure_message(preset.model_id, detail))
    snap = find_local_snapshot(preset.model_id)
    _evict_asr_cache(preset.model_id)
    prog(1.0, "下载完成")
    return {"preset": preset.name, "downloaded": snap is not None, "local_path": str(snap) if snap else None}


def _whisper_dtype(torch_mod: Any, device: str):
    if device == "cpu":
        return torch_mod.float32
    return torch_mod.float16


def _qwen_dtype(torch_mod: Any, device: str):
    if device == "cpu":
        return torch_mod.float32
    if device.startswith("cuda"):
        return torch_mod.bfloat16 if getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)() else torch_mod.float16
    return torch_mod.bfloat16


def _move_model_with_fallback(model: Any, torch_mod: Any, dev: str, dtype: Any) -> tuple[str, Any]:
    with _capture_ambient_exception():
        _guard_rocm_polluted_parent(dev, stage="model_load")
        try:
            model.eval().to(device=dev, dtype=dtype)
            return dev, dtype
        except (RuntimeError, NotImplementedError) as exc:
            if _must_preserve_exception(exc):
                raise
            # Apple MPS keeps its historical same-process retry/CPU fallback.
            if dev == "mps" and dtype == getattr(torch_mod, "bfloat16", None):
                try:
                    model.eval().to(device="mps", dtype=torch_mod.float16)
                    return "mps", torch_mod.float16
                except (RuntimeError, NotImplementedError):
                    pass
            # A failed ROCm CUDA placement must not touch the failed context
            # again in this process (especially not by moving the same model to CPU).
            if str(dev).startswith("cuda") and is_rocm(torch_mod):
                if _rocm_runtime_is_recoverable(exc):
                    raise _asr_gpu_error_from(
                        exc,
                        f"ASR 模型无法放置到 {dev}；ROCm 不在已失败的父进程中回退 CPU",
                        stage="model_load", requested_device=str(dev), actual_device=str(dev),
                    ) from exc
                raise
            # Legacy non-ROCm policy (NVIDIA CUDA, MPS and other placements):
            # move the original model to CPU in this process.
            model.eval().to(device="cpu", dtype=torch_mod.float32)
            return "cpu", torch_mod.float32


def _load_cached_model(
    engine: str,
    model_id: str,
    device: str,
    builder: Callable[[Any, Any, str, dict[str, Any], str], tuple[Any, Any, str, Any]],
    *,
    cancel: Optional[CancelToken] = None,
    snapshot_pin: Any = None,
) -> dict[str, Any]:
    _validate_asr_device_request(device)
    request_key = normalize_torch_device_request(device)
    if cancel is not None:
        cancel.check()
    _guard_rocm_polluted_parent(request_key, stage="model_load")
    torch_mod, transformers = _import_ml()
    active_call_pin = _ACTIVE_CALL_SNAPSHOT_PIN.get()
    active_verified = _ACTIVE_CALL_VERIFIED_SNAPSHOT.get()
    if snapshot_pin is None:
        snapshot_pin = active_call_pin
    pin = snapshot_pin
    verified_in_call = bool(
        pin is not None
        and active_call_pin is not None
        and pin is active_call_pin
        and active_verified == (str(pin.path), str(pin.fingerprint))
    )
    if pin is not None and not verified_in_call:
        from .asr_cpu_worker import verify_snapshot_pin
        try:
            pin = _call_with_supported_kwargs(
                verify_snapshot_pin,
                {"pin": pin},
                {"cancel": cancel, "deadline": _snapshot_verify_deadline()},
            )
        except (OSError, ValueError, RuntimeError) as exc:
            if type(exc).__name__ == "Cancelled":
                raise
            raise _asr_source_failure(
                "ASR 固定模型快照已变化，拒绝加载",
                exc, snapshot_path=pin.path, fingerprint=pin.fingerprint,
            ) from exc
    if engine == "whisper":
        _install_whisper_warning_filter()
    dev = resolve_device(request_key)
    rocm_gpu = False
    if str(dev).startswith("cuda"):
        rocm_gpu = bool(is_rocm(torch_mod))
        if rocm_gpu:
            from ..align.backends.rocm_recovery import rocm_execution_guard

            try:
                with rocm_execution_guard():
                    dev = canonical_cuda_device(dev, torch=torch_mod)
            except GpuInferenceError as exc:
                gpu_error = AsrGpuError(
                    f"ROCm ASR 模型加载无法规范化 CUDA 设备 {dev!r}（{type(exc).__name__}）",
                    stage="model_load", requested_device=str(request_key), actual_device=str(dev),
                    cause_type=type(exc).__name__,
                )
                if pin is not None:
                    _pin_error_snapshot(gpu_error, pin.path, pin=pin)
                _register_rocm_asr_breaker(torch_mod, gpu_error, request_key, dev)
                raise gpu_error from exc
    key = (engine, model_id, dev)
    # Lock hierarchy: NEVER hold asr._LOCK while acquiring _ROCM_EXEC_LOCK,
    # hashing model snapshots, or executing model builder code.
    with _LOCK:
        if cancel is not None:
            cancel.check()
        if key in _ASR_CACHE:
            cached = _ASR_CACHE[key]
            same_source = (
                pin is None
                or (
                    cached.get("_source_snapshot_fingerprint") == pin.fingerprint
                    and str(cached.get("_source_snapshot")) == str(pin.path)
                )
            )
            if same_source:
                # A model object is cached for reuse.  Inference still runs for
                # every slice; ``_asr_cache_hit`` is deliberately returned on a
                # shallow copy so one invocation cannot alter the cached entry.
                return {**cached, "_asr_cache_hit": True,
                        "_asr_requested_device": device, "_asr_resolved_device": dev}
            # A same-shaped cache key is not enough: an object loaded from a
            # different content pin must never satisfy this invocation.
            _ASR_CACHE.pop(key, None)

    need_pin = bool(rocm_gpu or _asr_in_cpu_worker())
    if pin is not None:
        snap = Path(pin.path)
    else:
        if _WORKER_LOCAL_SOURCE is not None:
            if not _asr_in_cpu_worker():
                raise RuntimeError("worker-local ASR snapshot cannot be used in the parent process")
            snap = _WORKER_LOCAL_SOURCE
        else:
            snap = find_local_snapshot(model_id)
        if snap is None:
            preset = next((p for p in ASR_PRESETS if p.model_id == model_id), None)
            if preset is not None:
                raise AsrModelNotDownloadedError(preset)
            raise RuntimeError(f"本地未找到模型 {model_id}")
        if need_pin:
            from .asr_cpu_worker import build_snapshot_pin

            try:
                pin = _call_with_supported_kwargs(
                    build_snapshot_pin,
                    {},
                    {"cancel": cancel, "deadline": _snapshot_verify_deadline()},
                    required_args=(snap,),
                )
            except FileNotFoundError:
                if rocm_gpu:
                    raise _asr_source_failure(
                        "ASR 模型快照在固定期间消失或不可读",
                        FileNotFoundError(str(snap)),
                        source_unavailable=True, snapshot_path=snap,
                    ) from None
                pin = None
            except (OSError, ValueError, RuntimeError) as exc:
                if type(exc).__name__ == "Cancelled":
                    raise
                if rocm_gpu:
                    raise _asr_source_failure(
                        "ASR 模型快照无法固定",
                        exc, snapshot_path=snap,
                    )
                pin = None

    if cancel is not None:
        cancel.check()
    source = str(snap)
    kwargs: dict[str, Any] = {"local_files_only": True}
    with _capture_ambient_exception():
        try:
            if rocm_gpu:
                model, processor, actual_dev, actual_dtype = _run_with_rocm_execution_guard(
                    torch_mod, (request_key, dev),
                    lambda: builder(torch_mod, transformers, source, kwargs, dev),
                    stage="model_load",
                )
            else:
                model, processor, actual_dev, actual_dtype = builder(
                    torch_mod, transformers, source, kwargs, dev,
                )
        except AsrGpuError as exc:
            _pin_error_snapshot(exc, snap, pin=pin)
            raise
        except (RuntimeError, NotImplementedError) as exc:
            if _must_preserve_exception(exc):
                raise
            if rocm_gpu and _rocm_runtime_is_recoverable(exc):
                gpu_error = _asr_gpu_error_from(
                    exc,
                    f"ASR 模型在 {dev} 上加载失败；ROCm 不在已失败的父进程中回退 CPU",
                    stage="model_load", requested_device=str(request_key), actual_device=str(dev),
                )
                _pin_error_snapshot(gpu_error, snap, pin=pin)
                _register_rocm_asr_breaker(torch_mod, gpu_error, request_key, dev)
                raise gpu_error from exc
            raise
    loaded_pin = pin
    if need_pin and pin is not None:
        # Verification before loading made the cache-hit decision.  Check
        # the real manifest again only at the actual model-load boundary,
        # so bytes changed while loading can never be recorded as loaded.
        from .asr_cpu_worker import verify_snapshot_pin
        try:
            loaded_pin = _call_with_supported_kwargs(
                verify_snapshot_pin,
                {"pin": pin},
                {"cancel": cancel, "deadline": _snapshot_verify_deadline()},
            )
        except (OSError, ValueError, RuntimeError) as exc:
            if type(exc).__name__ == "Cancelled":
                raise
            raise _asr_source_failure(
                "ASR 模型加载后快照校验失败",
                exc, snapshot_path=pin.path, fingerprint=pin.fingerprint,
            ) from exc
        if (str(loaded_pin.path) != str(pin.path)
                or str(loaded_pin.fingerprint) != str(pin.fingerprint)):
            drift = ValueError("loaded snapshot pin changed")
            raise _asr_source_failure(
                "ASR 模型加载后快照路径或指纹发生变化，拒绝缓存",
                drift, snapshot_path=pin.path, fingerprint=pin.fingerprint,
            ) from drift
    entry = {
        "model": model, "processor": processor, "device": actual_dev, "dtype": actual_dtype,
        "_source_snapshot": str(loaded_pin.path if loaded_pin is not None else snap),
        "_source_snapshot_fingerprint": (
            loaded_pin.fingerprint if loaded_pin is not None else None
        ),
        "_source_snapshot_verified_after_load": bool(need_pin and loaded_pin is not None),
    }
    with _LOCK:
        # Always index by the actual placement.  Non-ROCm legacy fallbacks
        # (MPS/CUDA) keep populating the requested key as before; a ROCm
        # failure never reaches this point with a CPU entry.
        _ASR_CACHE[(engine, model_id, actual_dev)] = entry
        if not (rocm_gpu and str(actual_dev) != dev):
            _ASR_CACHE[key] = entry
    return {**entry, "_asr_cache_hit": False,
            "_asr_requested_device": request_key, "_asr_resolved_device": dev,
            "_asr_fallback_from": dev if actual_dev != dev else None}


def load_whisper_asr(model_id: str, device: str = "auto", *, cancel: Optional[CancelToken] = None,
                     snapshot_pin: Any = None) -> dict[str, Any]:
    """Load a locally cached Whisper ASR model with ``local_files_only=True``.

    Never uses ``low_cpu_mem_usage=True`` or ``device_map`` so environments
    without ``accelerate`` (such as portable MiliKara builds) work reliably.
    """

    def _build(torch_mod, transformers, source, kwargs, dev):
        dtype = _whisper_dtype(torch_mod, dev)
        rocm_gpu = str(dev).startswith("cuda") and is_rocm(torch_mod)
        first_error: Optional[BaseException] = None
        try:
            model = transformers.WhisperForConditionalGeneration.from_pretrained(source, **kwargs)
        except Exception as exc:
            if _must_preserve_exception(exc):
                raise
            if rocm_gpu and _rocm_runtime_is_recoverable(exc):
                # A HIP failure while loading the preferred architecture is a
                # confirmed GPU load failure.  Do not issue a second load via
                # AutoModel, move a partially loaded model, or reach generate.
                raise _asr_gpu_error_from(
                    exc,
                    f"Whisper 模型无法在 {dev} 上加载；ROCm 不尝试第二种架构或 CPU 回退",
                    stage="model_load", requested_device=str(dev), actual_device=str(dev),
                ) from exc
            first_error = exc
        if first_error is not None:
            # Leave the first ``except`` block before attempting the compatible
            # architecture.  Otherwise Python implicitly chains a failure of
            # the second loader under the first ordinary error's context.
            try:
                model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(source, **kwargs)
            except Exception as exc:
                if _must_preserve_exception(exc):
                    raise
                if rocm_gpu and _rocm_runtime_is_recoverable(exc):
                    raise _asr_gpu_error_from(
                        exc,
                        f"Whisper 兼容架构无法在 {dev} 上加载；ROCm 不尝试 CPU 回退",
                        stage="model_load", requested_device=str(dev), actual_device=str(dev),
                    ) from exc
                raise
        processor = transformers.AutoProcessor.from_pretrained(source, **kwargs)
        actual_dev, actual_dtype = _move_model_with_fallback(model, torch_mod, dev, dtype)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.forced_decoder_ids = None
        return model, processor, actual_dev, actual_dtype

    return _load_cached_model("whisper", model_id, device, _build, cancel=cancel, snapshot_pin=snapshot_pin)


def load_qwen2_5_omni(model_id: str, device: str = "auto", *, cancel: Optional[CancelToken] = None,
                      snapshot_pin: Any = None) -> dict[str, Any]:
    """Load ``Qwen2.5-Omni`` Thinker-only offline without ``accelerate``."""

    def _build(torch_mod, transformers, source, kwargs, dev):
        dtype = _qwen_dtype(torch_mod, dev)
        model = transformers.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(source, **kwargs)
        processor = transformers.Qwen2_5OmniProcessor.from_pretrained(source, **kwargs)
        actual_dev, actual_dtype = _move_model_with_fallback(model, torch_mod, dev, dtype)
        return model, processor, actual_dev, actual_dtype

    return _load_cached_model("qwen2_5_omni", model_id, device, _build, cancel=cancel, snapshot_pin=snapshot_pin)


def load_qwen3_asr(model_id: str, device: str = "auto", *, cancel: Optional[CancelToken] = None,
                   snapshot_pin: Any = None) -> dict[str, Any]:
    """Load ``Qwen3-ASR`` via the vendored Apache-2.0 backend without ``accelerate``."""

    def _build(torch_mod, transformers, source, kwargs, dev):
        from . import qwen3_asr_backend

        qwen3_asr_backend.ensure_registered()
        dtype = _qwen_dtype(torch_mod, dev)
        model = transformers.AutoModel.from_pretrained(source, **kwargs)
        try:
            processor = transformers.AutoProcessor.from_pretrained(source, fix_mistral_regex=True, **kwargs)
        except TypeError:
            processor = transformers.AutoProcessor.from_pretrained(source, **kwargs)
        actual_dev, actual_dtype = _move_model_with_fallback(model, torch_mod, dev, dtype)
        return model, processor, actual_dev, actual_dtype

    return _load_cached_model("qwen3_asr", model_id, device, _build, cancel=cancel, snapshot_pin=snapshot_pin)


def _collapse_elongations(hiragana: str) -> str:
    """Collapse excessive repeated vowels/long marks from held singing notes."""
    out = re.sub(r"ー{2,}", "ー", hiragana)
    # 3+ identical pure vowel characters -> 2 (preserve genuine double vowels like おおきい)
    out = re.sub(r"([あいうえお])\1{2,}", r"\1\1", out)
    return out


_NOISE_TAG_RE = re.compile(r"\[[^\]]*\]|<\|[^|]*\|>|\([^)]*\)")
_STRIP_PUNCT_RE = re.compile(r"[\s\u3000、。,.!?！？・…「」『』（）()【】\[\]\"'`~～〜\-‐‑–—]+")


def normalize_asr_to_hiragana(text: str, output_script: str = "kana") -> str:
    """Clean raw Whisper ASR output into pure hiragana."""
    if not text:
        return ""
    cleaned = _NOISE_TAG_RE.sub("", text).strip()
    if not cleaned:
        return ""
    if output_script == "mixed" and any(is_kanji(c) for c in cleaned):
        parts: list[str] = []
        for seg in rule_segments(cleaned):
            if seg.reading:
                parts.append(to_hiragana(seg.reading))
            elif is_kana_text(seg.surface):
                parts.append(to_hiragana(seg.surface))
        joined = "".join(parts)
    else:
        joined = to_hiragana(cleaned)
    joined = _STRIP_PUNCT_RE.sub("", joined)
    # keep only hiragana + long vowel mark
    joined = "".join(c for c in joined if ("ぁ" <= c <= "ゖ") or c == "ー")
    return _collapse_elongations(joined)


def _rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def _collapse_long_repeats(text: str, thresh: int = 12) -> str:
    if not text:
        return ""
    res: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = 1
        while i + c < n and text[i + c] == text[i]:
            c += 1
        res.append(text[i] if c > thresh else text[i : i + c])
        i += c
    return "".join(res)


def _parse_qwen3_asr_output(raw: str) -> str:
    """Extract transcribed Japanese text from Qwen3-ASR raw decoded string."""
    s = _collapse_long_repeats((raw or "").strip())
    if not s:
        return ""
    if "<asr_text>" in s:
        meta, txt = s.split("<asr_text>", 1)
        if "language none" in meta.lower():
            return ""
        return txt.strip()
    return s


def _build_qwen2_5_omni_prompt(lyric_text: str) -> tuple[str, str]:
    sys_prompt = (
        "You are Qwen, a virtual human developed by the Qwen Team, "
        "capable of perceiving auditory inputs and generating text."
    )
    clean_lyric = (lyric_text or "").strip()
    if clean_lyric:
        user_prompt = (
            f"参考歌词原文：{clean_lyric}\n"
            "请仔细听这段日语歌声的实际唱音，仅输出听到的平假名读音。"
            "遇到当て字、异读或多音字时以实际唱音为准，不要输出汉字、罗马音或解释。"
        )
    else:
        user_prompt = "请仔细听这段日语歌声的实际发音，仅输出听到的平假名读音，不要输出汉字或解释。"
    return sys_prompt, user_prompt


def _move_inputs(batch: Any, torch_mod: Any, dev: str, dtype: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in dict(batch).items():
        if isinstance(v, torch_mod.Tensor):
            if v.is_floating_point():
                moved[k] = v.to(device=dev, dtype=dtype)
            else:
                moved[k] = v.to(device=dev)
        else:
            moved[k] = v
    return moved


def _normalize_mps_placement_label(value: Any) -> str:
    """Torch reports a bare MPS request as ``mps`` but placed tensors as
    ``mps:0``.  They denote the same (and only supported) MPS ordinal; leave
    every other label — including ``mps:1`` and all CUDA spellings — alone so
    CUDA canonicalisation and rejection of invalid MPS ordinals stay strict.
    """
    label = str(value)
    return "mps" if label in {"mps", "mps:0"} else label


def _verify_model_placement(entry: dict[str, Any], torch_mod: Any) -> tuple[bool, dict[str, Any]]:
    """Check actual module parameters without trusting a requested device label."""
    expected = str(entry.get("device"))
    module_type = getattr(getattr(torch_mod, "nn", None), "Module", None)
    model = entry.get("model")
    if module_type is None or not isinstance(model, module_type):
        return False, {
            "supported": False, "reason": "model_not_torch_module",
            "expected_device": expected, "parameter_devices": [], "parameter_count": 0,
        }
    try:
        normalized = expected
        if (expected == "cuda" or expected.startswith("cuda:")) and is_rocm(torch_mod):
            try:
                normalized = canonical_cuda_device(expected, torch=torch_mod)
            except (GpuInferenceError, AttributeError, TypeError, RuntimeError):
                try:
                    normalized = str(torch_mod.device(expected))
                except (AttributeError, TypeError, RuntimeError):
                    normalized = expected
        else:
            try:
                normalized = str(torch_mod.device(expected))
            except (AttributeError, TypeError, RuntimeError):
                normalized = expected
        normalized = _normalize_mps_placement_label(normalized)
        devices: set[str] = set()
        placement_devices: set[str] = set()
        count = 0
        for parameter in model.parameters():
            devices.add(str(parameter.device))
            placement_devices.add(_normalize_mps_placement_label(parameter.device))
            count += 1
    except (AttributeError, RuntimeError, TypeError) as exc:
        return False, {
            "supported": False, "reason": f"parameters_unavailable:{type(exc).__name__}",
            "expected_device": expected, "parameter_devices": [], "parameter_count": 0,
        }
    if count == 0:
        return False, {
            "supported": False, "reason": "model_has_no_parameters",
            "expected_device": normalized, "parameter_devices": [], "parameter_count": 0,
        }
    if normalized == "cuda":
        # Legacy non-ROCm bare CUDA requests must not be resolved through
        # current_device() merely for evidence.  Any concrete CUDA ordinal is
        # acceptable evidence for this unqualified request.
        verified = bool(placement_devices) and all(
            label == "cuda" or label.startswith("cuda:")
            for label in placement_devices
        )
    else:
        verified = placement_devices == {normalized}
    return verified, {
        "supported": True,
        "expected_device": normalized,
        "parameter_devices": sorted(devices),
        "parameter_count": count,
    }


def _register_rocm_asr_breaker(
    torch_mod: Any, exc: AsrGpuError, *candidates: Any,
) -> None:
    """Register a failed HIP context while the shared execution lock is held.

    Registration must work after the failure without touching torch: even
    ``current_device()`` may enter the poisoned HIP runtime.  Explicit
    ``cuda:N`` labels are preserved and bare ``cuda`` maps to logical index 0
    as a pure-text normalization, never as a fresh runtime query.
    """
    for candidate in (
        getattr(exc, "actual_device", None),
        getattr(exc, "requested_device", None),
        *candidates,
    ):
        if not isinstance(candidate, str) or not candidate.startswith("cuda"):
            continue
        try:
            device = normalize_cuda_device(candidate, allow_bare=True)
        except GpuConfigurationError:
            continue
        _record_rocm_process_failure(device, exc.__cause__ or exc)
        return


def _run_with_rocm_execution_guard(
    torch_mod: Any,
    candidates: tuple[Any, ...],
    call: Callable[[], Any],
    *,
    stage: str = "gpu_forward",
    check_breaker: bool = True,
) -> Any:
    """Run one parent ROCm operation and publish its breaker atomically.

    The guard is re-entrant, so engine-level entry points may nest it.  CPU
    workers and user callbacks run only after this helper has released it.
    """
    non_empty = [str(c).strip().lower() for c in candidates if c is not None and str(c).strip()]
    has_gpu_candidate = not non_empty or any(
        c in {"auto", "cuda", "rocm"} or c.startswith("cuda:") or c.startswith("rocm:")
        for c in non_empty
    )
    if _asr_in_cpu_worker() or not has_gpu_candidate:
        return call()
    if check_breaker and rocm_process_requires_recovery():
        from ..align.backends.rocm_recovery import rocm_execution_guard

        with rocm_execution_guard():
            _guard_rocm_polluted_parent(
                next((c for c in non_empty if c.startswith("cuda") or c == "auto"), "auto"),
                stage=stage,
            )
    if torch_mod is None or not is_rocm(torch_mod):
        return call()
    from ..align.backends.rocm_recovery import rocm_execution_guard

    with _capture_ambient_exception(), rocm_execution_guard():
        if check_breaker:
            _guard_rocm_polluted_parent(
                next((c for c in non_empty if c.startswith("cuda") or c == "auto"), "auto"),
                stage=stage,
            )
        ambient = sys.exc_info()[1]
        try:
            return call()
        except AsrGpuError as exc:
            if _is_asr_source_failure(exc):
                raise
            _register_rocm_asr_breaker(torch_mod, exc, *candidates)
            raise
        except GpuInferenceError:
            # Typed product failures (for example a ROCm auto-probe failure
            # or a source/broken-snapshot error) already carry their own
            # classification and evidence.  Do not relabel them as a generic
            # guarded-operation HIP failure.
            raise
        except Exception as exc:
            if _must_preserve_exception(exc) or _is_asr_source_failure(exc):
                raise
            if not isinstance(exc, (RuntimeError, NotImplementedError)):
                raise
            recoverable = _rocm_runtime_is_recoverable(exc, ambient=ambient)
            if not recoverable:
                raise
            # A raw HIP failure can surface in model placement, input/feature
            # preparation, or another guarded entry point that did not yet
            # translate it.  Translate while the lock is still held so the
            # breaker is published atomically before the exception unwinds.
            device_hint = next(
                (
                    candidate for candidate in candidates
                    if isinstance(candidate, str)
                    and candidate.strip().lower().startswith("cuda")
                ),
                candidates[0] if candidates else None,
            )
            typed = _asr_gpu_error_from(
                exc, "ROCm ASR 在受保护的 GPU 操作中失败",
                stage=stage, requested_device=device_hint,
                actual_device=device_hint,
            )
            _register_rocm_asr_breaker(torch_mod, typed, *candidates)
            raise typed from exc


def _run_with_cpu_fallback(
    p: AsrPreset,
    entry: dict[str, Any],
    device: str,
    loader: Callable[[str, str], dict[str, Any]],
    call_fn: Callable[[dict[str, Any]], Any],
    *,
    cancel: Optional[CancelToken] = None,
    evidence: Optional[dict[str, Any]] = None,
):
    """Serialize ROCm placement/forward/result work and breaker registration."""
    torch_mod, _ = _import_ml()
    raw_device = str(entry.get("device") or "")
    if not (raw_device.startswith("cuda") and is_rocm(torch_mod)):
        return _run_with_cpu_fallback_impl(
            p, entry, device, loader, call_fn, cancel=cancel, evidence=evidence,
        )

    def _invoke():
        return _run_with_cpu_fallback_impl(
            p, entry, device, loader, call_fn, cancel=cancel, evidence=evidence,
        )

    # The helper registers the broken HIP context before releasing the shared
    # lock, so a concurrent CTC/ASR operation cannot enter the poisoned PID.
    return _run_with_rocm_execution_guard(
        torch_mod, (device, raw_device, entry.get("device")), _invoke,
    )


def _run_with_cpu_fallback_impl(
    p: AsrPreset,
    entry: dict[str, Any],
    device: str,
    loader: Callable[[str, str], dict[str, Any]],
    call_fn: Callable[[dict[str, Any]], Any],
    *,
    cancel: Optional[CancelToken] = None,
    evidence: Optional[dict[str, Any]] = None,
):
    """Run one ASR forward while preventing ROCm from retrying in a failed PID.

    Apple MPS keeps its historical same-process CPU fallback.  A ROCm CUDA
    forward failure is raised as :class:`AsrGpuError` and is never reloaded on
    CPU in this process.  Other devices (including non-ROCm CUDA) propagate
    their RuntimeError as before.  ``evidence`` (when supplied) receives
    factual placement and cache information for this individual invocation.
    """
    torch_mod, _ = _import_ml()

    def _canonical_device_label(value: Any) -> str:
        label = _normalize_mps_placement_label(value)
        if label == "cuda" or label.startswith("cuda:"):
            if not is_rocm(torch_mod):
                return label
            try:
                return canonical_cuda_device(label, torch=torch_mod)
            except GpuInferenceError:
                return label
        return label

    dev = _canonical_device_label(entry["device"])
    ev = evidence if evidence is not None else {}
    attempts: list[dict[str, Any]] = []
    ev.update({
        "executed": False,
        "effective_device": None,
        "device_verified": False,
        "model_cache_hit": bool(entry.get("_asr_cache_hit", False)),
        "fallback_used": False,
        "attempts": attempts,
    })

    def placement(cur: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        cur_dev = _canonical_device_label(cur.get("device"))
        rocm_cuda = cur_dev.startswith("cuda") and bool(is_rocm(torch_mod))
        try:
            verified, details = _verify_model_placement(cur, torch_mod)
        except (RuntimeError, NotImplementedError) as exc:
            if (_must_preserve_exception(exc)
                    or not rocm_cuda
                    or not _rocm_runtime_is_recoverable(exc)):
                raise
            # A HIP fault during parameter inspection is a failed GPU
            # operation, not permission to run the forward anyway.
            verified, details = False, {
                "supported": False,
                "reason": f"parameters_unavailable:{type(exc).__name__}",
                "expected_device": cur_dev,
                "parameter_devices": [],
                "parameter_count": 0,
                "cause_type": type(exc).__name__,
            }
        record = {
            "device": cur_dev,
            "verified": bool(verified),
            "model_cache_hit": bool(cur.get("_asr_cache_hit", False)),
            **details,
        }
        attempts.append(record)
        if rocm_cuda and not (details.get("supported") is True and verified):
            actual = ",".join(details.get("parameter_devices") or []) or "unknown"
            reason = str(details.get("reason") or "placement_unverified")
            supported = details.get("supported") is True
            cause_type = (
                str(details.get("cause_type") or "AsrPlacementMismatch")
                if not supported else "AsrPlacementMismatch"
            )
            err = AsrGpuError(
                f"ASR 在 {cur_dev} 上无法确认模型参数与目标设备一致（{reason}）；"
                "ROCm 放置检查必须完整通过后才允许执行",
                stage="model_placement", requested_device=str(device),
                actual_device=actual if supported else cur_dev,
                cause_type=cause_type,
            )
            fingerprint = cur.get("_source_snapshot_fingerprint")
            _pin_error_snapshot(err, cur.get("_source_snapshot"), fingerprint=fingerprint)
            ev["failure"] = {
                "type": type(err).__name__, "stage": err.stage,
                "reason": str(err), "cause_type": cause_type,
                "device": cur_dev, "model_snapshot": cur.get("_source_snapshot"),
                "model_snapshot_fingerprint": fingerprint,
            }
            ev["attempted_device"] = cur_dev
            raise err
        if details.get("supported") and not verified:
            actual = ",".join(details.get("parameter_devices") or []) or "unknown"
            err = AsrGpuError(
                f"ASR 模型实际参数位于 {actual}，与加载器声称的 {cur_dev} 不符；已拒绝执行",
                stage="model_placement", requested_device=str(device), actual_device=actual,
                cause_type="AsrPlacementMismatch",
            )
            fingerprint = cur.get("_source_snapshot_fingerprint")
            _pin_error_snapshot(err, cur.get("_source_snapshot"), fingerprint=fingerprint)
            ev["failure"] = {"type": type(err).__name__, "stage": err.stage,
                             "reason": str(err), "device": cur_dev, "model_snapshot": cur.get("_source_snapshot"),
                             "model_snapshot_fingerprint": fingerprint}
            ev["attempted_device"] = cur_dev
            raise err
        return verified, record

    def failed(cur: dict[str, Any], exc: BaseException) -> None:
        cur_dev = _canonical_device_label(cur.get("device"))
        ev.update({
            "executed": False, "effective_device": None, "device_verified": False,
            "attempted_device": cur_dev,
            "failure": {"type": type(exc).__name__, "reason": str(exc),
                        "device": cur_dev,
                        "model_snapshot": cur.get("_source_snapshot"),
                        "model_snapshot_fingerprint": cur.get("_source_snapshot_fingerprint")},
        })

    with _capture_ambient_exception(), torch_mod.inference_mode():
        try:
            _guard_rocm_polluted_parent(dev, stage="gpu_forward")
        except AsrGpuError as exc:
            _pin_error_snapshot(exc, entry.get("_source_snapshot"),
                                fingerprint=entry.get("_source_snapshot_fingerprint"))
            failed(entry, exc)
            raise
        try:
            verified, _record = placement(entry)
        except GpuInferenceError:
            raise
        if _WORKER_PHASE_SINK is not None:
            # First real forward follows a successfully loaded/placed model.
            _WORKER_PHASE_SINK("inferencing")
        try:
            result = call_fn(entry)
        except Cancelled:
            failed(entry, Cancelled())
            ev["failure"]["type"] = "Cancelled"
            raise
        except GpuInferenceError as exc:
            _pin_error_snapshot(exc, entry.get("_source_snapshot"),
                                fingerprint=entry.get("_source_snapshot_fingerprint"))
            failed(entry, exc)
            raise
        except (RuntimeError, NotImplementedError) as exc:
            attempts[-1]["outcome"] = f"failed:{type(exc).__name__}"
            failed(entry, exc)
            if _must_preserve_exception(exc):
                raise
            if dev != "mps":
                if dev.startswith("cuda") and is_rocm(torch_mod):
                    if not _rocm_runtime_is_recoverable(exc):
                        raise
                    err = AsrGpuError(
                        f"ASR 在 {dev} 上运行失败（{type(exc).__name__}）；"
                        "ROCm 不在已失败的父进程中回退 CPU，也未更换设备重试",
                        stage="gpu_forward", requested_device=str(device), actual_device=dev,
                        cause_type=type(exc).__name__,
                    )
                    _pin_error_snapshot(err, entry.get("_source_snapshot"),
                                        fingerprint=entry.get("_source_snapshot_fingerprint"))
                    ev["failure"] = {"type": type(err).__name__, "stage": err.stage,
                                     "reason": str(err), "device": dev,
                                     "cause_type": type(exc).__name__,
                                     "model_snapshot": entry.get("_source_snapshot"),
                                     "model_snapshot_fingerprint": entry.get("_source_snapshot_fingerprint")}
                    raise err from exc
                raise
            if getattr(exc, _HOST_DECODE_ERROR_ATTR, False):
                # Ordinary tokenizer/text processing errors on MPS are not a
                # failed accelerator operation and must not evict/replace the
                # MPS cache entry or rerun generate on CPU.
                raise
            if cancel is not None:
                cancel.check()
            cpu_entry = loader(p.model_id, "cpu")
            # Preserve the legacy non-ROCm MPS fallback cache behavior.
            # Resolve outside _LOCK so _ROCM_EXEC_LOCK is never nested inside _LOCK.
            resolved_cache_dev = resolve_device(device)
            with _LOCK:
                _ASR_CACHE[(p.engine, p.model_id, resolved_cache_dev)] = cpu_entry
                _ASR_CACHE[(p.engine, p.model_id, dev)] = cpu_entry
            try:
                cpu_verified, _cpu_record = placement(cpu_entry)
            except GpuInferenceError:
                raise
            try:
                result = call_fn(cpu_entry)
            except Cancelled:
                failed(cpu_entry, Cancelled())
                ev["failure"]["type"] = "Cancelled"
                raise
            except GpuInferenceError as cpu_exc:
                failed(cpu_entry, cpu_exc)
                raise
            except (RuntimeError, NotImplementedError) as cpu_exc:
                attempts[-1]["outcome"] = f"failed:{type(cpu_exc).__name__}"
                failed(cpu_entry, cpu_exc)
                raise
            ev.update({
                "executed": True,
                "effective_device": str(cpu_entry.get("device")),
                "device_verified": bool(cpu_verified),
                "model_cache_hit": bool(cpu_entry.get("_asr_cache_hit", False)),
                "fallback_used": True,
                "fallback_from": dev,
                "fallback_reason": type(exc).__name__,
                "attempted_device": str(cpu_entry.get("device")),
                "model_snapshot": cpu_entry.get("_source_snapshot"),
                "model_snapshot_fingerprint": cpu_entry.get("_source_snapshot_fingerprint"),
                "loaded_model_snapshot": cpu_entry.get("_source_snapshot"),
                "loaded_model_snapshot_fingerprint": cpu_entry.get("_source_snapshot_fingerprint"),
            })
            ev.pop("failure", None)
            attempts[-1]["outcome"] = "succeeded"
            return result
        ev.update({
            "executed": True,
            "effective_device": dev,
            "device_verified": bool(verified),
            "model_cache_hit": bool(entry.get("_asr_cache_hit", False)),
            "attempted_device": dev,
            "model_snapshot": entry.get("_source_snapshot"),
            "model_snapshot_fingerprint": entry.get("_source_snapshot_fingerprint"),
            "loaded_model_snapshot": entry.get("_source_snapshot"),
            "loaded_model_snapshot_fingerprint": entry.get("_source_snapshot_fingerprint"),
        })
        ev.pop("failure", None)
        attempts[-1]["outcome"] = "succeeded"
        return result


def _prep_slice(audio_16k: np.ndarray, *, min_s: float = MIN_SLICE_SECONDS) -> Optional[np.ndarray]:
    x = np.asarray(audio_16k, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("transcribe_slice() 需要单声道 16 kHz 音频")
    if x.size < int(MIN_SLICE_SECONDS * 16000) or _rms_db(x) < SILENCE_RMS_DB:
        return None
    max_len = int(MAX_SLICE_SECONDS * 16000)
    if x.size > max_len:
        x = x[:max_len]
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = np.clip(x / peak, -1.0, 1.0).astype(np.float32)
    min_len = int(min_s * 16000)
    if x.size < min_len:
        x = np.pad(x, (0, min_len - x.size), mode="constant", constant_values=0.0).astype(np.float32)
    return x


def _cancel_stopping_criteria(
    transformers_mod: Any,
    cancel: Optional[CancelToken],
    torch_mod: Any = None,
) -> list[Any]:
    """Stop a ``generate`` step early on cancel (the caller then raises through ``cancel.check()``)."""
    if cancel is None:
        return []

    class _CancelCriteria(transformers_mod.StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            stopped = bool(cancel.cancelled)
            if torch_mod is not None and input_ids is not None and hasattr(input_ids, "shape") and hasattr(input_ids, "device"):
                return torch_mod.full((input_ids.shape[0],), stopped, dtype=torch_mod.bool, device=input_ids.device)
            return stopped

    list_cls = getattr(transformers_mod, "StoppingCriteriaList", list)
    return list_cls([_CancelCriteria()])


def _transcribe_whisper(
    p: AsrPreset, x: np.ndarray, device: str, cancel: Optional[CancelToken],
    evidence: Optional[dict[str, Any]] = None,
    snapshot_pin: Any = None,
) -> str:
    if snapshot_pin is None:
        entry = load_whisper_asr(p.model_id, device=device, cancel=cancel)
    else:
        entry = load_whisper_asr(p.model_id, device=device, cancel=cancel, snapshot_pin=snapshot_pin)
    if cancel is not None:
        cancel.check()
    _install_whisper_warning_filter()
    torch_mod, transformers_mod = _import_ml()
    processor = entry["processor"]

    def _prepare_inputs() -> tuple[Any, Any, dict[str, Any]]:
        fe = getattr(processor, "feature_extractor", processor)
        try:
            feats = fe(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        except TypeError:
            feats = fe(x, sampling_rate=16000, return_tensors="pt")
        prepared_features = feats.input_features
        prepared_mask = getattr(feats, "attention_mask", None)
        prepared_kwargs: dict[str, Any] = {
            "max_new_tokens": 128,
            "num_beams": 2,
            "no_repeat_ngram_size": 4,
            "condition_on_prev_tokens": False,
        }
        if getattr(getattr(entry["model"], "generation_config", None), "lang_to_id", None):
            prepared_kwargs["language"] = "ja"
            prepared_kwargs["task"] = "transcribe"
        prepared_criteria = _cancel_stopping_criteria(transformers_mod, cancel, torch_mod)
        if prepared_criteria:
            prepared_kwargs["stopping_criteria"] = prepared_criteria
        return prepared_features, prepared_mask, prepared_kwargs

    input_features, attention_mask, gen_kwargs = _run_with_rocm_execution_guard(
        torch_mod, (entry.get("device"),), _prepare_inputs,
        stage="gpu_forward",
    )
    if cancel is not None:
        cancel.check()

    def _run(cur: dict[str, Any]):
        kw = dict(gen_kwargs)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask.to(device=cur["device"])
        ids = cur["model"].generate(input_features.to(device=cur["device"], dtype=cur["dtype"]), **kw)
        # Token extraction, device-to-host synchronisation and detokenisation
        # can be where a deferred HIP fault surfaces.  Keep them inside the
        # protected invocation so success is recorded only after the text is
        # actually usable on the host.
        if cancel is not None:
            cancel.check()
        raw = _run_asr_host_decode(
            lambda: processor.batch_decode(ids, skip_special_tokens=True)[0]
        )
        return _run_asr_host_decode(
            lambda: normalize_asr_to_hiragana(raw, p.output_script)
        )

    return _run_with_cpu_fallback(
        p, entry, device, load_whisper_asr, _run, cancel=cancel, evidence=evidence,
    )


def _transcribe_qwen2_5_omni(
    p: AsrPreset,
    x: np.ndarray,
    device: str,
    lyric_text: str,
    cancel: Optional[CancelToken],
    evidence: Optional[dict[str, Any]] = None,
    snapshot_pin: Any = None,
) -> str:
    if snapshot_pin is None:
        entry = load_qwen2_5_omni(p.model_id, device=device, cancel=cancel)
    else:
        entry = load_qwen2_5_omni(p.model_id, device=device, cancel=cancel, snapshot_pin=snapshot_pin)
    if cancel is not None:
        cancel.check()
    torch_mod, transformers_mod = _import_ml()
    processor = entry["processor"]
    sys_prompt, user_prompt = _build_qwen2_5_omni_prompt(lyric_text)

    def _prepare_inputs() -> tuple[Any, int, Any]:
        conversations = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": [{"type": "audio", "audio": x}, {"type": "text", "text": user_prompt}]},
        ]
        text_prompt = processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )
        prepared = processor(text=[text_prompt], audio=[x], padding=True, return_tensors="pt")
        return prepared, int(prepared["input_ids"].shape[1]), processor.tokenizer

    inputs, input_len, tok = _run_with_rocm_execution_guard(
        torch_mod, (entry.get("device"),), _prepare_inputs,
        stage="gpu_forward",
    )
    if cancel is not None:
        cancel.check()

    criteria = _cancel_stopping_criteria(transformers_mod, cancel, torch_mod)

    def _run(cur: dict[str, Any]):
        moved = _move_inputs(inputs, torch_mod, cur["device"], cur["dtype"])
        out_ids = cur["model"].generate(
            **moved,
            max_new_tokens=160,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            **({"stopping_criteria": criteria} if criteria else {}),
        )
        if cancel is not None:
            cancel.check()
        def _decode_text() -> str:
            seqs = getattr(out_ids, "sequences", out_ids)
            raw = processor.batch_decode(
                seqs[:, input_len:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return normalize_asr_to_hiragana(raw, "mixed")

        return _run_asr_host_decode(_decode_text)

    return _run_with_cpu_fallback(
        p, entry, device, load_qwen2_5_omni, _run, cancel=cancel, evidence=evidence,
    )


def _transcribe_qwen3_asr(
    p: AsrPreset, x: np.ndarray, device: str, cancel: Optional[CancelToken],
    evidence: Optional[dict[str, Any]] = None,
    snapshot_pin: Any = None,
) -> str:
    if snapshot_pin is None:
        entry = load_qwen3_asr(p.model_id, device=device, cancel=cancel)
    else:
        entry = load_qwen3_asr(p.model_id, device=device, cancel=cancel, snapshot_pin=snapshot_pin)
    if cancel is not None:
        cancel.check()
    torch_mod, transformers_mod = _import_ml()
    processor = entry["processor"]

    def _prepare_inputs() -> tuple[Any, int]:
        msgs = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        prompt = processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False,
        ) + "language Japanese<asr_text>"
        prepared = processor(text=[prompt], audio=[x], return_tensors="pt", padding=True)
        return prepared, int(prepared["input_ids"].shape[1])

    inputs, input_len = _run_with_rocm_execution_guard(
        torch_mod, (entry.get("device"),), _prepare_inputs,
        stage="gpu_forward",
    )
    if cancel is not None:
        cancel.check()

    criteria = _cancel_stopping_criteria(transformers_mod, cancel, torch_mod)

    def _run(cur: dict[str, Any]):
        moved = _move_inputs(inputs, torch_mod, cur["device"], cur["dtype"])
        out_ids = cur["model"].generate(
            **moved,
            max_new_tokens=160,
            **({"stopping_criteria": criteria} if criteria else {}),
        )
        if cancel is not None:
            cancel.check()
        def _decode_text() -> str:
            seqs = getattr(out_ids, "sequences", out_ids)
            raw = processor.batch_decode(
                seqs[:, input_len:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return normalize_asr_to_hiragana(
                _parse_qwen3_asr_output(raw), "mixed"
            )

        return _run_asr_host_decode(_decode_text)

    return _run_with_cpu_fallback(
        p, entry, device, load_qwen3_asr, _run, cancel=cancel, evidence=evidence,
    )


def transcribe_slice(
    audio_16k: np.ndarray,
    *,
    preset: str = DEFAULT_ASR_PRESET,
    device: str = "auto",
    lyric_text: str = "",
    cancel: Optional[CancelToken] = None,
    evidence_out: Optional[dict[str, Any]] = None,
    _cpu_fallback_budgets: Any = None,
    fallback_session: Any = None,
    snapshot_pin: Any = None,
    preprocessed: bool = False,
) -> str:
    """Transcribe a 16 kHz mono audio slice to normalized hiragana.

    ``evidence_out`` optionally records factual per-invocation execution
    information (requested/resolved device, verified placement, model-cache
    reuse and whether a forward actually ran).  The return type is unchanged.
    ``fallback_session`` lets a caller reuse one job-scoped isolated CPU worker.
    Internal CPU workers pass an already-verified ``snapshot_pin`` and
    ``preprocessed=True`` for the worker's validated float32 audio; the latter
    bypasses preparation but still enforces all slice shape/dtype/range bounds.
    """
    # Pure-text configuration validation precedes every guard, import, audio
    # preparation or backend query.  A malformed CUDA request is never allowed
    # to reach a CPU worker.
    _validate_asr_device_request(device)
    requested_key = normalize_torch_device_request(device)
    worker_child = _asr_in_cpu_worker()
    if worker_child and requested_key != "cpu":
        raise RuntimeError("isolated ASR CPU worker only accepts explicit device='cpu'")
    if fallback_session is not None and getattr(fallback_session, "closed", False):
        raise RuntimeError("ASR CPU fallback session is already closed")
    if evidence_out is not None:
        evidence_out.clear()
        evidence_out.update({
            "schema": 1,
            "requested_device": str(device),
            "resolved_device": None,
            "executed": False,
            "effective_device": None,
            "device_verified": False,
            "model_cache_hit": False,
            "fallback_used": False,
            "attempts": [],
        })
    if cancel is not None:
        cancel.check()
    p = get_preset(preset)
    if p.engine == "mms_dict":
        raise ValueError("mms-dict 预设无需调用神经 ASR 模型")
    min_s = 0.5 if p.engine == "qwen3_asr" else MIN_SLICE_SECONDS
    if preprocessed:
        x = _validate_preprocessed_slice(audio_16k)
    else:
        x = _prep_slice(audio_16k, min_s=min_s)
    if x is None:
        if evidence_out is not None:
            evidence_out["reason"] = "empty_or_silent_slice"
        return ""

    active_session: Any = None
    if not worker_child:
        from .asr_cpu_worker import (
            AsrCpuFallbackError as _AsrCpuFallbackError,
            _asr_pin_failure as _make_asr_pin_failure,
            _snapshot_error_is_unavailable,
        )

        def _record_prepare_failure(exc: BaseException) -> None:
            if evidence_out is None:
                return
            record: dict[str, Any] = {
                "type": type(exc).__name__,
                "stage": getattr(exc, "stage", None) or "cpu_prepare",
                "reason": str(exc),
                "reason_code": getattr(exc, "reason_code", None) or "cpu_prepare_failed",
                "cleanup": bool(getattr(exc, "cleanup", False)),
            }
            cause = getattr(exc, "__cause__", None)
            if cause is not None:
                record["cause_type"] = type(cause).__name__
            pin = getattr(active_session, "pin", None) if active_session is not None else None
            if pin is not None:
                record["model_snapshot"] = pin.path
                record["model_snapshot_fingerprint"] = pin.fingerprint
                evidence_out["model_snapshot"] = pin.path
                evidence_out["model_snapshot_fingerprint"] = pin.fingerprint
            if active_session is not None and getattr(active_session, "closed", False):
                confirmed = bool(getattr(active_session, "cleanup_confirmed", False))
                spawned = getattr(active_session, "worker_pid", None) is not None
                evidence_out["fallback_session_closed"] = True
                evidence_out["fallback_cleanup_confirmed"] = confirmed
                evidence_out["fallback_session_terminal_reason"] = record["reason_code"]
                evidence_out["fallback_worker_spawned"] = spawned
                if confirmed:
                    evidence_out["fallback_worker_reaped"] = bool(spawned)
                    evidence_out["fallback_worker_reap_pending"] = False
            evidence_out["failure"] = record

        def _publish_confirmed_preparation_failure(
            exc: BaseException, failure_stage: str, failure_type: str,
        ) -> None:
            """Emit the confirmed-GPU-failure terminal even if setup failed.

            This uses the same run-scoped notice identity.  It is deliberately
            side-effect-free for non-ROCm paths, which never reach here.
            """
            nonlocal active_session
            owner = active_session
            if owner is None and fallback_session is not None:
                factory = getattr(fallback_session, "get_or_create", None)
                owner = factory() if callable(factory) else fallback_session
                active_session = owner
            if owner is None or not callable(getattr(owner, "fail_preparation", None)):
                from .asr_cpu_worker import AsrCpuFallbackSession as _Session
                owner = _Session(preset_name=p.name, budgets=_cpu_fallback_budgets)
                active_session = owner
            owner.fail_preparation(
                exc, failure_stage=str(failure_stage or "gpu_device_probe"),
                failure_type=str(failure_type or "AsrGpuError"),
            )
            if evidence_out is not None and getattr(owner, "closed", False):
                confirmed = bool(getattr(owner, "cleanup_confirmed", False))
                spawned = getattr(owner, "worker_pid", None) is not None
                evidence_out["fallback_session_closed"] = True
                evidence_out["fallback_cleanup_confirmed"] = confirmed
                evidence_out["fallback_session_terminal_reason"] = (
                    getattr(exc, "reason_code", None) or "cpu_prepare_failed"
                )
                evidence_out["fallback_worker_spawned"] = spawned
                if confirmed:
                    evidence_out["fallback_worker_reaped"] = bool(spawned)
                    evidence_out["fallback_worker_reap_pending"] = False

        def _ensure_process_pin(
            notification_stage: str = "gpu_device_probe",
            notification_type: str = "AsrGpuError",
            publish_failure: bool = False,
        ) -> None:
            """Select/verify the process pin once without touching any session."""
            nonlocal snapshot_pin
            if snapshot_pin is not None:
                # A worker/session pin was already verified while preparing
                # this run.  Adopt it without hashing the same files again in
                # the parent; the actual loader verifies the bytes it loads.
                try:
                    snapshot_pin = _adopt_verified_session_pin(
                        p, snapshot_pin,
                        cancel=cancel,
                        deadline=_snapshot_verify_deadline(_cpu_fallback_budgets),
                    )
                except _AsrCpuFallbackError as exc:
                    _record_prepare_failure(exc)
                    if publish_failure:
                        _publish_confirmed_preparation_failure(
                            exc, notification_stage, notification_type,
                        )
                    raise
                except (OSError, ValueError, RuntimeError) as exc:
                    if type(exc).__name__ == "Cancelled":
                        raise
                    typed = _make_asr_pin_failure(
                        "ASR 固定模型快照准备失败", exc,
                        source_unavailable=_snapshot_error_is_unavailable(exc),
                    )
                    _record_prepare_failure(typed)
                    if publish_failure:
                        _publish_confirmed_preparation_failure(
                            typed, notification_stage, notification_type,
                        )
                    raise typed from exc
                return
            try:
                snapshot_pin = _call_with_supported_kwargs(
                    _ensure_asr_snapshot_pin,
                    {},
                    {
                        "cancel": cancel,
                        "deadline": _snapshot_verify_deadline(_cpu_fallback_budgets),
                    },
                    required_args=(p,),
                )
            except _AsrCpuFallbackError as exc:
                _record_prepare_failure(exc)
                if publish_failure:
                    _publish_confirmed_preparation_failure(
                        exc, notification_stage, notification_type,
                    )
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                if type(exc).__name__ == "Cancelled":
                    raise
                typed = _make_asr_pin_failure(
                    "ASR 固定模型快照准备失败", exc,
                    source_unavailable=_snapshot_error_is_unavailable(exc),
                )
                _record_prepare_failure(typed)
                if publish_failure:
                    _publish_confirmed_preparation_failure(
                        typed, notification_stage, notification_type,
                    )
                raise typed from exc
            if evidence_out is not None and snapshot_pin is not None:
                evidence_out["model_snapshot"] = snapshot_pin.path
                evidence_out["model_snapshot_fingerprint"] = snapshot_pin.fingerprint

        def _prepare_confirmed_rocm_session(
            notification_stage: str = "gpu_device_probe",
            notification_type: str = "AsrGpuError",
            publish_failure: bool = True,
        ) -> None:
            """Create/prepare the fallback session only after ROCm GPU confirmation."""
            nonlocal snapshot_pin, active_session
            if fallback_session is None:
                return
            preflight_path: Optional[str] = None
            if snapshot_pin is None and getattr(fallback_session, "pin", None) is None:
                # Creating a reusable session is meaningful only after the
                # local snapshot has been located.  A missing/broken source
                # stays a preparation failure (no notice identity/owner).
                # The session then builds the complete manifest once; the
                # process pin adopts that verified result below.
                try:
                    located = find_local_snapshot(p.model_id)
                except _AsrCpuFallbackError as exc:
                    _record_prepare_failure(exc)
                    raise
                except (OSError, ValueError, RuntimeError) as exc:
                    if type(exc).__name__ == "Cancelled":
                        raise
                    typed = _make_asr_pin_failure(
                        "ASR 无法定位可固定的本地完整模型快照", exc,
                        source_unavailable=_snapshot_error_is_unavailable(exc),
                    )
                    _record_prepare_failure(typed)
                    raise typed from exc
                if located is None:
                    typed = _make_asr_pin_failure(
                        "ASR 模型没有可供独立 CPU 进程使用的本地完整快照",
                        FileNotFoundError("local ASR snapshot is unavailable"),
                        source_unavailable=True,
                    )
                    _record_prepare_failure(typed)
                    raise typed
                preflight_path = str(located)
            factory = getattr(fallback_session, "get_or_create", None)
            if callable(factory):
                if active_session is None:
                    active_session = factory()
            elif active_session is None:
                active_session = fallback_session
            assert active_session is not None
            try:
                seeded_path = (
                    preflight_path if preflight_path is not None
                    else snapshot_pin.path if snapshot_pin is not None else None
                )
                seeded_fingerprint = (
                    snapshot_pin.fingerprint if snapshot_pin is not None else None
                )
                snapshot_pin = _call_with_supported_kwargs(
                    active_session.prepare_before_gpu,
                    {"snapshot_path": seeded_path, "expected_fingerprint": seeded_fingerprint},
                    {"cancel": cancel, "deadline": _snapshot_verify_deadline(_cpu_fallback_budgets)},
                )
            except _AsrCpuFallbackError as exc:
                _record_prepare_failure(exc)
                if publish_failure:
                    _publish_confirmed_preparation_failure(
                        exc, notification_stage, notification_type,
                    )
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                if type(exc).__name__ == "Cancelled":
                    raise
                typed = _make_asr_pin_failure(
                    "ASR 固定模型快照准备失败", exc,
                    source_unavailable=_snapshot_error_is_unavailable(exc),
                )
                _record_prepare_failure(typed)
                if publish_failure:
                    _publish_confirmed_preparation_failure(
                        typed, notification_stage, notification_type,
                    )
                raise typed from exc
            if evidence_out is not None and snapshot_pin is not None:
                evidence_out["model_snapshot"] = snapshot_pin.path
                evidence_out["model_snapshot_fingerprint"] = snapshot_pin.fingerprint

        if fallback_session is not None and bool(
            getattr(fallback_session, "cpu_route_locked", False)
        ):
            # Once this run actually selected the CPU worker, remain on it for
            # every later valid slice: no resolver/probe/GPU re-entry at all.
            route_owner = getattr(fallback_session, "session", None) or fallback_session
            route_pin = getattr(route_owner, "pin", None)
            if evidence_out is not None and route_pin is not None:
                evidence_out["model_snapshot"] = route_pin.path
                evidence_out["model_snapshot_fingerprint"] = route_pin.fingerprint
            return route_owner.transcribe(
                x, lyric_text=lyric_text,
                failure_stage=str(getattr(
                    fallback_session, "cpu_failure_stage", "gpu_forward",
                )),
                failure_type=str(getattr(
                    fallback_session, "cpu_failure_type", "AsrGpuError",
                )),
                evidence=evidence_out, cancel=cancel,
            ).text

    def _run_cpu_fallback(exc: BaseException, default_stage: str) -> str:
        failure_stage = str(getattr(exc, "stage", None) or default_stage)
        failure_type = type(exc).__name__
        from .asr_cpu_worker import (
            AsrCpuFallbackError as _FallbackError,
            _asr_pin_failure,
            _snapshot_error_is_unavailable,
        )

        def _record_fallback_pin_failure(failure: BaseException) -> None:
            if evidence_out is None:
                return
            record: dict[str, Any] = {
                "type": type(failure).__name__,
                "stage": getattr(failure, "stage", None) or "cpu_prepare",
                "reason": str(failure),
                "reason_code": getattr(failure, "reason_code", None) or "cpu_prepare_failed",
                "cleanup": bool(getattr(failure, "cleanup", False)),
            }
            cause = getattr(failure, "__cause__", None)
            if cause is not None:
                record["cause_type"] = type(cause).__name__
            if active_session is not None and getattr(active_session, "closed", False):
                confirmed = bool(getattr(active_session, "cleanup_confirmed", False))
                spawned = getattr(active_session, "worker_pid", None) is not None
                evidence_out["fallback_session_closed"] = True
                evidence_out["fallback_cleanup_confirmed"] = confirmed
                evidence_out["fallback_session_terminal_reason"] = record["reason_code"]
                evidence_out["fallback_worker_spawned"] = spawned
                if confirmed:
                    evidence_out["fallback_worker_reaped"] = bool(spawned)
                    evidence_out["fallback_worker_reap_pending"] = False
            # The primary GPU failure stays intact; attach the CPU fallback's
            # preparation failure alongside it instead of erasing evidence.
            primary = evidence_out.get("failure")
            if isinstance(primary, dict):
                primary["fallback_failure"] = record
            evidence_out["fallback_failure"] = record

        try:
            # A failed forward may have raced an on-disk replacement after
            # the pre-forward verification.  Re-verify at this process/worker
            # hand-off boundary before reusing the pinned model on CPU.
            pin = _fallback_snapshot_pin(
                p,
                snapshot_path=getattr(exc, "model_snapshot", None),
                expected_fingerprint=getattr(exc, "model_snapshot_fingerprint", None),
                session=active_session,
                cancel=cancel,
                deadline=_snapshot_verify_deadline(_cpu_fallback_budgets),
            )
        except _FallbackError as pin_exc:
            _record_fallback_pin_failure(pin_exc)
            if not worker_child:
                _publish_confirmed_preparation_failure(
                    pin_exc, failure_stage, failure_type,
                )
            raise
        except (OSError, ValueError, RuntimeError) as pin_exc:
            if type(pin_exc).__name__ == "Cancelled":
                raise
            typed = _asr_pin_failure(
                "CPU 回退无法准备固定模型快照", pin_exc,
                source_unavailable=_snapshot_error_is_unavailable(pin_exc),
            )
            _record_fallback_pin_failure(typed)
            if not worker_child:
                _publish_confirmed_preparation_failure(
                    typed, failure_stage, failure_type,
                )
            raise typed from pin_exc
        if evidence_out is not None and pin is not None:
            evidence_out["model_snapshot"] = pin.path
            evidence_out["model_snapshot_fingerprint"] = pin.fingerprint
            failure_record = evidence_out.get("failure")
            if isinstance(failure_record, dict):
                failure_record["model_snapshot"] = pin.path
                failure_record["model_snapshot_fingerprint"] = pin.fingerprint
        if active_session is not None:
            return active_session.transcribe(
                x, lyric_text=lyric_text, failure_stage=failure_stage,
                failure_type=failure_type, evidence=evidence_out, cancel=cancel,
            ).text
        from .asr_cpu_worker import run_asr_cpu_fallback
        return run_asr_cpu_fallback(
            preset_name=p.name, audio_16k=x, lyric_text=lyric_text,
            failure_stage=failure_stage, failure_type=failure_type,
            evidence=evidence_out, cancel=cancel, budgets=_cpu_fallback_budgets,
            snapshot_path=getattr(exc, "model_snapshot", None),
            snapshot_pin=pin,
        ).text

    # Importing torch to classify the backend is not a GPU operation.  A
    # missing optional ML stack remains on the legacy non-ROCm path; the
    # original resolve/canonicalization call below still raises its usual
    # RuntimeError.  Crucially, no session is created or prepared here.
    rocm_torch = False
    preloaded_torch: Any = None
    if not worker_child and _rocm_gpu_candidate(device):
        try:
            preloaded_torch, _ = _import_ml()
        except RuntimeError:
            preloaded_torch = None
        if preloaded_torch is not None:
            rocm_torch = bool(is_rocm(preloaded_torch))

    rocm_gpu = False
    resolved: Any = None
    session_prepared = False
    forward_started = False

    def _gpu_attempt() -> str:
        """All parent-side GPU work; probe/pin stay unlocked, dispatch locks inside engines."""
        nonlocal resolved, rocm_gpu, session_prepared, forward_started, active_session, snapshot_pin
        from ..align.backends.rocm_recovery import rocm_execution_guard

        if rocm_torch or (not worker_child and _rocm_gpu_candidate(device) and rocm_process_requires_recovery()):
            with rocm_execution_guard():
                breaker = bool(rocm_process_requires_recovery())
            if breaker:
                # A tripped breaker is itself proof that this process already
                # entered ROCm GPU work.  Pin via the run session before the
                # guard refusal reaches the reusable CPU worker.
                _prepare_confirmed_rocm_session("gpu_device_probe", "AsrGpuError")
                _ensure_process_pin(
                    "gpu_device_probe", "AsrGpuError",
                    publish_failure=(
                        active_session is not None or fallback_session is not None
                    ),
                )
                session_prepared = True
                with rocm_execution_guard():
                    _guard_rocm_polluted_parent(
                        device, stage="gpu_device_probe", requires_recovery=breaker,
                    )
        # Resolve outside _ROCM_EXEC_LOCK so child _card_runs probes never stall
        # unrelated diagnostics or concurrent GPU threads.
        resolved = resolve_device(device)
        if isinstance(resolved, str) and resolved.startswith("cuda"):
            torch_mod = preloaded_torch if preloaded_torch is not None else _import_ml()[0]
            rocm_gpu = bool(is_rocm(torch_mod))
            if rocm_gpu and not session_prepared:
                # The resolver has now confirmed an actual ROCm CUDA path;
                # only here may the run-scoped fallback session be born.
                # Inspect the caller-supplied session BEFORE checking
                # ``_prepared_before_gpu`` so multi-slice healthy GPU runs
                # actually reuse the first slice's verified pin without
                # re-hashing multi-GB weights on every lyric line.
                existing_session = active_session
                if existing_session is None and fallback_session is not None:
                    if callable(getattr(fallback_session, "get_or_create", None)):
                        existing_session = getattr(fallback_session, "session", None)
                    else:
                        existing_session = fallback_session
                already_pinned = bool(
                    existing_session is not None
                    and getattr(existing_session, "_pin", None) is not None
                    and getattr(existing_session, "_prepared_before_gpu", False)
                )
                if already_pinned:
                    active_session = existing_session
                    if snapshot_pin is None:
                        snapshot_pin = getattr(existing_session, "pin", None)
                    if evidence_out is not None and snapshot_pin is not None:
                        evidence_out["model_snapshot"] = snapshot_pin.path
                        evidence_out["model_snapshot_fingerprint"] = snapshot_pin.fingerprint
                else:
                    _prepare_confirmed_rocm_session(
                        "gpu_device_probe", "AsrGpuError",
                        publish_failure=False,
                    )
                    if active_session is not None:
                        active_session._prepared_before_gpu = True
                _ensure_process_pin(
                    "gpu_device_probe", "AsrGpuError",
                    publish_failure=False,
                )
                session_prepared = True
            if rocm_gpu:
                with rocm_execution_guard():
                    _guard_rocm_polluted_parent(
                        resolved, stage="gpu_device_probe",
                    )
                    try:
                        resolved = canonical_cuda_device(resolved, torch=torch_mod)
                    except GpuInferenceError as norm_exc:
                        _register_rocm_asr_breaker(torch_mod, norm_exc, device, resolved)
                        typed = AsrGpuError(
                            f"ROCm ASR 无法规范化 CUDA 设备 {resolved!r}（{type(norm_exc).__name__}）",
                            stage="gpu_device_probe", requested_device=str(device),
                            actual_device=str(resolved), cause_type=type(norm_exc).__name__,
                        )
                        if snapshot_pin is not None:
                            _pin_error_snapshot(typed, snapshot_pin.path, pin=snapshot_pin)
                        raise typed from norm_exc
        if evidence_out is not None:
            evidence_out["resolved_device"] = resolved
        call_pin_token = _ACTIVE_CALL_SNAPSHOT_PIN.set(snapshot_pin)
        verified_token = _ACTIVE_CALL_VERIFIED_SNAPSHOT.set(
            None if snapshot_pin is None
            else (str(snapshot_pin.path), str(snapshot_pin.fingerprint))
        )
        forward_started = True
        ambient_dispatch = sys.exc_info()[1]
        try:
            # Every engine returns only after its ROCm result carrier has been
            # synchronised and decoded into ordinary CPU strings.  Returning
            # from this guarded call is therefore the first safe success point.
            if p.engine == "whisper":
                return _transcribe_whisper(p, x, resolved, cancel, evidence=evidence_out)
            if p.engine == "qwen2_5_omni":
                return _transcribe_qwen2_5_omni(p, x, resolved, lyric_text, cancel, evidence=evidence_out)
            if p.engine == "qwen3_asr":
                return _transcribe_qwen3_asr(p, x, resolved, cancel, evidence=evidence_out)
            raise ValueError(f"不支持的 ASR 引擎：{p.engine}")
        except AsrGpuError as exc:
            if rocm_gpu and not _is_asr_source_failure(exc):
                with rocm_execution_guard():
                    if not rocm_process_requires_recovery():
                        _register_rocm_asr_breaker(torch_mod, exc, device, resolved)
            if snapshot_pin is not None:
                _pin_error_snapshot(exc, snapshot_pin.path, pin=snapshot_pin)
            if rocm_gpu:
                _evict_failed_rocm_entry(p.engine, p.model_id, resolved)
                actual_evict = getattr(exc, "actual_device", None)
                if actual_evict and actual_evict != resolved:
                    _evict_failed_rocm_entry(p.engine, p.model_id, actual_evict)
            raise
        except Exception as exc:
            if (rocm_gpu and isinstance(exc, (RuntimeError, NotImplementedError))
                    and not _must_preserve_exception(exc) and not _is_asr_source_failure(exc)):
                from ..gpu import _detach_ambient_context, _restore_detached_context
                saved = _detach_ambient_context(exc, ambient_dispatch)
                try:
                    recoverable = _rocm_runtime_is_recoverable(exc)
                finally:
                    _restore_detached_context(saved)
                if recoverable:
                    typed = _asr_gpu_error_from(
                        exc, "ROCm ASR 在受保护的 GPU 操作中失败",
                        stage="gpu_forward", requested_device=str(device),
                        actual_device=str(resolved),
                    )
                    with rocm_execution_guard():
                        if not rocm_process_requires_recovery():
                            _register_rocm_asr_breaker(torch_mod, typed, device, resolved)
                    if snapshot_pin is not None:
                        _pin_error_snapshot(typed, snapshot_pin.path, pin=snapshot_pin)
                    _evict_failed_rocm_entry(p.engine, p.model_id, resolved)
                    raise typed from exc
            raise
        finally:
            _ACTIVE_CALL_VERIFIED_SNAPSHOT.reset(verified_token)
            _ACTIVE_CALL_SNAPSHOT_PIN.reset(call_pin_token)

    try:
        result_text = _gpu_attempt()
    except GpuInferenceError as exc:
        if not worker_child and isinstance(exc, _AsrCpuFallbackError):
            # Session snapshot preparation already emitted/reported its own
            # typed failure.  Never re-enter fallback and replace that cause.
            raise
        if forward_started and not rocm_gpu:
            # Preserve CUDA/MPS/native CPU exception semantics.  Their engines
            # already record their own evidence and never own a ROCm session.
            raise
        failure_stage = str(
            getattr(exc, "stage", None)
            or ("gpu_forward" if forward_started else "gpu_device_probe")
        )
        failure_type = type(exc).__name__
        if isinstance(exc, AsrGpuError) and snapshot_pin is not None:
            _pin_error_snapshot(exc, snapshot_pin.path, pin=snapshot_pin)
        if evidence_out is not None and not forward_started:
            evidence_out["failure"] = {
                "type": type(exc).__name__,
                "stage": getattr(exc, "stage", None),
                "reason": str(exc),
                "model_snapshot": getattr(exc, "model_snapshot", None)
                or (snapshot_pin.path if snapshot_pin is not None else None),
                "model_snapshot_fingerprint": getattr(exc, "model_snapshot_fingerprint", None)
                or (snapshot_pin.fingerprint if snapshot_pin is not None else None),
            }
            evidence_out["resolved_device"] = resolved
        rocm_confirmed_failure = (
            isinstance(exc, GpuDeviceSelectionFailure)
            or isinstance(exc, AsrGpuError)
            or (not forward_started and rocm_gpu)
        )
        if not worker_child and rocm_confirmed_failure:
            if not session_prepared:
                # Typed ROCm auto-probe failures happen before a resolved
                # device exists, yet are definite proof of a ROCm GPU path.
                _ensure_process_pin(
                    failure_stage, failure_type, publish_failure=True,
                )
                _prepare_confirmed_rocm_session(failure_stage, failure_type)
                session_prepared = True
            rocm_gpu = True
            # The shared guard has unwound before this CPU worker is prepared
            # or spawned.  Only GPU operations were serialized.
            return _run_cpu_fallback(exc, failure_stage)
        raise
    else:
        # Success is returned only after guarded synchronisation, extraction,
        # decoding, and evidence finalisation have all completed.
        return result_text


def info_hint() -> str:
    return ML_HINT
