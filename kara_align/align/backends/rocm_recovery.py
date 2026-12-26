"""ROCm failure state and the retired legacy ROCm retry diagnostic.

Production GPU recovery is a bounded CPU fallback owned by
:mod:`kara_align.align.backends.rocm_fallback`.  A failed GPU process never
runs another ROCm forward and never falls back to CPU in place.  The product
path is ``Wav2Vec2CTCBackend.emissions() ->
run_cpu_fallback_in_fresh_process()``, which plans real chunks, enforces
bounded stage budgets and publishes the ``inferencing`` phase before its first
fallback forward.

This module remains the home of the ROCm failure breaker, device-selection
helpers and model-metadata validation used by that production path.  The
historical ``retry_emissions_in_fresh_process`` entry is retired: its name is
kept only as an unconditional rejecting compatibility shim.  Its former
implementation is private as ``_diagnostic_retry_emissions_in_fresh_process``
and exists solely for isolated protocol diagnostics; product code must not
import or call it.  Neither name is part of ``__all__`` or exported by the
backends package.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, NoReturn, Optional

import numpy as np

from ...gpu import GpuInferenceError, GpuLaunchFailure, is_rocm, is_transient_launch_failure
from ...interfaces import Cancelled, Emission
from ...timebase import FrameMap
from .chunking import chunk_plan, conv_output_length, receptive_field
from .rocm_process import (
    ManagedWorker,
    ProcessReapResult,
    spawn_worker,
    terminate_and_reap,
    unreaped_workers,
)

_log = logging.getLogger(__name__)
_CHILD_FLAG = "KARA_ALIGN_ROCM_RETRY_CHILD"
PROTOCOL = "milikara.rocm-recovery/2.0"
_REQUEST_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_CANONICAL_CUDA_RE = re.compile(r"^cuda:(0|[1-9][0-9]*)$")
_ANY_CUDA_RE = re.compile(r"^cuda(?::([0-9]+))?$")
_MAX_REQUEST_BYTES = 1_048_576
_MAX_PROGRESS_BYTES = 2_048
_MAX_ERROR_BYTES = 65_536
_MAX_LOG_BYTES = 1_000_000
_TAIL_BYTES = 6_000
_LOGSUMF_EXP_TOLERANCE = 1e-4
_POLL_INTERVAL = 0.05
# Every integer in the worker request/response protocol is transported as a
# signed int64 numpy scalar or compared against one.  Python integers are
# unbounded, so validate the range at the text/JSON boundary instead of
# letting ``np.array(..., dtype=np.int64)`` raise OverflowError after the GPU
# forward has already run.
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1

__all__ = [
    "PROTOCOL",
    "RocmFailureState",
    "RecoveryBudgets",
    "configured_recovery_budgets",
    "RecoveryError",
    "RecoveryTimeout",
    "RecoveryLogLimitError",
    "RecoveryWorkerError",
    "RecoveryCleanupError",
    "RecoveryCancelled",
    "RecoveryApiRetiredError",
    "GpuExecutionFailure",
    "GpuInferenceError",
    "rocm_execution_guard",
    "rocm_failure_state",
    "rocm_process_requires_recovery",
    "rocm_selected_device",
    "remember_rocm_selection",
    "enter_rocm_failure",
    "require_canonical_cuda",
    "canonical_cuda_device",
    "metadata_fingerprint",
]


# ---------------------------------------------------------------------------
# Public state / exception / budget types


@dataclass(frozen=True)
class RocmFailureState:
    pid: int
    device: str
    error_type: str
    message: str


@dataclass(frozen=True)
class RecoveryBudgets:
    """Monotonic stage budgets; ``total_s`` caps all worker execution.

    ``startup_s``, ``load_s``, ``inference_s`` and ``commit_s`` cover the
    worker's whole lifetime, including writing and fsyncing its result.
    ``total_cap_s`` (when configured) is an additional hard wall-clock cap on
    that lifetime.  Reaping the worker is a separate bounded ``cleanup_s``
    operation, even when the worker fails or is cancelled.
    """

    startup_s: float = 20.0
    load_s: float = 150.0
    inference_s: float = 60.0
    cleanup_s: float = 5.0
    commit_s: float = 5.0
    total_cap_s: Optional[float] = None

    def validated(self) -> "RecoveryBudgets":
        for name in ("startup_s", "load_s", "inference_s", "cleanup_s", "commit_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"ROCm recovery budget {name} must be a finite positive number")
        cap = self.total_cap_s
        if cap is not None and (
            isinstance(cap, bool) or not isinstance(cap, (int, float))
            or not math.isfinite(float(cap)) or cap <= 0
        ):
            raise ValueError("ROCm recovery total_cap_s must be a finite positive number")
        return self

    @property
    def total_s(self) -> float:
        execution = float(self.startup_s + self.load_s + self.inference_s + self.commit_s)
        return min(execution, float(self.total_cap_s)) if self.total_cap_s is not None else execution


def configured_recovery_budgets(
    *, audio_seconds: float = 0.0, planned_chunks: int = 1,
) -> RecoveryBudgets:
    """Default budgets, with explicit environment overrides for operations."""
    inference = max(60.0, min(1800.0, max(0.0, float(audio_seconds)) * 6.0 + max(1, planned_chunks) * 5.0 + 30.0))

    def env_float(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return value

    budgets = RecoveryBudgets(
        startup_s=env_float("KARA_ALIGN_ROCM_RETRY_STARTUP_S", 20.0),
        load_s=env_float("KARA_ALIGN_ROCM_RETRY_LOAD_S", 150.0),
        inference_s=env_float("KARA_ALIGN_ROCM_RETRY_INFERENCE_S", inference),
        cleanup_s=env_float("KARA_ALIGN_ROCM_RETRY_CLEANUP_S", 5.0),
        commit_s=env_float("KARA_ALIGN_ROCM_RETRY_COMMIT_S", 5.0),
    ).validated()
    total_override = os.environ.get("KARA_ALIGN_ROCM_RETRY_TIMEOUT_S", "").strip()
    if total_override:
        total = float(total_override)
        if not math.isfinite(total) or total <= 0:
            raise ValueError("KARA_ALIGN_ROCM_RETRY_TIMEOUT_S must be a finite positive number")
        # Do not manufacture a disconnected minimum remaining slice: a
        # timeout shorter than startup/load must still truly cap the whole
        # worker at ``total`` seconds from spawn.
        budgets = RecoveryBudgets(
            startup_s=budgets.startup_s, load_s=budgets.load_s,
            inference_s=budgets.inference_s, cleanup_s=budgets.cleanup_s,
            commit_s=budgets.commit_s, total_cap_s=total,
        ).validated()
    return budgets


class RecoveryError(GpuInferenceError):
    def __init__(self, message: str, *, phase: str, pid: Optional[int] = None,
                 reap: Optional[ProcessReapResult] = None) -> None:
        super().__init__(message)
        self.phase = phase
        self.pid = pid
        self.reap = reap


class RecoveryTimeout(RecoveryError):
    pass


class RecoveryLogLimitError(RecoveryError):
    pass


class RecoveryWorkerError(RecoveryError):
    def __init__(self, message: str, *, phase: str, pid: Optional[int] = None,
                 returncode: Optional[int] = None, error_type: str = "", detail: str = "") -> None:
        super().__init__(message, phase=phase, pid=pid)
        self.returncode = returncode
        self.error_type = error_type
        self.detail = detail


class RecoveryCleanupError(RecoveryError):
    def __init__(self, message: str, *, phase: str, pid: Optional[int], reap: ProcessReapResult,
                 original: BaseException) -> None:
        super().__init__(message, phase=phase, pid=pid, reap=reap)
        self.original = original


class RecoveryCancelled(Cancelled):
    def __init__(self, reap: ProcessReapResult) -> None:
        super().__init__(f"ROCm 重试已取消，但子进程 {reap.pid} 回收未确认：{reap.error}")
        self.pid = reap.pid
        self.reap = reap


class GpuExecutionFailure(GpuInferenceError):
    """The real ROCm execution failed and must transition to CPU fallback.

    Cached failure state is only a breaker, not a substitute for the exception
    raised by this particular invocation.  ``worker_reaped`` is deliberately
    conservative: the original requester must not continue CPU work in this
    process anyway, but cleanup evidence still matters to the supervisor.
    """

    def __init__(self, message: str, *, stage: str, device: str, cause_type: str = "GpuLaunchFailure",
                 worker_pid: Optional[int] = None, worker_reaped: bool = False) -> None:
        super().__init__(message)
        self.stage = stage
        self.device = device
        self.cause_type = cause_type
        self.worker_pid = worker_pid
        self.worker_reaped = bool(worker_reaped)


class RecoveryApiRetiredError(GpuInferenceError):
    """A caller used the retired public ROCm retry API.

    This is an API-usage error, not a GPU failure signal.  Product recovery is
    owned by :func:`rocm_fallback.run_cpu_fallback_in_fresh_process`.
    """


_RETIRED_RETRY_API_MESSAGE = (
    "retry_emissions_in_fresh_process 已退役，仅保留为无条件拒绝的兼容入口："
    "它不再执行 ROCm 重试，也不会启动子进程、调用回调或回退 CPU。"
    "产品故障恢复统一通过 Wav2Vec2CTCBackend.emissions() 进入 "
    "rocm_fallback.run_cpu_fallback_in_fresh_process()；"
    "历史协议诊断只允许显式调用私有 "
    "_diagnostic_retry_emissions_in_fresh_process。"
)


# Process-global HIP-context state.  The lock serializes parent ROCm load,
# forward and the breaker transition, so a concurrent chunk cannot start in a
# context that another thread has just discovered is poisoned.
_ROCM_EXEC_LOCK = threading.RLock()
_ROCM_FAILURES: dict[int, RocmFailureState] = {}
_ROCM_SELECTED: dict[int, str] = {}
_ROCM_STATE_LOCK = threading.RLock()


@contextmanager
def rocm_execution_guard() -> Iterator[None]:
    with _ROCM_EXEC_LOCK:
        yield


def rocm_failure_state() -> Optional[RocmFailureState]:
    with _ROCM_STATE_LOCK:
        return _ROCM_FAILURES.get(os.getpid())


def rocm_process_requires_recovery() -> bool:
    return rocm_failure_state() is not None


def rocm_selected_device() -> Optional[str]:
    with _ROCM_STATE_LOCK:
        return _ROCM_SELECTED.get(os.getpid())


def remember_rocm_selection(device: str) -> None:
    canonical = require_canonical_cuda(device)
    with _ROCM_STATE_LOCK:
        pid = os.getpid()
        if pid not in _ROCM_FAILURES:
            _ROCM_SELECTED[pid] = canonical


def enter_rocm_failure(device: str, exc: BaseException) -> RocmFailureState:
    """Irreversibly trip the PID breaker; safe to call repeatedly."""
    canonical = require_canonical_cuda(device)
    with _ROCM_STATE_LOCK:
        pid = os.getpid()
        previous = _ROCM_FAILURES.get(pid)
        if previous is not None:
            return previous
        state = RocmFailureState(pid, canonical, type(exc).__name__, str(exc)[:2000])
        _ROCM_FAILURES[pid] = state
        _ROCM_SELECTED.setdefault(pid, canonical)
        _log.error("ROCm 进程 %s 的 HIP 上下文已停止使用：设备 %s，%s", pid, canonical, state.message)
        return state


def _reset_rocm_recovery_state_for_tests() -> None:
    with _ROCM_STATE_LOCK:
        pid = os.getpid()
        _ROCM_FAILURES.pop(pid, None)
        _ROCM_SELECTED.pop(pid, None)


def require_canonical_cuda(device: Any) -> str:
    """Strict IPC form ``cuda:N``; no bare ``cuda``, ``auto``, CPU or whitespace."""
    if not isinstance(device, str) or _CANONICAL_CUDA_RE.fullmatch(device) is None:
        raise GpuInferenceError(f"ROCm 恢复要求明确且规范化的 CUDA 设备 cuda:N，收到 {device!r}")
    try:
        index = int(device.split(":", 1)[1])
    except ValueError as exc:
        raise GpuInferenceError(f"ROCm 设备索引无法解析为 signed int64：{device!r}") from exc
    if index > _INT64_MAX:
        raise GpuInferenceError(f"ROCm 设备索引超出 signed int64 范围：{device!r}")
    return device


def canonical_cuda_device(device: Any, *, torch: Any = None) -> str:
    """Normalise a pre-failure GPU request to ``cuda:N``.

    Calling this with bare ``cuda`` may ask torch for its current device; never
    call it after the breaker has tripped.  Explicit ``cuda:N`` is pure text.
    """
    if not isinstance(device, str):
        raise GpuInferenceError(f"无效的 ROCm 设备请求 {device!r}")
    match = _ANY_CUDA_RE.fullmatch(device)
    if match is None:
        raise GpuInferenceError(f"ROCm 恢复只适用于明确的 CUDA/ROCm 显卡，收到 {device!r}")
    raw = match.group(1)
    if raw is None:
        if torch is None:
            raise GpuInferenceError("不能在故障父进程中重新解析裸 cuda；请先保存 cuda:N")
        try:
            index = int(torch.cuda.current_device())
        except Exception as exc:
            raise GpuInferenceError(f"无法规范化 cuda 的当前显卡索引：{type(exc).__name__}: {exc}") from exc
    else:
        # Avoid Python's integer-string digit limit surfacing as ValueError for
        # absurdly long device suffixes; this is still just an int64 index.
        digits = raw.lstrip("0") or "0"
        max_digits = str(_INT64_MAX)
        if len(digits) > len(max_digits) or (len(digits) == len(max_digits) and digits > max_digits):
            raise GpuInferenceError(f"无效的 ROCm 显卡索引 {device!r}")
        index = int(digits)
    if index < 0 or index > _INT64_MAX:
        raise GpuInferenceError(f"无效的 ROCm 显卡索引 {device!r}")
    return f"cuda:{index}"


def metadata_fingerprint(entry: dict[str, Any]) -> str:
    """Stable fingerprint of every metadata field that can affect emissions."""
    vocab = entry.get("vocab")
    if not isinstance(vocab, dict):
        raise GpuInferenceError("ROCm 模型元数据缺少 vocabulary")
    try:
        payload = {
            "sample_rate": int(entry["sample_rate"]),
            "do_normalize": bool(entry["do_normalize"]),
            "kernels": [int(x) for x in entry["kernels"]],
            "strides": [int(x) for x in entry["strides"]],
            "vocab_size": int(entry["vocab_size"]),
            "blank_id": int(entry["blank_id"]),
            "word_delimiter": entry.get("word_delimiter"),
            "vocab": sorted((str(k), int(v)) for k, v in vocab.items()),
            "special": sorted(str(x) for x in entry.get("special", [])),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (KeyError, TypeError, ValueError) as exc:
        raise GpuInferenceError(f"ROCm 模型元数据不完整：{type(exc).__name__}: {exc}") from exc
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Bounded file helpers


def _read_bytes_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes")
    return data


def _tail(path: Path, limit: int = _TAIL_BYTES) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit), os.SEEK_SET)
            data = handle.read(limit)
        return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _write_progress(path: Path, phase: str, fraction: float = 0.0) -> None:
    fraction = max(0.0, min(1.0, float(fraction)))
    _atomic_write_json(path, {"protocol": PROTOCOL, "phase": phase, "fraction": fraction})


def _read_progress(path: Path) -> Optional[dict[str, Any]]:
    try:
        raw = json.loads(_read_bytes_bounded(path, _MAX_PROGRESS_BYTES).decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict) or raw.get("protocol") != PROTOCOL:
        return None
    phase = raw.get("phase")
    fraction = raw.get("fraction")
    if phase not in {"starting", "loading", "inferencing", "committing", "done"}:
        return None
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)):
        return None
    return {"phase": phase, "fraction": max(0.0, min(1.0, float(fraction)))}


# ---------------------------------------------------------------------------
# Request construction and validation


@dataclass(frozen=True)
class _WorkerRequest:
    request_path: Path
    request_id: str
    parent_pid: int
    audio_path: Path
    result_path: Path
    error_path: Path
    progress_path: Path
    model_id: str
    revision: Optional[str]
    model_name: Optional[str]
    source_snapshot: Optional[str]
    device: str
    device_index: int
    sample_rate: int
    hop_samples: int
    kernels: tuple[int, ...]
    strides: tuple[int, ...]
    vocab_size: int
    blank_id: int
    do_normalize: bool
    metadata_digest: str
    chunk_s: float
    context_s: float
    delimiter_as_blank: bool
    origin_samples: int
    audio_samples: int
    frames: int
    result_max_bytes: int


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _strict_int64(value: Any, name: str) -> int:
    """Strict Python int that is representable as a signed int64 scalar."""
    result = _strict_int(value, name)
    if result < _INT64_MIN or result > _INT64_MAX:
        raise ValueError(f"{name} must be representable as a signed int64")
    return result


def _protocol_int64(value: Any, name: str) -> int:
    """Validate a worker-side integer before it is packed as an int64 scalar.

    Runtime values may come from numpy (for example ``int64`` / ``uint64``
    counters); normalize those to a Python int first.  Booleans and floats
    are not silently coerced, and out-of-range values are rejected before
    allocating or writing the result archive.
    """
    if isinstance(value, np.integer):
        value = value.item()
    return _strict_int64(value, name)


def _parse_worker_request(raw: Any, request_path: Path) -> _WorkerRequest:
    if not isinstance(raw, dict):
        raise ValueError("request must be a JSON object")
    if raw.get("protocol") != PROTOCOL:
        raise ValueError("unsupported recovery protocol")
    request_id = raw.get("request_id")
    if not isinstance(request_id, str) or _REQUEST_ID_RE.fullmatch(request_id) is None:
        raise ValueError("invalid request_id")
    parent_pid = _strict_int64(raw.get("parent_pid"), "parent_pid")
    if parent_pid <= 0:
        raise ValueError("invalid parent_pid")
    base = request_path.resolve().parent

    def child_path(key: str, expected_name: str) -> Path:
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"missing {key}")
        path = Path(value).resolve()
        if path.name != expected_name or path.parent != base:
            raise ValueError(f"{key} is outside the recovery workspace")
        return path

    audio_path = child_path("audio", "audio.npy")
    result_path = child_path("result", "result.npz")
    error_path = child_path("error", "error.json")
    progress_path = child_path("progress", "progress.json")

    model_id = raw.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("invalid model_id")
    revision = raw.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision):
        raise ValueError("invalid revision")
    model_name = raw.get("name")
    if model_name is not None and not isinstance(model_name, str):
        raise ValueError("invalid name")
    snapshot = raw.get("snapshot")
    if snapshot is not None:
        if not isinstance(snapshot, str) or not Path(snapshot).is_dir():
            raise ValueError("invalid source snapshot")
    device = require_canonical_cuda(raw.get("device"))
    device_index = int(device.split(":", 1)[1])
    origin = _strict_int64(raw.get("origin_samples"), "origin_samples")
    if origin < 0:
        raise ValueError("origin_samples must be non-negative")
    expected = raw.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("missing expected metadata contract")
    required = {
        "device", "device_index", "sample_rate", "hop_samples", "origin_samples", "kernels", "strides",
        "vocab_size", "blank_id", "do_normalize", "metadata_digest", "frames",
        "audio_samples", "result_max_bytes",
    }
    if set(expected) != required:
        raise ValueError("unexpected or missing expected metadata fields")
    if expected.get("device") != device or _strict_int64(expected.get("device_index"), "device_index") != device_index:
        raise ValueError("request/expected device mismatch")
    sr = _strict_int64(expected.get("sample_rate"), "sample_rate")
    hop = _strict_int64(expected.get("hop_samples"), "hop_samples")
    expected_origin = _strict_int64(expected.get("origin_samples"), "origin_samples")
    if expected_origin != origin:
        raise ValueError("origin_samples contract mismatch")
    vocab_size = _strict_int64(expected.get("vocab_size"), "vocab_size")
    blank_id = _strict_int64(expected.get("blank_id"), "blank_id")
    frames = _strict_int64(expected.get("frames"), "frames")
    audio_samples = _strict_int64(expected.get("audio_samples"), "audio_samples")
    result_max = _strict_int64(expected.get("result_max_bytes"), "result_max_bytes")
    kernels_raw, strides_raw = expected.get("kernels"), expected.get("strides")
    if not isinstance(kernels_raw, list) or not isinstance(strides_raw, list) or not kernels_raw or len(kernels_raw) != len(strides_raw):
        raise ValueError("invalid convolution geometry")
    kernels = tuple(_strict_int64(v, "kernel") for v in kernels_raw)
    strides = tuple(_strict_int64(v, "stride") for v in strides_raw)
    if any(v <= 0 for v in (*kernels, *strides)) or sr <= 0 or hop <= 0:
        raise ValueError("non-positive model geometry")
    if math.prod(strides) != hop:
        raise ValueError("hop_samples does not equal product(strides)")
    if vocab_size <= 1 or not 0 <= blank_id < vocab_size or frames < 0 or audio_samples < 0 or result_max <= 0:
        raise ValueError("invalid model/output dimensions")
    if result_max < frames * vocab_size * 4:
        raise ValueError("result budget cannot contain the declared logp tensor")
    if frames != conv_output_length(audio_samples, list(kernels), list(strides)):
        raise ValueError("frame count does not match deterministic geometry")
    if not isinstance(expected.get("do_normalize"), bool):
        raise ValueError("do_normalize must be boolean")
    digest = expected.get("metadata_digest")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("invalid metadata_digest")
    chunk_s, context_s = raw.get("chunk_s"), raw.get("context_s")
    for label, value, allow_zero in (("chunk_s", chunk_s, False), ("context_s", context_s, True)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"invalid {label}")
        if float(value) < 0 or (not allow_zero and float(value) == 0):
            raise ValueError(f"invalid {label}")
    delimiter = raw.get("delimiter_as_blank")
    if not isinstance(delimiter, bool):
        raise ValueError("invalid delimiter_as_blank")
    return _WorkerRequest(
        request_path=request_path.resolve(), request_id=request_id, parent_pid=parent_pid,
        audio_path=audio_path, result_path=result_path, error_path=error_path, progress_path=progress_path,
        model_id=model_id, revision=revision, model_name=model_name, source_snapshot=snapshot,
        device=device, device_index=device_index, sample_rate=sr, hop_samples=hop,
        kernels=kernels, strides=strides, vocab_size=vocab_size, blank_id=blank_id,
        do_normalize=bool(expected["do_normalize"]), metadata_digest=digest,
        chunk_s=float(chunk_s), context_s=float(context_s), delimiter_as_blank=delimiter,
        origin_samples=origin, audio_samples=audio_samples, frames=frames, result_max_bytes=result_max,
    )


def _expected_contract(entry: dict[str, Any], device: str, audio: np.ndarray, origin_samples: int) -> dict[str, Any]:
    device = require_canonical_cuda(device)
    try:
        origin = _strict_int64(origin_samples, "origin_samples")
    except ValueError as exc:
        raise GpuInferenceError(f"父进程 ROCm 音频 origin_samples 无效：{exc}") from exc
    if origin < 0:
        raise GpuInferenceError("父进程 ROCm 音频 origin_samples 无效")
    try:
        sr = _strict_int64(entry["sample_rate"], "sample_rate")
        raw_kernels, raw_strides = entry["kernels"], entry["strides"]
        if not isinstance(raw_kernels, (list, tuple)) or not isinstance(raw_strides, (list, tuple)):
            raise ValueError("kernels/strides are not sequences")
        kernels = [_strict_int64(v, "kernel") for v in raw_kernels]
        strides = [_strict_int64(v, "stride") for v in raw_strides]
        hop = math.prod(strides)
        vocab_size = _strict_int64(entry["vocab_size"], "vocab_size")
        blank_id = _strict_int64(entry["blank_id"], "blank_id")
        if not isinstance(entry["do_normalize"], bool):
            raise ValueError("do_normalize is not boolean")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise GpuInferenceError(f"父进程 ROCm 模型元数据无效：{type(exc).__name__}: {exc}") from exc
    if sr <= 0 or not kernels or len(kernels) != len(strides) or hop <= 0 or any(v <= 0 for v in (*kernels, *strides)):
        raise GpuInferenceError("父进程 ROCm 模型几何无效")
    if hop > _INT64_MAX:
        raise GpuInferenceError("父进程 ROCm 模型 hop_samples 超出 signed int64 范围")
    if vocab_size <= 1 or not 0 <= blank_id < vocab_size:
        raise GpuInferenceError("父进程 ROCm 词表/blank 无效")
    samples = int(audio.size)
    frames = int(conv_output_length(samples, kernels, strides))
    if frames < 0 or frames > _INT64_MAX:
        raise GpuInferenceError("父进程 ROCm 模型帧数超出 signed int64 范围")
    expected_bytes = frames * vocab_size * 4
    result_max = expected_bytes + 65_536
    if result_max > _INT64_MAX:
        raise GpuInferenceError("父进程 ROCm 结果预算超出 signed int64 范围")
    return {
        "device": device, "device_index": int(device.split(":", 1)[1]), "sample_rate": sr,
        "hop_samples": hop, "origin_samples": origin, "kernels": kernels, "strides": strides, "vocab_size": vocab_size,
        "blank_id": blank_id, "do_normalize": bool(entry["do_normalize"]),
        "metadata_digest": metadata_fingerprint(entry), "frames": frames,
        "audio_samples": samples, "result_max_bytes": result_max,
    }


# ---------------------------------------------------------------------------
# Parent-side worker supervision


def _reaped_message(phase: str, reap: ProcessReapResult) -> str:
    return f"ROCm 重试子进程 {reap.pid} 回收未确认（阶段 {phase}，returncode={reap.returncode}）：{reap.error}"


def _supervise_worker(
    worker: ManagedWorker,
    *,
    request_id: str,
    progress_path: Path,
    stdout_path: Path,
    stderr_path: Path,
    budgets: RecoveryBudgets,
    cancel: Any,
    progress: Optional[Callable[[float, str], None]],
    started: float,
    last_fraction: float,
) -> tuple[int, Optional[ProcessReapResult]]:
    """Poll until exit, enforcing cancellation, stage budgets and resource caps."""
    phase = "starting"
    phase_started = started
    overall_deadline = started + budgets.total_s
    log_limit = _MAX_LOG_BYTES
    phase_budgets = {
        "starting": budgets.startup_s,
        "loading": budgets.load_s,
        "inferencing": budgets.inference_s,
        "committing": budgets.commit_s,
        "done": budgets.commit_s,
    }
    while True:
        if cancel is not None:
            cancel.check()
        rc = worker.proc.poll()
        now = time.monotonic()
        state = _read_progress(progress_path)
        deadline = min(phase_started + phase_budgets[phase], overall_deadline)
        if state is not None and state["phase"] != phase:
            # The transition happened after the previous poll and no later than
            # now, but the progress file has no timestamp.  Permit only one
            # polling interval of observation slack past the previous phase's
            # deadline.  Without this bound, a worker that overruns inference
            # and then writes "done" could launder the overrun into a fresh
            # commit budget merely because its exit was observed first.
            if now > deadline + _POLL_INTERVAL:
                raise RecoveryTimeout(
                    f"ROCm 新进程重试超时（阶段 {phase}，PID {worker.pid}，总预算 {budgets.total_s:.3f}s）",
                    phase=phase, pid=worker.pid,
                )
            phase = state["phase"]
            phase_started = now
            deadline = min(phase_started + phase_budgets[phase], overall_deadline)
        # Enforce the deadline and log cap on the exit poll as well.  A
        # worker that has already exited (rc is not None) must not bypass
        # either limit and be reported as a successful retry.  An exit or a
        # terminal "done" written just before the boundary can be observed up
        # to one poll interval late; allow that observation race, not a new
        # stage budget.  Late non-terminal transitions get no such slack.
        observation_slack = _POLL_INTERVAL if rc is not None or phase == "done" else 0.0
        if now >= deadline + observation_slack:
            raise RecoveryTimeout(
                f"ROCm 新进程重试超时（阶段 {phase}，PID {worker.pid}，总预算 {budgets.total_s:.3f}s）",
                phase=phase, pid=worker.pid,
            )
        for log_path in (stdout_path, stderr_path):
            try:
                if log_path.stat().st_size > log_limit:
                    raise RecoveryLogLimitError(
                        f"ROCm 重试子进程日志超过 {log_limit} 字节上限，已终止（PID {worker.pid}）",
                        phase=phase, pid=worker.pid,
                    )
            except OSError:
                pass
        if rc is not None:
            return int(rc), None
        if progress is not None and state is not None and state["fraction"] > last_fraction:
            last_fraction = state["fraction"]
            progress(last_fraction, "新进程 ROCm GPU 推理中（仅一次重试，不回退 CPU）")
        remaining = max(0.0, deadline - now)
        time.sleep(min(_POLL_INTERVAL, max(0.001, remaining)))


def _read_error_contract(error_path: Path, request_id: str, pid: int) -> Optional[dict[str, Any]]:
    try:
        raw = json.loads(_read_bytes_bounded(error_path, _MAX_ERROR_BYTES).decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict) or raw.get("protocol") != PROTOCOL or raw.get("request_id") != request_id:
        return None
    try:
        worker_pid = _strict_int64(raw.get("worker_pid"), "worker_pid")
    except (TypeError, ValueError):
        return None
    if worker_pid != pid:
        return None
    if not isinstance(raw.get("error_type"), str) or not isinstance(raw.get("detail"), str) \
            or not isinstance(raw.get("phase"), str):
        return None
    return raw


def _scalar(data: Any, key: str) -> Any:
    arr = data[key]
    if getattr(arr, "shape", None) != ():
        raise ValueError(f"{key} is not scalar")
    return arr.item()


def _scalar_text(data: Any, key: str) -> str:
    value = _scalar(data, key)
    if not isinstance(value, str):
        raise ValueError(f"{key} is not a string scalar")
    return value


def _load_and_validate_result(
    result_path: Path,
    request_id: str,
    expected: dict[str, Any],
    pid: int,
    cancel: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    if cancel is not None:
        cancel.check()
    size = result_path.stat().st_size
    max_bytes = int(expected["result_max_bytes"])
    if size > max_bytes:
        raise ValueError(f"result exceeds negotiated size ({size} > {max_bytes})")
    frames, vocab = int(expected["frames"]), int(expected["vocab_size"])
    expected_logp_bytes = frames * vocab * 4
    with zipfile.ZipFile(result_path, "r") as archive:
        infos = archive.infolist()
        if len(infos) != 16:
            raise ValueError("unexpected number of result entries")
        names = {info.filename for info in infos}
        required = {
            "logp.npy", "protocol.npy", "request_id.npy", "worker_pid.npy", "device.npy",
            "device_index.npy", "sample_rate.npy", "hop_samples.npy", "offset_samples.npy",
            "origin_samples.npy", "blank_id.npy", "frames.npy", "vocab_size.npy",
            "metadata_digest.npy", "model_device_verified.npy", "forward_calls.npy",
        }
        if names != required:
            raise ValueError("result fields do not match the required set")
        if arch := [i for i in infos if i.filename not in required or i.compress_type != zipfile.ZIP_STORED]:
            raise ValueError("unexpected or compressed result entry")
        infos_by_name = {i.filename: i for i in infos}
        if infos_by_name["logp.npy"].file_size > expected_logp_bytes + 256:
            raise ValueError("logp payload exceeds negotiated shape budget")
        if sum(i.file_size for i in infos) > max_bytes:
            raise ValueError("uncompressed result exceeds negotiated budget")
    if cancel is not None:
        cancel.check()
    # Hold the file open: malformed archives can fail inside np.load and the
    # caller's temporary directory is still cleaned by its own context manager.
    with result_path.open("rb") as result_file:
        with np.load(result_file, allow_pickle=False) as data:
            if cancel is not None:
                cancel.check()
            logp_native = np.asarray(data["logp"])
            if logp_native.dtype != np.dtype(np.float32) or logp_native.shape != (frames, vocab):
                raise ValueError(f"logp dtype/shape mismatch: {logp_native.dtype} {logp_native.shape}")
            logp = np.ascontiguousarray(logp_native, dtype=np.float32)
            strings = {
                "protocol": _scalar_text(data, "protocol"), "request_id": _scalar_text(data, "request_id"),
                "device": _scalar_text(data, "device"), "metadata_digest": _scalar_text(data, "metadata_digest"),
            }
            ints = {
                key: _strict_int64(_scalar(data, key), key)
                for key in (
                    "worker_pid", "device_index", "sample_rate", "hop_samples", "offset_samples",
                    "origin_samples", "blank_id", "frames", "vocab_size", "forward_calls",
                )
            }
            verified = _scalar(data, "model_device_verified")
            if not isinstance(verified, (bool, np.bool_)) or not bool(verified):
                raise ValueError("worker did not attest model GPU placement")
    if cancel is not None:
        cancel.check()
    if strings["protocol"] != PROTOCOL or strings["request_id"] != request_id:
        raise ValueError("response protocol/request id mismatch")
    if ints["worker_pid"] != pid or ints["device_index"] != int(expected["device_index"]) or strings["device"] != expected["device"]:
        raise ValueError("response worker/device identity mismatch")
    for key in ("sample_rate", "hop_samples", "origin_samples", "blank_id", "frames", "vocab_size"):
        if ints[key] != int(expected[key]):
            raise ValueError(f"response {key} mismatch ({ints[key]} != {expected[key]})")
    if ints["offset_samples"] != 0:
        raise ValueError("response offset_samples violates the zero-offset contract")
    if strings["metadata_digest"] != expected["metadata_digest"]:
        raise ValueError("response metadata fingerprint mismatch")
    if ints["forward_calls"] < 1:
        raise ValueError("worker returned a result without a GPU forward")
    if not np.isfinite(logp).all():
        raise ValueError("logp contains non-finite values")
    if frames:
        if float(np.max(logp)) > _LOGSUMF_EXP_TOLERANCE:
            raise ValueError("logp contains a positive log-probability beyond tolerance")
        logsum = np.logaddexp.reduce(logp, axis=1)
        worst = float(np.max(np.abs(logsum)))
        if not math.isfinite(worst) or worst > _LOGSUMF_EXP_TOLERANCE:
            raise ValueError(f"logp rows are not normalized log-softmax (max |logsumexp|={worst:.3g})")
    return logp, {"device": strings["device"], "device_index": ints["device_index"], "forward_calls": ints["forward_calls"]}


def retry_emissions_in_fresh_process(*args: Any, **kwargs: Any) -> NoReturn:
    """Retired legacy entry: unconditionally reject; never run recovery.

    The old public name stays importable only so stale callers fail loudly with
    :class:`RecoveryApiRetiredError` instead of silently entering a historical
    GPU-retry path.  This shim inspects none of its arguments, checks no
    cancellation token, invokes no callback, reads no environment variable,
    creates no file and spawns no worker.  New and existing product code uses
    ``Wav2Vec2CTCBackend.emissions()``; protocol diagnostics call the private
    :func:`_diagnostic_retry_emissions_in_fresh_process` explicitly.
    """
    raise RecoveryApiRetiredError(_RETIRED_RETRY_API_MESSAGE)


def _diagnostic_retry_emissions_in_fresh_process(
    backend: Any,
    audio: np.ndarray,
    *,
    origin_samples: int,
    cancel: Any = None,
    progress: Optional[Callable[[float, str], None]] = None,
    first_error: Optional[BaseException] = None,
    budgets: Optional[RecoveryBudgets] = None,
) -> Emission:
    """Historical diagnostic-only harness for the legacy v2 worker protocol.

    This private helper is not a product recovery API and must never be called
    by ``gpu``, ``rocm_fallback``, ``asr`` or the backend.  Product GPU
    failures use ``run_cpu_fallback_in_fresh_process`` with real
    ``chunk_plan`` counts, bounded ``CpuFallbackBudgets`` and monotonic phase
    supervision.  The legacy ``RecoveryBudgets`` below are deliberately not the
    product budget authority; isolated diagnostics may call this helper only
    by its private name.
    """
    if cancel is not None:
        cancel.check()
    if os.environ.get(_CHILD_FLAG) == "1":
        raise GpuInferenceError("ROCm 重试子进程内再次请求递归恢复，已停止")
    if progress is not None:
        progress(0.0, "ROCm GPU 瞬态故障：正在新进程中重试（仅一次，不回退 CPU）")

    device = require_canonical_cuda(getattr(backend, "device", None))
    arr = np.asarray(audio)
    if arr.ndim != 1:
        raise GpuInferenceError("ROCm 重试需要单声道一维音频")
    wave = np.ascontiguousarray(arr, dtype=np.float32)
    try:
        origin = _strict_int64(origin_samples, "origin_samples")
    except ValueError as exc:
        raise GpuInferenceError(f"父进程 ROCm 音频 origin_samples 无效：{exc}") from exc
    # Metadata-only in the failed process: never resolves a GPU or loads weights.
    meta = backend._recovery_metadata()
    expected = _expected_contract(meta, device, wave, origin)
    request_id = os.urandom(16).hex()
    hop_samples = int(expected["hop_samples"])
    sample_rate = int(expected["sample_rate"])
    kernels, strides = expected["kernels"], expected["strides"]
    rf = receptive_field(kernels, strides)
    plan = chunk_plan(
        len(wave), hop_samples, rf,
        lambda n: conv_output_length(n, kernels, strides),
        int(float(backend.chunk_s) * sample_rate),
        int(float(backend.context_s) * sample_rate),
    )
    # Budget by the actual chunked-forward call count (at least the one probe
    # call), not by audio frame count.  Do not replace the explicit budget's
    # smaller plan with this estimate when a caller supplied one.
    planned_chunks = max(1, len(plan))
    if budgets is None:
        seconds = len(wave) / float(expected["sample_rate"])
        budgets = configured_recovery_budgets(audio_seconds=seconds, planned_chunks=planned_chunks)
    budgets = budgets.validated()
    try:
        context = tempfile.TemporaryDirectory(prefix="milikara-rocm-retry-", ignore_cleanup_errors=True)
        td = context.__enter__()
    except BaseException as exc:
        if isinstance(exc, (Cancelled, KeyboardInterrupt)):
            raise
        raise RecoveryError(f"无法创建 ROCm 重试临时目录：{type(exc).__name__}: {exc}", phase="setup") from exc
    try:
        return _retry_in_workspace(
            backend, wave, meta, expected, device, origin, request_id, Path(td), cancel, progress,
            first_error, budgets,
        )
    finally:
        context.__exit__(None, None, None)


def _retry_in_workspace(
    backend: Any, wave: np.ndarray, meta: dict[str, Any], expected: dict[str, Any], device: str,
    origin: int, request_id: str, directory: Path, cancel: Any, progress: Any,
    first_error: Optional[BaseException], budgets: RecoveryBudgets,
) -> Emission:
    audio_path = directory / "audio.npy"
    result_path, error_path = directory / "result.npz", directory / "error.json"
    progress_path, request_path = directory / "progress.json", directory / "request.json"
    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    try:
        np.save(audio_path, wave, allow_pickle=False)
        if cancel is not None:
            cancel.check()
        snapshot = meta.get("source")
        request = {
            "protocol": PROTOCOL, "request_id": request_id, "parent_pid": os.getpid(),
            "audio": str(audio_path), "result": str(result_path), "error": str(error_path),
            "progress": str(progress_path), "model_id": backend.model_id, "revision": backend.revision,
            "name": getattr(backend, "name", None), "snapshot": str(snapshot) if snapshot and Path(str(snapshot)).is_dir() else None,
            "device": device, "chunk_s": float(backend.chunk_s), "context_s": float(backend.context_s),
            "delimiter_as_blank": bool(backend.delimiter_as_blank), "origin_samples": origin,
            "expected": expected,
        }
        _atomic_write_json(request_path, request)
    except Cancelled:
        raise
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise RecoveryError(f"ROCm 重试准备失败：{type(exc).__name__}: {exc}", phase="setup") from exc
    python = _worker_python()
    package_root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    env[_CHILD_FLAG] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    prior_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = package_root + (os.pathsep + prior_pythonpath if prior_pythonpath else "")
    if cancel is not None:
        cancel.check()
    worker: Optional[ManagedWorker] = None
    started = time.monotonic()
    try:
        try:
            worker = spawn_worker(
                [str(python), "-m", "kara_align.align.backends.rocm_recovery", str(request_path)],
                env=env, stdout_path=stdout_path, stderr_path=stderr_path, cwd=str(directory),
            )
        except BaseException as exc:
            if not isinstance(exc, (Cancelled, KeyboardInterrupt)):
                raise RecoveryError(f"ROCm GPU 新进程重试未能启动：{type(exc).__name__}: {exc}", phase="spawn") from exc
            raise
        _log.info("ROCm 恢复子进程已启动：pid=%s transport=%s request=%s", worker.pid, worker.job_status, request_id)
        if cancel is not None:
            cancel.check()
        returncode, _ = _supervise_worker(
            worker, request_id=request_id, progress_path=progress_path, stdout_path=stdout_path,
            stderr_path=stderr_path, budgets=budgets, cancel=cancel, progress=progress,
            started=started, last_fraction=0.0,
        )
        if cancel is not None:
            cancel.check()
        reap = terminate_and_reap(worker, timeout_s=budgets.cleanup_s)
        if not reap.complete:
            raise RecoveryError(_reaped_message("exit", reap), phase="cleanup", pid=worker.pid, reap=reap)
        if returncode != 0:
            error = _read_error_contract(error_path, request_id, worker.pid)
            if error is not None:
                error_type = str(error.get("error_type", "WorkerError"))[:160]
                detail = str(error.get("detail", ""))[:8192]
                if error.get("launch_failure") is True and error_type in {"GpuLaunchFailure", "Wav2Vec2ROCmLaunchFailure"}:
                    raise GpuLaunchFailure(f"ROCm GPU 在新进程中的唯一一次重试仍失败：{error_type}: {detail}")
                raise RecoveryWorkerError(
                    f"ROCm GPU 新进程重试失败（{error_type}: {detail}）", phase=str(error.get("phase", "worker"))[:40],
                    pid=worker.pid, returncode=returncode, error_type=error_type, detail=detail,
                )
            tail = _tail(stderr_path) or _tail(stdout_path)
            detail = f"子进程退出码 {returncode}" + (f"：{tail}" if tail else "")
            raise RecoveryWorkerError(f"ROCm GPU 新进程重试失败（{detail}）", phase="worker", pid=worker.pid, returncode=returncode)
        if cancel is not None:
            cancel.check()
        try:
            logp, evidence = _load_and_validate_result(result_path, request_id, expected, worker.pid, cancel)
        except Cancelled:
            raise
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise RecoveryError(
                f"ROCm GPU 重试子进程的结果/协议校验失败：{type(exc).__name__}: {exc}",
                phase="validation", pid=worker.pid,
            ) from exc
        if cancel is not None:
            cancel.check()
        emission = Emission(
            logp=logp,
            frame_map=FrameMap(int(expected["sample_rate"]), int(expected["hop_samples"]), 0, origin),
            blank_id=int(expected["blank_id"]),
        )
        if cancel is not None:
            cancel.check()
        _log.info("ROCm 恢复成功：pid=%s request=%s forward_calls=%s frames=%s", worker.pid, request_id,
                  evidence["forward_calls"], emission.logp.shape[0])
        runtime_evidence = getattr(backend, "_runtime_evidence", None)
        if isinstance(runtime_evidence, dict):
            runtime_evidence.update({
                "model_device_verified": True,
                "forward_calls": int(runtime_evidence.get("forward_calls", 0)) + int(evidence["forward_calls"]),
                "recovery_worker_pid": int(worker.pid),
                "recovery_forward_calls": int(evidence["forward_calls"]),
                "recovery_used": int(runtime_evidence.get("recovery_used", 0)) + 1,
            })
        return emission
    except BaseException as exc:
        if worker is None:
            if isinstance(exc, (Cancelled, RecoveryError, KeyboardInterrupt)):
                raise
            raise RecoveryError(f"ROCm 重试失败：{type(exc).__name__}: {exc}", phase="spawn") from exc
        try:
            reap = terminate_and_reap(worker, timeout_s=budgets.cleanup_s)
        except BaseException as reap_exc:
            reap = ProcessReapResult(worker.pid, False, worker.proc.poll(), False, worker.job_used,
                                     f"{type(reap_exc).__name__}: {reap_exc}")
        if reap.complete:
            raise
        if isinstance(exc, Cancelled):
            raise RecoveryCancelled(reap) from None
        if isinstance(exc, RecoveryError):
            if exc.reap is None:
                exc.reap = reap
            raise
        raise RecoveryCleanupError(
            _reaped_message(getattr(exc, "phase", "unwind"), reap), phase=getattr(exc, "phase", "unwind"),
            pid=reap.pid, reap=reap, original=exc,
        ) from exc


# ---------------------------------------------------------------------------
# Worker side


def _worker_python() -> Path:
    """Use a real Python interpreter, never the native application launcher."""
    # Keep the venv entry point as written.  On POSIX ``sys.executable`` is
    # commonly a symlink such as venv/bin/python -> /usr/bin/python3.12;
    # resolving it would both lose that venv's site-packages and produce a
    # versioned basename.  Windows launchers still need the real python.exe
    # lookup below.
    current = Path(sys.executable)
    candidates = [current]
    if os.name == "nt":
        candidates.extend([
            current.with_name("python.exe"),
            current.parent / "python" / "python.exe",
            Path(sys.prefix) / "python.exe",
            current.resolve().with_name("python.exe"),
        ])
    else:
        candidates.extend([
            Path(sys.prefix) / "bin" / "python",
            Path(sys.prefix) / "bin" / "python3",
            current.resolve(),
        ])
    base = getattr(sys, "_base_executable", None)
    if isinstance(base, str) and base:
        candidates.append(Path(base))
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key in seen:
            continue
        seen.add(key)
        name = candidate.name.lower()
        valid_name = (
            re.fullmatch(r"python(?:\d+(?:\.\d+)*)?\.exe", name) is not None
            if os.name == "nt"
            else re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", name) is not None
        )
        if valid_name and candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            return candidate
    raise RecoveryError(
        f"找不到可启动 ROCm 恢复子进程的 Python 解释器（当前 {current}）", phase="setup",
    )


def _write_worker_error(path: Optional[Path], *, request_id: Optional[str], phase: str,
                        request_path: Optional[Path], exc: BaseException) -> None:
    if path is None:
        return
    try:
        path.resolve().relative_to(request_path.resolve().parent) if request_path is not None else None
        payload = {
            "protocol": PROTOCOL, "request_id": request_id or "", "worker_pid": os.getpid(),
            "error_type": type(exc).__name__, "detail": str(exc)[:8192], "phase": phase,
            "launch_failure": isinstance(exc, GpuLaunchFailure),
        }
        _atomic_write_json(path, payload)
    except BaseException:
        pass


def _worker_progress(progress_path: Path, phase: str, fraction: float = 0.0) -> None:
    _write_progress(progress_path, phase, fraction)


def _worker_main(request_path_text: str) -> int:
    request_path = Path(request_path_text)
    raw: Any = None
    error_path: Optional[Path] = None
    request_id: Optional[str] = None
    try:
        raw = json.loads(_read_bytes_bounded(request_path, _MAX_REQUEST_BYTES).decode("utf-8"))
        if isinstance(raw, dict):
            request_id = raw.get("request_id") if isinstance(raw.get("request_id"), str) else None
            candidate = raw.get("error")
            if isinstance(candidate, str):
                resolved = Path(candidate).resolve()
                if resolved.parent == request_path.resolve().parent and resolved.name == "error.json":
                    error_path = resolved
    except BaseException:
        raw = None
    try:
        request = _parse_worker_request(raw, request_path)
        error_path = request.error_path
    except BaseException as exc:
        _write_worker_error(error_path, request_id=request_id, phase="request-validation", request_path=request_path, exc=exc)
        traceback.print_exc(limit=8)
        return 2

    phase = "starting"
    try:
        _write_progress(request.progress_path, "starting", 0.0)
        if os.environ.get(_CHILD_FLAG) != "1":
            raise GpuInferenceError("拒绝直接启动 ROCm 恢复子进程（缺少一次性环境标记）")
        _start_parent_watchdog(request.parent_pid)
        from .wav2vec2_ctc import Wav2Vec2CTCBackend, _import_ml
        checkpoint = time.monotonic()
        torch, _transformers = _import_ml()
        if time.monotonic() - checkpoint > 60:
            raise GpuInferenceError("ROCm 子进程 ML 导入异常缓慢")
        if not is_rocm(torch):
            raise GpuInferenceError("ROCm 重试子进程实际不是 ROCm 版 torch")
        if not bool(torch.cuda.is_available()):
            raise GpuInferenceError("ROCm 重试子进程中显卡不可用")

        # Parse/validate the audio before loading any model weights.
        audio = np.load(request.audio_path, allow_pickle=False)
        if not isinstance(audio, np.ndarray) or audio.dtype != np.dtype(np.float32) or audio.ndim != 1 or audio.size != request.audio_samples:
            raise GpuInferenceError("ROCm 子进程收到的音频不符合请求约定")
        backend = Wav2Vec2CTCBackend(
            model_id=request.model_id, revision=request.revision, name=request.model_name,
            device=request.device, chunk_s=request.chunk_s, context_s=request.context_s,
            delimiter_as_blank=request.delimiter_as_blank,
        )
        backend.device = request.device
        backend._source_hint = request.source_snapshot
        backend._strict_gpu_worker = True

        phase = "loading"
        _write_progress(request.progress_path, phase, 0.0)
        entry = backend._load_gpu_strict()
        if metadata_fingerprint(entry) != request.metadata_digest:
            raise GpuInferenceError("ROCm 子进程加载的模型元数据与父进程预期不一致")
        if cancel_progress_safe(request):
            pass

        phase = "inferencing"
        # Publish the transition before the first forward: the chunk progress
        # callback fires only after a chunk has completed.
        _write_progress(request.progress_path, phase, 0.0)

        def child_progress(fraction: float, _message: str = "") -> None:
            _write_progress(request.progress_path, "inferencing", fraction)

        emission = backend._emissions_local(
            audio, origin_samples=request.origin_samples, cancel=None, progress=child_progress,
        )
        actual_device = require_canonical_cuda(backend.device)
        if actual_device != request.device:
            raise GpuInferenceError(f"ROCm 子进程实际设备 {actual_device!r} 与请求 {request.device!r} 不一致")
        logp_native = np.asarray(emission.logp)
        if logp_native.dtype != np.dtype(np.float32) or logp_native.shape != (request.frames, request.vocab_size):
            raise GpuInferenceError(f"ROCm 子进程输出形状不匹配：{logp_native.dtype} {logp_native.shape}")
        logp = np.ascontiguousarray(logp_native, dtype=np.float32).copy()
        if not np.isfinite(logp).all():
            raise GpuInferenceError("ROCm 子进程输出含有非有限值")
        if request.frames:
            logsum = np.logaddexp.reduce(logp, axis=1)
            worst = float(np.max(np.abs(logsum)))
            if not math.isfinite(worst) or worst > _LOGSUMF_EXP_TOLERANCE or float(np.max(logp)) > _LOGSUMF_EXP_TOLERANCE:
                raise GpuInferenceError(f"ROCm 子进程输出的 log-softmax 未归一化（{worst:.3g}）")
        verified = bool(backend._runtime_evidence.get("model_device_verified", False))
        forward_calls = int(backend._runtime_evidence.get("forward_calls", 0))
        if not verified or forward_calls < 1:
            raise GpuInferenceError("ROCm 子进程没有完成 GPU 模型放置/前向验证")
        try:
            # These fields are serialized as numpy int64 scalars below.  Check
            # the whole payload before starting the commit/progress handshake
            # so an unrepresentable runtime value becomes a typed worker
            # error instead of an OverflowError while np.savez is running.
            worker_pid = _protocol_int64(os.getpid(), "worker_pid")
            device_index = _protocol_int64(request.device_index, "device_index")
            sample_rate = _protocol_int64(emission.frame_map.sample_rate, "sample_rate")
            hop_samples = _protocol_int64(emission.frame_map.hop_samples, "hop_samples")
            offset_samples = _protocol_int64(emission.frame_map.offset_samples, "offset_samples")
            origin_samples = _protocol_int64(emission.frame_map.origin_samples, "origin_samples")
            blank_id = _protocol_int64(emission.blank_id, "blank_id")
            frames = _protocol_int64(request.frames, "frames")
            vocab_size = _protocol_int64(request.vocab_size, "vocab_size")
            forward_calls = _protocol_int64(forward_calls, "forward_calls")
        except ValueError as exc:
            raise GpuInferenceError(f"ROCm 子进程结果整数字段不符合协议范围：{exc}") from exc

        phase = "committing"
        _write_progress(request.progress_path, phase, 1.0)
        payload = {
            "logp": logp, "protocol": np.array(PROTOCOL), "request_id": np.array(request.request_id),
            "worker_pid": np.array(worker_pid, dtype=np.int64), "device": np.array(actual_device),
            "device_index": np.array(device_index, dtype=np.int64),
            "sample_rate": np.array(sample_rate, dtype=np.int64),
            "hop_samples": np.array(hop_samples, dtype=np.int64),
            "offset_samples": np.array(offset_samples, dtype=np.int64),
            "origin_samples": np.array(origin_samples, dtype=np.int64),
            "blank_id": np.array(blank_id, dtype=np.int64),
            "frames": np.array(frames, dtype=np.int64), "vocab_size": np.array(vocab_size, dtype=np.int64),
            "metadata_digest": np.array(request.metadata_digest),
            "model_device_verified": np.array(verified),
            "forward_calls": np.array(forward_calls, dtype=np.int64),
        }
        tmp = request.result_path.with_name(request.result_path.name + f".{os.getpid()}.tmp")
        try:
            with tmp.open("wb") as result_file:
                np.savez(result_file, **payload)
                result_file.flush()
                os.fsync(result_file.fileno())
            if tmp.stat().st_size > request.result_max_bytes:
                raise GpuInferenceError("ROCm 子进程结果超过已协商的大小上限")
            os.replace(tmp, request.result_path)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
        _write_progress(request.progress_path, "done", 1.0)
        return 0
    except BaseException as exc:
        _write_worker_error(error_path, request_id=request_id, phase=phase, request_path=request_path, exc=exc)
        traceback.print_exc(limit=8)
        return 1


def cancel_progress_safe(request: _WorkerRequest) -> bool:
    """Worker-local cancellation is parent-initiated; keep this hook false."""
    return False


def _start_parent_watchdog(parent_pid: int) -> None:
    """Make the worker exit promptly when its supervisor disappears."""
    import threading

    def watch() -> None:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
            if not handle:
                os._exit(87)
            try:
                while kernel32.WaitForSingleObject(handle, 500) == 0x102:  # WAIT_TIMEOUT
                    pass
                os._exit(87)
            finally:
                kernel32.CloseHandle(handle)
        else:
            while True:
                if os.getppid() != parent_pid:
                    os._exit(87)
                time.sleep(0.5)

    threading.Thread(target=watch, name="rocm-retry-parent-watchdog", daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv[1]))
