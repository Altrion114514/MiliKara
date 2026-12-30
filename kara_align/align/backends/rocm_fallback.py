"""One-shot, real CPU recovery for a failed ROCm model load or forward.

The failed process is never asked to continue a HIP workload.  A new Python
process starts from a content-bound local model snapshot, loads real CPU
weights, and runs the complete CTC forward itself.  The parent validates the
result before returning it to the original task; notifications describe this
factual transition and never replace the task's own terminal status.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import stat
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .chunking import chunk_plan, conv_output_length, receptive_field
from .rocm_process import (
    ManagedWorker,
    ProcessReapResult,
    WorkerAdmissionBlocked,
    WorkerJobUnavailable,
    WorkerSpawnCleanupError,
    spawn_worker,
    terminate_and_reap,
)
from .rocm_recovery import GpuInferenceError, _atomic_write_json, _strict_int64, metadata_fingerprint

_log = logging.getLogger(__name__)

CPU_FALLBACK_PROTOCOL = "milikara.rocm-cpu-fallback/1.0"
CPU_FALLBACK_ENV_FLAG = "KARA_ALIGN_ROCM_CPU_FALLBACK_WORKER"
_REQUEST_ID_RE = re.compile(r"[0-9a-f]{32}")
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_ERROR_BYTES = 64 * 1024
_MAX_PROGRESS_BYTES = 64 * 1024
_MAX_LOG_BYTES = 2 * 1024 * 1024
_LOGSUM_EXP_TOLERANCE = 1e-4
_POLL_INTERVAL = 0.05
_PHASE_ORDER = {"starting": 0, "loading": 1, "inferencing": 2, "committing": 3, "done": 4}
# Progress published by the worker is advisory.  Even a malformed or hostile
# progress file claiming 1.0 must stay below completion until the parent owns
# the reaped, validated result.  Committing normally reports 0.94; keeping that
# as the shared ceiling also avoids a backwards jump from committing to done.
_MAX_WORKER_PROGRESS = 0.94
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


class EmissionLogpError(ValueError):
    """A shared CPU/GPU emission semantic validation failure."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def validate_emission_logp(logp: Any, *, frames: int, vocab_size: int) -> np.ndarray:
    """Validate one emission tensor and return an owned contiguous float32 copy.

    This is deliberately torch-free so both the normal GPU path and the CPU
    fallback worker can enforce the same dtype, shape, finiteness and
    log-softmax contract without importing each other.
    """
    try:
        frames = _strict_int64(frames, "frames")
        vocab_size = _strict_int64(vocab_size, "vocab_size")
    except ValueError as exc:
        raise EmissionLogpError(str(exc), code="shape") from exc
    if frames < 0 or vocab_size <= 0:
        raise EmissionLogpError("invalid requested emission shape", code="shape")
    array = np.asarray(logp)
    if array.dtype != np.dtype(np.float32):
        raise EmissionLogpError(f"emission dtype must be float32, got {array.dtype}", code="dtype")
    if array.shape != (frames, vocab_size):
        raise EmissionLogpError(
            f"emission shape mismatch: {array.shape} != {(frames, vocab_size)}", code="shape",
        )
    result = np.ascontiguousarray(array, dtype=np.float32).copy()
    if not np.isfinite(result).all():
        raise EmissionLogpError("emission contains non-finite values", code="nonfinite")
    if frames:
        if float(np.max(result)) > _LOGSUM_EXP_TOLERANCE:
            raise EmissionLogpError("emission contains positive log-probability", code="normalization")
        row_logsum = np.logaddexp.reduce(result, axis=1)
        if not np.isfinite(row_logsum).all():
            raise EmissionLogpError("emission log-softmax normalization is non-finite", code="normalization")
        worst = float(np.max(np.abs(row_logsum)))
        if not math.isfinite(worst) or worst > _LOGSUM_EXP_TOLERANCE:
            raise EmissionLogpError(
                f"emission rows are not normalized log-softmax (max |logsumexp|={worst:.3g})",
                code="normalization",
            )
    return result


class CpuFallbackError(GpuInferenceError):
    """The real CPU replacement was selected but could not complete safely."""

    def __init__(self, message: str, *, stage: str = "cpu_fallback", reason_code: str = "cpu_fallback_failed",
                 pid: Optional[int] = None, cleanup: bool = False) -> None:
        super().__init__(message)
        self.stage = stage
        self.reason_code = reason_code
        self.pid = pid
        self.cleanup = cleanup


@dataclass(frozen=True)
class CpuFallbackBudgets:
    startup_s: float = 20.0
    load_s: float = 300.0
    inference_s: float = 1800.0
    commit_s: float = 30.0
    cleanup_s: float = 20.0
    total_s: float = 2200.0
    poll_s: float = _POLL_INTERVAL

    def validated(self) -> "CpuFallbackBudgets":
        values = (self.startup_s, self.load_s, self.inference_s, self.commit_s, self.cleanup_s, self.total_s, self.poll_s)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0
               for v in values):
            raise ValueError("CPU fallback budgets must be finite positive numbers")
        return self


@dataclass(frozen=True)
class CpuFallbackResult:
    logp: np.ndarray
    sample_rate: int
    hop_samples: int
    origin_samples: int
    blank_id: int
    worker_pid: int
    forward_calls: int
    metadata_digest: str
    source_fingerprint: str
    # These describe only a result that reached the final validated success
    # boundary; the function never returns this dataclass after cancellation
    # or a worker failure.
    actual_device: str = "cpu"
    final_phase: str = "done"


def default_cpu_fallback_budgets(*, audio_seconds: float, planned_chunks: int) -> CpuFallbackBudgets:
    if isinstance(audio_seconds, bool) or not isinstance(audio_seconds, (int, float, np.integer, np.floating)):
        raise ValueError("audio_seconds must be a finite non-negative number")
    seconds = float(audio_seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("audio_seconds must be a finite non-negative number")
    chunks = _strict_int64(planned_chunks, "planned_chunks")
    if chunks < 0:
        raise ValueError("planned_chunks must be non-negative")
    chunks = max(1, chunks)
    # This argument must be the count from the real chunk_plan (or one probe
    # forward for zero frames), never audio samples divided by the model hop.
    # Keep a bounded default so a wedged multi-chunk CPU run cannot own a
    # multi-day deadline; callers with unusually large jobs may supply budgets.
    inference = min(3600.0, max(600.0, seconds * 4.0 + chunks * 30.0 + 120.0))
    load = 300.0
    return CpuFallbackBudgets(
        startup_s=30.0, load_s=load, inference_s=inference, commit_s=60.0,
        cleanup_s=25.0, total_s=30.0 + load + inference + 60.0,
    ).validated()


def _bounded_read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise OSError("path is not a regular file")
    size = path.stat().st_size
    if size > limit:
        raise ValueError("file exceeds negotiated size limit")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file grew past negotiated size limit")
    return data


def _write_progress(path: Path, request_id: str, phase: str, fraction: float) -> None:
    payload = {
        "protocol": CPU_FALLBACK_PROTOCOL, "request_id": request_id, "worker_pid": os.getpid(),
        "phase": phase, "fraction": max(0.0, min(_MAX_WORKER_PROGRESS, float(fraction))),
    }
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
        # The supervisor reads this file while the worker publishes milestones.
        # On Windows an open destination can make os.replace fail transiently
        # with PermissionError; losing the final ``done`` publication used to
        # make successful runs look stuck at committing/0.94.  Only sharing
        # conflicts are retried, with a small bound so progress stays advisory
        # and cannot deadlock a worker.  Other filesystem errors remain ignored.
        for attempt in range(12):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 11:
                    return
                time.sleep(0.002)
    except OSError:
        pass
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _read_progress(path: Path, request_id: str, pid: int) -> Optional[dict[str, Any]]:
    # The worker publishes progress with an atomic replace.  Windows can
    # briefly report a sharing/PermissionError while the reader and replace
    # overlap (most visible when error reporting makes the worker exit very
    # quickly).  Missing files and malformed content stay hard failures; only
    # a transient sharing conflict gets a tiny bounded retry.
    raw_bytes: Optional[bytes] = None
    for attempt in range(4):
        try:
            raw_bytes = _bounded_read(path, _MAX_PROGRESS_BYTES)
            break
        except PermissionError:
            if attempt == 3:
                return None
            time.sleep(0.002)
        except OSError:
            return None
    if raw_bytes is None:
        return None
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if (
        not isinstance(raw.get("protocol"), str)
        or raw.get("protocol") != CPU_FALLBACK_PROTOCOL
        or not isinstance(raw.get("request_id"), str)
        or raw.get("request_id") != request_id
    ):
        return None
    try:
        worker_pid = _strict_int64(raw.get("worker_pid"), "worker_pid")
    except (TypeError, ValueError):
        return None
    phase = raw.get("phase")
    fraction = raw.get("fraction")
    if worker_pid != pid or not isinstance(phase, str) or phase not in _PHASE_ORDER:
        return None
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        return None
    try:
        value = float(fraction)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return {"phase": phase, "fraction": value}


def _resolve_python() -> Path:
    current = Path(sys.executable)
    candidates = [current]
    if os.name == "nt":
        candidates.extend([
            current.with_name("python.exe"),
            current.parent / "python" / "python.exe",
            current.resolve().with_name("python.exe"),
        ])
    else:
        candidates.extend([
            Path(sys.prefix) / "bin" / "python3",
            Path(sys.prefix) / "bin" / "python",
        ])
    for candidate in candidates:
        valid_name = (
            re.fullmatch(r"python(?:\d+(?:\.\d+)*)?\.exe", candidate.name.lower()) is not None
            if os.name == "nt"
            else re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", candidate.name) is not None
        )
        if valid_name and candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            return candidate
    raise CpuFallbackError("无法启动 CPU 回退进程", stage="cpu_setup", reason_code="cpu_python_missing")


def _worker_environment() -> dict[str, str]:
    package_root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    for key in list(env):
        upper = key.upper()
        if upper in {"PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONPATH", "PYTHONINSPECT"}:
            env.pop(key, None)
    env["PYTHONPATH"] = package_root
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        from ...project import store

        home = store.home_dir()
        protected = [home / "gpu-runtime"]
        rt_root_raw = env.get("MILIKARA_RUNTIME_ROOT", "").strip()
        if env.get("MILIKARA_INSTALL_MODE", "").strip().lower() == "installed" and rt_root_raw:
            protected.append(Path(rt_root_raw))
        for key, sub in (("NUMBA_CACHE_DIR", "numba"), ("PYTHONPYCACHEPREFIX", "pycache")):
            val = env.get(key, "").strip()
            if not val or any(store._paths_overlap(Path(val).expanduser(), p) for p in protected):
                env[key] = str(store.cache_dir(sub))
    except Exception:
        pass
    env[CPU_FALLBACK_ENV_FLAG] = "1"
    # This process is intentionally CPU-only.  Hiding devices also guarantees
    # that model loading cannot accidentally initialize the failed HIP stack.
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _fail_cleanup(pid: int, reap: ProcessReapResult, stage: str) -> CpuFallbackError:
    error = str(getattr(reap, "error", "") or "reap not confirmed")[:240]
    _log.error("CPU fallback worker %s cleanup failed at %s: %s", pid, stage, error)
    return CpuFallbackError(
        "CPU 回退进程未能确认退出，本次任务已失败；请先检查残留的 CPU 回退进程",
        stage="cpu_cleanup", reason_code="cpu_cleanup_unconfirmed", pid=pid, cleanup=True,
    )


def _call_progress(callback: Callable[..., Any], fraction: float, message: str, phase: str) -> None:
    """Call old one/two-argument callbacks and new phase-aware callbacks.

    The backend relay accepts ``phase=`` so UI wording is derived from the
    worker's explicit phase rather than guessed from a fraction.  User
    callbacks that only accept a fraction remain supported.
    """
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        callback(fraction, message)
        return
    candidates = (
        ((fraction, message), {"phase": phase}),
        ((fraction, message, phase), {}),
        ((fraction,), {"phase": phase}),
        ((fraction, message), {}),
        ((fraction,), {}),
    )
    for args, kwargs in candidates:
        try:
            signature.bind(*args, **kwargs)
        except TypeError:
            continue
        callback(*args, **kwargs)
        return
    callback(fraction, message)


def _supervise(
    worker: ManagedWorker, *, request_id: str, progress_path: Path, stdout_path: Path, stderr_path: Path,
    budgets: CpuFallbackBudgets, cancel: Any, progress: Optional[Callable[[float, str], None]],
) -> tuple[int, ProcessReapResult]:
    started = time.monotonic()
    last_poll = started
    phase = "starting"
    phase_started = started
    overall_deadline = started + budgets.total_s
    phase_budgets = {
        "starting": budgets.startup_s, "loading": budgets.load_s, "inferencing": budgets.inference_s,
        "committing": budgets.commit_s, "done": budgets.commit_s,
    }
    last_progress: Optional[tuple[str, float]] = None

    def timed_out(message: str, timeout_phase: str) -> CpuFallbackError:
        return CpuFallbackError(
            message, stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=worker.pid,
        )

    while True:
        if cancel is not None:
            cancel.check()
        rc = worker.proc.poll()
        now = time.monotonic()
        state = _read_progress(progress_path, request_id, worker.pid)
        # A stale/replayed phase can never replenish an already running phase
        # budget.  Only a strictly forward transition is accepted.  Its exact
        # time is unobservable between polls; charging it from the previous
        # poll (the conservative end of that interval) avoids granting a full
        # fresh budget to a process that already overran the old phase.
        previous_deadline = min(phase_started + phase_budgets[phase], overall_deadline)
        if state is not None:
            if _PHASE_ORDER[state["phase"]] > _PHASE_ORDER[phase]:
                if now > previous_deadline + budgets.poll_s:
                    raise timed_out("CPU 回退阶段超时", phase)
                phase = state["phase"]
                phase_started = last_poll
            elif _PHASE_ORDER[state["phase"]] < _PHASE_ORDER[phase]:
                # Regressive or forged stale phase: ignore both its phase and
                # its advertised fraction.
                state = None
        deadline = min(phase_started + phase_budgets[phase], overall_deadline)
        # Deadline and log checks precede every success return and callback.
        # A process already observed as exited gets one bounded polling
        # observation grace, never more than one poll interval and never a
        # renewed stage budget.  A still-running process gets that grace only
        # after publishing done (it still has to exit); a hung active phase is
        # cut at its hard deadline.
        slack = budgets.poll_s if rc is not None or phase == "done" else 0.0
        if now > deadline + slack:
            raise timed_out("CPU 回退处理超时", phase)
        for log_path in (stdout_path, stderr_path):
            try:
                info = log_path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_LOG_BYTES:
                raise CpuFallbackError("CPU 回退进程日志超出上限", stage="cpu_log_limit",
                                       reason_code="cpu_log_limit", pid=worker.pid)
        if cancel is not None:
            cancel.check()
        if progress is not None and state is not None:
            # ``done`` in the worker-owned file only announces that the result
            # archive has been written and the worker is exiting.  It is not
            # completion of the parent contract: the parent must first observe
            # the exit, confirm reaping, validate the archive and check
            # cancellation.  Keep public progress below 1.0 until then so a
            # cancelled/broken fallback can never flash a completed preview.
            # Cap every phase, not just ``done``: corrupt or hostile progress
            # data claiming 1.0 from loading/inferencing/committing must not
            # flash completion before exit/reap/result validation.
            reported_fraction = min(state["fraction"], _MAX_WORKER_PROGRESS)
            observed = (phase, reported_fraction)
            if last_progress is None or observed[0] != last_progress[0] or observed[1] > last_progress[1]:
                last_progress = observed
                remaining = max(0.0, deadline - now)
                _call_progress(
                    progress, reported_fraction,
                    f"CPU 回退运行中（{phase}，剩余阶段预算约 {remaining:.0f}s）", phase,
                )
                # Cancellation requested by the progress sink itself must win
                # before either another poll or accepting a completed result.
                if cancel is not None:
                    cancel.check()
        if rc is not None:
            return int(rc), terminate_and_reap(worker, timeout_s=budgets.cleanup_s)
        last_poll = now
        # When done was published just before the hard deadline, keep polling
        # at the bounded cadence through the observation grace so the actual
        # exit can be reaped instead of killing a process that already wrote
        # its result.  A still-running non-done phase has no grace here.
        wake_deadline = deadline + slack
        time.sleep(min(budgets.poll_s, max(0.001, wake_deadline - now)))


def _read_worker_error(path: Path, request_id: str, pid: int) -> Optional[dict[str, str]]:
    try:
        raw = json.loads(_bounded_read(path, _MAX_ERROR_BYTES).decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if (
        raw.get("protocol") != CPU_FALLBACK_PROTOCOL or raw.get("request_id") != request_id
        or raw.get("worker_pid") != pid
    ):
        return None
    stage, reason, error_type = raw.get("stage"), raw.get("reason_code"), raw.get("error_type")
    if not all(isinstance(v, str) and v and len(v) <= 120 for v in (stage, reason, error_type)):
        return None
    return {"stage": stage, "reason_code": reason, "error_type": error_type}


def _validate_result(path: Path, request_id: str, expected: dict[str, Any], pid: int) -> tuple[np.ndarray, int]:
    frames = _strict_int64(expected["frames"], "frames")
    vocab = _strict_int64(expected["vocab_size"], "vocab_size")
    max_bytes = _strict_int64(expected["result_max_bytes"], "result_max_bytes")
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing result archive")
    if path.stat().st_size > max_bytes:
        raise ValueError("result archive exceeds negotiated size")
    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        required = {
            "logp.npy", "protocol.npy", "request_id.npy", "worker_pid.npy", "device.npy",
            "sample_rate.npy", "hop_samples.npy", "offset_samples.npy", "origin_samples.npy",
            "blank_id.npy", "frames.npy", "vocab_size.npy", "metadata_digest.npy",
            "source_fingerprint.npy", "model_device_verified.npy", "forward_calls.npy",
        }
        if len(infos) != len(required) or {i.filename for i in infos} != required:
            raise ValueError("unexpected result archive entries")
        if any(i.compress_type != zipfile.ZIP_STORED or i.file_size < 0 for i in infos):
            raise ValueError("result archive entries must be uncompressed")
        if any(i.flag_bits & 0x1 for i in infos):
            raise ValueError("encrypted result archive entries are not accepted")
        if sum(i.file_size for i in infos) > max_bytes:
            raise ValueError("uncompressed result exceeds negotiated budget")
        if next(i for i in infos if i.filename == "logp.npy").file_size > frames * vocab * 4 + 256:
            raise ValueError("logp payload exceeds negotiated shape budget")
    with path.open("rb") as handle:
        with np.load(handle, allow_pickle=False) as data:
            if set(data.files) != {name.removesuffix(".npy") for name in required}:
                raise ValueError("unexpected numpy result fields")
            logp_native = data["logp"]
            try:
                logp = validate_emission_logp(logp_native, frames=frames, vocab_size=vocab)
            except EmissionLogpError as exc:
                raise ValueError(f"invalid logp ({exc.code}): {exc}") from exc

            def scalar_text(key: str) -> str:
                arr = data[key]
                if not isinstance(arr, np.ndarray) or arr.shape != () or arr.dtype.kind != "U":
                    raise ValueError(f"{key} is not a raw unicode text scalar")
                value = arr.item()
                if not isinstance(value, str):
                    raise ValueError(f"{key} is not text")
                return value

            def scalar_int(key: str) -> int:
                arr = data[key]
                if not isinstance(arr, np.ndarray) or arr.shape != () \
                        or arr.dtype != np.dtype(np.int64):
                    raise ValueError(f"{key} must be a raw int64 scalar, got {getattr(arr, 'dtype', None)}")
                value = arr.item()
                result = _strict_int64(value, key)
                if result < _INT64_MIN or result > _INT64_MAX:
                    raise ValueError(f"{key} overflows signed int64")
                return result

            protocol, req, device = scalar_text("protocol"), scalar_text("request_id"), scalar_text("device")
            metadata_digest, source_fingerprint = scalar_text("metadata_digest"), scalar_text("source_fingerprint")
            ints = {key: scalar_int(key) for key in (
                "worker_pid", "sample_rate", "hop_samples", "offset_samples", "origin_samples",
                "blank_id", "frames", "vocab_size", "forward_calls",
            )}
            verified_arr = data["model_device_verified"]
            if not isinstance(verified_arr, np.ndarray) or verified_arr.shape != () \
                    or verified_arr.dtype != np.dtype(np.bool_) or verified_arr.item() is not True:
                raise ValueError("worker did not attest real CPU model placement")
    if protocol != CPU_FALLBACK_PROTOCOL or req != request_id:
        raise ValueError("response protocol or request id mismatch")
    if device != "cpu" or ints["worker_pid"] != pid:
        raise ValueError("response CPU identity or worker pid mismatch")
    for key in ("sample_rate", "hop_samples", "origin_samples", "blank_id", "frames", "vocab_size"):
        if ints[key] != int(expected[key]):
            raise ValueError(f"response {key} mismatch")
    if ints["offset_samples"] != 0:
        raise ValueError("response offset must be zero")
    if metadata_digest != expected["metadata_digest"] or source_fingerprint != expected["source_fingerprint"]:
        raise ValueError("response model provenance mismatch")
    if ints["forward_calls"] != _strict_int64(expected["expected_forward_calls"], "expected_forward_calls"):
        raise ValueError("worker CPU forward count does not match the real chunk plan")
    if not isinstance(logp, np.ndarray) or logp.dtype != np.dtype(np.float32) \
            or logp.shape != (frames, vocab) or not logp.flags.c_contiguous:
        raise ValueError("validated logp contract mismatch")
    return logp, ints["forward_calls"]


def _validate_seconds(value: Any, name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        seconds = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is outside the finite number range") from exc
    if not math.isfinite(seconds) or seconds < 0.0 or (seconds == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'non-negative' if allow_zero else 'positive'} number")
    return seconds


def _samples_for_seconds(seconds: float, sample_rate: int, name: str) -> int:
    scaled = float(seconds) * float(sample_rate)
    if not math.isfinite(scaled) or scaled < 0.0 or scaled > _INT64_MAX:
        raise ValueError(f"{name} expands outside signed int64 sample range")
    return int(scaled)


def _cpu_chunk_plan(
    *, num_samples: int, kernels: list[int], strides: list[int], sample_rate: int,
    chunk_s: float, context_s: float,
) -> list[tuple[int, int, int, int]]:
    hop = math.prod(strides)
    rf = receptive_field(list(kernels), list(strides))
    chunk_samples = _samples_for_seconds(chunk_s, sample_rate, "chunk_s")
    context_samples = _samples_for_seconds(context_s, sample_rate, "context_s")
    return chunk_plan(
        int(num_samples), hop, rf,
        lambda length: conv_output_length(length, list(kernels), list(strides)),
        chunk_samples, context_samples,
    )


def _expected_cpu_contract(
    entry: dict[str, Any], audio: np.ndarray, origin: int, *,
    chunk_s: float = 20.0, context_s: float = 3.0,
) -> dict[str, Any]:
    """Validate the exact CPU contract, typing every preparation failure.

    This helper is only used to prepare a ROCm GPU-failure CPU fallback (or by
    its contract tests).  Callers and the degradation guard therefore need all
    failures here to surface as CpuFallbackError, never as a generic
    GpuInferenceError that an optional ASR stage might mistake for a normal
    non-fallback failure.
    """
    try:
        return _expected_cpu_contract_checked(
            entry, audio, origin, chunk_s=chunk_s, context_s=context_s,
        )
    except CpuFallbackError:
        raise
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError(
            f"CPU 回退契约校验失败：{type(exc).__name__}: {exc}",
            stage="cpu_setup", reason_code="cpu_contract_invalid",
        ) from exc


def _expected_cpu_contract_checked(
    entry: dict[str, Any], audio: np.ndarray, origin: int, *,
    chunk_s: float = 20.0, context_s: float = 3.0,
) -> dict[str, Any]:
    try:
        origin_i = _strict_int64(origin, "origin_samples")
        kernels = tuple(_strict_int64(v, "kernel") for v in entry["kernels"])
        strides = tuple(_strict_int64(v, "stride") for v in entry["strides"])
        sr = _strict_int64(entry["sample_rate"], "sample_rate")
        vocab = _strict_int64(entry["vocab_size"], "vocab_size")
        blank = _strict_int64(entry["blank_id"], "blank_id")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CpuFallbackError(
            "CPU 回退所需的模型元数据无效", stage="cpu_setup", reason_code="cpu_metadata_invalid",
        ) from exc
    if sr <= 0 or not kernels or len(kernels) != len(strides) or any(v <= 0 for v in (*kernels, *strides)):
        raise CpuFallbackError(
            "CPU 回退模型几何无效", stage="cpu_setup", reason_code="cpu_contract_invalid",
        )
    hop = math.prod(strides)
    rf = receptive_field(list(kernels), list(strides))
    if hop <= 0 or hop > _INT64_MAX or rf <= 0 or rf > _INT64_MAX:
        raise CpuFallbackError(
            "CPU 回退模型 hop/receptive field 超出 signed int64 范围",
            stage="cpu_setup", reason_code="cpu_contract_invalid",
        )
    if vocab <= 1 or not 0 <= blank < vocab or not isinstance(entry.get("do_normalize"), bool):
        raise CpuFallbackError(
            "CPU 回退词表或规格化设置无效", stage="cpu_setup", reason_code="cpu_metadata_invalid",
        )
    audio_array = np.asarray(audio)
    if audio_array.ndim != 1 or audio_array.size > _INT64_MAX:
        raise CpuFallbackError(
            "CPU 回退音频形状无效", stage="cpu_setup", reason_code="cpu_audio_invalid",
        )
    audio_samples = int(audio_array.size)
    frames = int(conv_output_length(audio_samples, list(kernels), list(strides)))
    if frames < 0 or frames > _INT64_MAX:
        raise CpuFallbackError(
            "CPU 回退帧数超出 signed int64 范围", stage="cpu_setup", reason_code="cpu_contract_invalid",
        )
    max_bytes = frames * vocab * 4 + 65_536
    if max_bytes <= 0 or max_bytes > _INT64_MAX:
        raise CpuFallbackError(
            "CPU 回退结果预算超出 signed int64 范围", stage="cpu_setup", reason_code="cpu_contract_invalid",
        )
    identity, fingerprint = entry.get("source_identity"), entry.get("source_fingerprint")
    if not isinstance(identity, str) or not identity or not isinstance(fingerprint, str) \
            or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        raise CpuFallbackError(
            "CPU 回退模型缺少可验证的本地来源指纹", stage="cpu_setup", reason_code="cpu_source_invalid",
        )
    try:
        chunk_seconds = _validate_seconds(chunk_s, "chunk_s", allow_zero=False)
        context_seconds = _validate_seconds(context_s, "context_s", allow_zero=True)
        plan = _cpu_chunk_plan(
            num_samples=audio_samples, kernels=list(kernels), strides=list(strides), sample_rate=sr,
            chunk_s=chunk_seconds, context_s=context_seconds,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise CpuFallbackError(
            f"CPU 回退分块参数无效：{exc}", stage="cpu_setup", reason_code="cpu_contract_invalid",
        ) from exc
    try:
        digest = metadata_fingerprint(entry)
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError(
            f"CPU 回退所需的模型元数据无效：{type(exc).__name__}: {exc}",
            stage="cpu_setup", reason_code="cpu_metadata_invalid",
        ) from exc
    planned_chunks = len(plan)
    expected_forward_calls = max(1, planned_chunks)
    return {
        "device": "cpu", "sample_rate": sr, "hop_samples": hop, "origin_samples": origin_i,
        "kernels": list(kernels), "strides": list(strides), "vocab_size": vocab, "blank_id": blank,
        "do_normalize": bool(entry["do_normalize"]), "metadata_digest": digest,
        "frames": frames, "audio_samples": audio_samples, "result_max_bytes": max_bytes,
        "source_identity": identity, "source_fingerprint": fingerprint,
        "chunk_s": chunk_seconds, "context_s": context_seconds,
        "planned_chunks": planned_chunks, "expected_forward_calls": expected_forward_calls,
    }


def run_cpu_fallback_in_fresh_process(
    backend: Any,
    audio: np.ndarray,
    *,
    origin_samples: int,
    cancel: Any = None,
    progress: Optional[Callable[[float, str], None]] = None,
    budgets: Optional[CpuFallbackBudgets] = None,
) -> CpuFallbackResult:
    """Load real CPU weights and compute complete log-probabilities in a new process.

    Once a ROCm GPU failure has selected this replacement, every ordinary
    failure here is a CPU-fallback failure.  Keeping that boundary typed is
    what prevents optional ASR stages and the pipeline degradation guard from
    mistaking it for an unrelated, ignorable GpuInferenceError.
    """
    try:
        return _run_cpu_fallback_in_fresh_process(
            backend, audio, origin_samples=origin_samples, cancel=cancel,
            progress=progress, budgets=budgets,
        )
    except CpuFallbackError:
        raise
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError(
            f"CPU 回退准备或执行失败：{type(exc).__name__}: {exc}",
            stage="cpu_setup", reason_code="cpu_fallback_failed",
        ) from exc


def _run_cpu_fallback_in_fresh_process(
    backend: Any,
    audio: np.ndarray,
    *,
    origin_samples: int,
    cancel: Any = None,
    progress: Optional[Callable[[float, str], None]] = None,
    budgets: Optional[CpuFallbackBudgets] = None,
) -> CpuFallbackResult:
    if os.environ.get(CPU_FALLBACK_ENV_FLAG) == "1":
        raise CpuFallbackError("CPU 回退子进程内拒绝递归回退", stage="cpu_setup", reason_code="cpu_recursive")
    if cancel is not None:
        cancel.check()
    arr = np.asarray(audio)
    if arr.ndim != 1 or arr.dtype != np.dtype(np.float32):
        raise CpuFallbackError(
            "CPU 回退需要单声道 float32 音频", stage="cpu_setup", reason_code="cpu_audio_invalid",
        )
    wave = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(wave).all():
        raise CpuFallbackError(
            "CPU 回退音频包含非有限值", stage="cpu_setup", reason_code="cpu_audio_invalid",
        )
    try:
        origin = _strict_int64(origin_samples, "origin_samples")
    except (TypeError, ValueError, OverflowError) as exc:
        raise CpuFallbackError(
            "CPU 回退音频 origin_samples 必须是 signed int64 整数",
            stage="cpu_setup", reason_code="cpu_origin_invalid",
        ) from exc
    try:
        meta = backend._recovery_metadata()
    except CpuFallbackError:
        raise
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        # Defensive boundary for third-party/custom backends that still raise
        # a plain GpuInferenceError while preparing fallback metadata.  Keep
        # the legacy notice reason here; _recovery_metadata itself supplies
        # more specific typed reasons whenever it can.
        raise CpuFallbackError(
            f"ROCm GPU 故障后的 CPU 回退元数据准备失败：{type(exc).__name__}: {exc}",
            stage="cpu_setup", reason_code="cpu_fallback_failed",
        ) from exc
    if not isinstance(meta, dict):
        raise CpuFallbackError(
            "CPU 回退所需的模型元数据无效：恢复元数据不是字典",
            stage="cpu_setup", reason_code="cpu_metadata_invalid",
        )
    binding = meta.get("model_source")
    raw_snapshot = getattr(binding, "snapshot", None) if binding is not None else None
    if not isinstance(raw_snapshot, (str, os.PathLike)) or not str(raw_snapshot):
        raise CpuFallbackError("模型没有可验证的本地快照，无法安全切换到 CPU", stage="cpu_setup",
                               reason_code="cpu_source_unavailable")
    try:
        snapshot_path = Path(raw_snapshot).expanduser().resolve(strict=True)
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except (OSError, RuntimeError, ValueError):
        raise CpuFallbackError("模型没有可验证的本地快照，无法安全切换到 CPU", stage="cpu_setup",
                               reason_code="cpu_source_unavailable") from None
    if not snapshot_path.is_dir():
        raise CpuFallbackError("模型没有可验证的本地快照，无法安全切换到 CPU", stage="cpu_setup",
                               reason_code="cpu_source_unavailable")
    # A worker runs in a private cwd.  Persist and pass the same absolute,
    # symlink-resolved snapshot identity the binding fingerprinted; a relative
    # hint must not silently mean a different directory in the child.
    canonical_snapshot = str(snapshot_path)
    expected = _expected_cpu_contract(
        meta, wave, origin, chunk_s=backend.chunk_s, context_s=backend.context_s,
    )
    binding_identity = getattr(binding, "identity", None)
    if (
        not isinstance(binding_identity, str)
        or os.path.normcase(binding_identity) != os.path.normcase(canonical_snapshot)
        or os.path.normcase(str(expected["source_identity"])) != os.path.normcase(canonical_snapshot)
        or getattr(binding, "fingerprint", None) != expected["source_fingerprint"]
    ):
        raise CpuFallbackError("CPU 回退模型来源绑定不一致", stage="cpu_setup", reason_code="cpu_source_mismatch")
    request_id = os.urandom(16).hex()
    try:
        if budgets is None:
            budgets = default_cpu_fallback_budgets(
                audio_seconds=wave.size / float(expected["sample_rate"]),
                planned_chunks=expected["planned_chunks"],
            )
        budgets = budgets.validated()
    except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError(
            f"CPU 回退预算无效：{type(exc).__name__}: {exc}",
            stage="cpu_setup", reason_code="cpu_budget_invalid",
        ) from exc
    try:
        context = tempfile.TemporaryDirectory(prefix="milikara-cpu-fallback-", ignore_cleanup_errors=True)
        directory = Path(context.__enter__())
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit, WorkerJobUnavailable)) \
                or type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError("无法创建 CPU 回退临时目录", stage="cpu_setup",
                               reason_code="cpu_workspace_failed") from None
    try:
        return _run_in_workspace(
            backend, wave, meta, expected, canonical_snapshot, origin, request_id, directory,
            cancel, progress, budgets,
        )
    finally:
        context.__exit__(None, None, None)


def _verify_fallback_result_source(expected: dict[str, Any], snapshot: str) -> None:
    """Recheck the requested snapshot after the worker has really exited.

    A valid result protocol (including a matching receipt) is not enough when
    the worker actually loaded a different snapshot.  Synthetic protocol
    fixtures use an identity unrelated to their snapshot path and are left to
    the receipt checks in ``_validate_result``.
    """
    if os.path.normcase(str(expected.get("source_identity", ""))) != os.path.normcase(str(snapshot)):
        return
    from . import wav2vec2_ctc as _wv
    try:
        _wv._verify_snapshot_binding(
            str(snapshot), expected["source_identity"], expected["source_fingerprint"],
            what="CPU 回退结果",
        )
    except _wv.GpuInferenceError:
        raise CpuFallbackError(
            "CPU 回退结果对应的模型来源或内容指纹发生变化",
            stage="cpu_validation", reason_code="cpu_source_mismatch",
        ) from None


def _run_in_workspace(
    backend: Any, wave: np.ndarray, meta: dict[str, Any], expected: dict[str, Any], snapshot: str,
    origin: int, request_id: str, directory: Path, cancel: Any,
    progress: Optional[Callable[[float, str], None]], budgets: CpuFallbackBudgets,
) -> CpuFallbackResult:
    audio_path, result_path, error_path = directory / "audio.npy", directory / "result.npz", directory / "error.json"
    progress_path, request_path = directory / "progress.json", directory / "request.json"
    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    try:
        np.save(audio_path, wave, allow_pickle=False)
        request = {
            "protocol": CPU_FALLBACK_PROTOCOL, "request_id": request_id, "parent_pid": os.getpid(),
            "audio": str(audio_path), "result": str(result_path), "error": str(error_path),
            "progress": str(progress_path), "model_id": backend.model_id, "revision": backend.revision,
            "source_snapshot": str(snapshot), "source_identity": expected["source_identity"],
            "source_fingerprint": expected["source_fingerprint"], "origin_samples": origin,
            "chunk_s": expected["chunk_s"], "context_s": expected["context_s"],
            "delimiter_as_blank": bool(backend.delimiter_as_blank), "expected": expected,
        }
        _atomic_write_json(request_path, request)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit, WorkerJobUnavailable)) \
                or type(exc).__name__ == "Cancelled":
            raise
        raise CpuFallbackError("CPU 回退准备失败", stage="cpu_setup", reason_code="cpu_prepare_failed") from None
    if cancel is not None:
        cancel.check()
    # No pending -> active notification before a real worker exists.  The
    # supervisor relays only the child's validated, atomically published phase
    # progress after spawn succeeds.
    worker: Optional[ManagedWorker] = None
    started = time.monotonic()
    try:
        try:
            worker = spawn_worker(
                [str(_resolve_python()), "-P", "-m", "kara_align.align.backends.rocm_fallback", str(request_path)],
                env=_worker_environment(), stdout_path=stdout_path, stderr_path=stderr_path, cwd=str(directory),
            )
        except CpuFallbackError:
            raise
        except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
            # These are owned admission/cleanup outcomes, not a generic spawn
            # failure.  Keep their original typed exception and reason_code.
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) or type(exc).__name__ == "Cancelled":
                raise
            raise CpuFallbackError("无法启动独立 CPU 回退进程", stage="cpu_setup",
                                   reason_code="cpu_spawn_failed") from exc
        _log.info("CPU fallback worker started: pid=%s transport=%s request=%s", worker.pid, worker.job_status, request_id)
        rc, reap = _supervise(
            worker, request_id=request_id, progress_path=progress_path, stdout_path=stdout_path,
            stderr_path=stderr_path, budgets=budgets, cancel=cancel, progress=progress,
        )
        if not getattr(reap, "complete", False):
            raise _fail_cleanup(worker.pid, reap, "exit")
        worker = None  # ownership has been completely reaped and closed
        if cancel is not None:
            cancel.check()
        if rc != 0:
            error = _read_worker_error(error_path, request_id, int(getattr(reap, "pid", 0) or 0))
            if error is not None:
                raise CpuFallbackError(
                    "CPU 回退模型处理失败", stage=error["stage"], reason_code=error["reason_code"],
                    pid=int(getattr(reap, "pid", 0) or 0),
                )
            raise CpuFallbackError(
                "CPU 回退进程异常退出", stage="cpu_worker", reason_code="cpu_worker_exited",
                pid=int(getattr(reap, "pid", 0) or 0),
            )
        try:
            logp, forward_calls = _validate_result(result_path, request_id, expected, int(getattr(reap, "pid", 0) or 0))
            # For a real pinned snapshot (not the synthetic identity used by
            # pure parent-protocol fixtures), rehash on the parent side too.
            # A worker that claims A while B was actually loaded cannot pass
            # with a fabricated receipt.  Identity and full manifest are both
            # checked against the pre-spawn expectation.
            _verify_fallback_result_source(expected, snapshot)
        except CpuFallbackError:
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit, WorkerJobUnavailable)) \
                    or type(exc).__name__ == "Cancelled":
                raise
            raise CpuFallbackError("CPU 回退结果未通过校验", stage="cpu_validation",
                                   reason_code="cpu_result_invalid") from None
        if cancel is not None:
            cancel.check()
        if progress is not None:
            # A real, reaped, validated CPU result is the only event allowed to
            # publish 1.0.  Do not depend on the last advisory progress-file
            # replace surviving Windows reader/writer contention.
            _call_progress(progress, 1.0, "CPU 回退结果已校验", "done")
            if cancel is not None:
                cancel.check()
        _log.info("CPU fallback completed: pid=%s request=%s forward_calls=%s frames=%s elapsed=%.2fs",
                  getattr(reap, "pid", 0), request_id, forward_calls, logp.shape[0], time.monotonic() - started)
        evidence = getattr(backend, "_runtime_evidence", None)
        if isinstance(evidence, dict):
            evidence.update({
                "cpu_fallback_model_device_verified": True,
                "cpu_fallback_segments": int(evidence.get("cpu_fallback_segments", 0)) + 1,
                "cpu_fallback_child_forward_calls": int(evidence.get("cpu_fallback_child_forward_calls", 0)) + forward_calls,
                "cpu_fallback_workers_reaped": int(evidence.get("cpu_fallback_workers_reaped", 0)) + 1,
            })
        return CpuFallbackResult(
            logp=np.asarray(logp, dtype=np.float32), sample_rate=int(expected["sample_rate"]),
            hop_samples=int(expected["hop_samples"]), origin_samples=int(origin),
            blank_id=int(expected["blank_id"]), worker_pid=int(getattr(reap, "pid", 0) or 0),
            forward_calls=forward_calls, metadata_digest=expected["metadata_digest"],
            source_fingerprint=expected["source_fingerprint"],
            actual_device="cpu", final_phase="done",
        )
    except BaseException as exc:
        if worker is not None:
            try:
                reap = terminate_and_reap(worker, timeout_s=budgets.cleanup_s)
            except BaseException as reap_exc:
                reap = ProcessReapResult(worker.pid, False, worker.proc.poll(), False, worker.job_used,
                                         f"{type(reap_exc).__name__}")
            if not getattr(reap, "complete", False):
                error = _fail_cleanup(worker.pid, reap, getattr(exc, "stage", "unwind"))
                error.__cause__ = exc if isinstance(exc, Exception) else None
                raise error from None
        if type(exc).__name__ == "Cancelled":
            raise
        if isinstance(exc, CpuFallbackError):
            raise
        if isinstance(exc, (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError)):
            raise
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise CpuFallbackError("CPU 回退处理失败", stage="cpu_worker", reason_code="cpu_unexpected") from exc


# ---------------------------------------------------------------------------
# Worker side


def _worker_parent_watchdog(parent_pid: int) -> None:
    def watch() -> None:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = k32.OpenProcess(0x00100000, False, parent_pid)
            if not handle:
                os._exit(87)
            try:
                while k32.WaitForSingleObject(handle, 500) == 0x102:
                    pass
                os._exit(87)
            finally:
                k32.CloseHandle(handle)
        else:
            while os.getppid() == parent_pid:
                time.sleep(0.5)
            os._exit(87)
    threading.Thread(target=watch, name="cpu-fallback-parent-watchdog", daemon=True).start()


def _parse_worker_request(raw: Any, request_path: Path) -> dict[str, Any]:
    required = {
        "protocol", "request_id", "parent_pid", "audio", "result", "error", "progress",
        "model_id", "revision", "source_snapshot", "source_identity", "source_fingerprint",
        "origin_samples", "chunk_s", "context_s", "delimiter_as_blank", "expected",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("invalid CPU fallback request fields")
    if raw["protocol"] != CPU_FALLBACK_PROTOCOL or not isinstance(raw["request_id"], str) \
            or _REQUEST_ID_RE.fullmatch(raw["request_id"]) is None:
        raise ValueError("invalid CPU fallback protocol or request id")
    parent_pid = _strict_int64(raw["parent_pid"], "parent_pid")
    origin = _strict_int64(raw["origin_samples"], "origin_samples")
    if parent_pid <= 0:
        raise ValueError("invalid parent pid")
    base = request_path.resolve().parent

    def path_for(key: str, name: str) -> Path:
        value = raw[key]
        if not isinstance(value, str):
            raise ValueError(f"missing {key}")
        resolved = Path(value).resolve()
        if resolved.name != name or resolved.parent != base:
            raise ValueError(f"{key} is outside CPU fallback workspace")
        return resolved

    audio = path_for("audio", "audio.npy")
    result = path_for("result", "result.npz")
    error = path_for("error", "error.json")
    progress = path_for("progress", "progress.json")
    model_id, snapshot = raw["model_id"], raw["source_snapshot"]
    revision = raw["revision"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("invalid model_id")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("invalid revision")
    if not isinstance(snapshot, str) or not snapshot or not Path(snapshot).is_absolute():
        raise ValueError("invalid local source snapshot")
    try:
        snapshot_path = Path(snapshot).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("invalid local source snapshot") from exc
    if not snapshot_path.is_dir() or str(snapshot_path) != snapshot:
        raise ValueError("invalid local source snapshot")
    identity, fingerprint = raw["source_identity"], raw["source_fingerprint"]
    if (
        not isinstance(identity, str) or not identity
        or os.path.normcase(identity) != os.path.normcase(snapshot)
        or not isinstance(fingerprint, str)
        or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None
    ):
        raise ValueError("invalid source provenance")
    chunk_seconds = _validate_seconds(raw["chunk_s"], "chunk_s", allow_zero=False)
    context_seconds = _validate_seconds(raw["context_s"], "context_s", allow_zero=True)
    if not isinstance(raw["delimiter_as_blank"], bool):
        raise ValueError("invalid delimiter_as_blank")
    expected = raw["expected"]
    expected_keys = {
        "device", "sample_rate", "hop_samples", "origin_samples", "kernels", "strides",
        "vocab_size", "blank_id", "do_normalize", "metadata_digest", "frames", "audio_samples",
        "result_max_bytes", "source_identity", "source_fingerprint",
        "chunk_s", "context_s", "planned_chunks", "expected_forward_calls",
    }
    if not isinstance(expected, dict) or set(expected) != expected_keys or expected.get("device") != "cpu":
        raise ValueError("invalid CPU fallback contract")
    if expected.get("source_identity") != identity or expected.get("source_fingerprint") != fingerprint:
        raise ValueError("source provenance mismatch")
    numeric_keys = (
        "sample_rate", "hop_samples", "origin_samples", "vocab_size", "blank_id", "frames",
        "audio_samples", "result_max_bytes", "planned_chunks", "expected_forward_calls",
    )
    normalized = dict(expected)
    for key in numeric_keys:
        normalized[key] = _strict_int64(expected[key], key)
    if (
        normalized["origin_samples"] != origin or normalized["sample_rate"] <= 0
        or normalized["hop_samples"] <= 0 or normalized["hop_samples"] > _INT64_MAX
        or normalized["vocab_size"] <= 1 or not 0 <= normalized["blank_id"] < normalized["vocab_size"]
        or normalized["frames"] < 0 or normalized["frames"] > _INT64_MAX
        or normalized["audio_samples"] < 0 or normalized["audio_samples"] > _INT64_MAX
        or normalized["result_max_bytes"] <= 0 or normalized["result_max_bytes"] > _INT64_MAX
        or normalized["planned_chunks"] < 0 or normalized["planned_chunks"] > _INT64_MAX
        or normalized["expected_forward_calls"] != max(1, normalized["planned_chunks"])
    ):
        raise ValueError("invalid CPU fallback numeric contract")
    raw_kernels, raw_strides = expected.get("kernels"), expected.get("strides")
    if not isinstance(raw_kernels, list) or not isinstance(raw_strides, list) \
            or not raw_kernels or len(raw_kernels) != len(raw_strides):
        raise ValueError("invalid CPU fallback geometry")
    try:
        kernels = [_strict_int64(v, "kernel") for v in raw_kernels]
        strides = [_strict_int64(v, "stride") for v in raw_strides]
        if any(v <= 0 for v in (*kernels, *strides)):
            raise ValueError("non-positive kernel or stride")
        hop = math.prod(strides)
        rf = receptive_field(kernels, strides)
        if hop != normalized["hop_samples"] or hop > _INT64_MAX or rf <= 0 or rf > _INT64_MAX:
            raise ValueError("hop or receptive field mismatch")
        frames = int(conv_output_length(normalized["audio_samples"], kernels, strides))
        if frames != normalized["frames"]:
            raise ValueError("frame geometry mismatch")
        if normalized["result_max_bytes"] != frames * normalized["vocab_size"] * 4 + 65_536:
            raise ValueError("result budget mismatch")
        chunk_expected = _validate_seconds(expected.get("chunk_s"), "chunk_s", allow_zero=False)
        context_expected = _validate_seconds(expected.get("context_s"), "context_s", allow_zero=True)
        if chunk_expected != chunk_seconds or context_expected != context_seconds:
            raise ValueError("chunk parameter mismatch")
        plan = _cpu_chunk_plan(
            num_samples=normalized["audio_samples"], kernels=kernels, strides=strides,
            sample_rate=normalized["sample_rate"], chunk_s=chunk_seconds, context_s=context_seconds,
        )
        if len(plan) != normalized["planned_chunks"]:
            raise ValueError("planned chunk count mismatch")
        normalized["kernels"], normalized["strides"] = kernels, strides
        normalized["chunk_s"], normalized["context_s"] = chunk_expected, context_expected
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid CPU fallback contract: {exc}") from exc
    digest = expected["metadata_digest"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None \
            or not isinstance(expected["do_normalize"], bool):
        raise ValueError("invalid metadata contract")
    return {
        **raw, "parent_pid": parent_pid, "origin_samples": origin, "audio": audio,
        "result": result, "error": error, "progress": progress,
        "source_snapshot": snapshot, "chunk_s": chunk_seconds, "context_s": context_seconds,
        "expected": normalized,
    }


def _worker_write_error(path: Optional[Path], request_id: Optional[str], stage: str, reason_code: str,
                        error_type: str) -> None:
    if path is None:
        return
    try:
        _atomic_write_json(path, {
            "protocol": CPU_FALLBACK_PROTOCOL, "request_id": request_id or "", "worker_pid": os.getpid(),
            "stage": stage[:120], "reason_code": reason_code[:120], "error_type": error_type[:120],
        })
    except BaseException:
        pass


def _worker_main(request_path_text: str) -> int:
    request_path = Path(request_path_text).resolve()
    raw: Any = None
    request_id: Optional[str] = None
    error_path: Optional[Path] = None
    try:
        raw = json.loads(_bounded_read(request_path, _MAX_REQUEST_BYTES).decode("utf-8"))
        if isinstance(raw, dict):
            request_id = raw.get("request_id") if isinstance(raw.get("request_id"), str) else None
            candidate = raw.get("error")
            if isinstance(candidate, str):
                resolved = Path(candidate).resolve()
                if resolved.parent == request_path.parent and resolved.name == "error.json":
                    error_path = resolved
    except BaseException:
        raw = None
    try:
        request = _parse_worker_request(raw, request_path)
        error_path, request_id = request["error"], request["request_id"]
    except BaseException as exc:
        _worker_write_error(error_path, request_id, "request_validation", "cpu_request_invalid", type(exc).__name__)
        return 2
    phase, reason_code = "starting", "cpu_worker_failed"
    try:
        if os.environ.get(CPU_FALLBACK_ENV_FLAG) != "1":
            raise RuntimeError("missing one-shot environment marker")
        _worker_parent_watchdog(request["parent_pid"])
        _write_progress(request["progress"], request_id, "starting", 0.0)
        from . import wav2vec2_ctc as wv
        audio = np.load(request["audio"], allow_pickle=False)
        expected = request["expected"]
        if audio.dtype != np.dtype(np.float32) or audio.ndim != 1 or audio.size != expected["audio_samples"]:
            raise ValueError("audio contract mismatch")

        phase = "loading"
        reason_code = "cpu_load_failed"
        _write_progress(request["progress"], request_id, phase, 0.05)
        backend = wv.Wav2Vec2CTCBackend(
            model_id=request["model_id"], revision=request["revision"], device="cpu",
            chunk_s=request["chunk_s"], context_s=request["context_s"],
            delimiter_as_blank=request["delimiter_as_blank"], source_hint=request["source_snapshot"],
            cpu_fallback=False, strict_gpu_worker=False,
        )
        backend.device = "cpu"
        backend._cpu_fallback_worker = True
        entry = backend._load_cpu_for_fallback()
        # Verify the actual loaded entry and rehash its complete manifest
        # against both the pre-load pin and the request.  Receipts below carry
        # those recomputed values, never the untrusted request declarations.
        pinned = backend._pinned_source
        if pinned is None:
            raise RuntimeError("CPU fallback did not pin its model snapshot")
        verified_fingerprint = wv._verify_loaded_model_source(
            entry, pinned,
            expected_identity=request["source_identity"],
            expected_fingerprint=request["source_fingerprint"],
            what="CPU 回退模型加载",
        )
        verified_metadata_digest = metadata_fingerprint(entry)
        if verified_metadata_digest != expected["metadata_digest"]:
            raise RuntimeError("CPU snapshot or metadata provenance changed")
        _write_progress(request["progress"], request_id, phase, 0.20)
        phase = "inferencing"
        reason_code = "cpu_forward_failed"
        # Publish the phase before the first (possibly slow) forward.  A
        # progress file still saying loading while a CPU model forward runs
        # would charge that work to the model-load budget.
        _write_progress(request["progress"], request_id, phase, 0.20)

        def child_progress(fraction: float, _message: str = "") -> None:
            if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) \
                    or not math.isfinite(float(fraction)):
                return
            _write_progress(request["progress"], request_id, "inferencing", 0.20 + 0.72 * max(0.0, min(1.0, float(fraction))))

        emission = backend._emissions_local(
            audio, origin_samples=request["origin_samples"], cancel=None, progress=child_progress,
        )
        if backend.device != "cpu":
            raise RuntimeError("CPU fallback backend left CPU device")
        logp = validate_emission_logp(
            emission.logp, frames=expected["frames"], vocab_size=expected["vocab_size"],
        )

        def i64(value: Any, label: str) -> int:
            return _strict_int64(value, label)

        frame_map = emission.frame_map
        actual_frame_fields = {
            "sample_rate": frame_map.sample_rate, "hop_samples": frame_map.hop_samples,
            "origin_samples": frame_map.origin_samples,
        }
        for key, value in actual_frame_fields.items():
            if i64(value, key) != expected[key]:
                raise RuntimeError(f"CPU emission {key} mismatch")
        if i64(frame_map.offset_samples, "offset_samples") != 0 \
                or i64(emission.blank_id, "blank_id") != expected["blank_id"]:
            raise RuntimeError("CPU emission offset or blank id mismatch")
        evidence = backend._runtime_evidence
        verified = evidence.get("model_device_verified") is True
        forward_calls = i64(evidence.get("forward_calls"), "forward_calls")
        if not verified or forward_calls != expected["expected_forward_calls"]:
            raise RuntimeError("CPU forward count or model placement does not match the negotiated plan")
        phase, reason_code = "committing", "cpu_commit_failed"
        _write_progress(request["progress"], request_id, phase, 0.94)

        payload = {
            "logp": logp, "protocol": np.array(CPU_FALLBACK_PROTOCOL), "request_id": np.array(request_id),
            "worker_pid": np.array(i64(os.getpid(), "worker_pid"), dtype=np.int64),
            "device": np.array("cpu"), "sample_rate": np.array(i64(frame_map.sample_rate, "sample_rate"), dtype=np.int64),
            "hop_samples": np.array(i64(frame_map.hop_samples, "hop_samples"), dtype=np.int64),
            "offset_samples": np.array(i64(frame_map.offset_samples, "offset_samples"), dtype=np.int64),
            "origin_samples": np.array(i64(frame_map.origin_samples, "origin_samples"), dtype=np.int64),
            "blank_id": np.array(i64(emission.blank_id, "blank_id"), dtype=np.int64),
            "frames": np.array(i64(expected["frames"], "frames"), dtype=np.int64),
            "vocab_size": np.array(i64(expected["vocab_size"], "vocab_size"), dtype=np.int64),
            "metadata_digest": np.array(verified_metadata_digest),
            "source_fingerprint": np.array(verified_fingerprint),
            "model_device_verified": np.array(verified), "forward_calls": np.array(i64(forward_calls, "forward_calls"), dtype=np.int64),
        }
        if payload["logp"].shape != (expected["frames"], expected["vocab_size"]) \
                or payload["logp"].dtype != np.dtype(np.float32) or not payload["logp"].flags.c_contiguous:
            raise RuntimeError("validated CPU emission contract changed before commit")
        tmp = request["result"].with_name(request["result"].name + f".{os.getpid()}.tmp")
        try:
            with tmp.open("wb") as handle:
                np.savez(handle, **payload)
                handle.flush()
                os.fsync(handle.fileno())
            if tmp.stat().st_size > expected["result_max_bytes"]:
                raise RuntimeError("result exceeds negotiated budget")
            os.replace(tmp, request["result"])
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
        _write_progress(request["progress"], request_id, "done", 1.0)
        return 0
    except BaseException as exc:
        _log.exception("CPU fallback worker failed at %s", phase)
        _worker_write_error(error_path, request_id, phase, reason_code, type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv[1]))
