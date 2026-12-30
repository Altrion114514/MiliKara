"""Isolated, real-CPU retry for a ROCm ASR failure.

The parent only freezes the request.  A fresh subprocess hides GPU devices,
loads the pinned local snapshot on explicit CPU, runs the complete ASR slice
again and returns a bounded, validated transcript.  The failed parent ASR
cache and PyTorch context are never reused.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import socket
import struct
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..align.backends.rocm_process import (
    ManagedWorker,
    WorkerAdmissionBlocked,
    WorkerJobUnavailable,
    WorkerSpawnCleanupError,
    spawn_worker,
    terminate_and_reap,
)
from ..gpu import GpuInferenceError
from ..interfaces import CancelToken, Cancelled
from ..runtime_notices import new_notice_id, publish_runtime_notice

_log = logging.getLogger(__name__)

ASR_CPU_FALLBACK_PROTOCOL = "milikara.asr-cpu-fallback/1.0"
ASR_CPU_SESSION_PROTOCOL = "milikara.asr-cpu-fallback-session/1.0"
ASR_CPU_FALLBACK_ENV = "MILIKARA_ASR_CPU_FALLBACK_WORKER"
ASR_CPU_SESSION_ENDPOINT = "MILIKARA_ASR_CPU_SESSION_ENDPOINT"
ASR_CPU_SESSION_TOKEN = "MILIKARA_ASR_CPU_SESSION_TOKEN"
_REQUEST_ID_RE = re.compile(r"[0-9a-f]{32}")
_MAX_REQUEST_BYTES = 4 * 1024 * 1024
_MAX_RESULT_BYTES = 1024 * 1024
_MAX_ERROR_BYTES = 64 * 1024
_MAX_PROGRESS_BYTES = 16 * 1024
_MAX_AUDIO_SAMPLES = 28 * 16000
_MAX_TEXT_BYTES = 64 * 1024
_MAX_MANIFEST_ENTRIES = 10000
_MAX_LYRIC_BYTES = 64 * 1024
_MAX_IPC_HEADER_BYTES = 512 * 1024
_MAX_WORKER_LOG_BYTES = 1_000_000
_MAX_LOG_TAIL_BYTES = 64 * 1024
_MAX_DIAGNOSTIC_TAIL_BYTES = 2048
_SNAPSHOT_HASH_CHUNK_BYTES = 1024 * 1024
_IPC_LENGTH = struct.Struct("!I")
_PHASE_ORDER = {
    "starting": 0, "verifying": 1, "loading": 2,
    "inferencing": 3, "revalidating": 4, "validating": 5, "done": 6,
}


class _SnapshotHashDeadlineExceeded(RuntimeError):
    """The bounded, cancellable full-snapshot verification budget elapsed."""


class AsrCpuFallbackError(GpuInferenceError):
    """The isolated ASR CPU replacement did not yield a validated transcript."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "cpu_worker",
        reason_code: str = "cpu_fallback_failed",
        pid: Optional[int] = None,
        cleanup: bool = False,
        source_failure: bool = False,
        gpu_failure_confirmed: Optional[bool] = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.reason_code = reason_code
        self.pid = pid
        self.cleanup = cleanup
        # Local fidelity mapping for callers: a source/setup error is not a
        # ROCm failure by itself.  Only a confirmed GPU failure may attach it
        # to the CPU-fallback terminal notice/evidence.
        self.source_failure = bool(source_failure)
        self.gpu_failure_confirmed = gpu_failure_confirmed


def _snapshot_error_is_unavailable(exc: BaseException) -> bool:
    """Whether a snapshot preparation error means the source is missing/unreadable."""
    if isinstance(exc, OSError):
        return True
    cause = getattr(exc, "__cause__", None)
    return isinstance(cause, OSError)


def _asr_pin_failure(
    message: str,
    exc: Optional[BaseException] = None,
    *,
    source_unavailable: bool = False,
) -> AsrCpuFallbackError:
    """Build one typed, non-cleanup ASR CPU snapshot/preparation failure.

    The caller raises the returned error ``from exc`` so the original cause is
    retained.  The summary is also embedded in the message because notices and
    execution receipts only serialize text/primitive fields.
    """
    reason_code = "cpu_source_unavailable" if source_unavailable else "cpu_prepare_failed"
    stage = "cpu_setup" if source_unavailable else "cpu_prepare"
    if exc is not None:
        message = f"{message}（{type(exc).__name__}: {exc}）"
    return AsrCpuFallbackError(
        message, stage=stage, reason_code=reason_code, cleanup=False,
        source_failure=True, gpu_failure_confirmed=False,
    )


@dataclass(frozen=True)
class AsrCpuFallbackBudgets:
    startup_s: float = 30.0
    load_s: float = 300.0
    inference_s: float = 1200.0
    commit_s: float = 60.0
    cleanup_s: float = 20.0
    total_s: float = 1700.0
    poll_s: float = 0.05
    # A full content hash is deliberate: metadata, size and sample checks are
    # not sufficient when a same-size file is replaced in place.  It is a
    # separate budget because a real multi-GB snapshot can legitimately take
    # longer than process startup, while still remaining bounded/cancellable.
    snapshot_verify_s: float = 300.0

    def validated(self) -> "AsrCpuFallbackBudgets":
        values = (self.startup_s, self.load_s, self.inference_s, self.commit_s,
                  self.cleanup_s, self.total_s, self.poll_s, self.snapshot_verify_s)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(float(v)) or float(v) <= 0 for v in values):
            raise ValueError("ASR CPU fallback budgets must be finite positive numbers")
        return self


@dataclass(frozen=True)
class AsrCpuFallbackResult:
    text: str
    worker_pid: int
    notice_id: str
    model_cache_hit: bool = False
    actual_device: str = "cpu"
    device_verified: bool = True
    executed: bool = True
    normalized: bool = True


@dataclass(frozen=True)
class AsrSnapshotPin:
    """One immutable choice of the complete model snapshot for a job."""

    path: str
    manifest: list[dict[str, Any]]
    fingerprint: str


def _check_snapshot_hash_budget(
    cancel: Optional[CancelToken], deadline: Optional[float],
) -> None:
    if cancel is not None:
        cancel.check()
    if deadline is not None and time.monotonic() >= deadline:
        raise _SnapshotHashDeadlineExceeded("ASR model snapshot content verification timed out")


_REAL_SNAPSHOT_MANIFEST = None


def _scan_snapshot_manifest(
    snapshot: Path, *, cancel: Optional[CancelToken], deadline: Optional[float],
) -> list[dict[str, Any]]:
    # Preserve the historical one-argument call shape for callers/fakes that
    # replace _snapshot_manifest when no new bound is requested.
    options: dict[str, Any] = {}
    if cancel is not None:
        options["cancel"] = cancel
    if deadline is not None:
        options["deadline"] = deadline
    if _snapshot_manifest is not _REAL_SNAPSHOT_MANIFEST and options:
        import inspect
        try:
            sig = inspect.signature(_snapshot_manifest)
            params = sig.parameters
            accepts_var_kw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            if not accepts_var_kw:
                options = {k: v for k, v in options.items() if k in params}
        except (TypeError, ValueError):
            options = {}
    return _snapshot_manifest(snapshot, **options)


def build_snapshot_pin(
    snapshot: Any,
    *,
    expected_fingerprint: Optional[str] = None,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> AsrSnapshotPin:
    _check_snapshot_hash_budget(cancel, deadline)
    resolved = Path(snapshot).resolve(strict=True)
    manifest = _scan_snapshot_manifest(resolved, cancel=cancel, deadline=deadline)
    fingerprint = _digest_json(manifest)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError("ASR model snapshot fingerprint changed after it was pinned")
    return AsrSnapshotPin(path=str(resolved), manifest=manifest, fingerprint=fingerprint)


def verify_snapshot_pin(
    pin: AsrSnapshotPin,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> AsrSnapshotPin:
    _check_snapshot_hash_budget(cancel, deadline)
    try:
        root = Path(pin.path)
        if not root.is_dir() or root.resolve(strict=True) != root:
            raise ValueError("pinned ASR model snapshot path changed")
        manifest = _scan_snapshot_manifest(root, cancel=cancel, deadline=deadline)
        _check_snapshot_hash_budget(cancel, deadline)
        if _digest_json(manifest) != pin.fingerprint:
            raise ValueError("ASR model snapshot changed after it was pinned")
    except OSError as exc:
        raise ValueError(f"ASR pinned model snapshot is unavailable: {exc}") from exc
    return pin


class _WorkerSourceFailure(Exception):
    """Typed failure for a pinned snapshot/source provenance violation."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = str(reason_code)


def _verify_worker_snapshot_pin(
    pin: AsrSnapshotPin,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> None:
    """Verify path and complete content fingerprint before/after model load."""
    try:
        verify_snapshot_pin(pin, cancel=cancel, deadline=deadline)
        return
    except (OSError, ValueError) as exc:
        unavailable = _snapshot_error_is_unavailable(exc)
        if not unavailable:
            try:
                root = Path(pin.path)
                unavailable = not (root.is_dir() and root.resolve(strict=True) == root)
            except OSError:
                unavailable = True
        reason = "cpu_source_unavailable" if unavailable else "cpu_source_mismatch"
        raise _WorkerSourceFailure(
            reason, f"独立 ASR CPU 进程固定快照校验失败：{exc}"
        ) from exc


_EVIDENCE_SOURCE_KEYS = (
    "model_snapshot", "model_snapshot_fingerprint",
    "loaded_model_snapshot", "loaded_model_snapshot_fingerprint",
)


def _validate_worker_source_binding(
    asr_mod: Any, pin: AsrSnapshotPin, evidence: Any,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> str:
    """Bind the real loaded cache entry and evidence to the pinned source.

    Returns the actual cache-entry fingerprint (which has been proved equal to
    both the parent pin and the evidence), never a value copied blindly from
    the request.  Callers use this returned value in the result receipt.
    """
    _verify_worker_snapshot_pin(pin, cancel=cancel, deadline=deadline)
    if not isinstance(evidence, dict):
        raise _WorkerSourceFailure("cpu_source_missing", "ASR CPU worker evidence 缺失")
    with asr_mod._LOCK:
        entries = list(asr_mod._ASR_CACHE.values())
    if not entries:
        raise _WorkerSourceFailure("cpu_source_missing", "ASR CPU worker 未装载固定模型")
    actual_fingerprints: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise _WorkerSourceFailure("cpu_source_missing", "ASR CPU 模型缓存 entry 无效")
        source = entry.get("_source_snapshot")
        fingerprint = entry.get("_source_snapshot_fingerprint")
        if not isinstance(source, str) or not source \
                or not isinstance(fingerprint, str) or not fingerprint:
            raise _WorkerSourceFailure(
                "cpu_source_missing", "ASR CPU 模型缓存 entry 缺少固定来源指纹"
            )
        if source != pin.path or fingerprint != pin.fingerprint:
            raise _WorkerSourceFailure(
                "cpu_source_mismatch", "ASR CPU 模型缓存 entry 来源与父侧固定快照不符"
            )
        if not str(entry.get("device", "")).lower().startswith("cpu"):
            raise ValueError("ASR worker model entry is not CPU")
        actual_fingerprints.append(fingerprint)
    missing = [key for key in _EVIDENCE_SOURCE_KEYS if key not in evidence]
    if missing:
        raise _WorkerSourceFailure(
            "cpu_source_missing",
            f"ASR CPU worker evidence 缺少实际来源字段：{','.join(missing)}",
        )
    expected_evidence = {
        "model_snapshot": pin.path,
        "model_snapshot_fingerprint": pin.fingerprint,
        "loaded_model_snapshot": pin.path,
        "loaded_model_snapshot_fingerprint": pin.fingerprint,
    }
    for key, expected in expected_evidence.items():
        actual = evidence.get(key)
        if not isinstance(actual, str) or not actual:
            raise _WorkerSourceFailure(
                "cpu_source_missing", f"ASR CPU worker evidence.{key} 缺失"
            )
        if actual != expected:
            raise _WorkerSourceFailure(
                "cpu_source_mismatch", f"ASR CPU worker evidence.{key} 与固定快照不符"
            )
    torch_mod, _ = asr_mod._import_ml()
    cuda_state = getattr(getattr(torch_mod, "cuda", None), "is_initialized", None)
    if callable(cuda_state) and bool(cuda_state()):
        raise ValueError("GPU context was initialized inside ASR CPU worker")
    for entry in entries:
        placed, _details = asr_mod._verify_model_placement(entry, torch_mod)
        if not placed:
            raise ValueError("ASR worker model parameters are not verified CPU")
    # Every entry and all four evidence fields matched the pin; carry the
    # fingerprint read from the actual entry into the result receipt.
    return actual_fingerprints[0]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # On Windows, a reader briefly holding the destination open can make
        # os.replace fail with a transient PermissionError.  Progress files
        # are polled frequently, so retry the replace with a small fixed
        # bound; the final failure is surfaced to the caller rather than
        # silently dropping a milestone (especially ``done``).
        for attempt in range(12):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.002)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _read_bounded(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise OSError("path is not a regular file")
    if path.stat().st_size > limit:
        raise ValueError("file exceeds size limit")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file grew beyond size limit")
    return data


def _digest_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(
    path: Path,
    memo: dict[str, str],
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> str:
    """Hash file content in bounded chunks, memoized for this scan only.

    A process-wide metadata cache would be unsound here: on some filesystems
    (including this project's Windows test host), replacing a same-size file
    and restoring its timestamps leaves size, inode and mtime unchanged.
    Re-reading content is therefore required for every new verification.
    Within one manifest scan, hard links and file links to the same resolved
    target are hashed only once.
    """
    _check_snapshot_hash_budget(cancel, deadline)
    key = str(path)
    cached = memo.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            _check_snapshot_hash_budget(cancel, deadline)
            chunk = handle.read(_SNAPSHOT_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            _check_snapshot_hash_budget(cancel, deadline)
            # Cooperative yielding matters when many files/chunks are scanned:
            # a local CancelToken can be set by another thread, and the parent
            # can stop a worker promptly at any chunk boundary.
            time.sleep(0)
    value = digest.hexdigest()
    memo[key] = value
    return value


def _check_log_limit(paths: tuple[Path, ...], *, pid: Optional[int] = None) -> None:
    """Fail closed when an isolated worker emits an unbounded log."""
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _MAX_WORKER_LOG_BYTES:
            raise AsrCpuFallbackError(
                f"独立 ASR CPU 进程日志超过 {_MAX_WORKER_LOG_BYTES} 字节上限，已终止",
                stage="cpu_logs", reason_code="cpu_log_limit", pid=pid,
            )


def _read_log_tail(
    path: Path, *, limit: int = _MAX_LOG_TAIL_BYTES,
) -> tuple[str, bool]:
    """Read only a bounded tail from a regular worker log, never the whole file."""
    try:
        if path.is_symlink() or not path.is_file():
            return "", False
        size = path.stat().st_size
        with path.open("rb") as handle:
            truncated = size > limit
            if truncated:
                handle.seek(size - limit)
            raw = handle.read(limit)
    except OSError:
        return "", False
    return raw.decode("utf-8", errors="replace"), truncated


def _diagnostic_log_tail(paths: tuple[Path, ...]) -> str:
    """Return a small, bounded tail suitable for a typed error message."""
    parts: list[str] = []
    for name, path in zip(("stdout", "stderr"), paths):
        text, truncated = _read_log_tail(path, limit=_MAX_DIAGNOSTIC_TAIL_BYTES)
        text = text.replace("\x00", "").strip()
        if text:
            parts.append(f"{name}{'(tail)' if truncated else ''}: {text}")
    return " | ".join(parts)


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
    raise AsrCpuFallbackError(
        "无法启动独立 ASR CPU 进程", stage="cpu_setup", reason_code="cpu_python_missing",
    )


def _worker_environment() -> dict[str, str]:
    package_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    for key in list(env):
        if key.upper() in {
            "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONPATH", "PYTHONINSPECT",
            "PYTHONBREAKPOINT",
        }:
            env.pop(key, None)
    env["PYTHONPATH"] = package_root
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        from ..project import store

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
    env[ASR_CPU_FALLBACK_ENV] = "1"
    # A fresh CPU-only process must not see, enumerate or initialize GPUs.
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                ASR_CPU_SESSION_ENDPOINT, ASR_CPU_SESSION_TOKEN):
        env[key] = ""
        if key in {ASR_CPU_SESSION_ENDPOINT, ASR_CPU_SESSION_TOKEN}:
            env.pop(key, None)
    return env


def _snapshot_manifest(
    snapshot: Path,
    *,
    cancel: Optional[CancelToken] = None,
    deadline: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Pin the resolved local snapshot's metadata and actual file content."""
    _check_snapshot_hash_budget(cancel, deadline)
    root = snapshot.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("ASR model snapshot is not a directory")
    entries: list[dict[str, Any]] = []
    digest_memo: dict[str, str] = {}
    pending = [root]
    while pending:
        _check_snapshot_hash_budget(cancel, deadline)
        directory = pending.pop()
        with os.scandir(directory) as scan:
            children = sorted(scan, key=lambda item: item.name)
        for child in children:
            _check_snapshot_hash_budget(cancel, deadline)
            if len(entries) >= _MAX_MANIFEST_ENTRIES:
                raise ValueError("ASR model snapshot has too many entries")
            path = Path(child.path)
            rel = path.relative_to(root).as_posix()
            if child.is_symlink():
                if child.is_dir(follow_symlinks=True):
                    raise ValueError("linked directories are not accepted in an ASR snapshot manifest")
                target = path.resolve(strict=True)
                st = target.stat()
                if not target.is_file():
                    raise ValueError("unexpected ASR snapshot link target")
                entries.append({"path": rel, "kind": "symlink", "target": str(target),
                                "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns),
                                 "sha256": _file_sha256(
                                     target, digest_memo, cancel=cancel, deadline=deadline
                                 )})
            elif child.is_dir(follow_symlinks=False):
                pending.append(path)
            elif child.is_file(follow_symlinks=False):
                st = child.stat(follow_symlinks=False)
                entries.append({"path": rel, "kind": "file", "size": int(st.st_size),
                                "mtime_ns": int(st.st_mtime_ns),
                                 "sha256": _file_sha256(
                                     path, digest_memo, cancel=cancel, deadline=deadline
                                 )})
            else:
                raise ValueError("unsupported ASR snapshot entry")
    entries.sort(key=lambda item: item["path"])
    return entries


_REAL_SNAPSHOT_MANIFEST = _snapshot_manifest


def _normalize_transcript_text(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError("ASR transcript is not text")
    normalized = unicodedata.normalize("NFC", text).strip()
    if any(ord(ch) < 32 and ch not in "\n\t" for ch in normalized) or "\x7f" in normalized:
        raise ValueError("ASR transcript contains control characters")
    try:
        raw = normalized.encode("utf-8", "strict")
    except UnicodeEncodeError as exc:
        raise ValueError("ASR transcript contains invalid Unicode") from exc
    if len(raw) > _MAX_TEXT_BYTES:
        raise ValueError("ASR transcript is too large")
    return normalized


def _validate_audio_file(path: Path, *, sha256: str, samples: int) -> np.ndarray:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_AUDIO_SAMPLES * 4 + 512:
        raise ValueError("audio payload is missing or too large")
    with path.open("rb") as handle:
        raw = handle.read(_MAX_AUDIO_SAMPLES * 4 + 513)
    if len(raw) > _MAX_AUDIO_SAMPLES * 4 + 512 or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("audio payload digest mismatch")
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype != np.dtype(np.float32) \
            or data.ndim != 1 or data.size != samples or not np.isfinite(data).all():
        raise ValueError("audio payload must be finite mono float32")
    return np.ascontiguousarray(data, dtype=np.float32).copy()


def _validate_result_payload(payload: Any, *, request_id: str, pid: int, expected_manifest_digest: str,
                             expected_samples: int, expected_preset: str, expected_engine: str,
                             expected_model_cache_hit: Optional[bool] = None) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {
        "protocol", "request_id", "worker_pid", "preset", "engine", "actual_device",
        "executed", "device_verified", "model_cache_hit", "normalized", "audio_samples",
        "model_manifest_digest", "transcript_sha256", "text",
    }:
        raise ValueError("invalid ASR CPU result fields")
    if payload["protocol"] != ASR_CPU_FALLBACK_PROTOCOL or payload["request_id"] != request_id:
        raise ValueError("ASR CPU result protocol or request id mismatch")
    if type(payload["worker_pid"]) is not int or payload["worker_pid"] != pid:
        raise ValueError("ASR CPU result worker pid mismatch")
    if payload["preset"] != expected_preset or payload["engine"] != expected_engine:
        raise ValueError("ASR CPU result preset/engine mismatch")
    expected_cache_hit = False if expected_model_cache_hit is None else expected_model_cache_hit
    if type(expected_cache_hit) is not bool:
        raise ValueError("invalid expected ASR CPU model cache state")
    if payload["actual_device"] != "cpu" or payload["executed"] is not True \
            or payload["device_verified"] is not True or payload["model_cache_hit"] is not expected_cache_hit \
            or payload["normalized"] is not True:
        raise ValueError("ASR CPU result did not attest the expected verified CPU execution")
    if type(payload["audio_samples"]) is not int or payload["audio_samples"] != expected_samples:
        raise ValueError("ASR CPU result audio sample count mismatch")
    if payload["model_manifest_digest"] != expected_manifest_digest:
        raise ValueError("ASR CPU result model snapshot digest mismatch")
    text = _normalize_transcript_text(payload["text"])
    if text != payload["text"]:
        raise ValueError("ASR CPU result transcript is not normalized")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != payload["transcript_sha256"]:
        raise ValueError("ASR CPU result transcript digest mismatch")
    return payload


class _NoticePublisher:
    def __init__(self, *, preset: str, engine: str, primary_reason: str, stage_hint: str) -> None:
        self.notice_id = new_notice_id("asr-cpu-fallback")
        self.preset = preset
        self.engine = engine
        self.primary_reason = primary_reason
        self.stage_hint = stage_hint
        self.terminal = False
        self._last: Optional[str] = None
        self.pid: Optional[int] = None

    def emit(self, state: str, stage: str, reason: str, message: str,
             *, meta: Optional[dict[str, Any]] = None) -> None:
        key = json.dumps([state, stage, reason, message, meta or {}], ensure_ascii=False, sort_keys=True)
        if self.terminal or key == self._last:
            return
        self._last = key
        body: dict[str, Any] = {
            "preset": self.preset, "engine": self.engine, "device": "cpu",
            "isolated_process": True, "reaped": False,
        }
        if self.pid is not None:
            body["worker_pid"] = int(self.pid)
        if meta:
            body.update(meta)
        if state in {"resolved", "failed", "cancelled"}:
            self.terminal = True
        publish_runtime_notice(
            "rocm_cpu_fallback", notice_id=self.notice_id, stage=stage, reason=reason,
            message=message, state=state, meta=body,
        )


def _stage_reason(stage: str) -> str:
    key = str(stage or "").lower()
    if "probe" in key or "device" in key or "selection" in key:
        return "rocm_asr_device_probe_failed"
    if "load" in key or "model" in key:
        return "rocm_asr_gpu_load_failed"
    return "rocm_asr_gpu_forward_failed"


def _canonical_progress(
    raw: Any, *, request_id: str, worker_pid: Optional[int] = None,
) -> Optional[tuple[str, float]]:
    if not isinstance(raw, dict) or set(raw) != {"protocol", "request_id", "worker_pid", "phase", "fraction"}:
        return None
    if raw["protocol"] != ASR_CPU_FALLBACK_PROTOCOL or raw["request_id"] != request_id:
        return None
    phase = raw["phase"]
    fraction = raw["fraction"]
    if phase not in _PHASE_ORDER or isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        return None
    if not math.isfinite(float(fraction)) or not 0.0 <= float(fraction) <= 1.0:
        return None
    if type(raw["worker_pid"]) is not int or raw["worker_pid"] <= 0:
        return None
    if worker_pid is not None and raw["worker_pid"] != worker_pid:
        return None
    return phase, float(fraction)


def _read_progress(
    path: Path, request_id: str, worker_pid: Optional[int] = None,
) -> Optional[tuple[str, float]]:
    try:
        raw = json.loads(_read_bounded(path, _MAX_PROGRESS_BYTES).decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    return _canonical_progress(raw, request_id=request_id, worker_pid=worker_pid)


def _supervise(
    worker: ManagedWorker,
    *,
    request_id: str,
    progress_path: Path,
    stdout_path: Optional[Path] = None,
    stderr_path: Optional[Path] = None,
    budgets: AsrCpuFallbackBudgets,
    cancel: Optional[CancelToken],
    on_phase: Callable[[str], None],
) -> int:
    started = time.monotonic()
    overall_deadline = started + budgets.total_s
    phase = "starting"
    phase_started = started
    phase_budgets = {
        "starting": budgets.startup_s, "verifying": budgets.snapshot_verify_s,
        "loading": budgets.load_s,
        "inferencing": budgets.inference_s,
        "revalidating": budgets.snapshot_verify_s, "validating": budgets.commit_s,
        "done": budgets.commit_s,
    }
    log_paths = tuple(path for path in (stdout_path, stderr_path) if path is not None)
    while True:
        if cancel is not None:
            cancel.check()
        _check_log_limit(log_paths, pid=worker.pid)
        now = time.monotonic()
        current = _read_progress(progress_path, request_id, worker_pid=int(worker.pid))
        if current is not None:
            seen_phase, _fraction = current
            if seen_phase != phase and _PHASE_ORDER.get(seen_phase, -1) > _PHASE_ORDER.get(phase, -1):
                deadline = min(overall_deadline, phase_started + phase_budgets[phase])
                if now >= deadline:
                    timeout_phase = "total" if now >= overall_deadline else phase
                    raise AsrCpuFallbackError(
                        f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                        stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=worker.pid,
                    )
                phase = seen_phase
                phase_started = now
                on_phase(phase)
        deadline = min(overall_deadline, phase_started + phase_budgets[phase])
        if now >= deadline:
            timeout_phase = "total" if now >= overall_deadline else phase
            raise AsrCpuFallbackError(
                f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=worker.pid,
            )
        rc = worker.proc.poll()
        if rc is not None:
            _check_log_limit(log_paths, pid=worker.pid)
            return int(rc)
        time.sleep(max(0.01, min(budgets.poll_s, max(0.0, deadline - now))))


def _read_worker_error(path: Path, request_id: str, pid: int) -> Optional[dict[str, Any]]:
    try:
        raw = json.loads(_read_bounded(path, _MAX_ERROR_BYTES).decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict) or set(raw) != {
        "protocol", "request_id", "worker_pid", "stage", "reason_code", "cause_type",
    }:
        return None
    if raw["protocol"] != ASR_CPU_FALLBACK_PROTOCOL or raw["request_id"] != request_id:
        return None
    if type(raw["worker_pid"]) is not int or raw["worker_pid"] != pid:
        return None
    if not all(isinstance(raw[k], str) and raw[k] and len(raw[k]) <= 160
               for k in ("stage", "reason_code", "cause_type")):
        return None
    return raw


def default_asr_cpu_fallback_budgets() -> AsrCpuFallbackBudgets:
    return AsrCpuFallbackBudgets().validated()


def _job_unavailable_meta(exc: WorkerJobUnavailable) -> dict[str, Any]:
    """Truthful terminal facts for a refused Windows Job boundary.

    ``WorkerJobUnavailable`` is raised before a worker is handed to this
    layer: ``create`` spawned no process, while ``assign``/``resume`` already
    cleaned the suspended process and proved its exit.  There is therefore no
    unconfirmed survivor and no worker for this layer to reap itself.
    """
    worker_spawned = exc.stage in {"assign", "resume"}
    return {
        "outcome": "failed",
        "reaped": True,
        "worker_spawned": worker_spawned,
        "cleanup_confirmed": True,
        "cleanup_unconfirmed": False,
        "failed_stage": exc.stage,
        "reason_code": exc.reason_code,
    }


def run_asr_cpu_fallback(
    *,
    preset_name: str,
    audio_16k: np.ndarray,
    lyric_text: str,
    failure_stage: str,
    failure_type: str,
    evidence: Optional[dict[str, Any]] = None,
    cancel: Optional[CancelToken] = None,
    budgets: Optional[AsrCpuFallbackBudgets] = None,
    snapshot_path: Optional[str] = None,
    snapshot_pin: Optional[AsrSnapshotPin] = None,
) -> AsrCpuFallbackResult:
    """Retry one failed ROCm ASR slice in a fresh, verified CPU subprocess."""
    from . import asr

    if cancel is not None:
        cancel.check()
    active_budgets = (budgets or default_asr_cpu_fallback_budgets()).validated()
    preset = asr.get_preset(preset_name)
    audio = np.ascontiguousarray(audio_16k, dtype=np.float32)
    if audio.ndim != 1 or audio.size <= 0 or audio.size > _MAX_AUDIO_SAMPLES or not np.isfinite(audio).all():
        raise AsrCpuFallbackError(
            "待独立 CPU 重新识别的音频边界无效", stage="cpu_prepare", reason_code="cpu_prepare_failed",
        )
    if not isinstance(lyric_text, str) or len(lyric_text.encode("utf-8")) > _MAX_LYRIC_BYTES:
        raise AsrCpuFallbackError(
            "歌词参考上下文过大或无效", stage="cpu_prepare", reason_code="cpu_prepare_failed",
        )
    notice = _NoticePublisher(
        preset=preset.name, engine=preset.engine,
        primary_reason=_stage_reason(failure_stage), stage_hint=str(failure_stage or "gpu_forward"),
    )
    worker: Optional[ManagedWorker] = None
    spawned = False
    req_id = os.urandom(16).hex()
    expected_manifest_digest = ""
    expected_samples = int(audio.size)
    verify_deadline = time.monotonic() + active_budgets.snapshot_verify_s
    try:
        # Preparation is deliberately completed before creating a pending
        # notice: that state means an actual worker launch is next.
        # A ROCm model-load/forward failure carries the exact snapshot used
        # by the parent.  Never re-resolve "latest" for that retry: the cache
        # may have been updated between loading the GPU model and its fault.
        try:
            if snapshot_pin is not None:
                pin = verify_snapshot_pin(
                    snapshot_pin, cancel=cancel, deadline=verify_deadline,
                )
                if snapshot_path is not None and Path(snapshot_path).resolve(strict=True) != Path(pin.path):
                    raise ValueError("ASR snapshot pin does not match the failed model snapshot")
            else:
                snapshot_raw = snapshot_path if snapshot_path else asr.find_local_snapshot(preset.model_id)
                if snapshot_raw is None:
                    raise _asr_pin_failure(
                        "ASR CPU 回退无法定位固定模型快照", source_unavailable=True,
                    )
                pin = build_snapshot_pin(
                    snapshot_raw, cancel=cancel, deadline=verify_deadline,
                )
            _check_snapshot_hash_budget(cancel, verify_deadline)
        except AsrCpuFallbackError:
            raise
        except _SnapshotHashDeadlineExceeded as exc:
            raise AsrCpuFallbackError(
                "独立 ASR CPU 回退的模型快照校验超过预算",
                stage="cpu_snapshot_verify", reason_code="cpu_timeout",
            ) from exc
        except (OSError, ValueError, RuntimeError) as exc:
            raise _asr_pin_failure(
                "ASR CPU 回退准备固定模型快照失败", exc,
                source_unavailable=_snapshot_error_is_unavailable(exc),
            ) from exc
        snapshot = Path(pin.path)
        manifest = pin.manifest
        expected_manifest_digest = pin.fingerprint
        with tempfile.TemporaryDirectory(prefix="milikara-asr-cpu-", ignore_cleanup_errors=True) as tmp:
            directory = Path(tmp).resolve()
            request_path = directory / "request.json"
            result_path = directory / "result.json"
            error_path = directory / "error.json"
            progress_path = directory / "progress.json"
            stdout_path = directory / "stdout.log"
            stderr_path = directory / "stderr.log"
            audio_path = directory / "audio.npy"
            with audio_path.open("wb") as handle:
                np.save(handle, audio, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            with audio_path.open("rb") as handle:
                audio_sha = hashlib.sha256(handle.read()).hexdigest()
            request = {
                "protocol": ASR_CPU_FALLBACK_PROTOCOL,
                "request_id": req_id,
                "parent_pid": os.getpid(),
                "preset": preset.name,
                "engine": preset.engine,
                "model_id": preset.model_id,
                "output_script": preset.output_script,
                "device": "cpu",
                "snapshot": str(snapshot),
                "manifest": manifest,
                "manifest_digest": expected_manifest_digest,
                "audio_sha256": audio_sha,
                "audio_samples": expected_samples,
                "lyric_text": lyric_text,
                "snapshot_verify_s": active_budgets.snapshot_verify_s,
            }
            encoded = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > _MAX_REQUEST_BYTES:
                raise ValueError("ASR request exceeds size budget")
            _atomic_json(request_path, request)
            if cancel is not None:
                cancel.check()

            notice.emit(
                "pending", notice.stage_hint, notice.primary_reason,
                "ROCm GPU 语音识别失败，正在启动独立 CPU 进程重新完整识别；任务将自动继续，无需用户操作",
            )
            try:
                worker = spawn_worker(
                    [str(_resolve_python()), "-P", "-m", "kara_align.reading.asr_cpu_worker", str(request_path)],
                    env=_worker_environment(), stdout_path=stdout_path, stderr_path=stderr_path,
                    cwd=str(directory),
                )
            except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError):
                raise
            except AsrCpuFallbackError:
                raise
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt) or type(exc).__name__ == "Cancelled":
                    raise
                raise AsrCpuFallbackError(
                    "无法启动独立 ASR CPU 进程", stage="cpu_setup", reason_code="cpu_spawn_failed",
                ) from exc
            spawned = True
            notice.pid = int(worker.pid)
            notice.emit(
                "active", "cpu_loading", notice.primary_reason,
                "ROCm GPU 语音识别失败，独立 CPU 进程正在加载本地模型并重新完整识别；任务将自动继续，无需用户操作",
                meta={"worker_pid": int(worker.pid)},
            )

            def _phase_seen(phase: str) -> None:
                if phase == "inferencing":
                    notice.emit(
                        "active", "cpu_inferencing", notice.primary_reason,
                        "ROCm GPU 语音识别失败，正在独立 CPU 进程中使用真实模型完整重新识别；任务将自动继续，无需用户操作",
                    )
                elif phase in {"validating", "done"}:
                    notice.emit(
                        "active", "cpu_validating", notice.primary_reason,
                        "ROCm GPU 语音识别失败，正在校验独立 CPU 进程的识别结果；任务尚未完成",
                    )

            rc = _supervise(
                worker, request_id=req_id, progress_path=progress_path,
                stdout_path=stdout_path, stderr_path=stderr_path,
                budgets=active_budgets, cancel=cancel, on_phase=_phase_seen,
            )
            try:
                reap = terminate_and_reap(worker, timeout_s=active_budgets.cleanup_s)
            except (WorkerAdmissionBlocked, WorkerSpawnCleanupError):
                worker = None  # owned unconfirmed cleanup; preserve its registry entry
                raise
            except BaseException as exc:
                worker = None
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                    stage="cpu_cleanup", reason_code="cleanup_unconfirmed",
                    pid=int(getattr(exc, "pid", 0) or 0), cleanup=True,
                ) from exc
            if not getattr(reap, "complete", False):
                pid = int(getattr(reap, "pid", 0) or worker.pid)
                worker = None
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                    stage="cpu_cleanup", reason_code="cleanup_unconfirmed", pid=pid, cleanup=True,
                )
            pid = int(getattr(reap, "pid", worker.pid) or worker.pid)
            worker = None  # confirmed reaped and closed; no child remains
            notice.pid = pid
            if cancel is not None:
                cancel.check()
            if rc != 0:
                detail = _read_worker_error(error_path, req_id, pid)
                log_tail = _diagnostic_log_tail((stdout_path, stderr_path))
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程未完成本次识别" + (f"（{log_tail}）" if log_tail else ""),
                    stage=(detail or {}).get("stage", "cpu_worker"),
                    reason_code=(detail or {}).get("reason_code", "cpu_worker_exited"),
                    pid=pid,
                )
            # Result ingestion is part of the fallback transaction: the child
            # is already reaped, but a real cancellation can still arrive while
            # reading or validating its output.  Never turn that cancellation
            # into a successful result or leave optimistic evidence behind.
            if cancel is not None:
                cancel.check()
            try:
                raw_result = _read_bounded(result_path, _MAX_RESULT_BYTES)
                if cancel is not None:
                    cancel.check()
                loaded = json.loads(raw_result.decode("utf-8"))
                if cancel is not None:
                    cancel.check()
                validated = _validate_result_payload(
                    loaded, request_id=req_id, pid=pid,
                    expected_manifest_digest=expected_manifest_digest,
                    expected_samples=expected_samples, expected_preset=preset.name,
                    expected_engine=preset.engine,
                )
                if cancel is not None:
                    cancel.check()
            except (OSError, ValueError, UnicodeError, TypeError) as exc:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 结果未通过校验", stage="cpu_validation",
                    reason_code="cpu_result_invalid", pid=pid,
                ) from exc
            if cancel is not None:
                cancel.check()
            text = validated["text"]
            original_evidence: Optional[dict[str, Any]] = None
            try:
                if evidence is not None:
                    original_evidence = dict(evidence)
                    previous_attempts = evidence.get("attempts")
                    evidence.update({
                        "executed": True,
                        "effective_device": "cpu",
                        "attempted_device": "cpu",
                        "device_verified": True,
                        "model_cache_hit": False,
                        "fallback_used": True,
                        "fallback_from": evidence.get("resolved_device") or evidence.get("requested_device"),
                        "fallback_reason": "AsrGpuError" if failure_type == "AsrGpuError" else str(failure_type or "AsrGpuError"),
                        "fallback_isolated_process": True,
                        "fallback_worker_pid": pid,
                        "fallback_worker_reaped": True,
                        "fallback_device_verified": True,
                        "fallback_result_normalized": True,
                        "fallback_primary_failure_stage": str(failure_stage or "gpu_forward"),
                        "fallback_notice_id": notice.notice_id,
                        "fallback_model_snapshot": str(snapshot),
                        "fallback_model_manifest_digest": expected_manifest_digest,
                        "attempts": (
                            [*previous_attempts, {
                                "device": "cpu", "verified": True, "executed": True,
                                "model_cache_hit": False, "isolated_process": True,
                                "worker_pid": pid, "outcome": "succeeded",
                            }] if isinstance(previous_attempts, list) else [{
                                "device": "cpu", "verified": True, "executed": True,
                                "model_cache_hit": False, "isolated_process": True,
                                "worker_pid": pid, "outcome": "succeeded",
                            }]
                        ),
                    })
                    evidence.pop("failure", None)
                if cancel is not None:
                    cancel.check()
                notice.emit(
                    "resolved", "cpu_completed", notice.primary_reason,
                    "ROCm GPU 语音识别失败，已在独立 CPU 进程完成本次完整识别",
                    meta={
                        "outcome": "fallback_succeeded", "reaped": True, "worker_pid": pid,
                        "executed": True, "device_verified": True, "model_cache_hit": False,
                        "normalized": True, "cpu_rerun_complete": True,
                    },
                )
            except BaseException:
                if evidence is not None and original_evidence is not None:
                    evidence.clear()
                    evidence.update(original_evidence)
                raise
            return AsrCpuFallbackResult(text=text, worker_pid=pid, notice_id=notice.notice_id)
    except BaseException as exc:
        # A normal exit reaps above.  Every other path that still owns a
        # worker must confirm bounded reaping before surfacing any error.
        if worker is not None:
            cleanup_error: Optional[AsrCpuFallbackError] = None
            try:
                reap = terminate_and_reap(worker, timeout_s=active_budgets.cleanup_s)
            except (WorkerAdmissionBlocked, WorkerSpawnCleanupError) as reap_exc:
                cleanup_error = AsrCpuFallbackError(
                    "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                    stage="cpu_cleanup", reason_code="cleanup_unconfirmed",
                    pid=int(worker.pid), cleanup=True,
                )
                cleanup_error.__cause__ = reap_exc
            except BaseException as reap_exc:
                cleanup_error = AsrCpuFallbackError(
                    "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                    stage="cpu_cleanup", reason_code="cleanup_unconfirmed",
                    pid=int(worker.pid), cleanup=True,
                )
                cleanup_error.__cause__ = reap_exc
            else:
                if not getattr(reap, "complete", False):
                    cleanup_error = AsrCpuFallbackError(
                        "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                        stage="cpu_cleanup", reason_code="cleanup_unconfirmed",
                        pid=int(getattr(reap, "pid", worker.pid)), cleanup=True,
                    )
            worker = None
            if cleanup_error is not None:
                if getattr(exc, "cleanup", None) is not True:
                    cleanup_error.__context__ = exc
                notice.emit(
                    "failed", "cpu_cleanup_failed", "cleanup_unconfirmed",
                    "ROCm GPU 语音识别失败，独立 CPU 进程回收未确认；任务已失败，请先检查残留的 CPU 回退进程",
                    meta={"cleanup_unconfirmed": True, "worker_pid": cleanup_error.pid, "reaped": False,
                          "worker_spawned": spawned, "cleanup_confirmed": False,
                          "outcome": "cleanup_unconfirmed"},
                )
                raise cleanup_error from exc

        if isinstance(exc, WorkerJobUnavailable):
            notice.emit(
                "failed", "cpu_failed", exc.reason_code,
                "ROCm GPU 语音识别失败，独立 CPU 进程未取得 Windows Job 保护；"
                "未留下运行中的回退进程，任务已失败且 GPU 未恢复",
                meta=_job_unavailable_meta(exc),
            )
            raise
        if isinstance(exc, (WorkerAdmissionBlocked, WorkerSpawnCleanupError)):
            notice.emit(
                "failed", "cpu_cleanup_failed", "cleanup_unconfirmed",
                "ROCm GPU 语音识别失败，独立 CPU 进程未能安全启动或清理；任务已失败，请先检查残留进程",
                meta={"cleanup_unconfirmed": True, "reaped": False, "worker_spawned": spawned,
                      "cleanup_confirmed": False, "outcome": "cleanup_unconfirmed"},
            )
            raise
        if type(exc).__name__ == "Cancelled":
            notice.emit(
                "cancelled", "cpu_cancelled", "user_cancelled",
                "ROCm GPU 语音识别失败，独立 CPU 进程重新识别随任务取消；任务未完成",
                meta={"reaped": bool(spawned), "worker_spawned": bool(spawned),
                      "cleanup_confirmed": True, "outcome": "cancelled"},
            )
            raise
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            notice.emit(
                "cancelled", "cpu_cancelled", "task_interrupted",
                "ROCm GPU 语音识别失败，任务在独立 CPU 重新识别完成前中断；任务未完成",
                meta={"reaped": bool(spawned), "worker_spawned": bool(spawned),
                      "cleanup_confirmed": True, "outcome": "interrupted"},
            )
            raise
        if isinstance(exc, AsrCpuFallbackError):
            cleanup = bool(exc.cleanup)
            notice.emit(
                "failed", "cpu_cleanup_failed" if cleanup else "cpu_failed", exc.reason_code,
                ("ROCm GPU 语音识别失败，独立 CPU 进程回收未确认；任务已失败，请先检查残留的 CPU 回退进程"
                 if cleanup else
                 "ROCm GPU 语音识别失败，独立 CPU 进程重新识别未完成；任务已失败，GPU 未恢复"),
                meta={"cleanup_unconfirmed": cleanup, "reaped": bool(spawned and not cleanup),
                      "worker_spawned": bool(spawned), "cleanup_confirmed": not cleanup,
                      "failed_stage": exc.stage, "worker_pid": exc.pid, "outcome": "failed"},
            )
            raise
        wrapped = AsrCpuFallbackError(
            "独立 ASR CPU 重新识别准备或执行失败", stage="cpu_prepare" if not spawned else "cpu_worker",
            reason_code="cpu_prepare_failed" if not spawned else "cpu_unexpected",
        )
        notice.emit(
            "failed", "cpu_failed", wrapped.reason_code,
            "ROCm GPU 语音识别失败，独立 CPU 进程重新识别未能启动或完成；任务已失败，GPU 未恢复",
            meta={"cleanup_unconfirmed": False, "reaped": bool(spawned), "worker_spawned": bool(spawned),
                  "cleanup_confirmed": True, "outcome": "failed"},
        )
        raise wrapped from exc


class _WorkerExited(Exception):
    def __init__(self, returncode: int) -> None:
        super().__init__(f"ASR CPU worker exited with code {returncode}")
        self.returncode = int(returncode)


class _InvalidSessionFrame(ValueError):
    pass


class _IncrementalFrameReader:
    """Consume one framed IPC message without discarding poll-timeout partials.

    The parent deliberately uses short socket timeouts to poll cancellation
    and worker liveness.  A timeout means "no bytes right now", not "restart
    the frame": already consumed length bytes, JSON bytes and payload bytes
    stay in this reader until the absolute deadline or a complete frame.
    Bytes belonging to a following frame stay buffered for the next call.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._header_len: Optional[int] = None
        self._header: Optional[dict[str, Any]] = None
        self._payload_len: Optional[int] = None

    def reset(self) -> None:
        self._buffer.clear()
        self._header_len = None
        self._header = None
        self._payload_len = None

    def feed(self, chunk: bytes) -> None:
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError("ASR CPU session frame chunk must be bytes")
        if chunk:
            self._buffer.extend(chunk)
        # One bound covers the largest legal frame plus a bounded read-ahead.
        # The protocol is strictly request/response, so an unbounded buffer is
        # itself invalid and must not be allowed to grow with a bad peer.
        maximum = _MAX_IPC_HEADER_BYTES + _MAX_AUDIO_SAMPLES * 4 + 4 * _IPC_LENGTH.size + 65536
        if len(self._buffer) > maximum:
            raise _InvalidSessionFrame("ASR CPU session frame exceeds buffer budget")

    def take(self, *, max_payload: int) -> Optional[tuple[dict[str, Any], bytes]]:
        if self._header_len is None:
            if len(self._buffer) < _IPC_LENGTH.size:
                return None
            self._header_len = int(_IPC_LENGTH.unpack(self._buffer[:_IPC_LENGTH.size])[0])
            del self._buffer[:_IPC_LENGTH.size]
            if self._header_len < 2 or self._header_len > _MAX_IPC_HEADER_BYTES:
                raise _InvalidSessionFrame("ASR CPU session header length is invalid")
        if self._header is None:
            if len(self._buffer) < self._header_len:
                return None
            raw_header = bytes(self._buffer[:self._header_len])
            del self._buffer[:self._header_len]
            header = json.loads(raw_header.decode("utf-8"))
            if not isinstance(header, dict):
                raise _InvalidSessionFrame("ASR CPU session header is not an object")
            self._header = header
        if self._payload_len is None:
            if len(self._buffer) < _IPC_LENGTH.size:
                return None
            self._payload_len = int(_IPC_LENGTH.unpack(self._buffer[:_IPC_LENGTH.size])[0])
            del self._buffer[:_IPC_LENGTH.size]
            if self._payload_len < 0 or self._payload_len > max_payload:
                raise _InvalidSessionFrame("ASR CPU session payload length is invalid")
        if len(self._buffer) < self._payload_len:
            return None
        payload = bytes(self._buffer[:self._payload_len])
        del self._buffer[:self._payload_len]
        header = self._header
        self._header_len = None
        self._header = None
        self._payload_len = None
        return header, payload


def _send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    if not isinstance(header, dict) or not isinstance(payload, (bytes, bytearray)):
        raise TypeError("invalid ASR CPU session frame")
    raw = json.dumps(header, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    body = bytes(payload)
    if not raw or len(raw) > _MAX_IPC_HEADER_BYTES:
        raise ValueError("ASR CPU session header exceeds size budget")
    if len(body) > _MAX_AUDIO_SAMPLES * 4:
        raise ValueError("ASR CPU session payload exceeds size budget")
    sock.sendall(_IPC_LENGTH.pack(len(raw)) + raw + _IPC_LENGTH.pack(len(body)) + body)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        try:
            chunk = sock.recv(remaining)
        except socket.timeout:
            # A poll timeout is not EOF and must not discard bytes already
            # consumed from this frame.  Keep waiting with ``remaining``
            # reduced by exactly what has arrived.
            continue
        if not chunk:
            raise EOFError("ASR CPU session socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket, *, max_payload: int) -> tuple[dict[str, Any], bytes]:
    raw_len = _recv_exact(sock, _IPC_LENGTH.size)
    header_len = int(_IPC_LENGTH.unpack(raw_len)[0])
    if header_len < 2 or header_len > _MAX_IPC_HEADER_BYTES:
        raise _InvalidSessionFrame("ASR CPU session header length is invalid")
    header = json.loads(_recv_exact(sock, header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise _InvalidSessionFrame("ASR CPU session header is not an object")
    raw_payload_len = _recv_exact(sock, _IPC_LENGTH.size)
    payload_len = int(_IPC_LENGTH.unpack(raw_payload_len)[0])
    if payload_len < 0 or payload_len > max_payload:
        raise _InvalidSessionFrame("ASR CPU session payload length is invalid")
    payload = _recv_exact(sock, payload_len) if payload_len else b""
    return header, payload


class AsrCpuFallbackSession:
    """Job/model-scoped isolated CPU worker reused by successive ASR slices.

    The heavy model is loaded once inside one fresh GPU-hidden process.  A
    single runtime notice spans the first pending state through one terminal
    state.  Failure, cancellation and unconfirmed cleanup are surfaced
    truthfully; an unconfirmed worker is never retried with a fresh budget.
    """

    def __init__(
        self,
        *,
        preset_name: str,
        budgets: Optional[AsrCpuFallbackBudgets] = None,
        snapshot_path: Optional[str] = None,
        expected_snapshot_fingerprint: Optional[str] = None,
    ) -> None:
        from . import asr

        self._asr = asr
        self.preset = asr.get_preset(preset_name)
        self._budgets = (budgets or default_asr_cpu_fallback_budgets()).validated()
        self.session_id = os.urandom(16).hex()
        self._notice = _NoticePublisher(
            preset=self.preset.name, engine=self.preset.engine,
            primary_reason="rocm_asr_cpu_fallback", stage_hint="gpu_forward",
        )
        self._requested_snapshot_path = snapshot_path
        self._requested_fingerprint = expected_snapshot_fingerprint
        self._pin: Optional[AsrSnapshotPin] = None
        self._worker: Optional[ManagedWorker] = None
        self._worker_pid: Optional[int] = None
        self._ever_started = False
        self._fallback_attempted = False
        self._gpu_failure_confirmed = False
        self._sock: Optional[socket.socket] = None
        self._listener: Optional[socket.socket] = None
        self._frame_reader = _IncrementalFrameReader()
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._log_paths: tuple[Path, ...] = ()
        self._token = ""
        self._closed = False
        self._cleanup_confirmed = True
        self._cleanup_error: Optional[AsrCpuFallbackError] = None
        self._slices_completed = 0
        self._last_cache_hit = False
        self._evidence_refs: list[dict[str, Any]] = []
        self._cpu_route_locked = False
        self._cpu_failure_stage = "gpu_forward"
        self._cpu_failure_type = "AsrGpuError"
        self._last_reap_complete: Optional[bool] = None
        self._last_reap_returncode: Optional[int] = None
        self._last_reap_terminated: Optional[bool] = None

    @property
    def notice_id(self) -> str:
        return self._notice.notice_id

    @property
    def pin(self) -> Optional[AsrSnapshotPin]:
        return self._pin

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def cleanup_confirmed(self) -> bool:
        return bool(self._closed and self._cleanup_confirmed)

    @property
    def gpu_failure_confirmed(self) -> bool:
        return bool(self._gpu_failure_confirmed)

    @property
    def worker_pid(self) -> Optional[int]:
        return self._worker_pid

    @property
    def slices_completed(self) -> int:
        return self._slices_completed

    @property
    def cpu_route_locked(self) -> bool:
        """Whether this session has been selected to consume subsequent slices."""
        return self._cpu_route_locked

    @property
    def cpu_failure_stage(self) -> str:
        return self._cpu_failure_stage

    @property
    def cpu_failure_type(self) -> str:
        return self._cpu_failure_type

    def fail_preparation(
        self, exc: BaseException, *,
        failure_stage: str = "gpu_device_probe",
        failure_type: str = "AsrGpuError",
        gpu_failure_confirmed: bool = True,
    ) -> None:
        """Close a confirmed-GPU-failure session whose pre-spawn setup failed.

        No worker was started, so the terminal notification must not invent a
        PID or claim that a process was reaped.  It keeps this session's one
        notice identity from pending through its single failed terminal.
        """
        if self._closed:
            return
        confirmed = bool(
            gpu_failure_confirmed or self._gpu_failure_confirmed
            or self._ever_started or self._slices_completed > 0
        )
        if not confirmed:
            # A pre-GPU source permission/scan/drift error is not a ROCm
            # failure and does not poison this reusable job-scoped session.
            return
        self._gpu_failure_confirmed = True
        self._fallback_attempted = True
        self._cpu_route_locked = True
        self._cpu_failure_stage = str(failure_stage or "gpu_device_probe")
        self._cpu_failure_type = str(failure_type or "AsrGpuError")
        if self._notice._last is None:
            self._notice.primary_reason = _stage_reason(failure_stage)
            self._notice.stage_hint = str(failure_stage or "gpu_device_probe")
        self._emit_pending_if_needed()
        terminal = self._fail_terminal(exc)
        if terminal is not exc:
            raise terminal

    def _emit_pending_if_needed(self) -> None:
        """Publish the run's pending identity before a confirmed CPU setup attempt."""
        if self._notice._last is None:
            self._notice.emit(
                "pending", self._notice.stage_hint, self._notice.primary_reason,
                "ROCm GPU 语音识别失败，正在准备独立 CPU 进程重新识别",
                meta={"outcome": "fallback_pending"},
            )

    def prepare_before_gpu(
        self,
        *,
        snapshot_path: Optional[str] = None,
        expected_fingerprint: Optional[str] = None,
        failure_stage: str = "gpu_device_probe",
        failure_type: str = "AsrGpuError",
        cancel: Optional[CancelToken] = None,
        deadline: Optional[float] = None,
    ) -> Optional[AsrSnapshotPin]:
        """Pin once before the parent's first ROCm GPU work.

        ``snapshot_path``/``expected_fingerprint`` seed this session from the
        process-wide pin already selected for this GPU attempt.  Explicit pins
        supplied to the session constructor always win; a seeded pin only
        avoids resolving the public snapshot pointer a second time.

        This method alone does not prove that a GPU failure occurred.  A
        missing/unreadable/changed source therefore raises the typed source
        error without publishing a ROCm-failed notice or closing the session.
        Callers that already confirmed a GPU fault still get the historical
        terminal fallback failure.
        """
        if self._closed:
            raise RuntimeError("ASR CPU fallback session is already closed")
        verify_deadline = (
            time.monotonic() + self._budgets.snapshot_verify_s
            if deadline is None else deadline
        )
        confirmed = bool(self._gpu_failure_confirmed or self._ever_started)
        try:
            if self._pin is None:
                if self._requested_snapshot_path is None and self._requested_fingerprint is None:
                    raw = snapshot_path
                    requested_fingerprint = expected_fingerprint
                else:
                    raw = self._requested_snapshot_path
                    requested_fingerprint = self._requested_fingerprint
                if raw is None:
                    raw = self._asr.find_local_snapshot(self.preset.model_id)
                if raw is None:
                    raise _asr_pin_failure(
                        "ASR 模型没有可供独立 CPU 进程使用的本地完整快照",
                        source_unavailable=True,
                    )
                pin = build_snapshot_pin(
                    raw, expected_fingerprint=requested_fingerprint,
                    cancel=cancel, deadline=verify_deadline,
                )
                self._pin = pin
            else:
                verify_snapshot_pin(
                    self._pin, cancel=cancel, deadline=verify_deadline,
                )
                if self._requested_fingerprint is not None and self._pin.fingerprint != self._requested_fingerprint:
                    raise ValueError("ASR model snapshot fingerprint differs from the requested pin")
            return self._pin
        except Cancelled:
            raise
        except _SnapshotHashDeadlineExceeded as exc:
            failure = AsrCpuFallbackError(
                "独立 CPU 回退使用的 ASR 模型快照校验超过预算",
                stage="cpu_snapshot_verify", reason_code="cpu_timeout",
                source_failure=True, gpu_failure_confirmed=confirmed,
            )
            if confirmed:
                self._notice.primary_reason = _stage_reason(failure_stage)
                self._notice.stage_hint = str(failure_stage or "gpu_device_probe")
                self._fallback_attempted = True
                self._gpu_failure_confirmed = True
                terminal = self._fail_terminal(failure)
                if terminal is not failure:
                    raise terminal from exc
            raise failure from exc
        except AsrCpuFallbackError as failure:
            if not confirmed:
                failure.gpu_failure_confirmed = False
                raise
            failure.gpu_failure_confirmed = True
            self._gpu_failure_confirmed = True
            self._fallback_attempted = True
            if self._notice._last is None:
                self._notice.primary_reason = _stage_reason(failure_stage)
                self._notice.stage_hint = str(failure_stage or "gpu_device_probe")
            terminal = self._fail_terminal(failure)
            if terminal is not failure:
                raise terminal
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            if type(exc).__name__ == "Cancelled":
                raise
            failure = _asr_pin_failure(
                "独立 CPU 回退使用的 ASR 模型快照校验失败", exc,
                source_unavailable=_snapshot_error_is_unavailable(exc),
            )
            if not confirmed:
                raise failure from exc
            failure.gpu_failure_confirmed = True
            self._gpu_failure_confirmed = True
            self._fallback_attempted = True
            if self._notice._last is None:
                self._notice.primary_reason = _stage_reason(failure_stage)
                self._notice.stage_hint = str(failure_stage or "gpu_device_probe")
            # No worker necessarily exists yet, but this session's expected
            # pin can no longer be trusted.  Close it with one truthful
            # terminal failure (and reap any worker from an earlier slice).
            terminal = self._fail_terminal(failure)
            if terminal is not failure:
                raise terminal from exc
            raise failure from exc

    def pin_snapshot_for_fallback(
        self,
        *,
        snapshot_path: Optional[str] = None,
        expected_fingerprint: Optional[str] = None,
        cancel: Optional[CancelToken] = None,
        deadline: Optional[float] = None,
        gpu_failure_confirmed: bool = True,
    ) -> AsrSnapshotPin:
        if self._closed:
            raise RuntimeError("ASR CPU fallback session is already closed")
        confirmed = bool(
            gpu_failure_confirmed or self._gpu_failure_confirmed
            or self._ever_started or self._slices_completed > 0
        )
        if confirmed:
            self._gpu_failure_confirmed = True
            self._fallback_attempted = True
        verify_deadline = (
            time.monotonic() + self._budgets.snapshot_verify_s
            if deadline is None else deadline
        )
        try:
            if self._pin is not None:
                verify_snapshot_pin(
                    self._pin, cancel=cancel, deadline=verify_deadline,
                )
                if snapshot_path is not None and Path(snapshot_path).resolve(strict=True) != Path(self._pin.path):
                    raise ValueError("ASR failure snapshot does not match the session snapshot pin")
                if expected_fingerprint is not None and expected_fingerprint != self._pin.fingerprint:
                    raise ValueError("ASR failure snapshot fingerprint does not match the session pin")
                return self._pin
            raw = snapshot_path if snapshot_path is not None else self._requested_snapshot_path
            if raw is None:
                raw = self._asr.find_local_snapshot(self.preset.model_id)
            if raw is None:
                raise _asr_pin_failure(
                    "ASR 模型没有可供独立 CPU 进程使用的本地完整快照",
                        source_unavailable=True,
                    )
            pin = build_snapshot_pin(
                raw, expected_fingerprint=self._requested_fingerprint,
                cancel=cancel, deadline=verify_deadline,
            )
            if expected_fingerprint is not None and pin.fingerprint != expected_fingerprint:
                raise ValueError("ASR failure snapshot fingerprint does not match the resolved pin")
            self._pin = pin
            return pin
        except Cancelled:
            raise
        except _SnapshotHashDeadlineExceeded as exc:
            failure = AsrCpuFallbackError(
                "独立 CPU 回退使用的 ASR 模型快照校验超过预算",
                stage="cpu_snapshot_verify", reason_code="cpu_timeout",
                source_failure=True, gpu_failure_confirmed=confirmed,
            )
            if confirmed:
                self._emit_pending_if_needed()
                terminal = self._fail_terminal(failure)
                if terminal is not failure:
                    raise terminal from exc
            raise failure from exc
        except AsrCpuFallbackError as failure:
            if not confirmed:
                failure.gpu_failure_confirmed = False
                raise
            # The pinned model is no longer usable by this session.  Reap any
            # worker started by an earlier slice and publish the one failed
            # terminal now, before this exception leaves the session boundary.
            failure.gpu_failure_confirmed = True
            self._emit_pending_if_needed()
            terminal = self._fail_terminal(failure)
            if terminal is not failure:
                raise terminal
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            failure = _asr_pin_failure(
                "独立 CPU 回退使用的 ASR 模型快照准备失败", exc,
                source_unavailable=_snapshot_error_is_unavailable(exc),
            )
            if not confirmed:
                raise failure from exc
            failure.gpu_failure_confirmed = True
            self._emit_pending_if_needed()
            terminal = self._fail_terminal(failure)
            if terminal is not failure:
                raise terminal from exc
            raise failure from exc

    def _close_listener(self) -> None:
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

    def _close_socket(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._frame_reader.reset()

    def _cleanup_tempdir(self) -> None:
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except OSError:
                pass
            self._tmpdir = None

    def _finish_resources(self) -> None:
        self._close_socket()
        self._close_listener()
        self._cleanup_tempdir()
        self._log_paths = ()

    def _ensure_logs_within_limit(self) -> None:
        _check_log_limit(self._log_paths, pid=self._worker_pid)

    def _worker_log_detail(self) -> str:
        detail = _diagnostic_log_tail(self._log_paths)
        return f"（{detail}）" if detail else ""

    def _reap_worker(self) -> tuple[bool, int, Optional[BaseException]]:
        worker = self._worker
        if worker is None:
            return self._cleanup_confirmed, int(self._worker_pid or 0), None
        pid = int(worker.pid)
        self._worker = None
        self._last_reap_complete = None
        self._last_reap_returncode = None
        self._last_reap_terminated = None
        try:
            reap = terminate_and_reap(worker, timeout_s=self._budgets.cleanup_s)
        except BaseException as exc:
            return False, int(getattr(exc, "pid", 0) or pid), exc
        complete = bool(getattr(reap, "complete", False))
        returncode = getattr(reap, "returncode", None)
        terminated = getattr(reap, "terminated", None)
        self._last_reap_complete = complete
        self._last_reap_returncode = (
            int(returncode) if type(returncode) is int else None
        )
        self._last_reap_terminated = (
            bool(terminated) if type(terminated) is bool else None
        )
        if not complete:
            return False, int(getattr(reap, "pid", pid) or pid), None
        return True, int(getattr(reap, "pid", pid) or pid), None

    def _recv_until(self, deadline: float, cancel: Optional[CancelToken]) -> dict[str, Any]:
        assert self._sock is not None and self._worker is not None
        while True:
            if cancel is not None:
                cancel.check()
            self._ensure_logs_within_limit()
            buffered = self._frame_reader.take(max_payload=0)
            if buffered is not None:
                frame, payload = buffered
                if payload:
                    raise _InvalidSessionFrame("unexpected payload on ASR CPU session status")
                return frame
            rc = self._worker.proc.poll()
            if rc is not None:
                # An exit and an already-buffered result both outrank the
                # deadline.  Drain bytes the kernel queued before exit without
                # waiting for a new frame from a process that is already gone.
                self._sock.settimeout(0.0)
                while True:
                    try:
                        chunk = self._sock.recv(65536)
                    except (BlockingIOError, socket.timeout):
                        break
                    except OSError:
                        break
                    if not chunk:
                        break
                    self._frame_reader.feed(chunk)
                    buffered = self._frame_reader.take(max_payload=0)
                    if buffered is not None:
                        frame, payload = buffered
                        if payload:
                            raise _InvalidSessionFrame("unexpected payload on ASR CPU session status")
                        return frame
                raise _WorkerExited(int(rc))
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError
            poll = max(0.01, min(self._budgets.poll_s, deadline - now))
            self._sock.settimeout(poll)
            try:
                chunk = self._sock.recv(65536)
            except socket.timeout:
                if rc is not None:
                    raise _WorkerExited(int(rc))
                continue
            except OSError as exc:
                if rc is not None:
                    raise _WorkerExited(int(rc)) from exc
                raise
            if not chunk:
                if rc is not None:
                    raise _WorkerExited(int(rc))
                raise EOFError("ASR CPU session socket closed")
            self._frame_reader.feed(chunk)

    def _ensure_worker(self, pin: AsrSnapshotPin, *, cancel: Optional[CancelToken]) -> ManagedWorker:
        if self._worker is not None:
            return self._worker
        if self._closed:
            raise RuntimeError("ASR CPU fallback session is already closed")
        tmp = tempfile.TemporaryDirectory(prefix="milikara-asr-cpu-session-", ignore_cleanup_errors=True)
        self._tmpdir = tmp
        directory = Path(tmp.name).resolve()
        request_path = directory / "session.json"
        stdout_path = directory / "stdout.log"
        stderr_path = directory / "stderr.log"
        self._log_paths = (stdout_path, stderr_path)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener = listener
        waiting_for_snapshot_verify = False
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            host, port = listener.getsockname()[:2]
            endpoint = f"{host}:{int(port)}"
            self._token = secrets.token_hex(32)
            config = {
                "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": self.session_id,
                "parent_pid": os.getpid(),
                "preset": self.preset.name,
                "engine": self.preset.engine,
                "model_id": self.preset.model_id,
                "output_script": self.preset.output_script,
                "device": "cpu",
                "snapshot": pin.path,
                "manifest": pin.manifest,
                "manifest_digest": pin.fingerprint,
                "snapshot_verify_s": self._budgets.snapshot_verify_s,
            }
            encoded = json.dumps(config, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > _MAX_REQUEST_BYTES:
                raise ValueError("ASR CPU session request exceeds size budget")
            _atomic_json(request_path, config)
            if cancel is not None:
                cancel.check()
            self._notice.emit(
                "pending", self._notice.stage_hint, self._notice.primary_reason,
                "ROCm GPU 语音识别失败，正在启动独立 CPU 进程重新完整识别；任务将自动继续，无需用户操作",
            )
            env = _worker_environment().copy()
            env[ASR_CPU_SESSION_ENDPOINT] = endpoint
            env[ASR_CPU_SESSION_TOKEN] = self._token
            try:
                worker = spawn_worker(
                    [str(_resolve_python()), "-P", "-m", "kara_align.reading.asr_cpu_worker",
                     "--session", str(request_path)],
                    env=env, stdout_path=stdout_path, stderr_path=stderr_path, cwd=str(directory),
                )
            except (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError,
                    AsrCpuFallbackError):
                raise
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)) or type(exc).__name__ == "Cancelled":
                    raise
                raise AsrCpuFallbackError(
                    "无法启动独立 ASR CPU 进程", stage="cpu_setup", reason_code="cpu_spawn_failed",
                ) from exc
            self._worker = worker
            self._worker_pid = int(worker.pid)
            self._ever_started = True
            self._cleanup_confirmed = False
            self._notice.pid = int(worker.pid)
            self._notice.emit(
                "active", "cpu_loading", self._notice.primary_reason,
                "ROCm GPU 语音识别失败，独立 CPU 进程正在加载本地模型并重新完整识别；任务将自动继续，无需用户操作",
                meta={"worker_pid": int(worker.pid)},
            )
            startup_deadline = time.monotonic() + self._budgets.startup_s
            # Accept only the loopback worker which proves the per-launch token.
            while self._sock is None:
                if cancel is not None:
                    cancel.check()
                self._ensure_logs_within_limit()
                now = time.monotonic()
                if now >= startup_deadline:
                    raise TimeoutError
                rc = worker.proc.poll()
                if rc is not None:
                    raise _WorkerExited(int(rc))
                listener.settimeout(max(0.01, min(self._budgets.poll_s, startup_deadline - now)))
                try:
                    conn, address = listener.accept()
                except socket.timeout:
                    continue
                if str(address[0]) != "127.0.0.1":
                    conn.close()
                    continue
                conn.settimeout(self._budgets.poll_s)
                self._sock = conn
                hello = self._recv_until(startup_deadline, cancel)
                if (set(hello) != {"type", "protocol", "token", "worker_pid"}
                        or hello.get("type") != "hello"
                        or hello.get("protocol") != ASR_CPU_SESSION_PROTOCOL
                        or not isinstance(hello.get("token"), str)
                        or not hmac.compare_digest(hello["token"], self._token)
                        or type(hello.get("worker_pid")) is not int
                        or hello["worker_pid"] != int(worker.pid)):
                    self._close_socket()
                    if isinstance(hello, dict) and hello.get("type") == "error":
                        raise _InvalidSessionFrame("ASR CPU session worker failed during setup")
                    continue
                # Startup covers only process admission and the cheap hello
                # handshake.  The full content fingerprint scan gets its own
                # bounded, cancellable phase and never consumes startup_s.
                waiting_for_snapshot_verify = True
                verify_deadline = time.monotonic() + self._budgets.snapshot_verify_s
                ready = self._recv_until(verify_deadline, cancel)
                if isinstance(ready, dict) and ready.get("type") == "error":
                    if (set(ready) != {"type", "protocol", "session_id", "request_id", "worker_pid",
                                       "stage", "reason_code", "cause_type"}
                            or ready.get("protocol") != ASR_CPU_SESSION_PROTOCOL
                            or ready.get("session_id") != self.session_id
                            or ready.get("worker_pid") != int(worker.pid)
                            or not isinstance(ready.get("reason_code"), str)
                            or not ready["reason_code"]):
                        raise _InvalidSessionFrame("ASR CPU session worker returned an invalid setup error")
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程启动时模型快照校验失败",
                        stage="cpu_snapshot_verify", reason_code=ready["reason_code"],
                        pid=int(worker.pid),
                    )
                if (set(ready) != {"type", "protocol", "worker_pid", "manifest_digest"}
                        or ready.get("type") != "ready"
                        or ready.get("protocol") != ASR_CPU_SESSION_PROTOCOL
                        or ready.get("worker_pid") != int(worker.pid)
                        or ready.get("manifest_digest") != pin.fingerprint):
                    raise _InvalidSessionFrame("ASR CPU session ready frame is invalid")
                self._close_listener()
                return worker
        except BaseException as exc:
            if self._worker is None:
                self._close_listener()
                self._finish_resources()
            if isinstance(exc, (WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError,
                                AsrCpuFallbackError,
                                KeyboardInterrupt, SystemExit)) or type(exc).__name__ == "Cancelled":
                raise
            if isinstance(exc, TimeoutError):
                if waiting_for_snapshot_verify:
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程启动时模型快照校验超时",
                        stage="cpu_snapshot_verify", reason_code="cpu_timeout",
                        pid=self._worker_pid,
                    ) from exc
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程启动握手超时", stage="cpu_startup", reason_code="cpu_timeout",
                    pid=self._worker_pid,
                ) from exc
            if isinstance(exc, _WorkerExited):
                if waiting_for_snapshot_verify:
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程在模型快照校验阶段退出",
                        stage="cpu_snapshot_verify", reason_code="cpu_worker_exited",
                        pid=self._worker_pid,
                    ) from exc
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程在启动握手阶段退出", stage="cpu_startup",
                    reason_code="cpu_worker_exited", pid=self._worker_pid,
                ) from exc
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程启动握手无效", stage="cpu_startup",
                reason_code="cpu_session_invalid", pid=self._worker_pid,
            ) from exc

    def _await_slice(
        self, *, request_id: str, audio_samples: int, cancel: Optional[CancelToken],
    ) -> dict[str, Any]:
        assert self._worker is not None and self._sock is not None
        pid = int(self._worker.pid)
        started = time.monotonic()
        overall_deadline = started + self._budgets.total_s
        phase = "loading" if self._slices_completed == 0 else "inferencing"
        phase_started = started
        seen_rank = 0  # 1 = inferencing seen, 2 = validating seen
        phase_budgets = {
            "verifying": self._budgets.snapshot_verify_s,
            "loading": self._budgets.load_s,
            "inferencing": self._budgets.inference_s,
            "validating": self._budgets.commit_s,
        }
        while True:
            now = time.monotonic()
            phase_deadline = phase_started + phase_budgets[phase]
            deadline = min(overall_deadline, phase_deadline)
            try:
                message = self._recv_until(deadline, cancel)
            except TimeoutError as exc:
                now = time.monotonic()
                timeout_phase = "total" if now >= overall_deadline else phase
                raise AsrCpuFallbackError(
                    f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                    stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                ) from exc
            except _WorkerExited as exc:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程未完成本次识别" + self._worker_log_detail(), stage="cpu_worker",
                    reason_code="cpu_worker_exited", pid=pid,
                ) from exc
            except (OSError, EOFError, ValueError, UnicodeError) as exc:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程通信失败或结果帧无效", stage="cpu_validation",
                    reason_code="cpu_result_invalid", pid=pid,
                ) from exc
            received_at = time.monotonic()
            if received_at >= deadline:
                # A complete frame already waiting in the socket buffer, or a
                # worker which has just exited, must not buy a fresh phase or
                # turn a late result into a successful fallback.
                timeout_phase = "total" if received_at >= overall_deadline else phase
                raise AsrCpuFallbackError(
                    f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                    stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                )
            kind = message.get("type")
            if kind == "status":
                if (set(message) != {"type", "protocol", "session_id", "request_id", "worker_pid", "phase"}
                        or message.get("protocol") != ASR_CPU_SESSION_PROTOCOL
                        or message.get("session_id") != self.session_id
                        or message.get("request_id") != request_id
                        or type(message.get("worker_pid")) is not int
                        or message.get("worker_pid") != pid
                        or message.get("phase") not in {"verifying", "inferencing", "validating"}):
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程状态帧未通过校验", stage="cpu_validation",
                        reason_code="cpu_result_invalid", pid=pid,
                    )
                next_phase = str(message["phase"])
                if next_phase == "verifying":
                    # Full content verification is its own phase and may be
                    # reported both before inference and after it (before the
                    # worker commits its result).  Each report starts a fresh
                    # snapshot_verify_s budget, never an unbounded wait.
                    if seen_rank >= 2:
                        continue
                    if phase == "verifying":
                        continue
                    if received_at >= deadline:
                        timeout_phase = "total" if received_at >= overall_deadline else phase
                        raise AsrCpuFallbackError(
                            f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                            stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                        )
                    phase = "verifying"
                    phase_started = received_at
                elif next_phase == "inferencing":
                    if seen_rank >= 1:
                        # Duplicate or stale inference progress cannot reset
                        # either the inference or validation budget.
                        continue
                    seen_rank = 1
                    if phase != "inferencing":
                        if received_at >= deadline:
                            timeout_phase = "total" if received_at >= overall_deadline else phase
                            raise AsrCpuFallbackError(
                                f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                                stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                            )
                        phase = "inferencing"
                        phase_started = received_at
                else:
                    if seen_rank >= 2:
                        continue
                    current_rank = _PHASE_ORDER.get(phase, -1)
                    next_rank = _PHASE_ORDER.get(next_phase, -1)
                    if seen_rank == 0:
                        # Legacy/current workers always emit inferencing first;
                        # retain the strict adjacent-phase check for workers
                        # which do not announce explicit snapshot verifying.
                        if next_rank < current_rank:
                            continue
                        if next_rank != current_rank + 1:
                            raise AsrCpuFallbackError(
                                "独立 ASR CPU 进程跳过阶段或阶段顺序无效", stage="cpu_validation",
                                reason_code="cpu_result_invalid", pid=pid,
                            )
                    if received_at >= deadline:
                        timeout_phase = "total" if received_at >= overall_deadline else phase
                        raise AsrCpuFallbackError(
                            f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                            stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                        )
                    seen_rank = 2
                    phase = next_phase
                    phase_started = received_at
                if phase == "inferencing":
                    self._notice.emit(
                        "active", "cpu_inferencing", self._notice.primary_reason,
                        "ROCm GPU 语音识别失败，正在独立 CPU 进程中使用真实模型完整重新识别；任务将自动继续，无需用户操作",
                    )
                elif phase == "validating":
                    self._notice.emit(
                        "active", "cpu_validating", self._notice.primary_reason,
                        "ROCm GPU 语音识别失败，正在校验独立 CPU 进程的识别结果；任务尚未完成",
                    )
                else:
                    self._notice.emit(
                        "active", "cpu_verifying", self._notice.primary_reason,
                        "ROCm GPU 语音识别失败，正在校验独立 CPU 进程的完整模型快照；任务尚未完成",
                    )
                continue
            if kind == "error":
                if set(message) != {"type", "protocol", "session_id", "request_id", "worker_pid",
                                    "stage", "reason_code", "cause_type"} \
                        or message.get("protocol") != ASR_CPU_SESSION_PROTOCOL \
                        or message.get("session_id") != self.session_id \
                        or message.get("request_id") != request_id \
                        or message.get("worker_pid") != pid:
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程错误帧未通过校验", stage="cpu_validation",
                        reason_code="cpu_result_invalid", pid=pid,
                    )
                fields = [message.get(k) for k in ("stage", "reason_code", "cause_type")]
                if not all(isinstance(v, str) and v and len(v) <= 160 for v in fields):
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程错误帧未通过校验", stage="cpu_validation",
                        reason_code="cpu_result_invalid", pid=pid,
                    )
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程未完成本次识别", stage=str(fields[0]),
                    reason_code=str(fields[1]), pid=pid,
                )
            if kind != "result":
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程返回未知帧", stage="cpu_validation",
                    reason_code="cpu_result_invalid", pid=pid,
                )
            payload = dict(message)
            payload.pop("type", None)
            try:
                validated = _validate_result_payload(
                    payload, request_id=request_id, pid=pid,
                    expected_manifest_digest=self._pin.fingerprint if self._pin else "",
                    expected_samples=audio_samples, expected_preset=self.preset.name,
                    expected_engine=self.preset.engine,
                    expected_model_cache_hit=self._slices_completed > 0,
                )
            except (ValueError, TypeError, UnicodeError) as exc:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 结果未通过校验", stage="cpu_validation",
                    reason_code="cpu_result_invalid", pid=pid,
                ) from exc
            if time.monotonic() >= deadline:
                timeout_phase = "total" if time.monotonic() >= overall_deadline else phase
                raise AsrCpuFallbackError(
                    f"独立 ASR CPU 进程在 {timeout_phase} 阶段超时",
                    stage=f"cpu_{timeout_phase}", reason_code="cpu_timeout", pid=pid,
                )
            return validated

    def transcribe(
        self,
        audio_16k: np.ndarray,
        *,
        lyric_text: str = "",
        failure_stage: str = "gpu_forward",
        failure_type: str = "AsrGpuError",
        evidence: Optional[dict[str, Any]] = None,
        cancel: Optional[CancelToken] = None,
    ) -> AsrCpuFallbackResult:
        """Transcribe one slice on this session's reusable isolated CPU worker."""
        if self._closed:
            if self._cleanup_error is not None:
                raise self._cleanup_error
            raise RuntimeError("ASR CPU fallback session is already closed")
        # transcribe() is the post-GPU-failure fallback API.  A caller only
        # enters it after ROCm failed, so notice/evidence wording is now tied
        # to a real GPU failure rather than merely to a worker/source error.
        self._gpu_failure_confirmed = True
        self._cpu_route_locked = True
        self._cpu_failure_stage = str(failure_stage or "gpu_forward")
        self._cpu_failure_type = str(failure_type or "AsrGpuError")
        if self._notice._last is None:
            self._notice.primary_reason = _stage_reason(failure_stage)
            self._notice.stage_hint = str(failure_stage or "gpu_forward")
        original_evidence: Optional[dict[str, Any]] = None
        try:
            if cancel is not None:
                cancel.check()
            self._fallback_attempted = True
            audio = np.ascontiguousarray(audio_16k, dtype=np.float32)
            if audio.ndim != 1 or audio.size <= 0 or audio.size > _MAX_AUDIO_SAMPLES \
                    or not np.isfinite(audio).all():
                raise AsrCpuFallbackError(
                    "待独立 CPU 重新识别的音频边界无效", stage="cpu_prepare",
                    reason_code="cpu_prepare_failed",
                )
            if not isinstance(lyric_text, str) or len(lyric_text.encode("utf-8")) > _MAX_LYRIC_BYTES:
                raise AsrCpuFallbackError(
                    "歌词参考上下文过大或无效", stage="cpu_prepare",
                    reason_code="cpu_prepare_failed",
                )
            try:
                pin = self.pin_snapshot_for_fallback(
                    cancel=cancel,
                    deadline=time.monotonic() + self._budgets.snapshot_verify_s,
                    gpu_failure_confirmed=True,
                )
            except AsrCpuFallbackError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                raise _asr_pin_failure(
                    "独立 CPU 进程使用的固定 ASR 模型快照校验失败", exc,
                    source_unavailable=_snapshot_error_is_unavailable(exc),
                ) from exc
            self._ensure_worker(pin, cancel=cancel)
            assert self._worker is not None and self._sock is not None
            pid = int(self._worker.pid)
            prior_slices = self._slices_completed
            request_id = os.urandom(16).hex()
            request = {
                "type": "transcribe", "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": self.session_id, "request_id": request_id,
                "manifest_digest": pin.fingerprint, "audio_samples": int(audio.size),
                "lyric_text": lyric_text,
            }
            little_endian = np.ascontiguousarray(audio, dtype="<f4").tobytes()
            if len(little_endian) != audio.size * 4:
                raise AsrCpuFallbackError(
                    "待独立 CPU 重新识别的音频编码无效", stage="cpu_prepare",
                    reason_code="cpu_prepare_failed",
                )
            self._sock.settimeout(min(self._budgets.commit_s, 30.0))
            _send_frame(self._sock, request, little_endian)
            validated = self._await_slice(request_id=request_id, audio_samples=int(audio.size), cancel=cancel)
            if cancel is not None:
                cancel.check()
            cache_hit = bool(validated["model_cache_hit"])
            if cache_hit != (prior_slices > 0):
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 模型复用证据不一致", stage="cpu_validation",
                    reason_code="cpu_result_invalid", pid=pid,
                )
            if evidence is not None:
                original_evidence = dict(evidence)
                evidence.update({
                    "executed": True, "effective_device": "cpu", "attempted_device": "cpu",
                    "device_verified": True, "model_cache_hit": cache_hit,
                    "fallback_used": True,
                    "fallback_from": evidence.get("resolved_device") or evidence.get("requested_device"),
                    "fallback_reason": "AsrGpuError" if failure_type == "AsrGpuError" else str(failure_type or "AsrGpuError"),
                    "fallback_isolated_process": True, "fallback_worker_pid": pid,
                    "fallback_worker_reaped": False, "fallback_worker_reap_pending": True,
                    "fallback_device_verified": True, "fallback_result_normalized": True,
                    "fallback_primary_failure_stage": str(failure_stage or "gpu_forward"),
                    "fallback_notice_id": self.notice_id,
                    "fallback_session_id": self.session_id,
                    "fallback_session_reused": prior_slices > 0,
                    "fallback_model_snapshot": pin.path,
                    "fallback_model_manifest_digest": pin.fingerprint,
                    "fallback_slices_completed": self._slices_completed + 1,
                })
                evidence.pop("failure", None)
                prior_attempts = original_evidence.get("attempts")
                attempts = list(prior_attempts) if isinstance(prior_attempts, list) else []
                attempts.append({
                    "device": "cpu", "verified": True, "executed": True,
                    "model_cache_hit": cache_hit, "isolated_process": True,
                    "worker_pid": pid, "session_id": self.session_id,
                    "session_reused": prior_slices > 0, "outcome": "succeeded",
                })
                evidence["attempts"] = attempts
            # Commit the slice outcome only after the last cancellation gate.
            # A cancellation raised by the evidence update/copy above restores
            # the caller's dict and reaches _fail_terminal as a cancelled job.
            if cancel is not None:
                cancel.check()
            self._slices_completed += 1
            self._last_cache_hit = cache_hit
            if evidence is not None and evidence not in self._evidence_refs:
                self._evidence_refs.append(evidence)
            return AsrCpuFallbackResult(
                text=validated["text"], worker_pid=pid, notice_id=self.notice_id,
                model_cache_hit=cache_hit,
            )
        except BaseException as exc:
            if evidence is not None and original_evidence is not None:
                evidence.clear()
                evidence.update(original_evidence)
            terminal = self._fail_terminal(exc)
            if terminal is exc:
                raise
            raise terminal from exc

    def _sync_evidence(self, *, reaped: bool, cleanup_confirmed: bool, reason: Optional[str] = None) -> None:
        worker_spawned = bool(self._ever_started and self._worker_pid is not None)
        effective_reaped = bool(reaped and worker_spawned)
        for evidence in self._evidence_refs:
            evidence["fallback_worker_spawned"] = worker_spawned
            evidence["fallback_worker_reaped"] = effective_reaped
            evidence["fallback_worker_reap_pending"] = False
            evidence["fallback_cleanup_confirmed"] = bool(cleanup_confirmed)
            evidence["fallback_session_closed"] = True
            if reason is not None:
                evidence["fallback_session_terminal_reason"] = reason
            evidence["fallback_worker_pid"] = self._worker_pid
        self._evidence_refs.clear()

    def _fail_terminal(self, exc: BaseException, *, job_level: bool = False) -> BaseException:
        if self._closed:
            return self._cleanup_error if self._cleanup_error is not None else exc
        if not self._ever_started and not self._fallback_attempted and self._notice._last is None:
            # No GPU fallback was ever attempted on this job (for example the
            # run was cancelled or failed during Stage-1 analysis).  Closing
            # the session must not fabricate a ROCm failure notification.
            self._closed = True
            self._cleanup_confirmed = True
            self._sync_evidence(reaped=True, cleanup_confirmed=True, reason="session_unused")
            self._finish_resources()
            return exc
        cleanup_error: Optional[AsrCpuFallbackError] = None
        cleanup_pid = int(self._worker_pid or getattr(exc, "pid", 0) or 0)
        if self._worker is not None:
            confirmed, cleanup_pid, reap_exc = self._reap_worker()
            self._cleanup_confirmed = confirmed
            if not confirmed:
                cleanup_error = AsrCpuFallbackError(
                    "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                    stage="cpu_cleanup", reason_code="cleanup_unconfirmed",
                    pid=cleanup_pid, cleanup=True,
                )
                cleanup_error.__cause__ = reap_exc
        self._closed = True
        managed_blocked = isinstance(exc, (WorkerAdmissionBlocked, WorkerSpawnCleanupError))
        if managed_blocked:
            self._cleanup_confirmed = False
            self._notice.emit(
                "failed", "cpu_cleanup_failed", "cleanup_unconfirmed",
                "ROCm GPU 语音识别失败，独立 CPU 进程未能安全启动或清理；任务已失败，请先检查残留进程",
                meta={"cleanup_unconfirmed": True, "reaped": False, "outcome": "cleanup_unconfirmed"},
            )
            self._sync_evidence(reaped=False, cleanup_confirmed=False, reason="cleanup_unconfirmed")
            self._finish_resources()
            return exc
        if cleanup_error is not None:
            self._cleanup_error = cleanup_error
            self._notice.emit(
                "failed", "cpu_cleanup_failed", "cleanup_unconfirmed",
                "ROCm GPU 语音识别失败，独立 CPU 进程回收未确认；任务已失败，请先检查残留的 CPU 回退进程",
                meta={"cleanup_unconfirmed": True, "worker_pid": cleanup_error.pid, "reaped": False,
                      "outcome": "cleanup_unconfirmed"},
            )
            self._sync_evidence(reaped=False, cleanup_confirmed=False, reason="cleanup_unconfirmed")
            self._finish_resources()
            return cleanup_error
        if isinstance(exc, WorkerJobUnavailable):
            # The spawn boundary guarantees that create left no process and
            # assign/resume already proved cleanup of the suspended process.
            # This is a failed fallback, not unconfirmed cleanup: keep the
            # original typed error and its exact create/assign/resume stage.
            self._cleanup_confirmed = True
            self._notice.emit(
                "failed", "cpu_failed", exc.reason_code,
                "ROCm GPU 语音识别失败，独立 CPU 进程未取得 Windows Job 保护；"
                "未留下运行中的回退进程，任务已失败且 GPU 未恢复",
                meta=_job_unavailable_meta(exc),
            )
            self._sync_evidence(reaped=True, cleanup_confirmed=True, reason=exc.reason_code)
            self._finish_resources()
            return exc
        cancelled = isinstance(exc, Cancelled) or type(exc).__name__ == "Cancelled"
        interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
        if cancelled or interrupted:
            self._notice.emit(
                "cancelled", "cpu_cancelled", "task_interrupted" if interrupted else "user_cancelled",
                ("ROCm GPU 语音识别失败，任务在独立 CPU 重新识别完成前中断；任务未完成" if interrupted else
                 "ROCm GPU 语音识别失败，独立 CPU 进程重新识别随任务取消；任务未完成"),
                meta={"reaped": True, "outcome": "interrupted" if interrupted else "cancelled"},
            )
            self._sync_evidence(reaped=True, cleanup_confirmed=True,
                                reason="task_interrupted" if interrupted else "user_cancelled")
            self._finish_resources()
            return exc
        if isinstance(exc, AsrCpuFallbackError):
            cleanup = bool(exc.cleanup)
            worker_spawned = bool(self._ever_started and self._worker_pid is not None)
            if cleanup:
                self._cleanup_confirmed = False
                self._cleanup_error = exc
            failed_meta: dict[str, Any] = {
                "worker_spawned": worker_spawned,
                "cleanup_unconfirmed": cleanup,
                "reaped": bool(not cleanup and worker_spawned),
                "cleanup_confirmed": not cleanup,
                "failed_stage": exc.stage, "reason_code": exc.reason_code,
                "outcome": "failed",
            }
            failed_pid = exc.pid or self._worker_pid
            if failed_pid:
                failed_meta["worker_pid"] = int(failed_pid)
            self._notice.emit(
                "failed", "cpu_cleanup_failed" if cleanup else "cpu_failed", exc.reason_code,
                ("ROCm GPU 语音识别失败，独立 CPU 进程回收未确认；任务已失败，请先检查残留的 CPU 回退进程"
                 if cleanup else
                 "ROCm GPU 语音识别失败，独立 CPU 进程重新识别未完成；任务已失败，GPU 未恢复"),
                meta=failed_meta,
            )
            self._sync_evidence(reaped=not cleanup, cleanup_confirmed=not cleanup, reason=exc.reason_code)
            self._finish_resources()
            return exc
        if job_level:
            # A downstream reader/validator failed after CPU ASR already
            # succeeded.  Stop the reusable worker, but preserve the original
            # job exception instead of misreporting it as a CPU inference
            # failure or claiming the job resolved.  Typed CPU preparation
            # failures are handled above even when closed by the job finally.
            self._notice.emit(
                "failed", "cpu_job_failed", "task_failed_after_cpu_fallback",
                "独立 CPU 语音识别进程已停止并确认回收；任务在后续阶段失败，未完成",
                meta={"reaped": True, "outcome": "failed_after_cpu_fallback",
                      "upstream_error_type": type(exc).__name__},
            )
            self._sync_evidence(reaped=True, cleanup_confirmed=True, reason="task_failed_after_cpu_fallback")
            self._finish_resources()
            return exc
        wrapped = AsrCpuFallbackError(
            "独立 ASR CPU 重新识别准备或执行失败",
            stage="cpu_worker" if self._ever_started else "cpu_prepare",
            reason_code="cpu_unexpected" if self._ever_started else "cpu_prepare_failed",
            pid=self._worker_pid,
        )
        self._notice.emit(
            "failed", "cpu_failed", wrapped.reason_code,
            "ROCm GPU 语音识别失败，独立 CPU 进程重新识别未能启动或完成；任务已失败，GPU 未恢复",
            meta={"cleanup_unconfirmed": False, "reaped": True,
                  "failed_stage": wrapped.stage, "outcome": "failed"},
        )
        self._sync_evidence(reaped=True, cleanup_confirmed=True, reason=wrapped.reason_code)
        self._finish_resources()
        return wrapped

    def _shutdown_worker_for_close(
        self, worker: ManagedWorker, *, cancel: Optional[CancelToken],
    ) -> int:
        """ACK the graceful protocol, then wait a bounded time for natural exit.

        Any protocol, timeout, abnormal-exit or cancellation error is returned
        to ``close`` as an exception.  ``close`` then takes the existing
        immediate terminate-and-reap path; successful forced cleanup is a
        failed/cancelled outcome, never a normal shutdown.
        """
        pid = int(worker.pid)
        if cancel is not None:
            cancel.check()
        self._ensure_logs_within_limit()
        sock = self._sock
        if sock is None:
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程缺少可关闭的会话连接", stage="cpu_shutdown",
                reason_code="cpu_session_invalid", pid=pid,
            )
        ack_timeout = min(float(self._budgets.commit_s), 5.0)
        try:
            sock.settimeout(ack_timeout)
            _send_frame(sock, {
                "type": "shutdown", "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": self.session_id,
            })
            reply = self._recv_until(time.monotonic() + ack_timeout, cancel)
        except Cancelled:
            raise
        except TimeoutError as exc:
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程关闭握手超时", stage="cpu_shutdown",
                reason_code="cpu_timeout", pid=pid,
            ) from exc
        except _WorkerExited as exc:
            if type(exc.returncode) is int:
                try:
                    worker.last_returncode = int(exc.returncode)
                except Exception:
                    pass
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程在关闭握手确认前异常退出", stage="cpu_shutdown",
                reason_code="cpu_worker_exited", pid=pid,
            ) from exc
        except (OSError, EOFError, ValueError, UnicodeError) as exc:
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程关闭握手通信失败", stage="cpu_shutdown",
                reason_code="cpu_session_invalid", pid=pid,
            ) from exc
        valid_ack = (
            isinstance(reply, dict)
            and set(reply) == {"type", "protocol", "session_id", "worker_pid"}
            and reply.get("type") == "shutdown_ack"
            and reply.get("protocol") == ASR_CPU_SESSION_PROTOCOL
            and reply.get("session_id") == self.session_id
            and type(reply.get("worker_pid")) is int
            and reply.get("worker_pid") == self._worker_pid
        )
        if not valid_ack:
            raise AsrCpuFallbackError(
                "独立 ASR CPU 进程关闭确认帧未通过校验", stage="cpu_shutdown",
                reason_code="cpu_session_invalid", pid=pid,
            )
        if cancel is not None:
            cancel.check()
        # The ACK proves protocol shutdown only.  Normal completion still
        # requires that the process itself exits with code 0 within a finite
        # grace period, before any forced cleanup is allowed to touch it.
        grace_s = min(float(self._budgets.cleanup_s), 5.0)
        deadline = time.monotonic() + grace_s
        poll_s = max(0.001, min(float(self._budgets.poll_s), 0.05))
        while True:
            if cancel is not None:
                cancel.check()
            try:
                rc = worker.proc.poll()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程关闭时退出状态查询失败", stage="cpu_shutdown",
                    reason_code="cpu_worker_exited", pid=pid,
                ) from exc
            if rc is not None:
                try:
                    rc_int = int(rc)
                except (TypeError, ValueError) as exc:
                    raise AsrCpuFallbackError(
                        "独立 ASR CPU 进程关闭退出码无效", stage="cpu_shutdown",
                        reason_code="cpu_worker_exited", pid=pid,
                    ) from exc
                try:
                    worker.last_returncode = rc_int
                except Exception:
                    pass
                if rc_int != 0:
                    raise AsrCpuFallbackError(
                        f"独立 ASR CPU 进程关闭时异常退出（code={rc_int}）",
                        stage="cpu_shutdown", reason_code="cpu_worker_exited", pid=pid,
                    )
                return rc_int
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程关闭确认后未在时限内自然退出",
                    stage="cpu_shutdown", reason_code="cpu_timeout", pid=pid,
                )
            time.sleep(min(poll_s, remaining))

    def close(
        self, error: Optional[BaseException] = None, *, cancel: Optional[CancelToken] = None,
    ) -> None:
        """Close the job: resolved only after ACK + natural exit 0 + confirmed reap.

        A worker cleanup whose reclamation is unconfirmed always ends as a
        failed cleanup.  Forced termination after a protocol/timeout/abnormal
        exit is likewise a failed or cancelled outcome, never a normal close.
        """
        if self._closed:
            if self._cleanup_error is not None:
                raise self._cleanup_error
            return
        if error is not None:
            terminal = self._fail_terminal(error, job_level=True)
            if terminal is not error:
                raise terminal
            return
        if self._worker is None:
            self._closed = True
            self._cleanup_confirmed = True
            self._sync_evidence(reaped=True, cleanup_confirmed=True, reason="no_worker_started")
            self._finish_resources()
            return
        worker = self._worker
        try:
            rc = self._shutdown_worker_for_close(worker, cancel=cancel)
            if rc != 0:
                raise AsrCpuFallbackError(
                    "独立 ASR CPU 进程关闭退出码非零", stage="cpu_shutdown",
                    reason_code="cpu_worker_exited", pid=int(worker.pid),
                )
            self._ensure_logs_within_limit()
        except BaseException as exc:
            terminal = self._fail_terminal(exc)
            if terminal is not exc:
                raise terminal from exc
            raise
        confirmed, pid, reap_exc = self._reap_worker()
        if not confirmed:
            self._closed = True
            self._cleanup_confirmed = False
            cleanup_error = AsrCpuFallbackError(
                "独立 ASR CPU 进程回收未确认；任务已失败，请先检查残留进程",
                stage="cpu_cleanup", reason_code="cleanup_unconfirmed", pid=pid, cleanup=True,
            )
            cleanup_error.__cause__ = reap_exc
            self._cleanup_error = cleanup_error
            self._notice.emit(
                "failed", "cpu_cleanup_failed", "cleanup_unconfirmed",
                "ROCm GPU 语音识别失败，独立 CPU 进程回收未确认；任务已失败，请先检查残留的 CPU 回退进程",
                meta={"cleanup_unconfirmed": True, "worker_pid": pid, "reaped": False,
                      "outcome": "cleanup_unconfirmed"},
            )
            self._sync_evidence(reaped=False, cleanup_confirmed=False, reason="cleanup_unconfirmed")
            self._finish_resources()
            raise cleanup_error
        self._worker_pid = pid
        self._notice.pid = pid
        self._cleanup_confirmed = True
        completed = self._slices_completed
        # Successful cleanup is not enough: the worker must have accepted the
        # shutdown protocol, exited naturally with code 0, and terminate_and_reap
        # must confirm that exact exit without a forced termination.
        normal_exit = (
            self._last_reap_complete is True
            and self._last_reap_returncode == 0
            and self._last_reap_terminated is False
            and completed > 0
        )
        if not normal_exit:
            if self._last_reap_returncode is not None and self._last_reap_returncode != 0:
                failure = AsrCpuFallbackError(
                    f"独立 ASR CPU 进程关闭回收时退出码非零（code={self._last_reap_returncode}）",
                    stage="cpu_shutdown", reason_code="cpu_worker_exited", pid=pid,
                )
            elif self._last_reap_terminated is True:
                failure = AsrCpuFallbackError(
                    "独立 ASR CPU 进程未正常自然退出，强制清理不作为正常关闭",
                    stage="cpu_shutdown", reason_code="cpu_session_invalid", pid=pid,
                )
            elif completed <= 0:
                failure = AsrCpuFallbackError(
                    "独立 ASR CPU 进程没有已验证切片，不能作为正常回退完成",
                    stage="cpu_validation", reason_code="cpu_result_invalid", pid=pid,
                )
            else:
                failure = AsrCpuFallbackError(
                    "独立 ASR CPU 进程关闭回收证据不完整",
                    stage="cpu_shutdown", reason_code="cpu_session_invalid", pid=pid,
                )
            terminal = self._fail_terminal(failure)
            if terminal is not failure:
                raise terminal from failure
            raise failure
        # Last cancellation boundary before publishing the success terminal.
        if cancel is not None:
            try:
                cancel.check()
            except BaseException as exc:
                terminal = self._fail_terminal(exc)
                if terminal is not exc:
                    raise terminal from exc
                raise
        self._closed = True
        self._notice.emit(
            "resolved", "cpu_completed", self._notice.primary_reason,
            "ROCm GPU 语音识别失败，已在独立 CPU 进程完成识别并确认回收",
            meta={
                "outcome": "fallback_succeeded", "reaped": True, "worker_pid": pid,
                "executed": True, "device_verified": True, "model_cache_hit": self._last_cache_hit,
                "normalized": True, "cpu_rerun_complete": True,
                "slices_completed": completed, "session_id": self.session_id,
                "model_cache_reused": completed > 1, "shutdown_ack": True,
            },
        )
        self._sync_evidence(reaped=True, cleanup_confirmed=True, reason="resolved")
        self._finish_resources()


class LazyAsrCpuFallbackSession:
    """Run-scoped owner that creates a CPU fallback session only when needed.

    A requested device can be ``auto`` on a non-ROCm machine, or a ROCm torch
    can resolve to CPU/MPS.  Constructing this owner is side-effect free: no
    notice identity, snapshot lookup or worker exists until the ASR entry
    point has positively confirmed ROCm GPU execution and calls
    :meth:`get_or_create`.  Closing an unused owner is silent.
    """

    def __init__(
        self,
        *,
        preset_name: str,
        budgets: Optional[AsrCpuFallbackBudgets] = None,
    ) -> None:
        self._preset_name = preset_name
        self._budgets = budgets
        self._lock = threading.Lock()
        self._session: Optional[AsrCpuFallbackSession] = None
        self._closed = False
        self._cpu_route_locked = False

    def get_or_create(self) -> AsrCpuFallbackSession:
        with self._lock:
            if self._closed:
                raise RuntimeError("ASR CPU fallback session scope is already closed")
            if self._session is None:
                self._session = AsrCpuFallbackSession(
                    preset_name=self._preset_name, budgets=self._budgets,
                )
            return self._session

    @property
    def session(self) -> Optional[AsrCpuFallbackSession]:
        return self._session

    @property
    def closed(self) -> bool:
        return bool(self._closed or (self._session is not None and self._session.closed))

    @property
    def cleanup_confirmed(self) -> bool:
        return bool(self._closed and (
            self._session is None or self._session.cleanup_confirmed
        ))

    @property
    def pin(self) -> Optional[AsrSnapshotPin]:
        return self._session.pin if self._session is not None else None

    @property
    def cpu_route_locked(self) -> bool:
        return bool(self._cpu_route_locked or (
            self._session is not None and self._session.cpu_route_locked
        ))

    @property
    def cpu_failure_stage(self) -> str:
        if self._session is not None:
            return self._session.cpu_failure_stage
        return "gpu_forward"

    @property
    def cpu_failure_type(self) -> str:
        if self._session is not None:
            return self._session.cpu_failure_type
        return "AsrGpuError"

    def fail_preparation(
        self, exc: BaseException, *,
        failure_stage: str = "gpu_device_probe",
        failure_type: str = "AsrGpuError",
        gpu_failure_confirmed: bool = True,
    ) -> None:
        if self._session is None and not gpu_failure_confirmed:
            return
        self._cpu_route_locked = True
        self.get_or_create().fail_preparation(
            exc, failure_stage=failure_stage, failure_type=failure_type,
            gpu_failure_confirmed=gpu_failure_confirmed,
        )

    @property
    def notice_id(self) -> str:
        if self._session is None:
            raise RuntimeError("no ASR CPU fallback notice was created")
        return self._session.notice_id

    @property
    def session_id(self) -> Optional[str]:
        return self._session.session_id if self._session is not None else None

    def close(
        self, error: Optional[BaseException] = None, *, cancel: Optional[CancelToken] = None,
    ) -> None:
        with self._lock:
            if self._closed:
                session = self._session
            else:
                session = self._session
                self._closed = True
        if session is None:
            return
        # Delegate even when this scope already observed the inner session's
        # closure so a recorded cleanup failure is still surfaced by close().
        if cancel is None:
            # Keep compatibility with wrappers/monkeypatches using the
            # original close(self, error=None) protocol.
            session.close(error=error)
        else:
            session.close(error=error, cancel=cancel)


def _write_progress(path: Path, request_id: str, pid: int, phase: str, fraction: float) -> None:
    # A progress milestone (notably ``done``) must not be silently dropped.
    # _atomic_json bounds Windows sharing-violation retries; if the bounded
    # retries are exhausted the worker fails instead of advancing without the
    # milestone.  Parent-side readers bind every observation to the worker PID.
    _atomic_json(path, {
        "protocol": ASR_CPU_FALLBACK_PROTOCOL, "request_id": request_id,
        "worker_pid": int(pid), "phase": phase, "fraction": float(fraction),
    })


def _worker_error(path: Path, request_id: str, stage: str, reason_code: str, cause: BaseException) -> None:
    try:
        _atomic_json(path, {
            "protocol": ASR_CPU_FALLBACK_PROTOCOL, "request_id": request_id,
            "worker_pid": int(os.getpid()), "stage": str(stage)[:160],
            "reason_code": str(reason_code)[:160], "cause_type": type(cause).__name__[:160],
        })
    except OSError:
        pass


def _worker_parent_watchdog(parent_pid: int) -> None:
    """Terminate an orphaned CPU-only worker if its supervisor disappears."""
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
        while os.getppid() == parent_pid:
            time.sleep(0.5)
        os._exit(87)

    threading.Thread(target=watch, name="asr-cpu-fallback-parent-watchdog", daemon=True).start()


def _worker_main(request_arg: str) -> int:
    if os.environ.get(ASR_CPU_FALLBACK_ENV) != "1":
        return 90
    phase = "starting"
    reason_code = "cpu_worker_failed"
    request_id = ""
    error_path: Optional[Path] = None
    progress_path: Optional[Path] = None
    try:
        request_path = Path(request_arg)
        root = request_path.resolve(strict=True).parent
        if request_path.resolve() != (root / "request.json").resolve():
            return 91
        error_path = root / "error.json"
        request = json.loads(_read_bounded(request_path, _MAX_REQUEST_BYTES).decode("utf-8"))
        required = {
            "protocol", "request_id", "parent_pid", "preset", "engine", "model_id", "output_script",
            "device", "snapshot", "manifest", "manifest_digest", "audio_sha256", "audio_samples",
            "lyric_text", "snapshot_verify_s",
        }
        if not isinstance(request, dict) or set(request) != required:
            raise ValueError("invalid ASR CPU worker request fields")
        if request["protocol"] != ASR_CPU_FALLBACK_PROTOCOL or not isinstance(request["request_id"], str) \
                or _REQUEST_ID_RE.fullmatch(request["request_id"]) is None:
            raise ValueError("invalid ASR CPU worker request identity")
        request_id = request["request_id"]
        progress_path = root / "progress.json"
        pid = os.getpid()
        verify_budget = request["snapshot_verify_s"]
        if isinstance(verify_budget, bool) or not isinstance(verify_budget, (int, float)) \
                or not math.isfinite(float(verify_budget)) or float(verify_budget) <= 0:
            raise ValueError("invalid ASR worker snapshot verification budget")
        if request["device"] != "cpu":
            raise ValueError("ASR CPU worker only accepts explicit CPU")
        if any(os.environ.get(key) != "" for key in (
            "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
        )):
            raise ValueError("ASR CPU worker GPU visibility was not isolated")
        samples, parent_pid = request["audio_samples"], request["parent_pid"]
        if type(samples) is not int or samples <= 0 or samples > _MAX_AUDIO_SAMPLES:
            raise ValueError("invalid ASR worker audio sample count")
        if type(parent_pid) is not int or parent_pid <= 0:
            raise ValueError("invalid parent pid")
        _worker_parent_watchdog(parent_pid)
        if not all(isinstance(request[k], str) and request[k] for k in
                   ("preset", "engine", "model_id", "output_script", "snapshot", "audio_sha256")):
            raise ValueError("invalid ASR worker string field")
        if not isinstance(request["lyric_text"], str):
            raise ValueError("invalid ASR worker lyric reference")
        if len(request["lyric_text"].encode("utf-8")) > _MAX_LYRIC_BYTES:
            raise ValueError("ASR worker lyric context too large")
        manifest = request["manifest"]
        if not isinstance(manifest, list) or len(manifest) > _MAX_MANIFEST_ENTRIES \
                or _digest_json(manifest) != request["manifest_digest"]:
            raise ValueError("invalid ASR worker model manifest")
        snapshot = Path(request["snapshot"])
        if not snapshot.is_dir() or snapshot.resolve(strict=True) != snapshot:
            raise ValueError("invalid pinned ASR model snapshot")
        # Report the verification phase before touching the full snapshot.
        # The parent budgets this separately from startup and can cancel or
        # time it out without weakening the content fingerprint check.
        phase = "verifying"
        reason_code = "cpu_verify_failed"
        verify_deadline = time.monotonic() + float(verify_budget)
        _write_progress(progress_path, request_id, pid, "verifying", 0.02)
        if _snapshot_manifest(snapshot, deadline=verify_deadline) != manifest:
            raise ValueError("ASR model snapshot changed after preparation")
        _check_snapshot_hash_budget(None, verify_deadline)
        pin = AsrSnapshotPin(
            path=str(snapshot), manifest=manifest,
            fingerprint=request["manifest_digest"],
        )

        audio = _validate_audio_file(root / "audio.npy", sha256=request["audio_sha256"], samples=samples)

        from . import asr
        preset = asr.get_preset(request["preset"])
        if preset.engine != request["engine"] or preset.model_id != request["model_id"] \
                or preset.output_script != request["output_script"]:
            raise ValueError("ASR worker preset contract mismatch")
        asr._bind_worker_local_source_for_cpu_fallback(snapshot)

        def phase_sink(next_phase: str) -> None:
            if next_phase == "inferencing":
                nonlocal phase, reason_code
                phase = "inferencing"
                reason_code = "cpu_forward_failed"
                _write_progress(progress_path, request_id, pid, "inferencing", 0.25)

        # _snapshot_manifest just verified the complete snapshot against
        # the request manifest; avoid immediately re-hashing multi-GB weights.
        phase = "loading"
        reason_code = "cpu_load_failed"
        _write_progress(progress_path, request_id, pid, "loading", 0.05)
        asr._set_asr_worker_phase_sink(phase_sink)
        evidence: dict[str, Any] = {}
        try:
            text = asr.transcribe_slice(
                audio, preset=preset.name, device="cpu",
                lyric_text=request["lyric_text"], evidence_out=evidence,
                snapshot_pin=pin, preprocessed=True,
            )
        finally:
            asr._set_asr_worker_phase_sink(None)
        phase = "revalidating"
        reason_code = "cpu_verify_failed"
        _write_progress(progress_path, request_id, pid, "revalidating", 0.86)
        revalidate_deadline = time.monotonic() + float(verify_budget)
        # Post-load verification binds the actual cache entry and all
        # evidence fields to the pin; the receipt uses this actual value.
        actual_manifest_digest = _validate_worker_source_binding(
            asr, pin, evidence, deadline=revalidate_deadline,
        )
        _check_snapshot_hash_budget(None, revalidate_deadline)
        phase = "validating"
        reason_code = "cpu_result_invalid"
        _write_progress(progress_path, request_id, pid, "validating", 0.92)
        normalized = _normalize_transcript_text(text)
        if normalized != text:
            raise ValueError("ASR worker transcript was not normalized")
        if evidence.get("executed") is not True or evidence.get("effective_device") != "cpu" \
                or evidence.get("device_verified") is not True or evidence.get("fallback_used") is not False \
                or evidence.get("model_cache_hit") is not False:
            raise ValueError("ASR CPU worker evidence did not attest fresh verified CPU execution")
        attempts = evidence.get("attempts")
        if not isinstance(attempts, list) or not attempts or attempts[-1].get("device") != "cpu" \
                or attempts[-1].get("verified") is not True or attempts[-1].get("outcome") != "succeeded" \
                or attempts[-1].get("model_cache_hit") is not False:
            raise ValueError("ASR CPU worker attempt evidence mismatch")
        result = {
            "protocol": ASR_CPU_FALLBACK_PROTOCOL, "request_id": request_id, "worker_pid": pid,
            "preset": preset.name, "engine": preset.engine, "actual_device": "cpu",
            "executed": True, "device_verified": True, "model_cache_hit": False, "normalized": True,
            "audio_samples": samples, "model_manifest_digest": actual_manifest_digest,
            "transcript_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(), "text": normalized,
        }
        _atomic_json(root / "result.json", result)
        _write_progress(progress_path, request_id, pid, "done", 1.0)
        return 0
    except BaseException as exc:
        code = "cpu_worker_cancelled" if type(exc).__name__ == "Cancelled" else reason_code
        if isinstance(exc, _SnapshotHashDeadlineExceeded):
            code = "cpu_timeout"
        elif isinstance(exc, _WorkerSourceFailure):
            code = exc.reason_code
        elif isinstance(exc, AsrCpuFallbackError) and str(getattr(exc, "reason_code", "")):
            code = str(exc.reason_code)
        if error_path is not None and request_id:
            _worker_error(error_path, request_id, phase, code, exc)
        return 1


def _worker_session_result(
    asr_mod: Any, *, evidence: dict[str, Any], request_id: str, pid: int,
    preset: Any, request: dict[str, Any], text: Any, expected_cache_hit: bool,
    pin: AsrSnapshotPin, verify_deadline: Optional[float] = None,
) -> dict[str, Any]:
    normalized = _normalize_transcript_text(text)
    if normalized != text:
        raise ValueError("ASR worker transcript was not normalized")
    # This verifies the complete snapshot again after the forward pass and
    # proves that the actual cache entry and all evidence source fields match
    # the parent's pin.  The returned receipt uses the entry's fingerprint.
    actual_manifest_digest = _validate_worker_source_binding(
        asr_mod, pin, evidence, deadline=verify_deadline,
    )
    if verify_deadline is not None:
        _check_snapshot_hash_budget(None, verify_deadline)
    cache_hit = evidence.get("model_cache_hit")
    if type(cache_hit) is not bool or cache_hit is not expected_cache_hit \
            or evidence.get("executed") is not True or evidence.get("effective_device") != "cpu" \
            or evidence.get("device_verified") is not True or evidence.get("fallback_used") is not False:
        raise ValueError("ASR CPU worker evidence did not attest verified CPU execution/model reuse")
    attempts = evidence.get("attempts")
    if not isinstance(attempts, list) or not attempts or attempts[-1].get("device") != "cpu" \
            or attempts[-1].get("verified") is not True or attempts[-1].get("outcome") != "succeeded" \
            or attempts[-1].get("model_cache_hit") is not expected_cache_hit:
        raise ValueError("ASR CPU worker attempt evidence mismatch")
    samples = int(request["audio_samples"])
    return {
        "protocol": ASR_CPU_FALLBACK_PROTOCOL, "request_id": request_id, "worker_pid": pid,
        "preset": preset.name, "engine": preset.engine, "actual_device": "cpu",
        "executed": True, "device_verified": True, "model_cache_hit": cache_hit, "normalized": True,
        "audio_samples": samples, "model_manifest_digest": actual_manifest_digest,
        "transcript_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(), "text": normalized,
    }


def _worker_session_main(request_arg: str) -> int:
    """Long-lived CPU worker: one model load, many framed slice requests."""
    if os.environ.get(ASR_CPU_FALLBACK_ENV) != "1":
        return 90
    sock: Optional[socket.socket] = None
    session_id = ""
    request_id = ""
    stage = "session_setup"
    reason_code = "session_setup_failed"
    try:
        request_path = Path(request_arg)
        root = request_path.resolve(strict=True).parent
        if request_path.resolve() != (root / "session.json").resolve():
            return 91
        config = json.loads(_read_bounded(request_path, _MAX_REQUEST_BYTES).decode("utf-8"))
        required = {
            "protocol", "session_id", "parent_pid", "preset", "engine", "model_id",
            "output_script", "device", "snapshot", "manifest", "manifest_digest",
            "snapshot_verify_s",
        }
        if not isinstance(config, dict) or set(config) != required:
            raise ValueError("invalid ASR CPU session config fields")
        if config["protocol"] != ASR_CPU_SESSION_PROTOCOL \
                or not isinstance(config["session_id"], str) \
                or _REQUEST_ID_RE.fullmatch(config["session_id"]) is None:
            raise ValueError("invalid ASR CPU session identity")
        session_id = config["session_id"]
        snapshot_verify_s = config["snapshot_verify_s"]
        if isinstance(snapshot_verify_s, bool) or not isinstance(snapshot_verify_s, (int, float)) \
                or not math.isfinite(float(snapshot_verify_s)) or float(snapshot_verify_s) <= 0:
            raise ValueError("invalid ASR CPU session snapshot verification budget")
        snapshot_verify_s = float(snapshot_verify_s)
        if config["device"] != "cpu":
            raise ValueError("ASR CPU session worker only accepts explicit CPU")
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                    "NVIDIA_VISIBLE_DEVICES"):
            if key in os.environ and os.environ[key] != "":
                raise ValueError("ASR CPU session worker GPU visibility was not isolated")
        parent_pid = config["parent_pid"]
        if type(parent_pid) is not int or parent_pid <= 0:
            raise ValueError("invalid parent pid")
        if not all(isinstance(config[k], str) and config[k] for k in
                   ("preset", "engine", "model_id", "output_script", "snapshot", "manifest_digest")):
            raise ValueError("invalid ASR CPU session string field")
        manifest = config["manifest"]
        if not isinstance(manifest, list) or len(manifest) > _MAX_MANIFEST_ENTRIES \
                or _digest_json(manifest) != config["manifest_digest"]:
            raise ValueError("invalid ASR CPU session model manifest")
        snapshot = Path(config["snapshot"])
        if not snapshot.is_dir() or snapshot.resolve(strict=True) != snapshot:
            raise ValueError("invalid pinned ASR CPU session snapshot")
        pin = AsrSnapshotPin(path=str(snapshot), manifest=manifest, fingerprint=config["manifest_digest"])

        endpoint = os.environ.get(ASR_CPU_SESSION_ENDPOINT, "")
        token = os.environ.get(ASR_CPU_SESSION_TOKEN, "")
        match = re.fullmatch(r"127\.0\.0\.1:(\d{1,5})", endpoint)
        if match is None or not 1 <= int(match.group(1)) <= 65535 \
                or re.fullmatch(r"[0-9a-f]{64}", token) is None:
            raise ValueError("invalid ASR CPU session endpoint or token")

        from . import asr
        preset = asr.get_preset(config["preset"])
        if preset.engine != config["engine"] or preset.model_id != config["model_id"] \
                or preset.output_script != config["output_script"]:
            raise ValueError("ASR CPU session preset contract mismatch")
        _worker_parent_watchdog(parent_pid)
        asr._bind_worker_local_source_for_cpu_fallback(snapshot)

        sock = socket.create_connection(("127.0.0.1", int(match.group(1))), timeout=5.0)
        sock.settimeout(None)
        pid = os.getpid()
        _send_frame(sock, {
            "type": "hello", "protocol": ASR_CPU_SESSION_PROTOCOL,
            "token": token, "worker_pid": pid,
        })
        stage, reason_code = "verifying", "cpu_verify_failed"
        verify_deadline = time.monotonic() + snapshot_verify_s
        verify_snapshot_pin(pin, deadline=verify_deadline)
        _check_snapshot_hash_budget(None, verify_deadline)
        _send_frame(sock, {
            "type": "ready", "protocol": ASR_CPU_SESSION_PROTOCOL,
            "worker_pid": pid, "manifest_digest": pin.fingerprint,
        })
        loaded_once = False
        while True:
            message, payload = _recv_frame(sock, max_payload=_MAX_AUDIO_SAMPLES * 4)
            kind = message.get("type")
            if kind == "shutdown":
                if set(message) != {"type", "protocol", "session_id"} \
                        or message.get("protocol") != ASR_CPU_SESSION_PROTOCOL \
                        or message.get("session_id") != session_id:
                    raise ValueError("invalid ASR CPU session shutdown frame")
                _send_frame(sock, {
                    "type": "shutdown_ack", "protocol": ASR_CPU_SESSION_PROTOCOL,
                    "session_id": session_id, "worker_pid": pid,
                })
                return 0
            if kind != "transcribe" or set(message) != {
                "type", "protocol", "session_id", "request_id", "manifest_digest",
                "audio_samples", "lyric_text",
            }:
                raise ValueError("invalid ASR CPU session request frame")
            if message.get("protocol") != ASR_CPU_SESSION_PROTOCOL \
                    or message.get("session_id") != session_id \
                    or not isinstance(message.get("request_id"), str) \
                    or _REQUEST_ID_RE.fullmatch(message["request_id"]) is None:
                raise ValueError("invalid ASR CPU session request identity")
            request_id = message["request_id"]
            stage, reason_code = "request", "cpu_prepare_failed"
            if message.get("manifest_digest") != pin.fingerprint:
                raise ValueError("ASR CPU session snapshot fingerprint mismatch")
            samples = message.get("audio_samples")
            if type(samples) is not int or samples <= 0 or samples > _MAX_AUDIO_SAMPLES:
                raise ValueError("invalid ASR CPU session audio sample count")
            lyric_text = message.get("lyric_text")
            if not isinstance(lyric_text, str) or len(lyric_text.encode("utf-8")) > _MAX_LYRIC_BYTES:
                raise ValueError("invalid ASR CPU session lyric context")
            if len(payload) != samples * 4:
                raise ValueError("ASR CPU session audio payload length mismatch")
            audio = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
            if audio.ndim != 1 or audio.size != samples or not np.isfinite(audio).all():
                raise ValueError("ASR CPU session audio payload is not finite float32")
            stage, reason_code = "verifying", "cpu_verify_failed"
            _send_frame(sock, {
                "type": "status", "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": session_id, "request_id": request_id,
                "worker_pid": pid, "phase": "verifying",
            })
            verify_deadline = time.monotonic() + snapshot_verify_s
            _verify_worker_snapshot_pin(pin, deadline=verify_deadline)
            _check_snapshot_hash_budget(None, verify_deadline)
            stage, reason_code = "loading", "cpu_load_failed"
            evidence: dict[str, Any] = {}
            inferencing_sent = False

            def phase_sink(next_phase: str) -> None:
                nonlocal stage, reason_code, inferencing_sent
                if next_phase == "inferencing" and not inferencing_sent:
                    instage, inreason = "inferencing", "cpu_forward_failed"
                    stage, reason_code = instage, inreason
                    inferencing_sent = True
                    _send_frame(sock, {
                        "type": "status", "protocol": ASR_CPU_SESSION_PROTOCOL,
                        "session_id": session_id, "request_id": request_id,
                        "worker_pid": pid, "phase": "inferencing",
                    })

            asr._set_asr_worker_phase_sink(phase_sink)
            try:
                text = asr.transcribe_slice(
                    audio, preset=preset.name, device="cpu",
                    lyric_text=lyric_text, evidence_out=evidence,
                    snapshot_pin=pin, preprocessed=True,
                )
            finally:
                asr._set_asr_worker_phase_sink(None)
            stage, reason_code = "verifying", "cpu_verify_failed"
            _send_frame(sock, {
                "type": "status", "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": session_id, "request_id": request_id,
                "worker_pid": pid, "phase": "verifying",
            })
            verify_deadline = time.monotonic() + snapshot_verify_s
            result = _worker_session_result(
                asr, evidence=evidence, request_id=request_id, pid=pid, preset=preset,
                request=message, text=text, expected_cache_hit=loaded_once, pin=pin,
                verify_deadline=verify_deadline,
            )
            stage, reason_code = "validating", "cpu_result_invalid"
            _send_frame(sock, {
                "type": "status", "protocol": ASR_CPU_SESSION_PROTOCOL,
                "session_id": session_id, "request_id": request_id,
                "worker_pid": pid, "phase": "validating",
            })
            loaded_once = True
            _send_frame(sock, {"type": "result", **result})
    except BaseException as exc:
        if isinstance(exc, _SnapshotHashDeadlineExceeded):
            reason_code = "cpu_timeout"
        elif isinstance(exc, _WorkerSourceFailure):
            reason_code = exc.reason_code
        elif isinstance(exc, AsrCpuFallbackError) and str(getattr(exc, "reason_code", "")):
            reason_code = str(exc.reason_code)
        if sock is not None:
            try:
                _send_frame(sock, {
                    "type": "error", "protocol": ASR_CPU_SESSION_PROTOCOL,
                    "session_id": session_id, "request_id": request_id,
                    "worker_pid": os.getpid(), "stage": stage[:160],
                    "reason_code": reason_code[:160], "cause_type": type(exc).__name__[:160],
                })
            except BaseException:
                pass
        return 1
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--session":
        raise SystemExit(_worker_session_main(sys.argv[2]))
    if len(sys.argv) != 2:
        raise SystemExit(92)
    raise SystemExit(_worker_main(sys.argv[1]))
