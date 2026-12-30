"""Lifecycle primitives for the one-shot ROCm recovery worker.

On Windows the child is created suspended, assigned to a kill-on-close Job
Object, and only then resumed.  A parent crash therefore cannot leave GPU
work running, and there is no interval in which the child executes outside the
job.  A Windows worker is never launched without that Job: unavailable Job
setup or a failed assign/resume is reported as ``WorkerJobUnavailable`` after
the never-authorized process (if any) has been confirmed cleaned.  POSIX uses
a new session/process group.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import logging
import math
import os
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Optional, Sequence

_log = logging.getLogger(__name__)

_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000
_THREAD_SUSPEND_RESUME = 0x0002
_TH32CS_SNAPTHREAD = 0x00000004
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_EXTENDED_LIMIT = 9
_WORKER_HANDSHAKE_PROTOCOL = "milikara.rocm-worker-identity/1"
_HANDSHAKE_FILE_LIMIT = 4096
_POLL_INTERVAL_S = 0.02
_CLEANUP_SLICE_S = 0.05
_HANDSHAKE_RETRY_DELAY_S = 0.001
_HANDSHAKE_RETRY_MAX_DELAY_S = 0.02
_HANDSHAKE_EXIT_GRACE_S = 0.05
_MAX_MANAGED_LOG_BYTES = 2 * 1024 * 1024


class ReapState(StrEnum):
    """Monotonic cleanup states for one ``ManagedWorker``."""

    RUNNING = "RUNNING"
    TERMINATION_REQUESTED = "TERMINATION_REQUESTED"
    EXIT_CONFIRMED = "EXIT_CONFIRMED"
    CLEANUP_UNCONFIRMED = "CLEANUP_UNCONFIRMED"
    CLEANED = "CLEANED"


_REAP_TRANSITIONS: dict[ReapState, frozenset[ReapState]] = {
    ReapState.RUNNING: frozenset({ReapState.TERMINATION_REQUESTED}),
    ReapState.TERMINATION_REQUESTED: frozenset({
        ReapState.EXIT_CONFIRMED, ReapState.CLEANUP_UNCONFIRMED,
    }),
    ReapState.EXIT_CONFIRMED: frozenset({
        ReapState.CLEANED, ReapState.CLEANUP_UNCONFIRMED,
    }),
    ReapState.CLEANUP_UNCONFIRMED: frozenset({ReapState.CLEANED}),
    ReapState.CLEANED: frozenset(),
}


@dataclass(frozen=True)
class WorkerIdentityHandshake:
    """Identity metadata proved before the worker may execute its target.

    ``execution_pid`` is the PID that owns the worker protocol socket/files.
    ``launcher_pid`` is the direct child returned by ``Popen`` and is only an
    OS wait target.  On Windows with a real Job Object,
    ``job_membership=True`` means ``IsProcessInJob(execution_pid, job)`` was
    observed while that process handle was alive.  ``transport="posix-session"``
    is the non-Windows default; no bootstrap wrapper is installed there.
    """

    protocol: str
    transport: str
    nonce: str
    launcher_pid: int
    execution_pid: int
    verified: bool
    job_membership: Optional[bool] = None
    evidence: str = ""

    @property
    def protocol_pid(self) -> int:
        return self.execution_pid


@dataclass(frozen=True)
class ProcessReapResult:
    """Outcome of a bounded terminate/wait attempt; never silently empty."""

    pid: int
    complete: bool
    returncode: Optional[int]
    terminated: bool = False
    job_used: bool = False
    error: str = ""
    launcher_pid: Optional[int] = None
    execution_pid: Optional[int] = None
    state: ReapState = ReapState.RUNNING
    evidence: tuple[str, ...] = ()
    first_unconfirmed_error: str = ""


@dataclass(frozen=True)
class ManagedProcessResult:
    """Confirmed result of :func:`run_managed_process` (binary captured logs)."""

    args: tuple[str, ...]
    returncode: int
    stdout: bytes
    stderr: bytes
    managed: bool = True
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class WorkerHandshakeTimeoutError(OSError):
    """Transient timeout waiting for the worker identity handshake before target execution."""


_unreaped: dict[int, str] = {}
_unreaped_lock = threading.Lock()
_spawn_gate = threading.RLock()


def unreaped_workers() -> dict[int, str]:
    """Snapshot of worker PIDs whose bounded reap could not be confirmed."""
    with _unreaped_lock:
        return dict(_unreaped)


def _set_unreaped(pid: int, error: Optional[str], *, deadline: Optional[float] = None) -> None:
    _update_unreaped((pid,), error, deadline=deadline)


def _update_unreaped(
    pids: Sequence[int],
    error: Optional[str],
    *,
    deadline: Optional[float] = None,
) -> None:
    keys = tuple(sorted({int(pid) for pid in pids if pid is not None and int(pid) > 0}))
    if not keys:
        return
    # Fast-path clear: if none of the worker's PIDs are registered, clearing
    # never needs _spawn_gate and cannot weaken admission safety.
    if error is None:
        with _unreaped_lock:
            if not any(pid in _unreaped for pid in keys):
                return
    acquired = False
    if deadline is None:
        _spawn_gate.acquire()
        acquired = True
    else:
        remaining = _remaining(deadline)
        acquired = (
            _spawn_gate.acquire(blocking=False)
            if remaining <= 0.0
            else _spawn_gate.acquire(timeout=remaining)
        )
    try:
        with _unreaped_lock:
            for pid in keys:
                if error is None:
                    _unreaped.pop(pid, None)
                else:
                    _unreaped[pid] = error
    finally:
        if acquired:
            _spawn_gate.release()


def _check_unreaped_blocked() -> None:
    blocked = unreaped_workers()
    if blocked:
        raise WorkerAdmissionBlocked(blocked)


class _WindowsJob:
    """A single kill-on-close Windows Job Object."""

    def __init__(self) -> None:
        if os.name != "nt":  # pragma: no cover - platform guard
            raise OSError("Windows Job Object requested on another platform")
        from ctypes import wintypes

        self._w = wintypes
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong), ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong), ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong), ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("TotalUserTime", ctypes.c_longlong),
                ("TotalKernelTime", ctypes.c_longlong),
                ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD),
            ]

        class THREADENTRY32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG), ("dwFlags", wintypes.DWORD),
            ]

        self._ThreadEntry = THREADENTRY32
        self._AccountingInfo = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        k = self._k32
        k.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k.SetInformationJobObject.restype = wintypes.BOOL
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.AssignProcessToJobObject.restype = wintypes.BOOL
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.TerminateJobObject.restype = wintypes.BOOL
        k.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        k.QueryInformationJobObject.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        k.Thread32First.restype = wintypes.BOOL
        k.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        k.Thread32Next.restype = wintypes.BOOL
        k.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenThread.restype = wintypes.HANDLE
        k.ResumeThread.argtypes = [wintypes.HANDLE]
        k.ResumeThread.restype = wintypes.DWORD

        handle = k.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.handle = handle
        # Once CloseHandle fails the OS handle is no longer ours to use.  Keep
        # the failure sticky: a later terminate/query/close must not become a
        # silent no-op and let the supervisor report a confirmed cleanup.
        self._close_error: Optional[OSError] = None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(handle, _JOB_EXTENDED_LIMIT, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            k.CloseHandle(handle)
            self.handle = None
            raise ctypes.WinError(error)

    def assign(self, proc: subprocess.Popen[Any]) -> None:
        if not self.handle:
            raise self._close_error or OSError("Job 句柄已关闭")
        if not self._k32.AssignProcessToJobObject(self.handle, int(proc._handle)):  # type: ignore[attr-defined]
            raise ctypes.WinError(ctypes.get_last_error())

    def resume_suspended(self, pid: int) -> None:
        """Resume the primary thread(s) of a just-created suspended process."""
        k = self._k32
        snapshot = None
        last_err = 0
        for attempt in range(8):
            snapshot = k.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
            if snapshot and snapshot != _INVALID_HANDLE_VALUE:
                break
            last_err = ctypes.get_last_error()
            if last_err != 24:  # ERROR_BAD_LENGTH
                raise ctypes.WinError(last_err)
            time.sleep(min(0.02, 0.005 * (attempt + 1)))
        if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
            raise ctypes.WinError(last_err or 24)
        resumed = 0
        open_errors: list[int] = []
        try:
            entry = self._ThreadEntry()
            entry.dwSize = ctypes.sizeof(self._ThreadEntry)
            ok = k.Thread32First(snapshot, ctypes.byref(entry))
            if not ok:
                err = ctypes.get_last_error()
                if err not in (0, 18):  # ERROR_SUCCESS / ERROR_NO_MORE_FILES
                    raise ctypes.WinError(err)
            while ok:
                if int(entry.th32OwnerProcessID) == int(pid):
                    thread = k.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                    if thread:
                        try:
                            if k.ResumeThread(thread) == 0xFFFFFFFF:
                                raise ctypes.WinError(ctypes.get_last_error())
                            resumed += 1
                        finally:
                            k.CloseHandle(thread)
                    else:
                        open_errors.append(ctypes.get_last_error())
                ok = k.Thread32Next(snapshot, ctypes.byref(entry))
                if not ok:
                    err = ctypes.get_last_error()
                    if err not in (0, 18):
                        raise ctypes.WinError(err)
        finally:
            k.CloseHandle(snapshot)
        if resumed == 0:
            if open_errors:
                raise ctypes.WinError(open_errors[0])
            raise OSError(f"未能恢复新建 ROCm 子进程 {pid} 的主线程")

    def terminate(self) -> None:
        if self._close_error is not None:
            raise self._close_error
        if not self.handle:
            raise OSError("Job 句柄已关闭")
        if not self._k32.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def active_processes(self) -> int:
        """Number of processes still associated with this job."""
        if self._close_error is not None:
            raise self._close_error
        if not self.handle:
            raise OSError("Job 句柄已关闭")
        info = self._AccountingInfo()
        returned = self._w.DWORD(0)
        if not self._k32.QueryInformationJobObject(
            self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.ActiveProcesses)

    def close(self) -> None:
        if self._close_error is not None:
            raise self._close_error
        if not self.handle:
            raise OSError("Job 句柄已关闭")
        handle, self.handle = self.handle, None
        if not self._k32.CloseHandle(handle):
            self._close_error = ctypes.WinError(ctypes.get_last_error())
            raise self._close_error

    def __del__(self) -> None:
        try:
            handle = getattr(self, "handle", None)
            k32 = getattr(self, "_k32", None)
            if handle and k32 is not None:
                self.handle = None
                k32.CloseHandle(handle)
        except Exception:
            pass


@dataclass
class ManagedWorker:
    proc: subprocess.Popen[Any]
    job: Optional[_WindowsJob] = None
    job_status: str = "posix-session"
    cleanup_confirmed: bool = False
    launcher_pid: Optional[int] = None
    execution_pid: Optional[int] = None
    handshake: Optional[WorkerIdentityHandshake] = None
    lifecycle_state: ReapState = ReapState.RUNNING
    cleanup_started_at: Optional[float] = None
    cleanup_deadline: Optional[float] = None
    cleanup_attempts: int = 0
    cleanup_evidence: list[str] = field(default_factory=list)
    first_unconfirmed_error: str = ""
    first_unconfirmed_at: Optional[float] = None
    last_cleanup_error: str = ""
    last_returncode: Optional[int] = None
    reap_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.launcher_pid is None:
            self.launcher_pid = int(self.proc.pid) if self.proc is not None else 0
        if self.cleanup_confirmed:
            if self.last_returncode is not None:
                self.lifecycle_state = ReapState.CLEANED
            else:
                self.cleanup_confirmed = False
        if self.lifecycle_state == ReapState.CLEANED and (
            not self.cleanup_confirmed or self.last_returncode is None
        ):
            raise ValueError("CLEANED 状态必须同时具备已确认清理标记与退出码")

    @property
    def pid(self) -> int:
        """Protocol/identity PID; use ``launcher_pid`` for direct OS waits."""
        if self.execution_pid is not None:
            return int(self.execution_pid)
        if self.launcher_pid is not None:
            return int(self.launcher_pid)
        return int(self.proc.pid)

    @property
    def protocol_pid(self) -> int:
        return self.pid

    @property
    def identity_verified(self) -> bool:
        if self.execution_pid is None:
            return False
        return self.handshake is None or self.handshake.verified

    @property
    def job_used(self) -> bool:
        return self.job is not None

    def close_job(self) -> str:
        if self.job is None:
            return ""
        try:
            self.job.close()
            self.job = None
            return ""
        except Exception as exc:
            return f"关闭 Job 句柄失败：{exc}"


class WorkerAdmissionBlocked(RuntimeError):
    """A new worker (including a degraded retry) is refused while reaping is unconfirmed."""

    reason_code = "cleanup_unconfirmed"

    def __init__(self, unreaped: Optional[dict[int, str]] = None) -> None:
        self.unreaped = dict(unreaped_workers() if unreaped is None else unreaped)
        detail = "；".join(f"PID {pid}: {error}" for pid, error in sorted(self.unreaped.items()))
        super().__init__(
            "存在回收未确认的 worker，拒绝启动或降级新的进程："
            + (detail or "未回收登记缺失")
        )


class WorkerSpawnCleanupError(RuntimeError):
    """Spawning failed and its bounded cleanup was not confirmed.

    Callers must surface ``reason_code == "cleanup_unconfirmed"`` rather than
    reporting only the original spawn failure.  ``worker`` is retained (when
    available) so a supervisor can still hold its Job/handles and retry bounded
    reaping against the original deadline; no success is implied.
    """

    reason_code = "cleanup_unconfirmed"

    def __init__(
        self,
        original_error: BaseException,
        *,
        worker: Optional[ManagedWorker] = None,
        reap: Optional[ProcessReapResult] = None,
        cleanup_error: Optional[BaseException] = None,
        unreaped: Optional[dict[int, str]] = None,
        detail: str = "",
    ) -> None:
        self.original_error = original_error
        self.original = original_error
        self.worker = worker
        self.reap = reap
        self.cleanup_error = cleanup_error
        self.unreaped = dict(unreaped_workers() if unreaped is None else unreaped)
        self.pid = (
            reap.pid if reap is not None
            else worker.pid if worker is not None
            else min(self.unreaped, default=0)
        )
        parts = [
            "worker 启动失败且资源清理未确认（cleanup_unconfirmed）："
            f"{type(original_error).__name__}: {original_error}",
        ]
        if detail:
            parts.append(detail)
        if cleanup_error is not None:
            parts.append(f"清理异常 {type(cleanup_error).__name__}: {cleanup_error}")
        if reap is not None and reap.error:
            parts.append(f"回收结果：{reap.error}")
        if self.unreaped:
            parts.append(
                "未回收登记：" + "；".join(
                    f"PID {pid}={error}" for pid, error in sorted(self.unreaped.items())
                )
            )
        self.detail = "；".join(parts)
        super().__init__(self.detail)


class WorkerJobUnavailable(OSError):
    """Windows refused a required kill-on-close Job for a worker start.

    ``stage`` is ``"create"``, ``"assign"`` or ``"resume"``.  At ``create`` no
    process was spawned.  At ``assign``/``resume`` the suspended worker was
    cleaned and its exit proved before this error is raised; neither case
    registers an unreaped worker or permits a jobless retry.
    """

    reason_code = "windows_job_unavailable"

    def __init__(self, detail: str, *, stage: str) -> None:
        self.stage = stage
        super().__init__(detail)


def _remove_handshake_dir(directory: Optional[Path]) -> None:
    if directory is not None:
        shutil.rmtree(directory, ignore_errors=True)


def _is_windows_handshake_conflict(exc: BaseException) -> bool:
    """Windows may briefly deny access while a peer opens/replaces a file."""
    if os.name != "nt" or not isinstance(exc, OSError):
        return False
    return getattr(exc, "winerror", None) in {32, 33} or exc.errno == errno.EACCES


def _backoff_handshake_conflict(
    exc: BaseException, deadline: Optional[float], attempt: int,
) -> bool:
    """Sleep a small, growing slice while inside the handshake deadline."""
    if deadline is None or not _is_windows_handshake_conflict(exc):
        return False
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    delay = min(
        _HANDSHAKE_RETRY_MAX_DELAY_S,
        _HANDSHAKE_RETRY_DELAY_S * (2 ** min(attempt, 5)),
        remaining,
    )
    time.sleep(delay)
    return True


def _write_json_atomic(
    path: Path, payload: dict[str, Any], *, deadline: Optional[float] = None,
) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    attempt = 0
    try:
        while True:
            try:
                with temporary.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                os.replace(temporary, path)
                return
            except OSError as exc:
                if not path.is_dir() and _backoff_handshake_conflict(exc, deadline, attempt):
                    attempt += 1
                    continue
                raise
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _read_json_bounded(path: Path, *, deadline: Optional[float] = None) -> dict[str, Any]:
    attempt = 0
    while True:
        try:
            with path.open("rb") as stream:
                raw = stream.read(_HANDSHAKE_FILE_LIMIT + 1)
            break
        except OSError as exc:
            if not path.is_dir() and _backoff_handshake_conflict(exc, deadline, attempt):
                attempt += 1
                continue
            raise
    if len(raw) > _HANDSHAKE_FILE_LIMIT:
        raise ValueError("握手文件超过大小上限")
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("握手文件不是 JSON 对象")
    return value


def _handshake_nonce(raw: dict[str, Any], nonce: str) -> None:
    if raw.get("protocol") != _WORKER_HANDSHAKE_PROTOCOL:
        raise OSError("worker 身份握手协议不匹配")
    if raw.get("nonce") != nonce:
        raise OSError("worker 身份握手 nonce 不匹配")


def _execution_pid_from_hello(raw: dict[str, Any], nonce: str) -> int:
    _handshake_nonce(raw, nonce)
    candidate = raw.get("execution_pid")
    if type(candidate) is not int or not 0 < candidate <= 0xFFFFFFFF:
        raise OSError("worker 身份握手 execution_pid 无效")
    if candidate == os.getpid():
        raise OSError("worker 身份握手 execution_pid 指向监督进程自身")
    return candidate


def _verify_windows_execution_pid(
    candidate: int,
    launcher_pid: int,
    job: Optional[_WindowsJob],
    *,
    before_ack: Any,
) -> tuple[bool, str]:
    """Prove that ``candidate`` is alive and belongs to this worker tree."""
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.GetProcessId.argtypes = [wintypes.HANDLE]
    k.GetProcessId.restype = wintypes.DWORD
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.IsProcessInJob.argtypes = [
        wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL),
    ]
    k.IsProcessInJob.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL

    handle = k.OpenProcess(0x1000 | 0x00100000, False, candidate)
    if not handle:
        raise OSError(
            f"无法打开执行 PID {candidate}：{ctypes.WinError(ctypes.get_last_error())}"
        )
    try:
        actual_pid = int(k.GetProcessId(handle))
        if actual_pid != candidate:
            raise OSError(
                f"执行 PID 身份不一致：握手声明 {candidate}，内核返回 {actual_pid}"
            )
        if k.WaitForSingleObject(handle, 0) != 0x102:  # WAIT_TIMEOUT
            raise OSError(f"执行 PID {candidate} 在握手验证时已退出")
        if job is not None:
            job_handle = getattr(job, "handle", None)
            if not job_handle:
                raise OSError("本次 Job 句柄已关闭，无法验证执行 PID 归属")
            in_job = wintypes.BOOL(0)
            if not k.IsProcessInJob(handle, job_handle, ctypes.byref(in_job)):
                raise OSError(
                    f"IsProcessInJob({candidate}) 失败："
                    f"{ctypes.WinError(ctypes.get_last_error())}"
                )
            if not in_job.value:
                raise OSError(f"执行 PID {candidate} 不属于本次 Windows Job")
            membership = True
            evidence = (
                f"OpenProcess+GetProcessId({actual_pid})+alive+IsProcessInJob=true"
            )
        else:
            if candidate != launcher_pid:
                table = _windows_process_table()
                if table.get(candidate) != launcher_pid:
                    raise OSError(
                        f"执行 PID {candidate} 的父进程不是 launcher PID {launcher_pid}"
                    )
            membership = False
            evidence = (
                f"OpenProcess+GetProcessId({actual_pid})+alive+parent_pid={launcher_pid}"
            )
        # The last required-liveness observation happens before the ACK is
        # published.  A very short target may finish after publication; from
        # then on the nonce-bound receipt (or the real process result) decides.
        if k.WaitForSingleObject(handle, 0) != 0x102:
            raise OSError(f"执行 PID {candidate} 在发布握手确认前退出")
        before_ack()
        return membership, evidence
    finally:
        k.CloseHandle(handle)


def _await_worker_identity(
    worker: ManagedWorker,
    handshake_dir: Path,
    nonce: str,
    timeout_s: float,
    *,
    job: Optional[_WindowsJob],
) -> WorkerIdentityHandshake:
    hello_path = handshake_dir / "hello.json"
    ack_path = handshake_dir / "ack.json"
    deadline = time.monotonic() + timeout_s
    exit_observed_at: Optional[float] = None
    while True:
        try:
            hello: Optional[dict[str, Any]] = _read_json_bounded(hello_path, deadline=deadline)
        except FileNotFoundError:
            hello = None
        except (OSError, UnicodeError, ValueError) as exc:
            raise OSError(f"worker 身份握手文件无效：{exc}") from exc
        if hello is not None:
            candidate = _execution_pid_from_hello(hello, nonce)
            break
        rc = worker.proc.poll()
        if rc is not None:
            now = time.monotonic()
            if exit_observed_at is None:
                exit_observed_at = now
            if now - exit_observed_at >= _HANDSHAKE_EXIT_GRACE_S:
                raise OSError(
                    f"worker 在执行身份握手前已退出：launcher_pid={worker.launcher_pid} "
                    f"returncode={rc}"
                )
        now = time.monotonic()
        remaining = deadline - now
        if exit_observed_at is not None:
            remaining = min(remaining, exit_observed_at + _HANDSHAKE_EXIT_GRACE_S - now)
        if remaining <= 0:
            if rc is not None:
                raise OSError(
                    f"worker 在执行身份握手前已退出：launcher_pid={worker.launcher_pid} "
                    f"returncode={rc}"
                )
            raise WorkerHandshakeTimeoutError(
                f"worker 身份握手超时：launcher_pid={worker.launcher_pid} "
                f"timeout={timeout_s:g}s"
            )
        time.sleep(min(0.005 if rc is not None else 0.01, remaining))

    def acknowledge() -> None:
        _write_json_atomic(
            ack_path,
            {
                "protocol": _WORKER_HANDSHAKE_PROTOCOL,
                "nonce": nonce,
                "execution_pid": candidate,
                "accepted": True,
            },
            deadline=deadline,
        )

    if os.name == "nt":
        membership, evidence = _verify_windows_execution_pid(
            candidate, int(worker.launcher_pid), job, before_ack=acknowledge,
        )
        transport = "windows-job" if job is not None else "windows-parent"
    else:  # pragma: no cover - handshake is only installed on Windows
        if candidate != worker.launcher_pid:
            raise OSError("POSIX worker execution_pid 必须等于 launcher_pid")
        acknowledge()
        membership, evidence, transport = False, "POSIX execution_pid==launcher_pid", "posix"

    # The ack is not proof of receipt: keep the handshake directory until the
    # worker has validated it and written an explicit, nonce-bound receipt.
    ready_path = handshake_dir / "ready.json"
    exit_observed_at = None
    while True:
        try:
            ready: Optional[dict[str, Any]] = _read_json_bounded(ready_path, deadline=deadline)
        except FileNotFoundError:
            ready = None
        except (OSError, UnicodeError, ValueError) as exc:
            raise OSError(f"worker 握手收据无效：{exc}") from exc
        if ready is not None:
            _handshake_nonce(ready, nonce)
            if ready.get("execution_pid") != candidate:
                raise OSError("worker 握手收据的 execution_pid 与 hello 不一致")
            break
        rc = worker.proc.poll()
        if rc is not None:
            now = time.monotonic()
            if exit_observed_at is None:
                exit_observed_at = now
            if now - exit_observed_at >= _HANDSHAKE_EXIT_GRACE_S:
                raise OSError(
                    f"worker 在确认握手前已退出：execution_pid={candidate} returncode={rc}"
                )
        now = time.monotonic()
        remaining = deadline - now
        if exit_observed_at is not None:
            remaining = min(remaining, exit_observed_at + _HANDSHAKE_EXIT_GRACE_S - now)
        if remaining <= 0:
            if rc is not None:
                raise OSError(
                    f"worker 在确认握手前已退出：execution_pid={candidate} returncode={rc}"
                )
            raise WorkerHandshakeTimeoutError(
                f"worker 未在期限内确认握手收据：execution_pid={candidate} "
                f"timeout={timeout_s:g}s"
            )
        time.sleep(min(0.005 if rc is not None else 0.01, remaining))
    return WorkerIdentityHandshake(
        protocol=_WORKER_HANDSHAKE_PROTOCOL,
        transport=transport,
        nonce=nonce,
        launcher_pid=int(worker.launcher_pid),
        execution_pid=candidate,
        verified=True,
        job_membership=membership,
        evidence=f"{evidence}+ack_receipt",
    )


_BOOTSTRAP_SAFE_FLAGS = frozenset({"-P", "-I", "-u", "-s", "-B", "-E", "-O"})


def _bootstrap_target_args(argv: list[str]) -> list[str]:
    index = 1
    while index < len(argv) and argv[index] in _BOOTSTRAP_SAFE_FLAGS:
        index += 1
    if index >= len(argv):
        raise ValueError("worker 身份握手需要 Python 目标参数（-m、-c 或脚本）")
    first = argv[index]
    if first in {"-m", "-c"} and index + 1 < len(argv):
        return argv[1:]
    if first and not first.startswith("-"):
        return argv[1:]
    raise ValueError(f"worker 身份握手不支持该 Python 启动参数：{first!r}")


def _split_bootstrap_args(argv: list[str]) -> tuple[list[str], list[str]]:
    target_args = _bootstrap_target_args(argv)
    index = 0
    while index < len(target_args) and target_args[index] in _BOOTSTRAP_SAFE_FLAGS:
        index += 1
    return target_args[:index], target_args[index:]


def _normalize_bootstrap_sys_path(entry: Optional[str]) -> None:
    boot_dir = os.path.dirname(os.path.abspath(__file__))
    if sys.path and os.path.normcase(os.path.abspath(sys.path[0])) == os.path.normcase(boot_dir):
        sys.path.pop(0)
    if entry is not None:
        sys.path.insert(0, entry)


def _run_bootstrapped_target(target: list[str]) -> None:
    """Run the original target in this process, so os.getpid() stays verified."""
    safe_path = (
        bool(getattr(sys.flags, "safe_path", 0))
        or bool(getattr(sys.flags, "isolated", 0))
        or (not bool(getattr(sys.flags, "ignore_environment", 0)) and bool(os.environ.get("PYTHONSAFEPATH")))
    )
    while target and target[0] in _BOOTSTRAP_SAFE_FLAGS:
        if target[0] in {"-P", "-I"}:
            safe_path = True
        target = target[1:]
    if not target:
        raise ValueError("bootstrap 缺少 Python 目标参数")
    if target[0] == "-c":
        sys.argv = ["-c", *target[2:]]
        _normalize_bootstrap_sys_path(None if safe_path else os.getcwd())
        main_mod = types.ModuleType("__main__")
        main_mod.__dict__["__builtins__"] = __builtins__
        sys.modules["__main__"] = main_mod
        code = compile(target[1], "<string>", "exec")
        exec(code, main_mod.__dict__, main_mod.__dict__)
    elif target[0] == "-m":
        sys.argv = [target[1], *target[2:]]
        _normalize_bootstrap_sys_path(None if safe_path else os.getcwd())
        runpy.run_module(target[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(target)
        script = os.path.abspath(target[0])
        _normalize_bootstrap_sys_path(None if safe_path else os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")


def _worker_bootstrap_main(argv: list[str]) -> None:
    """Windows-only handshake gateway; executes no target before ack."""
    def fail(message: str) -> None:
        print(f"ROCm worker 身份握手失败：{message}", file=sys.stderr, flush=True)
        raise SystemExit(70)

    if len(argv) < 5 or argv[3] != "--":
        fail("bootstrap 参数不完整")
    directory, nonce, timeout_text = Path(argv[0]), argv[1], argv[2]
    try:
        timeout_s = float(timeout_text)
    except ValueError:
        fail("握手超时参数无效")
        return
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        fail("握手超时参数必须为有限正数")
    hello_path, ack_path = directory / "hello.json", directory / "ack.json"
    deadline = time.monotonic() + timeout_s + 1.0
    try:
        _write_json_atomic(
            hello_path,
            {
                "protocol": _WORKER_HANDSHAKE_PROTOCOL,
                "nonce": nonce,
                "execution_pid": os.getpid(),
                "parent_pid": os.getppid(),
            },
            deadline=deadline,
        )
    except OSError as exc:
        fail(f"无法写入 hello：{exc}")
        return
    while True:
        try:
            ack = _read_json_bounded(ack_path, deadline=deadline)
        except FileNotFoundError:
            ack = None
        except (OSError, UnicodeError, ValueError) as exc:
            fail(f"确认文件无效：{exc}")
            return
        if ack is not None:
            try:
                _handshake_nonce(ack, nonce)
            except OSError as exc:
                fail(str(exc))
                return
            if ack.get("execution_pid") != os.getpid() or ack.get("accepted") is not True:
                fail("确认内容与当前执行 PID 不匹配")
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            fail("等待监督进程确认超时")
        time.sleep(min(0.01, remaining))
    try:
        _write_json_atomic(
            directory / "ready.json",
            {
                "protocol": _WORKER_HANDSHAKE_PROTOCOL,
                "nonce": nonce,
                "execution_pid": os.getpid(),
            },
            deadline=deadline,
        )
    except OSError as exc:
        fail(f"无法写入握手收据：{exc}")
        return
    for path in (hello_path, ack_path):
        try:
            path.unlink()
        except OSError:
            pass
    _run_bootstrapped_target(argv[4:])


def _popen_logged(
    argv: list[str],
    *,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    cwd: Optional[str],
    creationflags: int = 0,
    start_new_session: bool = False,
    spawned: Optional[list[subprocess.Popen[Any]]] = None,
) -> subprocess.Popen[Any]:
    """Popen and publish it to ``spawned`` before closing either log handle.

    If a log context's ``__exit__`` fails after Popen succeeded, the caller
    still owns the process via ``spawned``.  If Popen itself failed, a close
    failure is diagnostic only and must not mask the original exception.
    """
    stack = contextlib.ExitStack()
    proc: Optional[subprocess.Popen[Any]] = None
    try:
        stdout = stack.enter_context(stdout_path.open("wb"))
        stderr = stack.enter_context(stderr_path.open("wb"))
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            env=env, cwd=cwd, creationflags=creationflags,
            start_new_session=start_new_session, close_fds=True,
        )
        if spawned is not None:
            spawned.append(proc)
        stack.close()
        return proc
    except BaseException as exc:
        try:
            stack.close()
        except BaseException as close_exc:
            if close_exc is not exc:
                _log.warning("关闭子进程日志句柄失败：%s", close_exc)
        raise


def _abort_unowned_windows_process(
    proc: subprocess.Popen[Any],
    job: Optional[_WindowsJob],
    cleanup_timeout_s: float,
) -> tuple[Optional[str], Optional[BaseException]]:
    """Boundedly clean a Windows Popen whose ManagedWorker was never built."""
    errors: list[str] = []
    cleanup_exc: Optional[BaseException] = None
    try:
        proc.kill()
    except BaseException as kill_exc:
        cleanup_exc = kill_exc
        errors.append(f"终止未接管进程失败：{type(kill_exc).__name__}: {kill_exc}")
    rc: Optional[int] = None
    try:
        rc = _wait_value(proc, _sanitize_timeout(cleanup_timeout_s))
    except BaseException as wait_exc:
        if cleanup_exc is None:
            cleanup_exc = wait_exc
        errors.append(f"等待未接管进程失败：{type(wait_exc).__name__}: {wait_exc}")
    if rc is None:
        errors.append("创建失败后未在期限内确认 launcher 退出")
    if job is None:
        errors.append("无 Job 的新 worker 可能已运行子进程，不能证明整棵进程树退出")
    return ("；".join(errors) if errors else None), cleanup_exc


def _launch_windows_worker(
    argv: list[str],
    *,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    cwd: Optional[str],
    job: Optional[_WindowsJob],
    job_status: str,
    handshake: bool,
    handshake_timeout_s: float,
    owned: list[ManagedWorker],
    cleanup_timeout_s: float,
) -> tuple[Optional[Path], str]:
    """Start the process and immediately publish its owner to ``owned``.

    On failure after Popen, cleanup and unconfirmed registration happen here
    until an owner is appended.  Once appended, the caller owns failure cleanup.
    """
    handshake_dir: Optional[Path] = None
    nonce = ""
    command = argv
    if handshake:
        interpreter_flags, target_tail = _split_bootstrap_args(argv)
        handshake_dir = Path(tempfile.mkdtemp(
            prefix=".rocm-identity-", dir=str(stdout_path.parent),
        ))
        nonce = os.urandom(16).hex()
        command = [
            argv[0], *interpreter_flags,
            str(Path(__file__).resolve()), "--worker-bootstrap",
            str(handshake_dir), nonce, format(handshake_timeout_s, ".17g"), "--",
            *target_tail,
        ]
    flags = _CREATE_NO_WINDOW | (_CREATE_SUSPENDED if job is not None else 0)
    spawned: list[subprocess.Popen[Any]] = []
    proc: Optional[subprocess.Popen[Any]] = None
    worker: Optional[ManagedWorker] = None
    try:
        proc = _popen_logged(
            command, env=env, stdout_path=stdout_path, stderr_path=stderr_path,
            cwd=cwd, creationflags=flags, spawned=spawned,
        )
        if proc is None and spawned:
            proc = spawned[0]
        if proc is None:
            raise RuntimeError("Popen 成功后未取得子进程句柄")
        worker = ManagedWorker(
            proc, job=job, job_status=job_status, launcher_pid=int(proc.pid),
        )
        owned.append(worker)
        return handshake_dir, nonce
    except BaseException as exc:
        _remove_handshake_dir(handshake_dir)
        if owned:
            raise
        if worker is not None:
            cleanup_error = _spawn_cleanup_error(worker, exc, cleanup_timeout_s)
            if cleanup_error is not None:
                raise cleanup_error from exc
            raise
        raw = proc if proc is not None else (spawned[0] if spawned else None)
        if raw is None:
            raise
        detail, cleanup_exc = _abort_unowned_windows_process(
            raw, job, cleanup_timeout_s,
        )
        if detail is not None:
            _set_unreaped(int(raw.pid), detail)
            raise WorkerSpawnCleanupError(
                exc, cleanup_error=cleanup_exc, unreaped=unreaped_workers(), detail=detail,
            ) from exc
        raise


def _spawn_cleanup_error(
    worker: ManagedWorker,
    original_error: BaseException,
    cleanup_timeout_s: float,
) -> Optional[BaseException]:
    """Attempt bounded cleanup; return a fatal error unless cleanup is proved."""
    try:
        reap = terminate_and_reap(worker, timeout_s=cleanup_timeout_s)
    except BaseException as cleanup_error:
        if isinstance(cleanup_error, (WorkerSpawnCleanupError, WorkerAdmissionBlocked)):
            return cleanup_error
        return WorkerSpawnCleanupError(
            original_error, worker=worker, cleanup_error=cleanup_error,
            unreaped=unreaped_workers(),
        )
    if reap.complete:
        return None
    return WorkerSpawnCleanupError(
        original_error, worker=worker, reap=reap, unreaped=unreaped_workers(),
    )


def _abort_unowned_posix_process(
    proc: subprocess.Popen[Any],
    cleanup_timeout_s: float,
) -> Optional[str]:
    """Boundedly clean a POSIX child whose ManagedWorker was never assigned."""
    pid = int(proc.pid)
    deadline = time.monotonic() + _sanitize_timeout(cleanup_timeout_s)
    errors: list[str] = []
    kill_failed = False
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except BaseException as exc:
        kill_failed = True
        errors.append(f"终止新建进程组失败：{type(exc).__name__}: {exc}")
    rc: Optional[int] = None
    try:
        rc = _wait_value(proc, _remaining(deadline))
    except BaseException as exc:
        errors.append(f"等待新建进程失败：{type(exc).__name__}: {exc}")
    if rc is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        except BaseException as exc:
            if not kill_failed:
                errors.append(f"终止新建进程失败：{type(exc).__name__}: {exc}")
        try:
            rc = _wait_value(proc, _remaining(deadline))
        except BaseException as exc:
            errors.append(f"再次等待新建进程失败：{type(exc).__name__}: {exc}")
    if rc is None:
        errors.append("创建失败后未在期限内确认主进程退出")
    group_error = _wait_posix_group_gone(pid, deadline)
    if group_error:
        errors.append(group_error)
    return "；".join(errors) if errors else None


def _assert_spawn_admitted() -> None:
    pending = unreaped_workers()
    if pending:
        raise WorkerAdmissionBlocked(pending)


def spawn_worker(
    argv: Sequence[str],
    *,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    cwd: Optional[str] = None,
    handshake: bool = True,
    handshake_timeout_s: float = 20.0,
    cleanup_timeout_s: float = 5.0,
    before_launch: Optional[Callable[[], None]] = None,
) -> ManagedWorker:
    """Spawn a worker and establish resource ownership immediately after Popen.

    Windows verifies the real Python execution PID through a short bootstrap
    handshake.  POSIX needs no wrapper: ``execution_pid == launcher_pid``.
    Passing ``handshake=False`` is a legacy escape hatch for callers that do
    not use a venv launcher and deliberately accept the Popen PID as identity.
    """
    args = list(argv)
    if not args:
        raise ValueError("worker argv 不能为空")
    cleanup_timeout = _sanitize_timeout(cleanup_timeout_s)
    if os.name != "nt":
        if before_launch is not None:
            _assert_spawn_admitted()
            before_launch()
        with _spawn_gate:
            if before_launch is None:
                _assert_spawn_admitted()
            else:
                _check_unreaped_blocked()
            spawned: list[subprocess.Popen[Any]] = []
            proc: Optional[subprocess.Popen[Any]] = None
            worker: Optional[ManagedWorker] = None
            try:
                _check_unreaped_blocked()
                proc = _popen_logged(
                    args, env=env, stdout_path=stdout_path, stderr_path=stderr_path,
                    cwd=cwd, start_new_session=True, spawned=spawned,
                )
                if proc is None and spawned:
                    proc = spawned[0]
                if proc is None:
                    raise RuntimeError("Popen 成功后未取得子进程句柄")
                pid = int(proc.pid)
                metadata = WorkerIdentityHandshake(
                    protocol=_WORKER_HANDSHAKE_PROTOCOL,
                    transport="posix-session",
                    nonce="",
                    launcher_pid=pid,
                    execution_pid=pid,
                    verified=True,
                    job_membership=False,
                    evidence="POSIX new session; execution_pid == launcher_pid",
                )
                worker = ManagedWorker(
                    proc, job=None, job_status="posix-process-group",
                    launcher_pid=pid, execution_pid=pid, handshake=metadata,
                )
                _check_unreaped_blocked()
                return worker
            except BaseException as exc:
                if worker is not None:
                    cleanup_error = _spawn_cleanup_error(worker, exc, cleanup_timeout)
                    if cleanup_error is not None:
                        raise cleanup_error from exc
                    raise
                raw = proc if proc is not None else (spawned[0] if spawned else None)
                if raw is not None:
                    detail = _abort_unowned_posix_process(raw, cleanup_timeout)
                    if detail is not None:
                        _set_unreaped(int(raw.pid), detail)
                        raise WorkerSpawnCleanupError(
                            exc, unreaped=unreaped_workers(), detail=detail,
                        ) from exc
                raise

    if handshake:
        try:
            timeout = float(handshake_timeout_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("handshake_timeout_s 必须为有限正数") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("handshake_timeout_s 必须为有限正数")
        _bootstrap_target_args(args)
    else:
        timeout = 0.0
    worker: Optional[ManagedWorker] = None
    handshake_dir: Optional[Path] = None
    nonce = ""
    if before_launch is not None:
        _assert_spawn_admitted()
        before_launch()
    # Admission check, Popen, ownership creation and Job takeover form one
    # serialized boundary with unconfirmed-cleanup registration.
    with _spawn_gate:
        if before_launch is None:
            _assert_spawn_admitted()
        else:
            _check_unreaped_blocked()
        try:
            job = _WindowsJob()
        except OSError as exc:
            raise WorkerJobUnavailable(
                f"Windows Job Object 不可用，拒绝启动 worker：{exc}", stage="create",
            ) from exc
        owned: list[ManagedWorker] = []
        stage = "launch"
        try:
            _check_unreaped_blocked()
            handshake_dir, nonce = _launch_windows_worker(
                args, env=env, stdout_path=stdout_path, stderr_path=stderr_path,
                cwd=cwd, job=job, job_status="windows-job-kill-on-close",
                handshake=handshake, handshake_timeout_s=timeout,
                owned=owned, cleanup_timeout_s=cleanup_timeout,
            )
            worker = owned[0]
            stage = "assign"
            job.assign(worker.proc)
            _check_unreaped_blocked()
            stage = "resume"
            job.resume_suspended(int(worker.launcher_pid))
        except BaseException as exc:
            _remove_handshake_dir(handshake_dir)
            if worker is None and owned:
                worker = owned[0]
            if worker is None:
                # No owner escaped _launch_windows_worker; it already
                # performed bounded raw cleanup/registration when needed.
                try:
                    job.close()
                except BaseException as close_exc:
                    _log.warning("关闭未绑定 worker 的 Job 句柄失败：%s", close_exc)
                raise
            cleanup_error = _spawn_cleanup_error(worker, exc, cleanup_timeout)
            if cleanup_error is not None:
                raise cleanup_error from exc
            if isinstance(exc, (WorkerAdmissionBlocked, WorkerSpawnCleanupError)):
                raise
            if isinstance(exc, OSError) and stage in ("assign", "resume"):
                raise WorkerJobUnavailable(
                    f"Windows Job {stage} 失败，已确认回收未执行目标的 worker：{exc}",
                    stage=stage,
                ) from exc
            raise
    try:
        if handshake:
            assert handshake_dir is not None
            metadata = _await_worker_identity(
                worker, handshake_dir, nonce, timeout, job=worker.job,
            )
            worker.handshake = metadata
            worker.execution_pid = metadata.execution_pid
        _remove_handshake_dir(handshake_dir)
        return worker
    except BaseException as exc:
        _remove_handshake_dir(handshake_dir)
        cleanup_error = _spawn_cleanup_error(worker, exc, cleanup_timeout)
        if cleanup_error is not None:
            raise cleanup_error from exc
        raise


def _wait_bounded(proc: subprocess.Popen[Any], timeout_s: float) -> Optional[int]:
    try:
        return int(proc.wait(timeout=max(0.0, timeout_s)))
    except subprocess.TimeoutExpired:
        return proc.poll()


def _taskkill_tree(pid: int, timeout_s: float = 3.0) -> str:
    """Best-effort Windows tree kill for degraded fallback; returns error text."""
    if timeout_s <= 0:
        return "taskkill 未执行：清理预算已耗尽"
    try:
        result = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=timeout_s, check=False,
        )
        return "" if result.returncode == 0 else f"taskkill 返回 {result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"taskkill 失败：{type(exc).__name__}: {exc}"


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _sanitize_timeout(timeout_s: Any) -> float:
    try:
        budget = float(timeout_s)
    except (TypeError, ValueError):
        return 0.0
    return budget if math.isfinite(budget) and budget > 0 else 0.0


def _windows_process_table() -> dict[int, int]:
    """Snapshot of live Windows ``pid -> parent pid`` pairs via Toolhelp."""
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k.Process32FirstW.restype = wintypes.BOOL
    k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k.Process32NextW.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL

    snapshot = None
    last_err = 0
    for attempt in range(8):
        snapshot = k.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
        if snapshot and snapshot != _INVALID_HANDLE_VALUE:
            break
        last_err = ctypes.get_last_error()
        if last_err != 24:  # ERROR_BAD_LENGTH
            raise ctypes.WinError(last_err)
        time.sleep(min(0.02, 0.005 * (attempt + 1)))
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError(last_err or 24)
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        table: dict[int, int] = {}
        ok = k.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            table[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = k.Process32NextW(snapshot, ctypes.byref(entry))
        last_error = ctypes.get_last_error()
        if not table:
            raise ctypes.WinError(last_error or 18)
        if last_error not in (0, 18):  # ERROR_SUCCESS / ERROR_NO_MORE_FILES
            raise ctypes.WinError(last_error)
        return table
    finally:
        k.CloseHandle(snapshot)


def _windows_descendants(root_pid: int) -> set[int]:
    table = _windows_process_table()
    children: dict[int, list[int]] = {}
    for pid, ppid in table.items():
        if pid > 0 and pid != ppid:
            children.setdefault(ppid, []).append(pid)
    descendants: set[int] = set()
    stack = [root_pid]
    seen = {root_pid}
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in seen:
                seen.add(child)
                descendants.add(child)
                stack.append(child)
    return descendants


def _terminate_windows_pids(pids: Sequence[int], deadline: float) -> str:
    """Terminate and wait for already-enumerated Windows PIDs, opening each
    handle before any termination so exited PIDs cannot be recycled mid-kill."""
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k.TerminateProcess.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL

    handles: list[tuple[int, Any]] = []
    errors: list[str] = []
    try:
        for raw_pid in sorted(set(int(value) for value in pids)):
            if raw_pid <= 0 or raw_pid == os.getpid():
                continue
            handle = k.OpenProcess(0x0001 | 0x00100000, False, raw_pid)  # TERMINATE | SYNCHRONIZE
            if not handle:
                error = ctypes.get_last_error()
                if error != 87:  # ERROR_INVALID_PARAMETER: process already gone
                    errors.append(f"OpenProcess({raw_pid}) 失败：{ctypes.WinError(error)}")
                continue
            handles.append((raw_pid, handle))
        for raw_pid, handle in handles:
            if k.WaitForSingleObject(handle, 0) == 0:
                continue
            if not k.TerminateProcess(handle, 1):
                error = ctypes.get_last_error()
                if k.WaitForSingleObject(handle, 0) != 0:
                    errors.append(f"TerminateProcess({raw_pid}) 失败：{ctypes.WinError(error)}")
        for raw_pid, handle in handles:
            remaining = _remaining(deadline)
            timeout_ms = min(0xFFFFFFFE, max(0, int(remaining * 1000)))
            result = k.WaitForSingleObject(handle, timeout_ms)
            if result == 0xFFFFFFFF:
                errors.append(
                    f"等待进程 {raw_pid} 退出失败：{ctypes.WinError(ctypes.get_last_error())}"
                )
            elif result != 0:
                errors.append(f"进程 {raw_pid} 在清理期限内未退出")
    finally:
        for _, handle in handles:
            k.CloseHandle(handle)
    return "; ".join(errors)


def _drain_windows_tree(root_pid: int, deadline: float) -> str:
    """Kill and confirm all currently discoverable descendants of root_pid."""
    while True:
        try:
            descendants = _windows_descendants(root_pid)
        except Exception as exc:
            return f"枚举 Windows 进程树失败：{type(exc).__name__}: {exc}"
        if not descendants:
            return ""
        error = _terminate_windows_pids(tuple(descendants), deadline)
        if error:
            return error
        remaining = _remaining(deadline)
        if remaining <= 0:
            try:
                if not _windows_descendants(root_pid):
                    return ""
            except Exception as exc:
                return f"枚举 Windows 进程树失败：{type(exc).__name__}: {exc}"
            return "Windows 子进程树在清理期限内未退出"
        time.sleep(min(0.01, remaining))


def _reap_windows_degraded(
    proc: subprocess.Popen[Any], pid: int, rc: Optional[int],
    deadline: float, errors: list[str],
) -> Optional[int]:
    """Clean a degraded (jobless) Windows worker tree even after root exit."""
    if rc is not None:
        try:
            descendants = _windows_descendants(pid)
        except Exception as exc:
            errors.append(f"枚举 Windows 进程树失败：{type(exc).__name__}: {exc}")
            return rc
        if descendants:
            error = _drain_windows_tree(pid, deadline)
            if error:
                errors.append(error)
        return rc

    remaining = _remaining(deadline)
    if remaining <= 0:
        kill_error = "taskkill 未执行：清理预算已耗尽"
    else:
        kill_error = _taskkill_tree(pid, min(remaining, max(0.05, remaining / 2.0)))
    if not kill_error:
        rc = _wait_bounded(proc, _remaining(deadline))
        if rc is None:
            try:
                proc.kill()
            except Exception as exc:
                errors.append(f"终止主进程失败：{type(exc).__name__}: {exc}")
            rc = _wait_bounded(proc, _remaining(deadline))
        error = _drain_windows_tree(pid, deadline)
        if error:
            errors.append(error)
        return rc

    errors.append(kill_error)
    try:
        proc.kill()
    except Exception as exc:
        errors.append(f"终止主进程失败：{type(exc).__name__}: {exc}")
    error = _drain_windows_tree(pid, deadline)
    if error:
        errors.append(error)
    if rc is None:
        rc = _wait_bounded(proc, _remaining(deadline))
    return rc


def _wait_posix_group_gone(pgid: int, deadline: float) -> str:
    last_error = "进程组在清理期限内未退出"
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return ""
        except PermissionError as exc:
            # On macOS (XNU), killpg(pgid, 0) returns EPERM while a zombie group
            # leader has exited but has not yet been reaped. Poll until ESRCH or
            # deadline instead of failing immediately on transient EPERM.
            err_msg = f"确认进程组退出失败：{type(exc).__name__}: {exc}"
            if sys.platform != "darwin":
                return err_msg
            last_error = err_msg
        except Exception as exc:
            return f"确认进程组退出失败：{type(exc).__name__}: {exc}"
        else:
            last_error = "进程组在清理期限内未退出"
        remaining = _remaining(deadline)
        if remaining <= 0:
            return last_error
        time.sleep(min(0.02, remaining))


def _reap_posix_group(
    proc: subprocess.Popen[Any], pgid: int, rc: Optional[int],
    deadline: float, errors: list[str],
) -> Optional[int]:
    kill_failed = False
    kill_perm_error = ""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        kill_failed = True
        msg = f"终止进程组失败：{type(exc).__name__}: {exc}"
        if sys.platform == "darwin":
            kill_perm_error = msg
        else:
            errors.append(msg)
    except Exception as exc:
        kill_failed = True
        errors.append(f"终止进程组失败：{type(exc).__name__}: {exc}")
    if rc is None:
        if kill_failed:
            try:
                proc.kill()
            except Exception as exc:
                errors.append(f"终止主进程失败：{type(exc).__name__}: {exc}")
        rc = _wait_bounded(proc, _remaining(deadline))
        if rc is None:
            try:
                proc.kill()
            except Exception as exc:
                errors.append(f"终止主进程失败：{type(exc).__name__}: {exc}")
            rc = _wait_bounded(proc, _remaining(deadline))
    # Root exit alone is never tree proof.  Always observe the process group,
    # including when a late poll (outside this helper) finds the exit code.
    error = _wait_posix_group_gone(pgid, deadline)
    if error:
        if kill_perm_error:
            errors.append(kill_perm_error)
        errors.append(error)
    elif kill_perm_error and rc is None:
        errors.append(kill_perm_error)
    return rc


def _job_active_count(job: Any) -> Optional[int]:
    query = getattr(job, "active_processes", None)
    if not callable(query):
        return None
    try:
        active = int(query())
    except Exception:
        return None
    return max(0, active) if active >= 0 else None


def _wait_job_empty(query: Any, deadline: float) -> str:
    """Retry a Job accounting query; a raised query is never proof of empty."""
    last_error = "Job 活动进程查询未执行"
    while True:
        try:
            active = int(query())
            if active < 0:
                raise ValueError(f"ActiveProcesses={active}")
        except Exception as exc:
            active = None
            last_error = f"Job 活动进程查询失败，无法确认整棵进程树退出：{type(exc).__name__}: {exc}"
        else:
            if active == 0:
                return ""
            last_error = f"Job 在清理期限内仍有 {active} 个活动进程"
        remaining = _remaining(deadline)
        if remaining <= 0:
            return last_error
        time.sleep(min(0.02, remaining))


def _record_evidence(worker: ManagedWorker, text: str) -> None:
    if worker.cleanup_evidence and worker.cleanup_evidence[-1] == text:
        return
    worker.cleanup_evidence.append(text)
    if len(worker.cleanup_evidence) > 96:
        worker.cleanup_evidence = [
            worker.cleanup_evidence[0], *worker.cleanup_evidence[-80:],
        ]


def _transition_worker(worker: ManagedWorker, new: ReapState, detail: str = "") -> None:
    old = worker.lifecycle_state
    if old == new:
        return
    if new not in _REAP_TRANSITIONS.get(old, frozenset()):
        raise RuntimeError(f"非法清理状态转换：{old.value} -> {new.value}")
    if new in (ReapState.EXIT_CONFIRMED, ReapState.CLEANED) and worker.last_returncode is None:
        raise RuntimeError(f"缺少已确认退出码，不能转换到 {new.value}")
    worker.lifecycle_state = new
    worker.cleanup_confirmed = new == ReapState.CLEANED
    suffix = f"（{detail}）" if detail else ""
    _record_evidence(worker, f"{old.value}->{new.value}{suffix}")


def _worker_pid_keys(worker: ManagedWorker) -> tuple[int, ...]:
    candidates = {worker.launcher_pid, worker.execution_pid}
    if worker.proc is not None:
        candidates.add(int(worker.proc.pid))
    return tuple(sorted(pid for pid in candidates if pid is not None and pid > 0))


def _mark_worker_unreaped(
    worker: ManagedWorker, error: str, *, deadline: Optional[float] = None,
) -> None:
    _update_unreaped(_worker_pid_keys(worker), error, deadline=deadline)


def _clear_worker_unreaped(
    worker: ManagedWorker, *, deadline: Optional[float] = None,
) -> None:
    _update_unreaped(_worker_pid_keys(worker), None, deadline=deadline)


def _append_diagnostic(diagnostics: list[str], message: str) -> None:
    if diagnostics and diagnostics[-1] == message:
        return
    if len(diagnostics) >= 64:
        del diagnostics[1]
    diagnostics.append(message)


def _guarded(
    label: str,
    function: Any,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> tuple[bool, Any]:
    try:
        return True, function()
    except BaseException as exc:
        _append_diagnostic(
            diagnostics, f"{label}：{type(exc).__name__}: {exc}",
        )
        if not isinstance(exc, Exception):
            interrupts.append(exc)
        return False, None


def _wait_value(proc: subprocess.Popen[Any], timeout_s: float) -> Optional[int]:
    try:
        value = proc.wait(timeout=max(0.0, timeout_s))
    except subprocess.TimeoutExpired:
        return None
    return None if value is None else int(value)


def _poll_returncode(
    proc: subprocess.Popen[Any],
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> Optional[int]:
    ok, value = _guarded("查询进程退出码", proc.poll, diagnostics, interrupts)
    if not ok or value is None:
        return None
    return int(value)


def _note_returncode(worker: ManagedWorker, rc: Optional[int]) -> None:
    if rc is None:
        return
    value = int(rc)
    worker.last_returncode = value
    if worker.lifecycle_state == ReapState.TERMINATION_REQUESTED:
        _transition_worker(worker, ReapState.EXIT_CONFIRMED, f"rc={value}")
    elif worker.lifecycle_state == ReapState.CLEANUP_UNCONFIRMED:
        _record_evidence(worker, f"后续证据确认进程退出 rc={value}")


@dataclass
class _CleanupOutcome:
    complete: bool = False
    rc: Optional[int] = None
    terminated: bool = False
    had_job: bool = False
    errors: list[str] = field(default_factory=list)


def _close_verified_job(
    worker: ManagedWorker,
    outcome: _CleanupOutcome,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> None:
    ok, value = _guarded("关闭 Job 句柄", worker.close_job, diagnostics, interrupts)
    if not ok:
        message = f"关闭 Job 句柄失败：{diagnostics[-1]}"
        outcome.errors.append(message)
        _record_evidence(worker, message)
    elif value:
        outcome.errors.append(str(value))
        _record_evidence(worker, str(value))
    else:
        outcome.complete = True
        _record_evidence(worker, "Job 句柄关闭成功，整棵工作进程树已确认清理")


def _cleanup_job_worker(
    worker: ManagedWorker,
    deadline: float,
    retry: bool,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> _CleanupOutcome:
    proc, job = worker.proc, worker.job
    assert job is not None
    rc = worker.last_returncode
    outcome = _CleanupOutcome(rc=rc, terminated=False, had_job=True)
    if rc is None:
        rc = _poll_returncode(proc, diagnostics, interrupts)
        if rc is not None:
            _note_returncode(worker, rc)
    outcome.rc = rc
    probe = callable(getattr(job, "active_processes", None))
    active_known, active, query_error = False, 0, ""

    def query_now() -> None:
        nonlocal active_known, active, query_error
        def read_active() -> int:
            value = int(job.active_processes())
            if value < 0:
                raise ValueError(f"ActiveProcesses={value}")
            return value

        ok, value = _guarded("查询 Job 活动进程", read_active, diagnostics, interrupts)
        if not ok:
            active_known = False
            query_error = diagnostics[-1]
            _record_evidence(worker, "Job 活动进程查询失败，不能作为进程树退出的证据")
            return
        active_known, active, query_error = True, int(value), ""
        _record_evidence(worker, f"Job ActiveProcesses={active}")

    def wait_once(timeout_s: float) -> Optional[int]:
        def wait() -> Optional[int]:
            return _wait_value(proc, timeout_s)

        ok, value = _guarded(f"等待工作进程({timeout_s:g}s)", wait, diagnostics, interrupts)
        return int(value) if ok and value is not None else None

    def tree_proven() -> bool:
        return rc is not None and (not probe or (active_known and active == 0))

    termination_error = ""
    if retry:
        if rc is None:
            reaped = wait_once(0.0)
            if reaped is not None:
                rc = reaped
                _note_returncode(worker, rc)
        if probe:
            query_now()
    else:
        if probe:
            query_now()
            if rc == 0 and active_known and active > 0:
                # On Windows a venv launcher can report rc=0 milliseconds
                # before the real child interpreter finishes CRT teardown.
                # Give ActiveProcesses a short natural drain before forcing
                # TerminateJobObject so a clean shutdown is not mislabelled
                # as forced termination.
                drain_end = min(deadline, time.monotonic() + 0.5)
                while active_known and active > 0 and time.monotonic() < drain_end:
                    time.sleep(min(0.01, max(0.0, drain_end - time.monotonic())))
                    query_now()
        needs_termination = (
            rc is None or not active_known or active > 0
            if probe else rc is None
        )
        if needs_termination:
            outcome.terminated = True
            _record_evidence(worker, "请求终止本次 Windows Job")
            ok, _ = _guarded("终止 Job", job.terminate, diagnostics, interrupts)
            if ok:
                _record_evidence(worker, "TerminateJobObject 已接受")
            else:
                termination_error = diagnostics[-1]
                _record_evidence(worker, f"TerminateJobObject 失败：{termination_error}")
            if rc is None:
                # TerminateJobObject only reaches processes that were actually
                # assigned.  In particular, a failed assignment leaves this
                # suspended child outside the Job; a successful termination
                # call with ActiveProcesses=0 is therefore not enough to
                # release it.  Always terminate the direct child as well.
                killed, _ = _guarded("终止 launcher 主进程", proc.kill, diagnostics, interrupts)
                if killed:
                    suffix = "（TerminateJobObject 已接受）" if ok else ""
                    _record_evidence(
                        worker,
                        f"已 best-effort 终止 launcher{suffix}；仍须 Job/退出状态证明进程树退出",
                    )
                else:
                    _record_evidence(worker, f"终止 launcher 失败：{diagnostics[-1]}")
        if not tree_proven():
            while True:
                if rc is None:
                    remaining = _remaining(deadline)
                    if remaining <= 0:
                        break
                    reaped = wait_once(min(_CLEANUP_SLICE_S, remaining))
                    if reaped is not None:
                        rc = reaped
                        _note_returncode(worker, rc)
                if probe:
                    query_now()
                if tree_proven():
                    break
                remaining = _remaining(deadline)
                if remaining <= 0:
                    break
                if rc is not None:
                    time.sleep(min(_POLL_INTERVAL_S, remaining))

    outcome.rc = rc
    if tree_proven():
        _close_verified_job(worker, outcome, diagnostics, interrupts)
    else:
        if rc is None:
            outcome.errors.append("进程在清理期限内未退出")
        if probe:
            if not active_known:
                outcome.errors.append(
                    "Job 活动进程查询失败，无法确认整棵进程树退出："
                    f"{query_error or '未知错误'}"
                )
            elif active > 0:
                outcome.errors.append(f"Job 在清理期限内仍有 {active} 个活动进程")
        if termination_error:
            outcome.errors.append(termination_error)
        outcome.errors = list(dict.fromkeys(outcome.errors)) or ["Job 回收未确认"]
        _record_evidence(worker, "Job 清理未确认，保留句柄与首次证据：" + "; ".join(outcome.errors))
    return outcome


def _cleanup_posix_worker(
    worker: ManagedWorker,
    deadline: float,
    retry: bool,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> _CleanupOutcome:
    proc = worker.proc
    launcher_pid = int(worker.launcher_pid)
    rc = worker.last_returncode
    outcome = _CleanupOutcome(rc=rc, terminated=False, had_job=False)
    if rc is None:
        rc = _poll_returncode(proc, diagnostics, interrupts)
        if rc is not None:
            _note_returncode(worker, rc)
    errors: list[str] = []
    if retry:
        if rc is None:
            ok, value = _guarded(
                "等待 POSIX 进程(0s)",
                lambda: _wait_value(proc, 0.0),
                diagnostics, interrupts,
            )
            if ok and value is not None:
                rc = int(value)
                _note_returncode(worker, rc)
    else:
        if rc is None:
            outcome.terminated = True
        ok, value = _guarded(
            "回收 POSIX 进程组",
            lambda: _reap_posix_group(proc, launcher_pid, rc, deadline, errors),
            diagnostics, interrupts,
        )
        if ok and value is not None:
            rc = int(value)
            _note_returncode(worker, rc)
        elif not ok:
            errors.append(diagnostics[-1])
        if rc is None:
            polled = _poll_returncode(proc, diagnostics, interrupts)
            if polled is not None:
                rc = polled
                _note_returncode(worker, rc)
    # This probe is unconditional: it must also cover the late-poll path that
    # obtains ``rc`` after _reap_posix_group already returned.  No branch may
    # report complete from the root exit code or a collapsed deadline alone.
    ok, group_error = _guarded(
        "独立确认 POSIX 进程组退出",
        lambda: _wait_posix_group_gone(launcher_pid, deadline),
        diagnostics, interrupts,
    )
    if not ok:
        errors.append(diagnostics[-1])
    elif group_error:
        errors.append(group_error)
    outcome.rc = rc
    if rc is None:
        errors.append("进程在清理期限内未退出")
    if errors:
        outcome.errors = list(dict.fromkeys(errors))
        _record_evidence(worker, "POSIX 清理未确认：" + "; ".join(outcome.errors))
    else:
        outcome.complete = True
        _record_evidence(worker, "POSIX 进程组已确认退出")
    return outcome


def _cleanup_degraded_windows_worker(
    worker: ManagedWorker,
    deadline: float,
    retry: bool,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> _CleanupOutcome:
    proc = worker.proc
    launcher_pid = int(worker.launcher_pid)
    rc = worker.last_returncode
    outcome = _CleanupOutcome(rc=rc, terminated=False, had_job=False)
    if rc is None:
        rc = _poll_returncode(proc, diagnostics, interrupts)
        if rc is not None:
            _note_returncode(worker, rc)
    errors: list[str] = []
    if retry:
        # The original deadline is already exhausted: only observe/reap; no
        # second kill round and never turn degraded cleanup into a success.
        if rc is None:
            ok, value = _guarded(
                "等待降级 Windows 进程(0s)",
                lambda: _wait_value(proc, 0.0),
                diagnostics, interrupts,
            )
            if ok and value is not None:
                rc = int(value)
                _note_returncode(worker, rc)
    else:
        if rc is None:
            outcome.terminated = True
        ok, value = _guarded(
            "Windows 无 Job 降级树回收",
            lambda: _reap_windows_degraded(proc, launcher_pid, rc, deadline, errors),
            diagnostics, interrupts,
        )
        if ok and value is not None:
            rc = int(value)
            _note_returncode(worker, rc)
        elif not ok:
            errors.append(diagnostics[-1])
        if rc is None:
            polled = _poll_returncode(proc, diagnostics, interrupts)
            if polled is not None:
                rc = polled
                _note_returncode(worker, rc)
    outcome.rc = rc
    if rc is None:
        errors.append("进程在清理期限内未退出")
    errors.append(
        "Windows 无 Job 降级路径没有内核级进程树边界，无法证明整棵进程树退出"
    )
    outcome.errors = list(dict.fromkeys(errors))
    _record_evidence(worker, "Windows 降级清理未确认：" + "; ".join(outcome.errors))
    return outcome


def _emergency_cleanup(
    worker: ManagedWorker,
    deadline: float,
    diagnostics: list[str],
    interrupts: list[BaseException],
) -> _CleanupOutcome:
    """Last bounded cleanup pass after an unexpected exception/interrupt."""
    proc, job = worker.proc, worker.job
    rc = worker.last_returncode
    if rc is None:
        rc = _poll_returncode(proc, diagnostics, interrupts)
        if rc is None:
            ok, value = _guarded(
                "紧急等待 launcher(0s)", lambda: _wait_value(proc, 0.0),
                diagnostics, interrupts,
            )
            if ok and value is not None:
                rc = int(value)
        if rc is not None:
            _note_returncode(worker, rc)
    outcome = _CleanupOutcome(rc=rc, terminated=False, had_job=job is not None)
    if job is not None:
        probe = callable(getattr(job, "active_processes", None))

        def read_active_state() -> tuple[bool, int]:
            if not probe:
                return False, 0

            def read_active() -> int:
                return int(job.active_processes())

            ok, value = _guarded(
                "紧急查询 Job 活动进程", read_active, diagnostics, interrupts,
            )
            if ok and value is not None and int(value) >= 0:
                return True, int(value)
            return False, 0

        active_known, active = read_active_state()
        needs_termination = (rc is None or not active_known or active > 0) if probe else (rc is None)
        termination_error = ""
        if needs_termination:
            _record_evidence(worker, "紧急请求终止本次 Windows Job")
            outcome.terminated = True
            term_ok, _ = _guarded("紧急终止 Job", job.terminate, diagnostics, interrupts)
            if term_ok:
                _record_evidence(worker, "紧急 TerminateJobObject 已接受")
            else:
                termination_error = diagnostics[-1] if diagnostics else "紧急 TerminateJobObject 失败"
                _record_evidence(worker, f"紧急 TerminateJobObject 失败：{termination_error}")
            if rc is None:
                _guarded("紧急终止 launcher 进程", proc.kill, diagnostics, interrupts)
            ok, value = _guarded(
                "紧急等待 launcher(0s)", lambda: _wait_value(proc, 0.0),
                diagnostics, interrupts,
            )
            if ok and value is not None:
                rc = int(value)
                _note_returncode(worker, rc)
            active_known, active = read_active_state()
        outcome.rc = rc
        if rc is not None and (not probe or (active_known and active == 0)):
            _close_verified_job(worker, outcome, diagnostics, interrupts)
        else:
            if termination_error:
                outcome.errors.append(termination_error)
            if rc is None:
                outcome.errors.append("进程退出未确认")
            if probe and not active_known:
                outcome.errors.append("Job 活动进程查询失败")
            elif probe and active > 0:
                outcome.errors.append(f"Job 仍有 {active} 个活动进程")
        return outcome

    if os.name == "nt":
        if rc is None:
            outcome.terminated = True
            _guarded("紧急终止 Windows 进程", proc.kill, diagnostics, interrupts)
            ok, value = _guarded(
                "紧急等待降级 Windows 进程(0s)",
                lambda: _wait_value(proc, 0.0), diagnostics, interrupts,
            )
            if ok and value is not None:
                rc = int(value)
                _note_returncode(worker, rc)
        remaining = _remaining(deadline)
        if remaining > 0:
            outcome.terminated = True
            ok, kill_error = _guarded(
                "紧急 taskkill /T",
                lambda: _taskkill_tree(int(worker.launcher_pid), min(remaining, 1.0)),
                diagnostics, interrupts,
            )
            if ok and kill_error:
                outcome.errors.append(str(kill_error))
            remaining = _remaining(deadline)
            if rc is None and remaining > 0:
                ok, value = _guarded(
                    "紧急等待降级 Windows 进程",
                    lambda: _wait_value(proc, min(remaining, 0.5)),
                    diagnostics, interrupts,
                )
                if ok and value is not None:
                    rc = int(value)
                    _note_returncode(worker, rc)
        outcome.rc = rc
        outcome.errors.append(
            "Windows 无 Job 降级路径无法证明整棵进程树退出"
        )
        return outcome

    launcher_pid = int(worker.launcher_pid)

    def send_emergency_sigkill() -> bool:
        try:
            os.killpg(launcher_pid, signal.SIGKILL)
            return True
        except ProcessLookupError:
            return False

    ok, signaled = _guarded("紧急 SIGKILL 进程组", send_emergency_sigkill, diagnostics, interrupts)
    if (not ok) or bool(signaled):
        outcome.terminated = True
    if rc is None:
        outcome.terminated = True
        _guarded("紧急终止 POSIX 主进程", proc.kill, diagnostics, interrupts)
        ok, value = _guarded(
            "紧急等待 POSIX 进程",
            lambda: _wait_value(proc, min(_remaining(deadline), 0.5)),
            diagnostics, interrupts,
        )
        if ok and value is not None:
            rc = int(value)
            _note_returncode(worker, rc)
    ok, group_error = _guarded(
        "紧急确认 POSIX 进程组退出",
        lambda: _wait_posix_group_gone(launcher_pid, deadline),
        diagnostics, interrupts,
    )
    outcome.rc = rc
    if not ok:
        outcome.errors.append(diagnostics[-1])
    elif group_error:
        outcome.errors.append(str(group_error))
    if rc is None:
        outcome.errors.append("进程退出未确认")
    if not outcome.errors:
        outcome.complete = True
    return outcome


def _finalize_worker(
    worker: ManagedWorker,
    outcome: _CleanupOutcome,
    *,
    deadline: Optional[float] = None,
) -> ProcessReapResult:
    if outcome.complete and outcome.rc is None:
        outcome.complete = False
        outcome.errors.insert(0, "清理结果标记为完成但缺少退出码，不能确认清理成功")
    if outcome.complete:
        worker.last_returncode = outcome.rc
        if worker.lifecycle_state != ReapState.CLEANED:
            if worker.lifecycle_state == ReapState.TERMINATION_REQUESTED:
                _transition_worker(worker, ReapState.EXIT_CONFIRMED, f"rc={outcome.rc}")
            _transition_worker(worker, ReapState.CLEANED, f"rc={outcome.rc}")
        worker.cleanup_confirmed = True
        worker.last_cleanup_error = ""
        _clear_worker_unreaped(worker, deadline=deadline)
        error = ""
    else:
        latest = "; ".join(dict.fromkeys(e for e in outcome.errors if e)) or "回收未确认"
        if worker.lifecycle_state != ReapState.CLEANUP_UNCONFIRMED:
            if worker.lifecycle_state == ReapState.RUNNING:
                _transition_worker(worker, ReapState.TERMINATION_REQUESTED, "cleanup unfinished")
            _transition_worker(worker, ReapState.CLEANUP_UNCONFIRMED, latest)
        worker.cleanup_confirmed = False
        if not worker.first_unconfirmed_error:
            worker.first_unconfirmed_error = latest
            worker.first_unconfirmed_at = time.monotonic()
            error = latest
        else:
            error = worker.first_unconfirmed_error
            if latest != worker.first_unconfirmed_error:
                error = f"{error}; 后续复核：{latest}"
        worker.last_cleanup_error = latest
        _mark_worker_unreaped(worker, worker.first_unconfirmed_error, deadline=deadline)
    return ProcessReapResult(
        pid=worker.pid,
        complete=outcome.complete,
        returncode=outcome.rc,
        terminated=outcome.terminated,
        job_used=outcome.had_job,
        error=error,
        launcher_pid=worker.launcher_pid,
        execution_pid=worker.execution_pid,
        state=worker.lifecycle_state,
        evidence=tuple(worker.cleanup_evidence[-32:]),
        first_unconfirmed_error=worker.first_unconfirmed_error,
    )


def _terminate_and_reap_locked(
    worker: ManagedWorker,
    timeout_s: float,
    *,
    call_deadline: Optional[float] = None,
) -> ProcessReapResult:
    op_deadline = (
        call_deadline if call_deadline is not None else (time.monotonic() + _sanitize_timeout(timeout_s))
    )
    if worker.lifecycle_state == ReapState.CLEANED:
        rc = worker.last_returncode
        if rc is None and worker.proc is not None:
            diagnostics: list[str] = []
            interrupts: list[BaseException] = []
            rc = _poll_returncode(worker.proc, diagnostics, interrupts)
            if rc is not None:
                worker.last_returncode = rc
        if rc is None:
            error = "worker 已为 CLEANED 但缺少退出码，不能确认清理成功"
            _mark_worker_unreaped(worker, error, deadline=op_deadline)
            return ProcessReapResult(
                pid=worker.pid, complete=False, returncode=None,
                terminated=False, job_used=worker.job is not None,
                error=error,
                launcher_pid=worker.launcher_pid,
                execution_pid=worker.execution_pid,
                state=worker.lifecycle_state,
                evidence=tuple(worker.cleanup_evidence[-32:]),
                first_unconfirmed_error=worker.first_unconfirmed_error or error,
            )
        _clear_worker_unreaped(worker, deadline=op_deadline)
        return ProcessReapResult(
            pid=worker.pid, complete=True, returncode=rc,
            terminated=False, job_used=worker.job is not None,
            error="",
            launcher_pid=worker.launcher_pid,
            execution_pid=worker.execution_pid,
            state=worker.lifecycle_state,
            evidence=tuple(worker.cleanup_evidence[-32:]),
            first_unconfirmed_error=worker.first_unconfirmed_error,
        )

    previous_state = worker.lifecycle_state
    if previous_state == ReapState.RUNNING:
        _transition_worker(worker, ReapState.TERMINATION_REQUESTED, "terminate_and_reap 请求清理")
    retry = previous_state == ReapState.CLEANUP_UNCONFIRMED
    now = time.monotonic()
    if worker.cleanup_started_at is None:
        worker.cleanup_started_at = now
    if worker.cleanup_deadline is None:
        worker.cleanup_deadline = now + _sanitize_timeout(timeout_s)
    deadline = worker.cleanup_deadline
    reg_deadline = min(op_deadline, deadline)
    worker.cleanup_attempts += 1
    _record_evidence(
        worker,
        f"cleanup attempt#{worker.cleanup_attempts} "
        f"{'retry-original-deadline' if retry else 'initial-budget'}"
        f" remaining={_remaining(deadline):.3f}s",
    )

    diagnostics: list[str] = []
    interrupts: list[BaseException] = []
    hard_failure: Optional[BaseException] = None
    try:
        if worker.job is not None:
            outcome = _cleanup_job_worker(worker, deadline, retry, diagnostics, interrupts)
        elif os.name == "nt":
            outcome = _cleanup_degraded_windows_worker(
                worker, deadline, retry, diagnostics, interrupts,
            )
        else:
            outcome = _cleanup_posix_worker(worker, deadline, retry, diagnostics, interrupts)
    except BaseException as exc:
        hard_failure = exc
        message = f"清理核心异常：{type(exc).__name__}: {exc}"
        _append_diagnostic(diagnostics, message)
        _record_evidence(worker, "清理核心异常，进入统一有界兜底清理")
        try:
            outcome = _emergency_cleanup(worker, deadline, diagnostics, interrupts)
        except BaseException as emergency_exc:
            message2 = f"兜底清理异常：{type(emergency_exc).__name__}: {emergency_exc}"
            _append_diagnostic(diagnostics, message2)
            saw_term = any(
                ("TerminateJobObject" in e or "终止" in e or "SIGKILL" in e)
                for e in worker.cleanup_evidence
            )
            outcome = _CleanupOutcome(
                rc=worker.last_returncode, terminated=saw_term, had_job=worker.job is not None,
                errors=[message, message2],
            )
        if not outcome.complete:
            outcome.errors.insert(0, message)

    if interrupts and not outcome.complete:
        try:
            emergency = _emergency_cleanup(worker, deadline, diagnostics, interrupts)
        except BaseException as emergency_exc:
            _append_diagnostic(
                diagnostics, f"中断兜底清理异常：{type(emergency_exc).__name__}: {emergency_exc}",
            )
            emergency = None
        if emergency is not None and emergency.complete:
            emergency.terminated = outcome.terminated or emergency.terminated
            outcome = emergency
        elif emergency is not None:
            outcome.terminated = outcome.terminated or emergency.terminated
            outcome.errors.extend(emergency.errors)
            if outcome.rc is None and emergency.rc is not None:
                outcome.rc = emergency.rc

    result = _finalize_worker(worker, outcome, deadline=reg_deadline)
    if hard_failure is not None:
        raise hard_failure
    if interrupts:
        raise interrupts[0]
    return result


def terminate_and_reap(worker: ManagedWorker, timeout_s: float = 5.0) -> ProcessReapResult:
    """Kill the worker tree and confirm exit within a hard bounded wait.

    The first call fixes a monotonic deadline on ``worker``.  Later calls on a
    ``CLEANUP_UNCONFIRMED`` worker reuse that deadline and only accept fresh,
    verifiable evidence; they never grant a new cleanup budget, close a Job
    merely to force success, or downgrade a failed Job path to snapshot-based
    tree killing.
    """
    budget = _sanitize_timeout(timeout_s)
    call_deadline = time.monotonic() + budget
    acquired = (
        worker.reap_lock.acquire(blocking=False)
        if budget <= 0.0
        else worker.reap_lock.acquire(timeout=budget)
    )
    if not acquired:
        error = f"等待并发清理锁超时（{budget:g}s），尚无法确认工作进程树已清理"
        return ProcessReapResult(
            pid=worker.pid,
            complete=False,
            returncode=worker.last_returncode,
            terminated=False,
            job_used=worker.job is not None,
            error=error,
            launcher_pid=worker.launcher_pid,
            execution_pid=worker.execution_pid,
            state=worker.lifecycle_state,
            evidence=tuple(worker.cleanup_evidence[-32:]),
            first_unconfirmed_error=worker.first_unconfirmed_error or error,
        )
    try:
        remaining = max(0.0, call_deadline - time.monotonic())
        return _terminate_and_reap_locked(worker, remaining, call_deadline=call_deadline)
    finally:
        worker.reap_lock.release()


def run_managed_process(
    argv: Sequence[str],
    *,
    timeout_s: float,
    cleanup_timeout_s: float = 5.0,
    handshake_timeout_s: float = 20.0,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str] = None,
    handshake: bool = True,
) -> ManagedProcessResult:
    """Run a short probe under the same admission/Job/tree-cleanup guarantees.

    Captures binary stdout/stderr and inherits ``os.environ`` when ``env`` is
    omitted.  A timeout is raised as :class:`subprocess.TimeoutExpired` only
    after bounded cleanup proves the worker tree gone.  Unconfirmed cleanup is
    always :class:`WorkerSpawnCleanupError`; admission refusal remains
    :class:`WorkerAdmissionBlocked`.  Neither is disguised as a timeout or an
    ordinary startup ``OSError``.  Spawn failures preserve their original type.
    """
    args = list(argv)
    if not args:
        raise ValueError("argv 不能为空")
    try:
        timeout = float(timeout_s)
        cleanup_timeout = float(cleanup_timeout_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout_s 与 cleanup_timeout_s 必须为有限正数") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_s 必须为有限正数")
    if not math.isfinite(cleanup_timeout) or cleanup_timeout <= 0:
        raise ValueError("cleanup_timeout_s 必须为有限正数")

    workdir = Path(tempfile.mkdtemp(prefix="rocm-managed-process-"))
    stdout_path = workdir / "stdout.log"
    stderr_path = workdir / "stderr.log"
    try:
        worker = spawn_worker(
            args,
            env=os.environ.copy() if env is None else env,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            cwd=cwd,
            handshake=handshake,
            handshake_timeout_s=handshake_timeout_s,
            cleanup_timeout_s=cleanup_timeout,
        )
        wait_error: Optional[BaseException] = None
        timed_out = False
        try:
            worker.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            wait_error = exc
        except BaseException as exc:
            wait_error = exc

        try:
            reap = terminate_and_reap(worker, timeout_s=cleanup_timeout)
        except BaseException as reap_exc:
            if worker.cleanup_confirmed:
                if wait_error is not None and not timed_out:
                    raise wait_error from reap_exc
                raise
            if isinstance(reap_exc, (WorkerSpawnCleanupError, WorkerAdmissionBlocked)):
                raise
            raise WorkerSpawnCleanupError(
                reap_exc,
                worker=worker,
                cleanup_error=reap_exc,
                unreaped=unreaped_workers(),
            ) from reap_exc
        if not reap.complete:
            original = wait_error or RuntimeError(
                f"受管进程清理未确认：{reap.error or '未知原因'}"
            )
            raise WorkerSpawnCleanupError(
                original, worker=worker, reap=reap, unreaped=unreaped_workers(),
            )

        def bounded_tail(path: Path) -> tuple[bytes, bool]:
            # The worker is already reaped here.  Keep only a bounded tail for
            # diagnostics instead of ever pulling an attacker-sized log file
            # into memory (the probe's stdout/stderr are not a protocol).
            limit = int(_MAX_MANAGED_LOG_BYTES)
            size = path.stat().st_size
            with path.open("rb") as stream:
                if size > limit:
                    stream.seek(size - limit)
                    return stream.read(limit), True
                return stream.read(), False

        stdout, stdout_truncated = bounded_tail(stdout_path)
        stderr, stderr_truncated = bounded_tail(stderr_path)
        if wait_error is not None:
            if timed_out:
                raise subprocess.TimeoutExpired(
                    args, timeout, output=stdout, stderr=stderr,
                )
            raise wait_error
        assert reap.returncode is not None
        return ManagedProcessResult(
            args=tuple(args),
            returncode=int(reap.returncode),
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker-bootstrap":
        _worker_bootstrap_main(sys.argv[2:])
    else:
        raise SystemExit("rocm_process.py 仅支持内部 --worker-bootstrap 入口")
