"""Process ownership, identity handshake, and bounded reaping contracts."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from kara_align.align.backends import rocm_process as RP


@pytest.fixture(autouse=True)
def _isolate_unreaped_registry():
    with RP._unreaped_lock:
        saved = dict(RP._unreaped)
        RP._unreaped.clear()
    try:
        yield
    finally:
        with RP._unreaped_lock:
            RP._unreaped.clear()
            RP._unreaped.update(saved)


class FakeProc:
    def __init__(self, pid: int = 101, returncode: Optional[int] = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.kill_calls = 0
        self.kill_error: Optional[BaseException] = None
        self.kill_returncode: Optional[int] = -9
        self.wait_calls: list[Optional[float]] = []
        self.wait_error: Optional[BaseException] = None
        self.poll_error: Optional[BaseException] = None
        self.poll_calls = 0

    def poll(self) -> Optional[int]:
        self.poll_calls += 1
        if self.poll_error is not None:
            raise self.poll_error
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        self.wait_calls.append(timeout)
        if self.wait_error is not None:
            raise self.wait_error
        if self.returncode is None:
            raise subprocess.TimeoutExpired(["fake-worker"], 0.0 if timeout is None else timeout)
        return self.returncode

    def kill(self) -> None:
        self.kill_calls += 1
        if self.kill_error is not None:
            raise self.kill_error
        if self.kill_returncode is not None:
            self.returncode = self.kill_returncode


class FakeJob:
    def __init__(self, active: int = 0) -> None:
        self.active = active
        self.terminate_calls = 0
        self.query_calls = 0
        self.close_calls = 0
        self.closed = False
        self.query_error: Optional[BaseException] = None
        self.terminate_error: Optional[BaseException] = None
        self.close_error: Optional[BaseException] = None
        self.terminate_changes_active = False
        self.on_terminate: Optional[Callable[[], None]] = None

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.terminate_error is not None:
            raise self.terminate_error
        if self.on_terminate is not None:
            self.on_terminate()
        if self.terminate_changes_active:
            self.active = 0

    def active_processes(self) -> int:
        self.query_calls += 1
        if self.query_error is not None:
            raise self.query_error
        return self.active

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error
        if self.closed:
            raise OSError("fake job already closed")
        self.closed = True


def _fake_worker(
    *, pid: int = 101, returncode: Optional[int] = None, job: Optional[FakeJob] = None,
) -> tuple[RP.ManagedWorker, FakeProc]:
    proc = FakeProc(pid=pid, returncode=returncode)
    worker = RP.ManagedWorker(proc, job, "fake-job")  # type: ignore[arg-type]
    return worker, proc


def _windows_pid_alive(pid: int) -> bool:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x00100000, False, int(pid))
    if not handle:
        return False
    try:
        return int(kernel32.WaitForSingleObject(handle, 0)) == 0x102
    finally:
        kernel32.CloseHandle(handle)


def _wait_dead(pid: int, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _windows_pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _windows_pid_alive(pid)


def _wait_pid_file(path: Path, timeout_s: float = 8.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = ""
        if text:
            return int(text)
        time.sleep(0.02)
    raise AssertionError(f"worker 未在期限内写入 PID 文件：{path}")


def test_lifecycle_is_monotonic_and_cleaned_requires_exit_evidence():
    worker, _ = _fake_worker()
    with pytest.raises(RuntimeError, match="非法清理状态转换"):
        RP._transition_worker(worker, RP.ReapState.CLEANED)
    RP._transition_worker(worker, RP.ReapState.TERMINATION_REQUESTED)
    with pytest.raises(RuntimeError, match="缺少已确认退出码"):
        RP._transition_worker(worker, RP.ReapState.EXIT_CONFIRMED)
    with pytest.raises(RuntimeError, match="非法清理状态转换"):
        RP._transition_worker(worker, RP.ReapState.RUNNING)
    with pytest.raises(RuntimeError, match="非法清理状态转换"):
        RP._transition_worker(worker, RP.ReapState.CLEANED)
    worker.last_returncode = -9
    RP._transition_worker(worker, RP.ReapState.EXIT_CONFIRMED)
    RP._transition_worker(worker, RP.ReapState.CLEANUP_UNCONFIRMED)
    assert not worker.cleanup_confirmed
    # Only fresh proof can leave the unconfirmed state, and CLEANED is terminal.
    worker.last_cleanup_error = "later evidence confirmed"
    RP._transition_worker(worker, RP.ReapState.CLEANED)
    assert worker.cleanup_confirmed and worker.lifecycle_state == RP.ReapState.CLEANED
    for target in RP.ReapState:
        if target != RP.ReapState.CLEANED:
            with pytest.raises(RuntimeError, match="非法清理状态转换"):
                RP._transition_worker(worker, target)
    with pytest.raises(ValueError, match="CLEANED 状态必须"):
        RP.ManagedWorker(
            FakeProc(), job=None, lifecycle_state=RP.ReapState.CLEANED,
            cleanup_confirmed=True, last_returncode=None,
        )


def test_worker_metadata_separates_protocol_execution_pid_from_launcher_pid():
    handshake = RP.WorkerIdentityHandshake(
        protocol=RP._WORKER_HANDSHAKE_PROTOCOL,
        transport="windows-job",
        nonce="nonce",
        launcher_pid=101,
        execution_pid=202,
        verified=True,
        job_membership=True,
        evidence="test",
    )
    worker = RP.ManagedWorker(
        FakeProc(pid=101), launcher_pid=101, execution_pid=202, handshake=handshake,
    )
    assert worker.launcher_pid == 101
    assert worker.execution_pid == worker.pid == worker.protocol_pid == 202
    assert handshake.protocol_pid == 202
    assert worker.identity_verified


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
@pytest.mark.parametrize("method", ["assign", "resume_suspended"])
def test_windows_spawn_keyboard_interrupt_cleans_suspended_job_child(
    tmp_path, monkeypatch, method,
):
    captured: list[tuple[RP.ManagedWorker, BaseException, Any]] = []
    original_cleanup = RP._spawn_cleanup_error

    def spy_cleanup(worker, original_error, timeout_s):
        captured.append((worker, original_error, worker.job))
        return original_cleanup(worker, original_error, timeout_s)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("injected during startup")

    monkeypatch.setattr(RP, "_spawn_cleanup_error", spy_cleanup)
    monkeypatch.setattr(RP._WindowsJob, method, interrupted)
    pidfile = tmp_path / "must-not-run.pid"
    code = (
        "import os,pathlib,sys,time;"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)"
    )
    with pytest.raises(KeyboardInterrupt, match="injected during startup"):
        RP.spawn_worker(
            [sys.executable, "-c", code, str(pidfile)], env=os.environ.copy(),
            stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
            cwd=str(tmp_path), cleanup_timeout_s=3.0,
        )
    assert len(captured) == 1
    worker, error, job = captured[0]
    assert isinstance(error, KeyboardInterrupt)
    assert worker.lifecycle_state == RP.ReapState.CLEANED
    assert worker.proc.returncode is not None and worker.proc.poll() is not None
    assert worker.job is None and job.handle is None
    assert worker.handshake is None and worker.execution_pid is None
    assert not pidfile.exists()
    assert not list(tmp_path.glob(".rocm-identity-*"))
    assert not (
        {worker.launcher_pid, worker.pid} & set(RP.unreaped_workers())
    )


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
def test_windows_post_handshake_failure_reaps_resumed_worker_and_propagates(
    tmp_path, monkeypatch,
):
    captured: list[RP.ManagedWorker] = []
    original_cleanup = RP._spawn_cleanup_error

    def spy_cleanup(worker, original_error, timeout_s):
        captured.append(worker)
        return original_cleanup(worker, original_error, timeout_s)

    def fail_handshake(worker, *args, **kwargs):
        raise OSError("injected post-resume handshake failure")

    monkeypatch.setattr(RP, "_spawn_cleanup_error", spy_cleanup)
    monkeypatch.setattr(RP, "_await_worker_identity", fail_handshake)
    code = "import time; time.sleep(30)"
    with pytest.raises(OSError, match="injected post-resume handshake failure"):
        RP.spawn_worker(
            [sys.executable, "-c", code], env=os.environ.copy(),
            stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
            cwd=str(tmp_path), cleanup_timeout_s=3.0,
        )
    worker = captured[0]
    assert worker.lifecycle_state == RP.ReapState.CLEANED
    assert worker.proc.returncode is not None and worker.job is None
    assert not list(tmp_path.glob(".rocm-identity-*"))
    assert worker.launcher_pid not in RP.unreaped_workers()


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
def test_windows_real_job_handshake_and_tree_reap(tmp_path):
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        pytest.skip("该证据测试要求在 Windows 虚拟环境启动器下运行")
    pidfile, childfile = tmp_path / "execution.pid", tmp_path / "child.pid"
    code = (
        "import os,pathlib,subprocess,sys,time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\n"
        "pathlib.Path(sys.argv[2]).write_text(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    worker = RP.spawn_worker(
        [sys.executable, "-c", code, str(pidfile), str(childfile)],
        env=os.environ.copy(), stdout_path=tmp_path / "out.log",
        stderr_path=tmp_path / "err.log", cwd=str(tmp_path),
        handshake_timeout_s=8.0, cleanup_timeout_s=5.0,
    )
    try:
        execution_pid = _wait_pid_file(pidfile)
        child_launcher_pid = _wait_pid_file(childfile)
        assert worker.proc.pid == worker.launcher_pid
        assert worker.launcher_pid != worker.execution_pid == execution_pid
        assert worker.pid == worker.protocol_pid == execution_pid
        assert worker.identity_verified and worker.handshake is not None
        assert worker.handshake.verified and worker.handshake.job_membership is True
        assert worker.handshake.protocol == RP._WORKER_HANDSHAKE_PROTOCOL
        assert worker.handshake.transport == "windows-job"
        assert "IsProcessInJob=true" in worker.handshake.evidence
        assert worker.job is not None
        deadline = time.monotonic() + 5.0
        active = 0
        while time.monotonic() < deadline:
            active = worker.job.active_processes()
            if active >= 2:
                break
            time.sleep(0.02)
        assert active >= 2
        job = worker.job
        result = RP.terminate_and_reap(worker, timeout_s=5.0)
        assert result.complete is True and result.error == ""
        assert result.returncode == worker.proc.poll() and result.returncode is not None
        assert result.job_used is True
        assert result.state == RP.ReapState.CLEANED
        assert (result.launcher_pid, result.execution_pid) == (
            worker.launcher_pid, execution_pid,
        )
        assert result.first_unconfirmed_error == ""
        assert job.handle is None and worker.job is None
        assert any("ActiveProcesses=0" in line for line in result.evidence)
        assert not (
            {worker.launcher_pid, execution_pid} & set(RP.unreaped_workers())
        )
        assert _wait_dead(execution_pid) and _wait_dead(child_launcher_pid)
        again = RP.terminate_and_reap(worker, timeout_s=5.0)
        assert again.complete is True and again.state == RP.ReapState.CLEANED
        assert worker.cleanup_attempts == 1
    finally:
        if worker.proc.poll() is None:
            RP.terminate_and_reap(worker, timeout_s=1.0)


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
def test_windows_legacy_no_handshake_keeps_launcher_pid_as_compatible_pid(tmp_path):
    pidfile = tmp_path / "execution.pid"
    code = (
        "import os,pathlib,sys,time;"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)"
    )
    worker = RP.spawn_worker(
        [sys.executable, "-c", code, str(pidfile)], env=os.environ.copy(),
        stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
        cwd=str(tmp_path), handshake=False, cleanup_timeout_s=3.0,
    )
    try:
        actual_pid = _wait_pid_file(pidfile)
        assert worker.proc.pid == worker.launcher_pid
        assert worker.execution_pid is None and worker.handshake is None
        assert worker.identity_verified is False
        assert worker.pid == worker.protocol_pid == worker.launcher_pid
        assert actual_pid != 0
        result = RP.terminate_and_reap(worker, timeout_s=3.0)
        assert result.complete is True and result.state == RP.ReapState.CLEANED
        assert result.launcher_pid == worker.launcher_pid
        assert result.execution_pid is None
    finally:
        if worker.proc.poll() is None:
            RP.terminate_and_reap(worker, timeout_s=1.0)


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
@pytest.mark.parametrize("failure_stage", ["create", "assign", "resume"])
def test_windows_job_failure_refuses_start_and_reaps_without_target(
    tmp_path, monkeypatch, failure_stage,
):
    captured: list[RP.ManagedWorker] = []
    original_cleanup = RP._spawn_cleanup_error

    def spy_cleanup(worker, original_error, timeout_s):
        captured.append(worker)
        return original_cleanup(worker, original_error, timeout_s)

    monkeypatch.setattr(RP, "_spawn_cleanup_error", spy_cleanup)
    if failure_stage == "create":
        def fail_create():
            raise OSError("injected CreateJobObject failure")

        def forbidden_popen(*args, **kwargs):
            raise AssertionError("Job 创建失败后不得尝试无 Job 启动")

        monkeypatch.setattr(RP, "_WindowsJob", fail_create)
        monkeypatch.setattr(RP, "_popen_logged", forbidden_popen)
    elif failure_stage == "assign":
        def fail_assign(self, proc):
            raise OSError("injected AssignProcessToJobObject failure")

        monkeypatch.setattr(RP._WindowsJob, "assign", fail_assign)
    else:
        def fail_resume(self, pid):
            raise OSError("injected ResumeThread failure")

        monkeypatch.setattr(RP._WindowsJob, "resume_suspended", fail_resume)

    assert not hasattr(RP, "_spawn_windows_degraded")
    pidfile = tmp_path / f"never-{failure_stage}.pid"
    code = (
        "import os,pathlib,sys,time;"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)"
    )
    with pytest.raises(RP.WorkerJobUnavailable) as caught:
        RP.spawn_worker(
            [sys.executable, "-c", code, str(pidfile)], env=os.environ.copy(),
            stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
            cwd=str(tmp_path), handshake_timeout_s=8.0, cleanup_timeout_s=4.0,
        )
    error = caught.value
    assert isinstance(error, OSError)
    assert error.reason_code == "windows_job_unavailable"
    assert error.stage == failure_stage
    assert isinstance(error.__cause__, OSError)
    assert "injected" in str(error.__cause__)
    assert not pidfile.exists(), "目标代码不得在 Job 绑定/恢复确认前执行"
    assert RP.unreaped_workers() == {}
    if failure_stage == "create":
        assert captured == []
    else:
        assert len(captured) == 1
        suspended = captured[0]
        assert suspended.lifecycle_state == RP.ReapState.CLEANED
        assert suspended.cleanup_confirmed is True
        assert suspended.proc.returncode is not None and suspended.job is None
        assert _wait_dead(suspended.launcher_pid)


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 测试")
def test_windows_query_failure_keeps_real_job_and_closed_job_retry_stays_unconfirmed(
    tmp_path, monkeypatch,
):
    pidfile = tmp_path / "query.pid"
    code = (
        "import os,pathlib,sys,time;"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)"
    )
    worker = RP.spawn_worker(
        [sys.executable, "-c", code, str(pidfile)], env=os.environ.copy(),
        stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
        cwd=str(tmp_path), handshake_timeout_s=8.0, cleanup_timeout_s=0.15,
    )
    try:
        execution_pid = _wait_pid_file(pidfile)
        job = worker.job
        assert job is not None and worker.execution_pid == execution_pid

        def fail_query():
            raise OSError("injected QueryInformationJobObject failure")

        monkeypatch.setattr(job, "active_processes", fail_query)
        started = time.monotonic()
        first = RP.terminate_and_reap(worker, timeout_s=0.15)
        elapsed = time.monotonic() - started
        assert elapsed < 1.5
        assert first.complete is False and worker.cleanup_attempts == 1
        assert first.state == RP.ReapState.CLEANUP_UNCONFIRMED
        assert first.returncode is not None
        assert "查询失败" in first.first_unconfirmed_error
        assert worker.job is job and job.handle is not None
        assert {worker.launcher_pid, execution_pid} <= set(RP.unreaped_workers())
        deadline = worker.cleanup_deadline

        # Closing the handle is observable and removed from the worker, but it
        # must not convert the historical failure into a weaker success.
        assert worker.close_job() == ""
        assert worker.job is None and job.handle is None
        second = RP.terminate_and_reap(worker, timeout_s=10.0)
        assert second.complete is False and second.job_used is False
        assert second.state == RP.ReapState.CLEANUP_UNCONFIRMED
        assert second.first_unconfirmed_error == first.first_unconfirmed_error
        assert second.error.startswith(first.first_unconfirmed_error)
        assert "后续复核" in second.error
        assert worker.cleanup_deadline == deadline and worker.cleanup_attempts == 2
        assert {worker.launcher_pid, execution_pid} <= set(RP.unreaped_workers())
        assert _wait_dead(execution_pid)
    finally:
        if worker.job is not None:
            worker.close_job()
        if worker.proc.poll() is None:
            RP._taskkill_tree(worker.launcher_pid, 1.0)


def test_failed_job_query_is_unknown_not_zero_and_retry_is_bounded():
    job = FakeJob(active=7)
    job.query_error = OSError("query unavailable")
    worker, proc = _fake_worker(pid=201, returncode=0, job=job)
    started = time.monotonic()
    first = RP.terminate_and_reap(worker, timeout_s=0.07)
    elapsed = time.monotonic() - started
    assert elapsed < 0.75
    assert first.complete is False and first.returncode == 0
    assert first.state == RP.ReapState.CLEANUP_UNCONFIRMED
    assert "查询失败" in first.first_unconfirmed_error
    assert job.terminate_calls == 1 and job.close_calls == 0 and not job.closed
    assert job.query_calls >= 1 and proc.kill_calls == 0
    assert 201 in RP.unreaped_workers()
    deadline, first_error = worker.cleanup_deadline, first.first_unconfirmed_error
    query_calls = job.query_calls
    second = RP.terminate_and_reap(worker, timeout_s=10.0)
    assert second.complete is False and second.error == first_error
    assert second.state == RP.ReapState.CLEANUP_UNCONFIRMED
    assert job.query_calls == query_calls + 1 and job.terminate_calls == 1
    assert worker.cleanup_attempts == 2 and worker.cleanup_deadline == deadline
    assert 201 in RP.unreaped_workers()
    assert any("初始" not in item and "initial-budget" in item for item in second.evidence)


def test_retry_can_complete_only_from_fresh_zero_job_evidence():
    job = FakeJob(active=1)
    worker, proc = _fake_worker(pid=301, returncode=7, job=job)
    first = RP.terminate_and_reap(worker, timeout_s=0.05)
    assert first.complete is False and first.state == RP.ReapState.CLEANUP_UNCONFIRMED
    assert first.returncode == 7 and "仍有 1 个活动进程" in first.first_unconfirmed_error
    assert 301 in RP.unreaped_workers() and worker.job is job
    deadline, first_error = worker.cleanup_deadline, first.first_unconfirmed_error
    job.active = 0
    started = time.monotonic()
    second = RP.terminate_and_reap(worker, timeout_s=10.0)
    assert time.monotonic() - started < 0.5
    assert second.complete is True and second.error == ""
    assert second.returncode == 7 and second.state == RP.ReapState.CLEANED
    assert worker.cleanup_deadline == deadline and worker.cleanup_attempts == 2
    assert second.first_unconfirmed_error == first_error
    assert job.closed and worker.job is None and job.terminate_calls == 1
    assert 301 not in RP.unreaped_workers() and not proc.kill_calls
    assert any("CLEANUP_UNCONFIRMED->CLEANED" in item for item in worker.cleanup_evidence)
    assert any("ActiveProcesses=0" in item for item in worker.cleanup_evidence)


def test_cleanup_core_exception_uses_bounded_emergency_and_preserves_error(monkeypatch):
    job = FakeJob(active=0)
    worker, proc = _fake_worker(pid=401, job=job)

    def broken(*args, **kwargs):
        raise RuntimeError("cleanup core exploded")

    monkeypatch.setattr(RP, "_cleanup_job_worker", broken)
    with pytest.raises(RuntimeError, match="cleanup core exploded"):
        RP.terminate_and_reap(worker, timeout_s=0.2)
    assert proc.kill_calls == 1 and job.terminate_calls == 1 and job.closed
    assert worker.job is None and worker.lifecycle_state == RP.ReapState.CLEANED
    assert 401 not in RP.unreaped_workers()
    assert any("清理核心异常" in item for item in worker.cleanup_evidence)


def test_cleanup_and_emergency_failures_remain_unconfirmed_not_exception_masked(monkeypatch):
    job = FakeJob(active=0)
    job.terminate_error = OSError("job terminate denied")
    job.query_error = OSError("job query denied")
    worker, proc = _fake_worker(pid=501, job=job)
    proc.kill_error = PermissionError("kill denied")
    def broken(*args, **kwargs):
        raise RuntimeError("cleanup core exploded")

    monkeypatch.setattr(RP, "_cleanup_job_worker", broken)
    with pytest.raises(RuntimeError, match="cleanup core exploded"):
        RP.terminate_and_reap(worker, timeout_s=0.06)
    assert worker.lifecycle_state == RP.ReapState.CLEANUP_UNCONFIRMED
    assert worker.job is job and not job.closed
    assert "cleanup core exploded" in worker.first_unconfirmed_error
    assert "查询" in worker.first_unconfirmed_error
    assert 501 in RP.unreaped_workers()
    assert proc.kill_calls >= 1 and len(proc.wait_calls) >= 1


def test_failed_job_close_stays_unconfirmed_until_a_later_close_succeeds():
    job = FakeJob(active=0)
    job.close_error = OSError("CloseHandle failed")
    worker, proc = _fake_worker(pid=601, returncode=0, job=job)
    first = RP.terminate_and_reap(worker, timeout_s=0.05)
    assert first.complete is False and "关闭 Job 句柄失败" in first.first_unconfirmed_error
    assert worker.job is job and job.close_calls == 1
    assert 601 in RP.unreaped_workers()
    second = RP.terminate_and_reap(worker, timeout_s=5.0)
    assert second.complete is False and second.state == RP.ReapState.CLEANUP_UNCONFIRMED
    assert job.close_calls == 2 and worker.job is job
    assert 601 in RP.unreaped_workers()
    assert not proc.kill_calls and not job.terminate_calls
    # This job handle was never closed.  A later, observed successful close is
    # fresh evidence; unlike a close-then-degrade retry, it may complete.
    job.close_error = None
    third = RP.terminate_and_reap(worker, timeout_s=5.0)
    assert third.complete is True and third.state == RP.ReapState.CLEANED
    assert job.close_calls == 3 and worker.job is None and job.closed
    assert 601 not in RP.unreaped_workers()


def test_posix_spawn_contract_keeps_launcher_equal_execution_pid(monkeypatch):
    proc = FakeProc(pid=701)
    calls: list[dict[str, Any]] = []

    def fake_popen(args, **kwargs):
        calls.append({"args": list(args), **kwargs})
        return proc

    monkeypatch.setattr(RP.os, "name", "posix")
    monkeypatch.setattr(RP, "_popen_logged", fake_popen)
    worker = RP.spawn_worker(
        ["python", "-m", "fake.module"], env={"X": "1"},
        stdout_path=Path("unused-stdout"), stderr_path=Path("unused-stderr"),
        handshake=True,
    )
    assert calls and calls[0]["args"] == ["python", "-m", "fake.module"]
    assert calls[0]["start_new_session"] is True
    assert worker.job is None and worker.job_status == "posix-process-group"
    assert worker.launcher_pid == worker.execution_pid == worker.pid == 701
    assert worker.handshake is not None and worker.handshake.verified
    assert worker.handshake.transport == "posix-session"
    assert worker.handshake.job_membership is False
    assert worker.identity_verified


def test_bootstrap_accepts_safe_path_and_keeps_it_out_of_target_arguments():
    assert RP._bootstrap_target_args(
        ["python", "-P", "-m", "pkg.worker", "arg"]
    ) == ["-P", "-m", "pkg.worker", "arg"]
    assert RP._bootstrap_target_args(
        ["python", "-P", "-c", "pass", "arg"]
    ) == ["-P", "-c", "pass", "arg"]
    assert RP._bootstrap_target_args(
        ["python", "-P", "worker.py", "-P"]
    ) == ["-P", "worker.py", "-P"]
    assert RP._bootstrap_target_args(
        ["python", "-m", "pkg.worker", "-P"]
    ) == ["-m", "pkg.worker", "-P"]
    with pytest.raises(ValueError, match="目标参数"):
        RP._bootstrap_target_args(["python", "-P"])
    with pytest.raises(ValueError, match="不支持该 Python 启动参数"):
        RP._bootstrap_target_args(["python", "-P", "-X", "dev"])


@pytest.mark.skipif(os.name != "nt", reason="Windows 共享访问冲突回归")
def test_windows_handshake_read_retries_eacces_within_deadline(tmp_path, monkeypatch):
    path = tmp_path / "hello.json"
    path.write_text('{"nonce":"ok"}', encoding="utf-8")
    original_open = Path.open
    attempts = 0

    def flaky_open(self, *args, **kwargs):
        nonlocal attempts
        if self == path:
            attempts += 1
            if attempts <= 2:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    started = time.monotonic()
    payload = RP._read_json_bounded(path, deadline=started + 0.5)
    assert payload == {"nonce": "ok"}
    assert attempts == 3
    assert time.monotonic() - started < 0.5

    attempts = 0

    def always_denied(self, *args, **kwargs):
        nonlocal attempts
        if self == path:
            attempts += 1
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", always_denied)
    class FakeClock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(0.0, seconds)

    clock = FakeClock()
    monkeypatch.setattr(RP, "time", clock)
    started = time.monotonic()
    with pytest.raises(PermissionError) as caught:
        RP._read_json_bounded(path, deadline=clock.monotonic() + 0.08)
    elapsed = time.monotonic() - started
    assert caught.value.errno == errno.EACCES and path.name in str(caught.value)
    assert 2 <= attempts <= 16 and clock.now == pytest.approx(0.08)
    assert 0.0 <= elapsed < 0.75


@pytest.mark.skipif(os.name != "nt", reason="Windows 共享访问冲突回归")
def test_windows_handshake_read_keeps_non_sharing_and_malformed_errors_fatal(
    tmp_path, monkeypatch,
):
    directory, malformed, payload = (
        tmp_path / "directory", tmp_path / "bad.json", tmp_path / "hello.json",
    )
    directory.mkdir()
    malformed.write_text('{"nonce":', encoding="utf-8")
    payload.write_text('{"nonce":"ok"}', encoding="utf-8")
    original_open = Path.open
    attempts: dict[Path, int] = {}

    def denied_open(self, *args, **kwargs):
        if self not in {directory, payload}:
            return original_open(self, *args, **kwargs)
        attempts[self] = attempts.get(self, 0) + 1
        error_number = errno.EIO if self == payload else errno.EACCES
        raise PermissionError(error_number, "injected read denial", str(self))

    monkeypatch.setattr(Path, "open", denied_open)
    deadline = time.monotonic() + 1.0
    with pytest.raises(PermissionError) as directory_error:
        RP._read_json_bounded(directory, deadline=deadline)
    assert directory_error.value.errno == errno.EACCES
    assert attempts[directory] == 1
    with pytest.raises(PermissionError) as io_error:
        RP._read_json_bounded(payload, deadline=deadline)
    assert io_error.value.errno == errno.EIO
    assert attempts[payload] == 1
    with pytest.raises(json.JSONDecodeError):
        RP._read_json_bounded(malformed, deadline=deadline)


@pytest.mark.skipif(os.name != "nt", reason="Windows 握手共享冲突与提前退出竞态")
def test_windows_handshake_await_retries_both_files_despite_early_rc70(
    tmp_path, monkeypatch,
):
    nonce = "nonce-await"
    directory = tmp_path / "handshake"
    directory.mkdir()
    hello_path, ready_path = directory / "hello.json", directory / "ready.json"
    hello_path.write_text(json.dumps({
        "protocol": RP._WORKER_HANDSHAKE_PROTOCOL,
        "nonce": nonce, "execution_pid": 202,
    }), encoding="utf-8")
    ready_path.write_text(json.dumps({
        "protocol": RP._WORKER_HANDSHAKE_PROTOCOL,
        "nonce": nonce, "execution_pid": 202,
    }), encoding="utf-8")
    proc = FakeProc(pid=101, returncode=70)
    worker = RP.ManagedWorker(proc, job=None, launcher_pid=101)
    original_open = Path.open
    attempts = {hello_path: 0, ready_path: 0}

    def flaky_open(self, *args, **kwargs):
        if self in attempts:
            attempts[self] += 1
            if attempts[self] <= 2:
                raise PermissionError(errno.EACCES, "sharing race", str(self))
        return original_open(self, *args, **kwargs)

    verified: list[int] = []

    def verify(candidate, launcher_pid, job, *, before_ack):
        verified.append(candidate)
        before_ack()
        return True, "injected-job-membership"

    monkeypatch.setattr(Path, "open", flaky_open)
    monkeypatch.setattr(RP, "_verify_windows_execution_pid", verify)
    started = time.monotonic()
    result = RP._await_worker_identity(
        worker, directory, nonce, 1.0, job=None,
    )
    assert time.monotonic() - started < 0.5
    assert attempts == {hello_path: 3, ready_path: 3}
    assert verified == [202]
    assert result.execution_pid == 202 and result.verified
    assert result.job_membership is True
    assert json.loads((directory / "ack.json").read_text(encoding="utf-8"))[
        "execution_pid"
    ] == 202


@pytest.mark.skipif(os.name != "nt", reason="Windows 握手提前退出收据竞态")
def test_windows_handshake_await_finds_receipt_published_as_worker_exits(
    tmp_path, monkeypatch,
):
    nonce = "nonce-exit"
    directory = tmp_path / "handshake"
    directory.mkdir()
    hello_path, ready_path = directory / "hello.json", directory / "ready.json"
    payload = json.dumps({
        "protocol": RP._WORKER_HANDSHAKE_PROTOCOL,
        "nonce": nonce, "execution_pid": 303,
    })

    class ExitingProc(FakeProc):
        def poll(self):
            self.poll_calls += 1
            if self.poll_calls == 1:
                hello_path.write_text(payload, encoding="utf-8")
            elif self.poll_calls == 2:
                ready_path.write_text(payload, encoding="utf-8")
            return 70

    proc = ExitingProc(pid=301)
    worker = RP.ManagedWorker(proc, job=None, launcher_pid=301)
    monkeypatch.setattr(
        RP, "_verify_windows_execution_pid",
        lambda candidate, launcher_pid, job, *, before_ack: (
            before_ack(), (True, "injected-job-membership")
        )[1],
    )
    started = time.monotonic()
    result = RP._await_worker_identity(worker, directory, nonce, 1.0, job=None)
    assert time.monotonic() - started < 0.25
    assert proc.poll_calls >= 2
    assert result.execution_pid == 303 and result.verified
    assert (directory / "ack.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows 握手非共享协议错误")
@pytest.mark.parametrize("invalid", ["malformed-json", "wrong-nonce"])
def test_windows_handshake_await_does_not_retry_protocol_errors(
    tmp_path, monkeypatch, invalid,
):
    nonce = "expected"
    directory = tmp_path / "handshake"
    directory.mkdir()
    hello_path = directory / "hello.json"
    if invalid == "malformed-json":
        hello_path.write_text('{"protocol":', encoding="utf-8")
    else:
        hello_path.write_text(json.dumps({
            "protocol": RP._WORKER_HANDSHAKE_PROTOCOL,
            "nonce": "someone-else", "execution_pid": 404,
        }), encoding="utf-8")
    original_open = Path.open
    attempts = 0

    # Once a read reaches valid UTF-8/JSON it must not loop on protocol
    # mismatch or malformed content.  Only the sharing denial is retried.
    allowed = {"left": 1}

    def transient_open(self, *args, **kwargs):
        nonlocal attempts
        if self == hello_path and allowed["left"]:
            allowed["left"] -= 1
            attempts += 1
            raise PermissionError(errno.EACCES, "sharing race", str(self))
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", transient_open)
    proc = FakeProc(pid=401, returncode=70)
    worker = RP.ManagedWorker(proc, job=None, launcher_pid=401)
    started = time.monotonic()
    with pytest.raises(OSError, match="非|无效|不匹配|JSON"):
        RP._await_worker_identity(worker, directory, nonce, 1.0, job=None)
    assert attempts == 1
    assert time.monotonic() - started < 0.25


@pytest.mark.skipif(os.name != "nt", reason="Windows 共享访问冲突回归")
def test_windows_handshake_replace_retries_eacces_and_cleans_temporary(
    tmp_path, monkeypatch,
):
    destination = tmp_path / "ack.json"
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise PermissionError(errno.EACCES, "sharing violation", str(target))
        real_replace(source, target)

    monkeypatch.setattr(RP.os, "replace", flaky_replace)
    RP._write_json_atomic(destination, {"accepted": True}, deadline=time.monotonic() + 0.5)
    assert attempts == 3
    assert json.loads(destination.read_text(encoding="utf-8")) == {"accepted": True}
    assert not list(tmp_path.glob(".ack.json.*.tmp"))

    attempts = 0

    def always_denied(source, target):
        nonlocal attempts
        attempts += 1
        raise PermissionError(errno.EACCES, "sharing violation", str(target))

    class FakeClock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(0.0, seconds)

    clock = FakeClock()
    monkeypatch.setattr(RP, "time", clock)
    monkeypatch.setattr(RP.os, "replace", always_denied)
    started = clock.monotonic()
    with pytest.raises(PermissionError) as caught:
        RP._write_json_atomic(
            tmp_path / "again.json", {"accepted": True}, deadline=started + 0.08,
        )
    assert caught.value.errno == errno.EACCES and "again.json" in str(caught.value)
    assert 2 <= attempts <= 16 and clock.now == pytest.approx(0.08)
    assert not list(tmp_path.glob(".*.tmp"))
    assert not (tmp_path / "again.json").exists()

    attempts = 0

    def fatal_replace(source, target):
        nonlocal attempts
        attempts += 1
        raise PermissionError(errno.EIO, "fatal replace denial", str(target))

    monkeypatch.setattr(RP.os, "replace", fatal_replace)
    with pytest.raises(PermissionError, match="fatal replace denial"):
        RP._write_json_atomic(
            tmp_path / "fatal.json", {"accepted": True}, deadline=time.monotonic() + 1.0,
        )
    assert attempts == 1 and not list(tmp_path.glob(".*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Windows 共享访问冲突回归")
def test_windows_concurrent_handshakes_survive_replace_open_races(tmp_path):
    def run_job(index: int) -> Optional[str]:
        job = tmp_path / f"job-{index}"
        job.mkdir()
        worker: Optional[RP.ManagedWorker] = None
        try:
            worker = RP.spawn_worker(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                env=os.environ.copy(),
                stdout_path=job / "out.log", stderr_path=job / "err.log",
                cwd=str(job), handshake_timeout_s=8.0, cleanup_timeout_s=5.0,
            )
            assert worker.identity_verified and worker.execution_pid is not None
            result = RP.terminate_and_reap(worker, timeout_s=5.0)
            assert result.complete is True and result.state == RP.ReapState.CLEANED
            return None
        except BaseException as exc:
            try:
                diagnostics = (job / "err.log").read_text(
                    encoding="utf-8", errors="replace",
                )[-1200:]
            except OSError:
                diagnostics = "<stderr unavailable>"
            return f"job {index}: {type(exc).__name__}: {exc}; stderr={diagnostics}"
        finally:
            if worker is not None and (
                worker.proc.poll() is None or worker.job is not None
            ):
                try:
                    RP.terminate_and_reap(worker, timeout_s=2.0)
                except BaseException:
                    pass

    with ThreadPoolExecutor(max_workers=16) as pool:
        failures = [failure for failure in pool.map(run_job, range(128)) if failure]
    assert not failures, "\n".join(failures[:4])


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows Job/PID 与 bootstrap 测试")
@pytest.mark.parametrize("mode", ["module", "code", "script"])
def test_windows_safe_path_reaches_bootstrap_without_unsafe_sys_path(tmp_path, mode):
    probe = "\n".join([
        "import json, pathlib, sys, time",
        "try:",
        "    import decoy_safe_probe",
        "    imported = True",
        "except ModuleNotFoundError:",
        "    imported = False",
        "data = {'safe_path': bool(sys.flags.safe_path),",
        "        'imported': imported, 'sys_path': list(sys.path)}",
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(data), encoding='utf-8')",
        "time.sleep(30)",
    ])
    cwd, scripts, site = tmp_path / "cwd", tmp_path / "scripts", tmp_path / "site"
    for directory in (cwd, scripts, site / "probe_pkg"):
        directory.mkdir(parents=True, exist_ok=True)
    for directory in (cwd, scripts):
        (directory / "decoy_safe_probe.py").write_text("IMPORTED = True\n", encoding="utf-8")
    (scripts / "probe.py").write_text(probe, encoding="utf-8")
    (site / "probe_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (site / "probe_pkg" / "__main__.py").write_text(probe, encoding="utf-8")
    output_path = tmp_path / "probe.json"
    if mode == "module":
        args = [sys.executable, "-P", "-m", "probe_pkg", str(output_path)]
    elif mode == "code":
        args = [sys.executable, "-P", "-c", probe, str(output_path)]
    else:
        args = [sys.executable, "-P", str(scripts / "probe.py"), str(output_path)]

    env = os.environ.copy()
    for key in list(env):
        if key.upper() == "PYTHONPATH":
            env.pop(key)
    env["PYTHONPATH"] = str(site)
    worker: Optional[RP.ManagedWorker] = None
    try:
        worker = RP.spawn_worker(
            args, env=env, stdout_path=tmp_path / "out.log",
            stderr_path=tmp_path / "err.log", cwd=str(cwd),
            handshake_timeout_s=8.0, cleanup_timeout_s=4.0,
        )
        deadline = time.monotonic() + 8.0
        while (not output_path.exists() or output_path.stat().st_size == 0):
            if worker.proc.poll() is not None:
                raise AssertionError(
                    f"safe-path worker 提前退出: {worker.proc.returncode}; "
                    f"stderr={(tmp_path / 'err.log').read_text(encoding='utf-8', errors='replace')}"
                )
            if time.monotonic() >= deadline:
                raise AssertionError("safe-path worker 未在期限内写入探针输出")
            time.sleep(0.02)
        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert data["safe_path"] is True
        assert data["imported"] is False
        paths = [os.path.abspath(entry) if entry else entry for entry in data["sys_path"]]
        assert "" not in paths
        forbidden = {cwd, scripts, Path(RP.__file__).resolve().parent}
        normalized = {os.path.normcase(os.path.abspath(entry)) for entry in paths if entry}
        assert os.path.normcase(str(site)) in normalized
        assert not ({os.path.normcase(str(path)) for path in forbidden} & normalized)
        result = RP.terminate_and_reap(worker, timeout_s=4.0)
        assert result.complete is True and result.state == RP.ReapState.CLEANED
    finally:
        if worker is not None and (
            worker.proc.poll() is None or worker.job is not None
        ):
            RP.terminate_and_reap(worker, timeout_s=2.0)


def test_unreaped_registration_and_spawn_share_atomic_gate(monkeypatch):
    import threading

    started, done = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def register() -> None:
        started.set()
        try:
            RP._set_unreaped(9901, "concurrent cleanup failure")
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=register, daemon=True)
    with RP._spawn_gate:
        worker.start()
        assert started.wait(1.0)
        assert not done.wait(0.15)
        assert 9901 not in RP.unreaped_workers()
    assert done.wait(1.0) and not errors
    assert 9901 in RP.unreaped_workers()

    # An admission launched while the gate is held must observe the failure
    # registration that won the same boundary, before any Job or Popen call.
    RP._unreaped.pop(9901, None)
    spawn_errors: list[BaseException] = []
    popen_calls: list[Any] = []
    spawn_started = threading.Event()
    monkeypatch.setattr(
        RP, "_popen_logged",
        lambda *args, **kwargs: popen_calls.append(args) or pytest.fail("Popen escaped gate"),
    )

    def admit() -> None:
        spawn_started.set()
        try:
            RP.spawn_worker(
                [sys.executable, "-c", "pass"], env=os.environ.copy(),
                stdout_path=Path("unused-stdout"), stderr_path=Path("unused-stderr"),
            )
        except BaseException as exc:
            spawn_errors.append(exc)

    entrant = threading.Thread(target=admit, daemon=True)
    with RP._spawn_gate:
        entrant.start()
        assert spawn_started.wait(1.0)
        time.sleep(0.05)
        RP._set_unreaped(9902, "won before admission")
        assert entrant.is_alive() and not popen_calls
    entrant.join(2.0)
    assert not entrant.is_alive() and not popen_calls
    assert len(spawn_errors) == 1
    assert isinstance(spawn_errors[0], RP.WorkerAdmissionBlocked)
    assert spawn_errors[0].unreaped.get(9902) == "won before admission"


@pytest.mark.parametrize(
    ("group_error", "complete"),
    [("", True), ("进程组在清理期限内未退出", False)],
)
def test_posix_late_returncode_still_requires_group_proof(
    monkeypatch, group_error, complete,
):
    proc = FakeProc(pid=811, returncode=None)
    worker = RP.ManagedWorker(
        proc, job=None, job_status="posix-process-group",
        launcher_pid=811, execution_pid=811,
    )
    proofs: list[int] = []

    def reap_returns_without_rc(proc, pgid, rc, deadline, errors):
        proc.returncode = 23  # only a later poll observes this late exit
        return None

    def observe_group(pgid, deadline):
        proofs.append(pgid)
        return group_error

    monkeypatch.setattr(RP.os, "name", "posix")
    monkeypatch.setattr(RP, "_reap_posix_group", reap_returns_without_rc)
    monkeypatch.setattr(RP, "_wait_posix_group_gone", observe_group)
    result = RP.terminate_and_reap(worker, timeout_s=0.2)
    assert proofs == [811]
    assert result.returncode == 23
    assert result.complete is complete
    if complete:
        assert result.state == RP.ReapState.CLEANED
        assert worker.cleanup_confirmed and 811 not in RP.unreaped_workers()
    else:
        assert result.state == RP.ReapState.CLEANUP_UNCONFIRMED
        assert group_error in result.first_unconfirmed_error
        assert not worker.cleanup_confirmed and 811 in RP.unreaped_workers()


def test_posix_reap_checks_group_even_when_root_already_exited(monkeypatch):
    proc = FakeProc(pid=812, returncode=17)
    signals: list[int] = []

    def fake_killpg(pgid, sig):
        assert pgid == 812
        signals.append(sig)
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr(RP.os, "killpg", fake_killpg, raising=False)
    monkeypatch.setattr(RP.signal, "SIGKILL", 9, raising=False)
    errors: list[str] = []
    rc = RP._reap_posix_group(
        proc, 812, 17, time.monotonic() + 0.2, errors,
    )
    assert rc == 17 and errors == []
    assert signals == [9, 0]


def test_darwin_posix_reap_handles_transient_zombie_eperm(monkeypatch):
    proc = FakeProc(pid=814, returncode=0)
    calls: list[int] = []

    def fake_killpg(pgid, sig):
        assert pgid == 814
        calls.append(sig)
        if sig == 9 or len(calls) == 2:
            raise PermissionError(1, "Operation not permitted")
        raise ProcessLookupError

    monkeypatch.setattr(RP.sys, "platform", "darwin")
    monkeypatch.setattr(RP.os, "killpg", fake_killpg, raising=False)
    monkeypatch.setattr(RP.signal, "SIGKILL", 9, raising=False)
    errors: list[str] = []
    rc = RP._reap_posix_group(
        proc, 814, 0, time.monotonic() + 0.2, errors,
    )
    assert rc == 0 and errors == []
    assert calls == [9, 0, 0]


def test_darwin_posix_reap_fails_on_persistent_eperm(monkeypatch):
    proc = FakeProc(pid=815, returncode=0)

    def fake_killpg(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(RP.sys, "platform", "darwin")
    monkeypatch.setattr(RP.os, "killpg", fake_killpg, raising=False)
    monkeypatch.setattr(RP.signal, "SIGKILL", 9, raising=False)
    errors: list[str] = []
    rc = RP._reap_posix_group(
        proc, 815, 0, time.monotonic() + 0.05, errors,
    )
    assert rc == 0
    assert any("终止进程组失败" in e for e in errors)
    assert any("确认进程组退出失败" in e for e in errors)


def test_emergency_posix_requires_group_gone_within_budget(monkeypatch):
    proc = FakeProc(pid=813, returncode=None)
    worker = RP.ManagedWorker(
        proc, job=None, job_status="posix-process-group",
        launcher_pid=813, execution_pid=813,
    )
    diagnostics: list[str] = []
    interrupts: list[BaseException] = []
    deadline = time.monotonic() + 0.2
    probes: list[tuple[int, float]] = []

    monkeypatch.setattr(RP.os, "name", "posix")
    monkeypatch.setattr(RP.os, "killpg", lambda pgid, sig: None, raising=False)
    monkeypatch.setattr(
        RP, "_wait_posix_group_gone",
        lambda pgid, until: probes.append((pgid, until)) or "进程组在清理期限内未退出",
    )
    outcome = RP._emergency_cleanup(worker, deadline, diagnostics, interrupts)
    assert proc.kill_calls >= 1 and probes == [(813, deadline)]
    assert not outcome.complete
    assert any("进程组在清理期限内未退出" in item for item in outcome.errors)


def test_popen_logged_publishes_spawn_before_log_close_failure(monkeypatch):
    import io

    class BrokenLog:
        def __init__(self, message: str) -> None:
            self.message = message

        def __enter__(self):
            return io.BytesIO()

        def __exit__(self, *args: Any) -> None:
            raise OSError(self.message)

    class LogPath:
        def __init__(self, message: str) -> None:
            self.message = message

        def open(self, mode: str) -> BrokenLog:
            assert mode == "wb"
            return BrokenLog(self.message)

    proc = FakeProc(pid=1201)
    spawned: list[Any] = []

    def fake_popen(argv, **kwargs):
        return proc

    monkeypatch.setattr(RP.subprocess, "Popen", fake_popen)
    with pytest.raises(OSError, match="log close failed"):
        RP._popen_logged(
            ["fake-worker"], env={}, stdout_path=LogPath("log close failed"),
            stderr_path=LogPath("second close failed"), cwd=None, spawned=spawned,
        )
    assert spawned == [proc]

    def fail_popen(argv, **kwargs):
        raise FileNotFoundError("missing worker executable")

    monkeypatch.setattr(RP.subprocess, "Popen", fail_popen)
    spawned.clear()
    with pytest.raises(FileNotFoundError, match="missing worker executable"):
        RP._popen_logged(
            ["fake-worker"], env={}, stdout_path=LogPath("close during failed spawn"),
            stderr_path=LogPath("second close during failed spawn"), cwd=None,
            spawned=spawned,
        )
    assert spawned == []


@pytest.mark.parametrize("kind", ["spawn_cleanup", "admission"])
def test_spawn_cleanup_error_does_not_rewrap_typed_evidence(monkeypatch, kind):
    worker, _ = _fake_worker(pid=1301)
    if kind == "spawn_cleanup":
        sentinel: BaseException = RP.WorkerSpawnCleanupError(
            RuntimeError("original unresolved"), worker=worker, unreaped={1301: "still held"},
        )
    else:
        sentinel = RP.WorkerAdmissionBlocked({1301: "still held"})

    def fail_cleanup(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(RP, "terminate_and_reap", fail_cleanup)
    assert RP._spawn_cleanup_error(
        worker, OSError("spawn failed"), 0.5,
    ) is sentinel


def test_run_managed_process_real_success_captures_logs_env_and_cwd(tmp_path):
    code = "\n".join([
        "import os, pathlib, sys",
        "print('managed-out:' + os.environ['ROCM_PROCESS_TEST_TOKEN'])",
        "print('managed-err', file=sys.stderr)",
        "pathlib.Path('ran-here.txt').write_text(os.getcwd(), encoding='utf-8')",
        "sys.exit(7)",
    ])
    env = dict(os.environ)
    env["ROCM_PROCESS_TEST_TOKEN"] = "captured"
    result = RP.run_managed_process(
        [sys.executable, "-c", code], timeout_s=10.0, cleanup_timeout_s=4.0,
        env=env, cwd=str(tmp_path),
    )
    assert result.returncode == 7 and result.managed is True
    assert result.args == (sys.executable, "-c", code)
    assert b"managed-out:captured" in result.stdout
    assert b"managed-err" in result.stderr
    assert (tmp_path / "ran-here.txt").read_text(encoding="utf-8") == str(tmp_path)
    assert RP.unreaped_workers() == {}


def test_run_managed_process_bounds_oversized_logs_and_keeps_diagnostic_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(RP, "_MAX_MANAGED_LOG_BYTES", 64)
    code = "\n".join([
        "import sys",
        "sys.stdout.buffer.write(b'x' * 1000 + b'OUT-TAIL')",
        "sys.stderr.buffer.write(b'y' * 1000 + b'ERR-TAIL')",
    ])
    result = RP.run_managed_process(
        [sys.executable, "-c", code], timeout_s=10.0, cleanup_timeout_s=4.0,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0
    assert len(result.stdout) == 64 and result.stdout.endswith(b"OUT-TAIL")
    assert len(result.stderr) == 64 and result.stderr.endswith(b"ERR-TAIL")
    assert result.stdout_truncated is True and result.stderr_truncated is True
    assert RP.unreaped_workers() == {}


def test_run_managed_process_real_timeout_raises_only_after_cleanup(tmp_path):
    code = (
        "import sys, time;"
        "print('probe-started', flush=True);"
        "sys.stderr.write('probe-pending'); sys.stderr.flush();"
        "time.sleep(30)"
    )
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        RP.run_managed_process(
            [sys.executable, "-c", code], timeout_s=1.0, cleanup_timeout_s=4.0,
            cwd=str(tmp_path),
        )
    elapsed = time.monotonic() - started
    assert 0.9 <= elapsed < 9.0
    assert b"probe-started" in (caught.value.output or b"")
    assert b"probe-pending" in (caught.value.stderr or b"")
    assert RP.unreaped_workers() == {}


def test_run_managed_process_preserves_ordinary_spawn_oserror(tmp_path):
    with pytest.raises(OSError) as caught:
        RP.run_managed_process(
            [str(tmp_path / "missing-worker.exe"), "-c", "pass"],
            timeout_s=1.0, cleanup_timeout_s=1.0,
        )
    assert not isinstance(
        caught.value, (RP.WorkerSpawnCleanupError, RP.WorkerAdmissionBlocked),
    )
    assert RP.unreaped_workers() == {}


def test_run_managed_process_propagates_admission_block():
    RP._set_unreaped(8801, "pre-existing unconfirmed worker")
    with pytest.raises(RP.WorkerAdmissionBlocked) as caught:
        RP.run_managed_process([sys.executable, "-c", "pass"], timeout_s=1.0)
    assert caught.value.reason_code == "cleanup_unconfirmed"
    assert caught.value.unreaped.get(8801) == "pre-existing unconfirmed worker"


@pytest.mark.parametrize("kind", ["spawn_cleanup", "admission"])
def test_run_managed_process_preserves_typed_cleanup_errors(monkeypatch, kind):
    worker, _ = _fake_worker(pid=710, returncode=0)
    monkeypatch.setattr(RP, "spawn_worker", lambda *args, **kwargs: worker)
    if kind == "spawn_cleanup":
        sentinel: BaseException = RP.WorkerSpawnCleanupError(
            RuntimeError("unconfirmed fixture"), worker=worker, unreaped={710: "held"},
        )
    else:
        sentinel = RP.WorkerAdmissionBlocked({710: "held"})

    def fail_reap(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(RP, "terminate_and_reap", fail_reap)
    with pytest.raises(type(sentinel)) as caught:
        RP.run_managed_process(["fake-worker"], timeout_s=1.0, cleanup_timeout_s=0.5)
    assert caught.value is sentinel


def test_run_managed_process_unconfirmed_timeout_is_cleanup_error(monkeypatch):
    worker, proc = _fake_worker(pid=720, returncode=None)

    def wait_times_out(timeout=None):
        raise subprocess.TimeoutExpired(["fake-worker"], timeout or 0.05)

    proc.wait = wait_times_out  # type: ignore[method-assign]
    monkeypatch.setattr(RP, "spawn_worker", lambda *args, **kwargs: worker)
    reap = RP.ProcessReapResult(
        pid=720, complete=False, returncode=None, terminated=True, job_used=True,
        error="Job query unavailable after timeout", state=RP.ReapState.CLEANUP_UNCONFIRMED,
    )
    monkeypatch.setattr(RP, "terminate_and_reap", lambda *args, **kwargs: reap)
    with pytest.raises(RP.WorkerSpawnCleanupError) as caught:
        RP.run_managed_process(["fake-worker"], timeout_s=0.05, cleanup_timeout_s=0.5)
    error = caught.value
    assert isinstance(error.original_error, subprocess.TimeoutExpired)
    assert error.reap is reap and error.reason_code == "cleanup_unconfirmed"
    assert "Job query unavailable after timeout" in str(error)


def test_run_managed_process_wraps_cleanup_exception_with_unreaped_evidence(monkeypatch):
    worker, _ = _fake_worker(pid=730, returncode=0)
    monkeypatch.setattr(RP, "spawn_worker", lambda *args, **kwargs: worker)
    RP._set_unreaped(8802, "held by failed timeout cleanup")

    def fail_reap(*args, **kwargs):
        raise OSError("cleanup backend crashed")

    monkeypatch.setattr(RP, "terminate_and_reap", fail_reap)
    with pytest.raises(RP.WorkerSpawnCleanupError) as caught:
        RP.run_managed_process(["fake-worker"], timeout_s=1.0, cleanup_timeout_s=0.5)
    error = caught.value
    assert isinstance(error.cleanup_error, OSError)
    assert error.reason_code == "cleanup_unconfirmed"
    assert error.unreaped.get(8802) == "held by failed timeout cleanup"
