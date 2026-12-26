"""Contract regressions for the isolated ROCm CPU fallback worker."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.align.backends import rocm_fallback as fallback
from kara_align.interfaces import Cancelled


REQUEST_ID = "0123456789abcdef0123456789abcdef"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _Proc:
    def __init__(self, actions) -> None:
        self._actions = list(actions)
        self._rc = None

    def poll(self):
        if self._actions:
            action = self._actions.pop(0)
            if callable(action):
                action()
            else:
                self._rc = action
        return self._rc


class _Cancel:
    def __init__(self, *, requested: bool = False) -> None:
        self.requested = requested

    def check(self) -> None:
        if self.requested:
            raise _Cancelled()


class _Cancelled(Exception):
    pass


def _write_progress(path: Path, pid: int, phase: str, fraction: float) -> None:
    fallback._write_progress(path, REQUEST_ID, phase, fraction)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["worker_pid"] == os.getpid()
    # _write_progress records the real process id; tests drive a synthetic pid.
    if pid != os.getpid():
        payload["worker_pid"] = pid
        path.write_text(json.dumps(payload), encoding="utf-8")


def _supervisor_paths(tmp_path: Path, pid: int):
    progress = tmp_path / "progress.json"
    stdout = tmp_path / "stdout.log"
    stderr = tmp_path / "stderr.log"
    stdout.write_bytes(b"")
    stderr.write_bytes(b"")
    _write_progress(progress, pid, "starting", 0.0)
    return progress, stdout, stderr


def _run_supervisor(monkeypatch, tmp_path, *, actions, pid=4242, cancel=None,
                    progress=None, budgets=None, stdout_size=0, touch_logs=True):
    clock = _Clock()
    monkeypatch.setattr(fallback, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))
    reaped = []

    class _Reap:
        complete = True

    monkeypatch.setattr(
        fallback, "terminate_and_reap",
        lambda worker, timeout_s: reaped.append((worker.pid, timeout_s)) or _Reap(),
    )
    progress_path, stdout, stderr = _supervisor_paths(tmp_path, pid)
    if not touch_logs:
        stdout.unlink()
        stderr.unlink()
    else:
        stdout.write_bytes(b"x" * stdout_size)
    worker = SimpleNamespace(pid=pid, proc=_Proc(actions), job_used=False)
    if budgets is None:
        budgets = fallback.CpuFallbackBudgets(
            startup_s=0.1, load_s=0.1, inference_s=0.1, commit_s=0.1,
            cleanup_s=0.1, total_s=0.3, poll_s=0.01,
        )
    return clock, reaped, lambda: fallback._supervise(
        worker, request_id=REQUEST_ID, progress_path=progress_path,
        stdout_path=stdout, stderr_path=stderr, budgets=budgets,
        cancel=cancel, progress=progress,
    )


def test_supervisor_accepts_normal_exit_and_missing_logs(monkeypatch, tmp_path):
    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, actions=[0], touch_logs=False,
    )
    rc, reap = run()
    assert rc == 0 and reap.complete is True
    assert reaped == [(4242, 0.1)]
    assert clock.sleeps == []


def test_supervisor_checks_log_limit_before_accepting_exit(monkeypatch, tmp_path):
    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, actions=[0], stdout_size=fallback._MAX_LOG_BYTES + 1,
    )
    with pytest.raises(fallback.CpuFallbackError) as raised:
        run()
    assert raised.value.stage == "cpu_log_limit"
    assert raised.value.reason_code == "cpu_log_limit"
    assert reaped == [] and clock.sleeps == []


def test_supervisor_rejects_nonregular_log_even_after_exit(monkeypatch, tmp_path):
    clock, reaped, run = _run_supervisor(monkeypatch, tmp_path, actions=[0])
    stdout = tmp_path / "stdout.log"
    stdout.unlink()
    stdout.mkdir()
    with pytest.raises(fallback.CpuFallbackError) as raised:
        run()
    assert raised.value.reason_code == "cpu_log_limit"
    assert reaped == []


def test_supervisor_deadline_wins_over_late_exited_success(monkeypatch, tmp_path):
    # The worker exits successfully only after the hard total deadline has
    # elapsed.  poll() returning 0 must not short-circuit the deadline check.
    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, actions=[None] * 100 + [0],
        budgets=fallback.CpuFallbackBudgets(
            startup_s=10, load_s=10, inference_s=10, commit_s=10,
            cleanup_s=0.1, total_s=0.05, poll_s=0.01,
        ),
    )
    with pytest.raises(fallback.CpuFallbackError) as raised:
        run()
    assert raised.value.stage == "cpu_starting"
    assert raised.value.reason_code == "cpu_timeout"
    assert clock.now > 0.05
    assert reaped == []


def test_supervisor_accepts_done_exit_within_grace(monkeypatch, tmp_path):
    def publish_done():
        _write_progress(tmp_path / "progress.json", 4242, "done", 1.0)

    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, actions=[publish_done, 0],
        budgets=fallback.CpuFallbackBudgets(
            startup_s=0.05, load_s=0.05, inference_s=0.05, commit_s=0.05,
            cleanup_s=0.1, total_s=0.05, poll_s=0.01,
        ),
    )
    rc, reap = run()
    assert rc == 0 and reap.complete is True
    # It published done without exiting, slept one poll interval, then exited
    # inside the bounded grace instead of being killed at the hard deadline.
    assert clock.sleeps == [0.01]
    assert reaped == [(4242, 0.1)]


def test_supervisor_reports_forward_phases_and_stops_on_progress_cancel(monkeypatch, tmp_path):
    observed = []
    pid = 4242
    progress_path = tmp_path / "progress.json"

    def advance(phase, fraction):
        return lambda: _write_progress(progress_path, pid, phase, fraction)

    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, pid=pid,
        actions=[advance("loading", 0.25), advance("inferencing", 0.25), advance("done", 1.0), 0],
        progress=lambda fraction, message, phase=None: observed.append((phase, fraction, message)),
    )
    rc, reap = run()
    assert rc == 0 and reap.complete is True
    assert [phase for phase, _, _ in observed] == ["loading", "inferencing", "done"]
    assert all("成功" not in message and "完成" not in message for _, _, message in observed)
    assert reaped == [(pid, 0.1)]

    observed.clear()
    cancel = _Cancel()

    def cancel_during_progress(fraction, message, phase=None):
        observed.append((phase, fraction))
        cancel.requested = True

    _, reaped, run = _run_supervisor(
        monkeypatch, tmp_path, cancel=cancel, progress=cancel_during_progress,
        actions=[lambda: _write_progress(progress_path, pid, "loading", 0.5), 0],
    )
    with pytest.raises(_Cancelled):
        run()
    assert observed == [("loading", 0.5)]
    assert reaped == []


def test_supervisor_keeps_done_below_completion_until_parent_validates(monkeypatch, tmp_path):
    observed = []
    clock, reaped, run = _run_supervisor(
        monkeypatch, tmp_path,
        actions=[lambda: _write_progress(tmp_path / "progress.json", 4242, "done", 1.0), 0],
        progress=lambda fraction, message, phase=None: observed.append((phase, fraction, message)),
    )
    rc, reap = run()
    assert rc == 0 and reap.complete is True
    assert [phase for phase, _, _ in observed] == ["done"]
    assert observed[0][1] == pytest.approx(0.94)
    assert all("成功" not in message and "完成" not in message for _, _, message in observed)
    assert reaped == [(4242, 0.1)]


def test_progress_writer_retries_transient_windows_replace_contention(monkeypatch, tmp_path):
    path = tmp_path / "progress.json"
    real_replace = fallback.os.replace
    calls = []

    def flaky_replace(source, destination):
        calls.append(Path(destination).name)
        if len(calls) < 3:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(fallback.os, "replace", flaky_replace)
    fallback._write_progress(path, REQUEST_ID, "done", 1.0)
    assert calls == ["progress.json"] * 3
    assert json.loads(path.read_text(encoding="utf-8"))["phase"] == "done"
    assert not list(tmp_path.glob("*.tmp"))


def test_progress_callback_compatibility_and_budget_plan(monkeypatch):
    calls = []
    callbacks = (
        (lambda value: calls.append(("one", value)), ("one", 0.5)),
        (lambda value, message: calls.append(("two", value, message)),
         ("two", 0.5, "running")),
        (lambda value, message, phase=None: calls.append(("kw", value, message, phase)),
         ("kw", 0.5, "running", "loading")),
    )
    for callback, expected in callbacks:
        fallback._call_progress(callback, 0.5, "running", "loading")
        assert calls[-1] == expected
    fallback._call_progress(lambda value, *, phase: calls.append(("phase", value, phase)), 0.5, "running", "loading")
    assert calls[-1] == ("phase", 0.5, "loading")
    small = fallback.default_cpu_fallback_budgets(audio_seconds=1.0, planned_chunks=0)
    large = fallback.default_cpu_fallback_budgets(audio_seconds=1.0, planned_chunks=20)
    assert small.inference_s >= 600.0 and large.inference_s > small.inference_s
    assert large.total_s == 30.0 + 300.0 + large.inference_s + 60.0
    with pytest.raises(ValueError):
        fallback.default_cpu_fallback_budgets(audio_seconds=1.0, planned_chunks=-1)


def _make_contract(tmp_path):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    snapshot = tmp_path / "model"
    snapshot.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    audio = np.zeros(64, dtype=np.float32)
    identity = os.path.normcase(str(snapshot.resolve()))
    entry = {
        "sample_rate": 16000, "do_normalize": False, "kernels": [4], "strides": [2],
        "vocab": {"a": 0, "b": 1, "c": 2, "d": 3}, "vocab_size": 4, "blank_id": 0,
        "word_delimiter": None, "special": [],
        "source_identity": identity, "source_fingerprint": "c" * 64,
    }
    expected = fallback._expected_cpu_contract(
        entry, audio, 123, chunk_s=20.0, context_s=3.0,
    )
    raw = {
        "protocol": fallback.CPU_FALLBACK_PROTOCOL, "request_id": REQUEST_ID,
        "parent_pid": 1234,
        "audio": str(work / "audio.npy"), "result": str(work / "result.npz"),
        "error": str(work / "error.json"), "progress": str(work / "progress.json"),
        "model_id": "fixture-model", "revision": None,
        "source_snapshot": str(snapshot.resolve()), "source_identity": identity,
        "source_fingerprint": "c" * 64, "origin_samples": 123,
        "chunk_s": 20.0, "context_s": 3.0, "delimiter_as_blank": True,
        "expected": expected,
    }
    np.save(work / "audio.npy", audio, allow_pickle=False)
    fallback._atomic_write_json(work / "request.json", raw)
    return raw, work


def test_parse_worker_request_rejects_malformed_and_out_of_range_fields(tmp_path):
    raw, work = _make_contract(tmp_path)
    parsed = fallback._parse_worker_request(copy.deepcopy(raw), work / "request.json")
    assert parsed["expected"]["planned_chunks"] == 1
    assert parsed["expected"]["expected_forward_calls"] == 1
    assert parsed["expected"]["kernels"] == [4] and parsed["expected"]["strides"] == [2]

    def expected_update(**updates):
        def mutate(value):
            value["expected"].update(updates)
        return mutate

    mutations = (
        lambda value: value.update(parent_pid=True),
        lambda value: value.update(parent_pid=1 << 63),
        lambda value: value.update(origin_samples=1 << 63),
        lambda value: value.update(origin_samples=124),
        lambda value: value.update(chunk_s=float("nan")),
        lambda value: value.update(chunk_s=21.0),
        lambda value: value.update(context_s=-1.0),
        lambda value: value.update(delimiter_as_blank=1),
        lambda value: value.update(source_snapshot="relative/model"),
        lambda value: value.update(source_identity="C:/not-the-snapshot"),
        lambda value: value.update(source_fingerprint="C" * 64),
        lambda value: value["expected"].update(frames=True),
        expected_update(frames=1 << 63),
        expected_update(expected_forward_calls=2),
        expected_update(planned_chunks=0),
        expected_update(origin_samples=124),
        expected_update(kernels=[True]),
        expected_update(metadata_digest="D" * 64),
        expected_update(extra="not-negotiabled"),
        lambda value: value["expected"].update(chunk_s=21.0),
        lambda value: value["expected"].update(source_identity="C:/other"),
    )
    for mutate in mutations:
        candidate = copy.deepcopy(raw)
        mutate(candidate)
        with pytest.raises(ValueError):
            fallback._parse_worker_request(candidate, work / "request.json")


def test_worker_rejects_invalid_request_before_importing_model(monkeypatch, tmp_path):
    raw, work = _make_contract(tmp_path)
    raw["origin_samples"] = 1 << 63
    fallback._atomic_write_json(work / "request.json", raw)
    monkeypatch.delenv(fallback.CPU_FALLBACK_ENV_FLAG, raising=False)
    assert fallback._worker_main(str(work / "request.json")) == 2
    error = json.loads((work / "error.json").read_text(encoding="utf-8"))
    assert error["stage"] == "request_validation"
    assert error["reason_code"] == "cpu_request_invalid"
    assert error["request_id"] == REQUEST_ID and error["worker_pid"] == os.getpid()

    raw, work = _make_contract(tmp_path / "valid")
    fallback._atomic_write_json(work / "request.json", raw)
    assert fallback._worker_main(str(work / "request.json")) == 1
    error = json.loads((work / "error.json").read_text(encoding="utf-8"))
    assert error["stage"] == "starting" and error["reason_code"] == "cpu_worker_failed"
    assert error["error_type"] == "RuntimeError"


def _valid_result(tmp_path):
    raw, work = _make_contract(tmp_path)
    expected = copy.deepcopy(raw["expected"])
    frames, vocab = expected["frames"], expected["vocab_size"]
    expected.update({
        "metadata_digest": "b" * 64, "source_fingerprint": "c" * 64,
    })
    logp = np.full((frames, vocab), -math.log(vocab), dtype=np.float32)
    payload = {
        "logp": logp,
        "protocol": np.array(fallback.CPU_FALLBACK_PROTOCOL),
        "request_id": np.array(REQUEST_ID),
        "worker_pid": np.int64(4242), "device": np.array("cpu"),
        "sample_rate": np.int64(expected["sample_rate"]),
        "hop_samples": np.int64(expected["hop_samples"]),
        "offset_samples": np.int64(0),
        "origin_samples": np.int64(expected["origin_samples"]),
        "blank_id": np.int64(expected["blank_id"]),
        "frames": np.int64(frames), "vocab_size": np.int64(vocab),
        "metadata_digest": np.array(expected["metadata_digest"]),
        "source_fingerprint": np.array(expected["source_fingerprint"]),
        "model_device_verified": np.array(True, dtype=np.bool_),
        "forward_calls": np.int64(expected["expected_forward_calls"]),
    }
    return payload, expected, work


def _save_result(path: Path, payload: dict, extra: dict | None = None) -> None:
    values = dict(payload)
    if extra:
        values.update(extra)
    np.savez(path, **values)


def test_validate_result_accepts_authentic_payload_and_rejects_tampering(tmp_path):
    payload, expected, work = _valid_result(tmp_path)
    path = work / "result.npz"
    _save_result(path, payload)
    logp, calls = fallback._validate_result(path, REQUEST_ID, expected, 4242)
    assert logp.shape == (expected["frames"], expected["vocab_size"])
    assert logp.dtype == np.dtype(np.float32) and logp.flags.c_contiguous
    assert calls == expected["expected_forward_calls"]

    cases = (
        ({"forward_calls": np.int64(expected["expected_forward_calls"] + 1)}, "forward count"),
        ({"model_device_verified": np.array(False, dtype=np.bool_)}, "attest"),
        ({"model_device_verified": np.array(True, dtype=np.int64)}, "attest"),
        ({"sample_rate": np.int32(expected["sample_rate"])}, "raw int64 scalar"),
        ({"logp": payload["logp"].astype(np.float64)}, "logp"),
        ({"logp": np.zeros_like(payload["logp"])}, "logp"),
        ({"protocol": np.array("evil")}, "protocol or request id"),
        ({"worker_pid": np.int64(9999)}, "worker pid mismatch"),
        ({"offset_samples": np.int64(1)}, "offset must be zero"),
        ({"metadata_digest": np.array("d" * 64)}, "model provenance"),
    )
    for changes, match in cases:
        candidate = dict(payload)
        candidate.update(changes)
        _save_result(path, candidate)
        with pytest.raises(ValueError, match=match):
            fallback._validate_result(path, REQUEST_ID, expected, 4242)

    _save_result(path, payload, {"unexpected": np.int64(1)})
    with pytest.raises(ValueError, match="unexpected result archive entries"):
        fallback._validate_result(path, REQUEST_ID, expected, 4242)
    _save_result(path, payload)
    too_small = dict(expected, result_max_bytes=16)
    with pytest.raises(ValueError, match="exceeds negotiated size"):
        fallback._validate_result(path, REQUEST_ID, too_small, 4242)
    with pytest.raises(ValueError, match="worker pid mismatch"):
        fallback._validate_result(path, REQUEST_ID, expected, 1111)


def _spawn_workspace_fixture(tmp_path):
    raw, work = _make_contract(tmp_path)
    snapshot = Path(raw["source_snapshot"])
    binding = SimpleNamespace(
        snapshot=str(snapshot),
        identity=raw["source_identity"],
        fingerprint=raw["source_fingerprint"],
    )
    meta = {
        "sample_rate": 16000,
        "do_normalize": False,
        "kernels": [4],
        "strides": [2],
        "vocab": {"a": 0, "b": 1, "c": 2, "d": 3},
        "vocab_size": 4,
        "blank_id": 0,
        "word_delimiter": None,
        "special": [],
        "source_identity": raw["source_identity"],
        "source_fingerprint": raw["source_fingerprint"],
        "model_source": binding,
    }
    backend = SimpleNamespace(
        model_id="fixture-model",
        revision=None,
        chunk_s=20.0,
        context_s=3.0,
        delimiter_as_blank=True,
        _runtime_evidence={},
        _recovery_metadata=lambda: meta,
    )
    audio = np.zeros(64, dtype=np.float32)
    return backend, audio


@pytest.mark.parametrize("stage", ["create", "assign", "resume"])
def test_worker_job_unavailable_propagates_unchanged_from_spawn_stage(
    monkeypatch, tmp_path, stage,
):
    backend, audio = _spawn_workspace_fixture(tmp_path)
    failure = fallback.WorkerJobUnavailable(
        f"injected Windows Job {stage} failure", stage=stage,
    )
    spawn_calls = []

    def refuse_spawn(*args, **kwargs):
        spawn_calls.append((args, kwargs))
        raise failure

    def must_not_reap(*_args, **_kwargs):
        pytest.fail("WorkerJobUnavailable must not trigger a second cleanup")

    monkeypatch.setattr(fallback, "spawn_worker", refuse_spawn)
    monkeypatch.setattr(fallback, "terminate_and_reap", must_not_reap)

    with pytest.raises(fallback.WorkerJobUnavailable) as caught:
        fallback.run_cpu_fallback_in_fresh_process(backend, audio, origin_samples=123)

    assert caught.value is failure
    assert failure.stage == stage
    assert failure.reason_code == "windows_job_unavailable"
    assert len(spawn_calls) == 1
    assert backend._runtime_evidence == {}


def test_worker_job_unavailable_propagates_unchanged_from_recovery_metadata(
    monkeypatch, tmp_path,
):
    backend, audio = _spawn_workspace_fixture(tmp_path)
    failure = fallback.WorkerJobUnavailable("metadata boundary unavailable", stage="create")

    def fail_metadata():
        raise failure

    backend._recovery_metadata = fail_metadata
    monkeypatch.setattr(
        fallback, "spawn_worker",
        lambda *_args, **_kwargs: pytest.fail("metadata failure must not spawn"),
    )
    with pytest.raises(fallback.WorkerJobUnavailable) as caught:
        fallback.run_cpu_fallback_in_fresh_process(backend, audio, origin_samples=123)
    assert caught.value is failure


def test_worker_job_unavailable_propagates_unchanged_from_contract_metadata(
    monkeypatch, tmp_path,
):
    raw, _work = _make_contract(tmp_path)
    failure = fallback.WorkerJobUnavailable("contract metadata unavailable", stage="create")
    audio = np.zeros(64, dtype=np.float32)

    def fail_fingerprint(_entry):
        raise failure

    monkeypatch.setattr(fallback, "metadata_fingerprint", fail_fingerprint)
    with pytest.raises(fallback.WorkerJobUnavailable) as caught:
        fallback._expected_cpu_contract(
            raw["expected"], audio, 123, chunk_s=20.0, context_s=3.0,
        )
    assert caught.value is failure


@pytest.mark.parametrize("kind", ["admission_blocked", "spawn_cleanup"])
def test_worker_boundary_failures_propagate_unchanged_from_contract_metadata(
    monkeypatch, tmp_path, kind,
):
    """Defensive P3: worker ownership failures must never become CPU fallback errors."""
    raw, _work = _make_contract(tmp_path)
    failure = (
        fallback.WorkerAdmissionBlocked({4242: "cleanup pending"})
        if kind == "admission_blocked"
        else fallback.WorkerSpawnCleanupError(RuntimeError("spawn failed"), detail="cleanup pending")
    )
    audio = np.zeros(64, dtype=np.float32)

    def fail_fingerprint(_entry):
        raise failure

    monkeypatch.setattr(fallback, "metadata_fingerprint", fail_fingerprint)
    with pytest.raises(type(failure)) as caught:
        fallback._expected_cpu_contract(
            raw["expected"], audio, 123, chunk_s=20.0, context_s=3.0,
        )
    assert caught.value is failure


def _boundary_failure(kind: str) -> BaseException:
    if kind == "worker_job_unavailable":
        return fallback.WorkerJobUnavailable("boundary job failure", stage="resume")
    if kind == "system_exit":
        return SystemExit(17)
    return Cancelled()


@pytest.mark.parametrize("boundary", ["tempdir", "prepare", "spawn", "validate"])
@pytest.mark.parametrize(
    "kind", ["worker_job_unavailable", "system_exit", "cancelled"],
)
def test_fallback_boundaries_preserve_nonwrappable_exceptions(
    monkeypatch, tmp_path, boundary, kind,
):
    backend, audio = _spawn_workspace_fixture(tmp_path)
    failure = _boundary_failure(kind)
    spawn_calls = []

    def must_not_reap(*_args, **_kwargs):
        pytest.fail("boundary exception must not cause a second cleanup")

    def refuse_spawn(*args, **kwargs):
        spawn_calls.append((args, kwargs))
        raise failure

    monkeypatch.setattr(fallback, "terminate_and_reap", must_not_reap)
    if boundary == "tempdir":
        class _FailingTempDir:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                raise failure

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(fallback.tempfile, "TemporaryDirectory", _FailingTempDir)
    elif boundary == "prepare":
        monkeypatch.setattr(
            fallback, "_atomic_write_json",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
        )
    elif boundary == "spawn":
        monkeypatch.setattr(fallback, "spawn_worker", refuse_spawn)
    else:
        monkeypatch.setattr(
            fallback, "spawn_worker",
            lambda *args, **kwargs: SimpleNamespace(
                pid=4242, job_status="none", job_used=False,
                proc=SimpleNamespace(poll=lambda: 0),
            ),
        )
        monkeypatch.setattr(
            fallback, "_supervise",
            lambda *args, **kwargs: (
                0, SimpleNamespace(complete=True, pid=4242, returncode=0),
            ),
        )
        monkeypatch.setattr(
            fallback, "_validate_result",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
        )

    with pytest.raises(type(failure)) as caught:
        fallback.run_cpu_fallback_in_fresh_process(backend, audio, origin_samples=123)

    assert caught.value is failure
    assert len(spawn_calls) == (1 if boundary == "spawn" else 0)
    assert backend._runtime_evidence == {}
