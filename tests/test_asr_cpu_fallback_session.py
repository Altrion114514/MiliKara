"""Job-scoped real-subprocess ASR CPU fallback session contracts.

The child interpreter receives the fake torch/transformers package only via
its test-site ``sitecustomize.py``.  Every test therefore exercises a fresh,
GPU-hidden native process and the production framed loopback IPC transport.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from kara_align import service as S
from kara_align.interfaces import Cancelled, CancelToken
from kara_align.align.backends import rocm_recovery as _rocm_recovery
from kara_align.align.backends.rocm_process import WorkerJobUnavailable
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.reading import audio_reading as audio_reading_module
from kara_align.reading.audio_reading import analyze_audio_readings
from kara_align.runtime_notices import notice_scope

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_asr_cpu_fallback import PRESET, TEXT, _FAKE_SITE, _audio  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_rocm_process_breaker():
    """Never leak a deliberately tripped parent breaker into another test."""
    _rocm_recovery._reset_rocm_recovery_state_for_tests()
    yield
    _rocm_recovery._reset_rocm_recovery_state_for_tests()


@pytest.fixture
def real_worker(tmp_path, monkeypatch):
    asr._reset_asr_snapshot_pins_for_tests()
    site = tmp_path / "fake_site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(textwrap.dedent(_FAKE_SITE), encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("tiny pinned fixture\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("MILIKARA_TEST_ASR_LOG", str(log))
    monkeypatch.setenv("MILIKARA_TEST_ASR_TEXT", TEXT)
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "ok")
    monkeypatch.delenv("MILIKARA_TEST_ASR_DELAY", raising=False)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snapshot)
    original_env = ACW._worker_environment

    def child_env():
        env = original_env()
        env["PYTHONPATH"] = str(site) + os.pathsep + env["PYTHONPATH"]
        return env

    monkeypatch.setattr(ACW, "_worker_environment", child_env)

    def events():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        yield SimpleNamespace(snapshot=snapshot, log=log, events=events)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def _budgets(**overrides):
    values = dict(startup_s=8, load_s=5, inference_s=5, commit_s=2,
                  cleanup_s=2, total_s=12, poll_s=0.02)
    values.update(overrides)
    return ACW.AsrCpuFallbackBudgets(**values)


def test_session_reuses_one_fresh_cpu_process_model_and_single_notice(real_worker, monkeypatch):
    updated = real_worker.snapshot.parent / "snapshot-updated"
    updated.mkdir()
    (updated / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (updated / "weights.txt").write_text("a newer on-disk snapshot\n", encoding="utf-8")
    lookups = []

    def find_snapshot(model_id):
        lookups.append(model_id)
        return real_worker.snapshot if len(lookups) == 1 else updated

    monkeypatch.setattr(asr, "find_local_snapshot", find_snapshot)
    notices, first, second = [], {}, {}
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        r1 = session.transcribe(
            _audio(), lyric_text="あいう", failure_stage="gpu_forward",
            failure_type="AsrGpuError", evidence=first,
        )
        r2 = session.transcribe(
            _audio(), lyric_text="かきく", failure_stage="gpu_device_probe",
            failure_type="AsrGpuError", evidence=second,
        )
        # Even if the mutable "latest" pointer changes, the second slice never
        # resolves or accepts another snapshot.
        assert lookups == [PRESET_MODEL_ID]
        assert session.closed is False
        session.close()
        session.close()

    assert r1.text == r2.text == TEXT
    assert r1.worker_pid == r2.worker_pid != os.getpid()
    assert r1.model_cache_hit is False and r2.model_cache_hit is True
    assert r1.notice_id == r2.notice_id == session.notice_id
    assert session.cleanup_confirmed is True and session.slices_completed == 2
    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) == 2
    assert Path(loads[0]["source"]).resolve() == real_worker.snapshot.resolve()
    assert all(e["pid"] == r1.worker_pid != os.getpid() for e in loads + forwards)
    assert all(e["worker"] == "1" and e["hip"] == "" and e["cuda_visible"] == "" for e in loads + forwards)
    assert all(e["device"] == "cpu" for e in forwards)
    assert not [e for e in events if e["pid"] == os.getpid()]

    assert second["fallback_used"] is True and second["effective_device"] == "cpu"
    assert second["fallback_isolated_process"] is True
    assert second["fallback_session_reused"] is True
    assert second["fallback_session_id"] == session.session_id
    assert second["fallback_worker_pid"] == r1.worker_pid
    assert second["fallback_worker_reaped"] is True
    assert second["fallback_worker_reap_pending"] is False
    assert second["fallback_cleanup_confirmed"] is True
    assert second["fallback_session_closed"] is True
    assert second["fallback_slices_completed"] == 2
    assert second["model_cache_hit"] is True
    assert second["fallback_model_snapshot"] == session.pin.path
    assert second["fallback_model_manifest_digest"] == session.pin.fingerprint
    assert len(second["attempts"]) == 1 and second["attempts"][-1]["session_reused"] is True
    assert "failure" not in second

    json.dumps(notices)
    assert {n["id"] for n in notices} == {session.notice_id}
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    terminal = [n for n in notices if n["state"] in {"resolved", "failed", "cancelled"}]
    assert len(terminal) == 1 and terminal[0]["stage"] == "cpu_completed"
    assert terminal[0]["meta"]["reaped"] is True and terminal[0]["meta"]["model_cache_reused"] is True
    assert terminal[0]["meta"]["slices_completed"] == 2
    assert terminal[0]["meta"]["shutdown_ack"] is True
    assert terminal[0]["meta"]["worker_pid"] == r1.worker_pid


PRESET_MODEL_ID = "sbintuitions/kana-whisper"


def test_session_mutated_snapshot_rejects_next_slice_and_keeps_failed_notice(real_worker):
    notices = []
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        first = session.transcribe(_audio(), lyric_text="あいう", evidence={})
        before = real_worker.events()
        assert len([e for e in before if e["op"] == "model_forward"]) == 1
        (real_worker.snapshot / "weights.txt").write_text("tampered weights\n", encoding="utf-8")
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.transcribe(_audio(), lyric_text="かきく", evidence={})
        session.close()

    assert caught.value.reason_code == "cpu_prepare_failed" and caught.value.cleanup is False
    assert session.closed is True and session.cleanup_confirmed is True
    after = real_worker.events()
    assert len([e for e in after if e["op"] == "model_load"]) == 1
    assert len([e for e in after if e["op"] == "model_forward"]) == 1
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[-1]["state"] == "failed"
    assert not any(n["state"] == "resolved" for n in notices)
    assert notices[-1]["meta"]["reaped"] is True
    assert first.model_cache_hit is False


def test_session_failure_after_a_successful_slice_never_resolves(real_worker):
    notices = []
    first_evidence = {}
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        first = session.transcribe(_audio(), lyric_text="あいう", evidence=first_evidence)
        assert first.model_cache_hit is False
        # This fails validation in the parent before any second inference; the
        # already-loaded worker must still be reaped and the notice must fail.
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.transcribe(_audio(), lyric_text="x" * 70000, evidence={})
    assert caught.value.reason_code == "cpu_prepare_failed" and caught.value.cleanup is False
    assert first_evidence["fallback_worker_reaped"] is True
    assert first_evidence["fallback_cleanup_confirmed"] is True
    assert session.closed is True and session.cleanup_confirmed is True
    events = real_worker.events()
    assert len([e for e in events if e["op"] == "model_load"]) == 1
    assert len([e for e in events if e["op"] == "model_forward"]) == 1
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["reason"] == "cpu_prepare_failed"
    assert not any(n["state"] == "resolved" for n in notices)
    assert not any(n["state"] == "cancelled" for n in notices)


def test_session_cancellation_reaps_same_worker_and_never_resolves(real_worker, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "slow")
    monkeypatch.setenv("MILIKARA_TEST_ASR_DELAY", "8")
    token, notices = CancelToken(), []
    session = ACW.AsrCpuFallbackSession(
        preset_name=PRESET, budgets=_budgets(inference_s=10, total_s=15),
    )

    def cancel_when_inferencing():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(n.get("state") == "active" and n.get("stage") == "cpu_inferencing" for n in notices):
                token.cancel()
                return
            time.sleep(0.02)

    thread = threading.Thread(target=cancel_when_inferencing, daemon=True)
    thread.start()
    started = time.monotonic()
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            session.transcribe(_audio(), lyric_text="あいう", cancel=token, evidence={})
        session.close()
    elapsed = time.monotonic() - started
    thread.join(1)
    assert elapsed < 4.0
    assert session.closed is True and session.cleanup_confirmed is True
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[-1]["state"] == "cancelled" and notices[-1]["stage"] == "cpu_cancelled"
    assert notices[-1]["meta"]["reaped"] is True
    assert not any(n["state"] == "resolved" for n in notices)
    assert not [e for e in real_worker.events() if e["op"] == "forward_returned"]


def test_session_worker_child_failure_has_truthful_failed_terminal(real_worker, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "cpu_forward_fail")
    notices, evidence = [], {}
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.transcribe(_audio(), lyric_text="あいう", evidence=evidence)
    assert caught.value.reason_code == "cpu_forward_failed" and caught.value.cleanup is False
    assert session.closed is True and session.cleanup_confirmed is True
    events = real_worker.events()
    assert len([e for e in events if e["op"] == "model_load"]) == 1
    assert len([e for e in events if e["op"] == "model_forward"]) == 1
    assert "fallback_worker_reaped" not in evidence
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[-1]["state"] == "failed" and notices[-1]["stage"] == "cpu_failed"
    assert notices[-1]["reason"] == "cpu_forward_failed"
    assert notices[-1]["meta"]["reaped"] is True
    assert not any(n["state"] == "resolved" for n in notices)


def test_session_unconfirmed_cleanup_is_non_soft_and_close_keeps_raising(real_worker, monkeypatch):
    pid = os.getpid() + 100000

    def fake_spawn(command, **kwargs):
        return SimpleNamespace(pid=pid, proc=SimpleNamespace(poll=lambda: None))

    def unconfirmed(worker, timeout_s=0):
        return SimpleNamespace(complete=False, pid=worker.pid)

    monkeypatch.setattr(ACW, "spawn_worker", fake_spawn)
    monkeypatch.setattr(ACW, "terminate_and_reap", unconfirmed)
    notices = []
    session = ACW.AsrCpuFallbackSession(
        preset_name=PRESET, budgets=_budgets(startup_s=0.08, total_s=0.5),
    )
    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.transcribe(_audio(), lyric_text="あいう", evidence={})
        with pytest.raises(ACW.AsrCpuFallbackError) as repeated:
            session.close()
    assert caught.value.reason_code == "cleanup_unconfirmed" and caught.value.cleanup is True
    assert repeated.value is caught.value
    assert session.closed is True and session.cleanup_confirmed is False
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[-1]["state"] == "failed" and notices[-1]["stage"] == "cpu_cleanup_failed"
    assert notices[-1]["reason"] == "cleanup_unconfirmed"
    assert notices[-1]["meta"]["reaped"] is False and notices[-1]["meta"]["cleanup_unconfirmed"] is True
    assert not any(n["state"] == "resolved" for n in notices)


@pytest.mark.parametrize("stage", ["create", "assign", "resume"])
def test_session_windows_job_unavailable_keeps_original_error_and_failed_terminal(
    real_worker, monkeypatch, stage,
):
    assert ACW.WorkerJobUnavailable is WorkerJobUnavailable
    failure = WorkerJobUnavailable(
        f"injected Windows Job {stage} infrastructure failure", stage=stage,
    )
    spawn_calls = []

    def refused(*args, **kwargs):
        spawn_calls.append((args, kwargs))
        raise failure

    monkeypatch.setattr("kara_align.reading.asr_cpu_worker.spawn_worker", refused)
    notices = []
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        with pytest.raises(WorkerJobUnavailable) as caught:
            session.transcribe(_audio(), lyric_text="あいう", evidence={})
        session.close()
        session.close()

    assert caught.value is failure
    assert failure.stage == stage and failure.reason_code == "windows_job_unavailable"
    assert len(spawn_calls) == 1
    assert session.closed is True and session.cleanup_confirmed is True
    assert session.worker_pid is None and session.slices_completed == 0
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[0]["state"] == "pending"
    terminal = notices[-1]
    assert terminal["state"] == "failed" and terminal["stage"] == "cpu_failed"
    assert terminal["reason"] == "windows_job_unavailable"
    meta = terminal["meta"]
    assert meta["outcome"] == "failed" and meta["failed_stage"] == stage
    assert meta["reason_code"] == "windows_job_unavailable"
    assert meta["reaped"] is True and meta["cleanup_confirmed"] is True
    assert meta["cleanup_unconfirmed"] is False
    assert [n["state"] for n in notices].count("failed") == 1
    assert not any(n["state"] in {"resolved", "cancelled"} for n in notices)
    assert real_worker.events() == []


def test_unused_session_closes_silently_on_cancel_without_spawning(real_worker):
    token, notices = CancelToken(), []
    token.cancel()
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            session.transcribe(_audio(), cancel=token, evidence={})
        session.close()
    assert session.closed is True and session.cleanup_confirmed is True
    assert notices == [] and real_worker.events() == []


def test_rocm_bare_cuda_canonical_failure_notifies_and_runs_real_cpu_worker(
    real_worker, monkeypatch,
):
    """P2-C: a bare-cuda normalization error is a typed ROCm failure, not a raw GPU error."""
    notices, evidence = [], {}
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), SimpleNamespace()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda")

    def cannot_resolve_bare_cuda(device, *, torch=None):
        assert device == "cuda"
        raise asr.GpuInferenceError("ROCm bare cuda current-device query failed")

    monkeypatch.setattr(asr, "canonical_cuda_device", cannot_resolve_bare_cuda)
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        result = asr.transcribe_slice(
            _audio(), preset=PRESET, device="cuda", lyric_text="あいう",
            evidence_out=evidence, fallback_session=session,
        )
        session.close()

    assert result == TEXT
    assert evidence["fallback_used"] is True and evidence["effective_device"] == "cpu"
    assert evidence["fallback_reason"] == "AsrGpuError"
    assert evidence["fallback_primary_failure_stage"] == "gpu_device_probe"
    assert evidence["attempts"][-1]["outcome"] == "succeeded"
    assert "failure" not in evidence
    assert evidence["model_snapshot_fingerprint"] == session.pin.fingerprint
    assert Path(evidence["fallback_model_snapshot"]).resolve() == real_worker.snapshot.resolve()
    assert evidence["fallback_model_manifest_digest"] == session.pin.fingerprint
    events = real_worker.events()
    assert [e["op"] for e in events].count("model_load") == 1
    assert [e["op"] for e in events].count("model_forward") == 1
    assert all(e["device"] == "cpu" and e["pid"] != os.getpid() for e in events if "device" in e)
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    assert any(n["stage"] == "cpu_loading" for n in notices)
    assert len([n for n in notices if n["state"] in {"resolved", "failed", "cancelled"}]) == 1
    assert session.cleanup_confirmed is True


def test_rocm_breaker_second_line_reuses_session_worker_and_expected_snapshot(
    real_worker, monkeypatch,
):
    """P2-A/P1-B: after the first GPU fault, the next line is still served by one worker/pin."""
    updated = real_worker.snapshot.parent / "snapshot-updated"
    updated.mkdir()
    (updated / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (updated / "weights.txt").write_text("newer replacement snapshot\n", encoding="utf-8")
    lookups = []

    def changing_snapshot(model_id):
        lookups.append(model_id)
        return real_worker.snapshot if len(lookups) == 1 else updated

    monkeypatch.setattr(asr, "find_local_snapshot", changing_snapshot)
    state = {"breaker": False}
    entered = []
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: state["breaker"])

    def trip_breaker(device, exc):
        entered.append((device, type(exc).__name__))
        state["breaker"] = True

    monkeypatch.setattr(asr, "enter_rocm_failure", trip_breaker)
    monkeypatch.setattr(asr, "_prep_slice", lambda audio, *, min_s=0.5: audio)
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), SimpleNamespace()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    dispatched = []

    def failing_rocm(_preset, _audio, device, _cancel, evidence=None):
        dispatched.append(device)
        raise asr.AsrGpuError(
            "HIP kernel execution failed", stage="gpu_forward", requested_device="cuda:0",
            actual_device="cuda:0", cause_type="RuntimeError",
        )

    monkeypatch.setattr(asr, "_transcribe_whisper", failing_rocm)
    notices, first_evidence, second_evidence = [], {}, {}
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        r1 = asr.transcribe_slice(
            _audio(), preset=PRESET, device="auto", lyric_text="あいう",
            evidence_out=first_evidence, fallback_session=session,
        )
        assert state["breaker"] is True
        r2 = asr.transcribe_slice(
            _audio(), preset=PRESET, device="auto", lyric_text="かきく",
            evidence_out=second_evidence, fallback_session=session,
        )
        session.close()

    assert r1 == r2 == TEXT
    assert dispatched == ["cuda:0"]
    assert entered == [("cuda:0", "AsrGpuError")]
    assert lookups == [PRESET_MODEL_ID]
    pin = session.pin
    assert pin.path == str(real_worker.snapshot.resolve())
    for evidence, failure_stage, slices_completed in (
        (first_evidence, "gpu_forward", 1),
        (second_evidence, "gpu_forward", 2),
    ):
        assert evidence["fallback_reason"] == "AsrGpuError"
        assert evidence["fallback_primary_failure_stage"] == failure_stage
        assert "failure" not in evidence
        assert evidence["model_snapshot"] == pin.path
        assert evidence["model_snapshot_fingerprint"] == pin.fingerprint
        assert Path(evidence["fallback_model_snapshot"]).resolve() == Path(pin.path).resolve()
        assert evidence["fallback_model_manifest_digest"] == pin.fingerprint
        assert evidence["fallback_used"] is True and evidence["effective_device"] == "cpu"
        assert evidence["fallback_worker_reaped"] is True
        assert evidence["fallback_slices_completed"] == slices_completed
    assert first_evidence["fallback_session_reused"] is False
    assert second_evidence["fallback_session_reused"] is True
    assert second_evidence["fallback_worker_pid"] == first_evidence["fallback_worker_pid"]
    events = real_worker.events()
    assert [e["op"] for e in events].count("model_load") == 1
    assert [e["op"] for e in events].count("model_forward") == 2
    assert len({e["pid"] for e in events}) == 1
    assert all(Path(e["source"]).resolve() == real_worker.snapshot.resolve() for e in events if "source" in e)
    assert {n["id"] for n in notices} == {session.notice_id}
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    assert len([n for n in notices if n["state"] in {"resolved", "failed", "cancelled"}]) == 1


def test_close_after_downstream_failure_reaps_worker_and_preserves_original_error(real_worker):
    notices, evidence = [], {}
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        assert session.transcribe(_audio(), lyric_text="あいう", evidence=evidence).text == TEXT
        assert evidence["fallback_worker_reap_pending"] is True
        assert evidence["fallback_worker_reaped"] is False
        upstream = ValueError("downstream alignment failed after ASR")
        with pytest.raises(ValueError) as caught:
            try:
                raise upstream
            finally:
                session.close(error=upstream)

    assert caught.value is upstream
    assert session.closed is True and session.cleanup_confirmed is True
    assert evidence["fallback_worker_reaped"] is True
    assert evidence["fallback_worker_reap_pending"] is False
    assert evidence["fallback_cleanup_confirmed"] is True
    assert evidence["fallback_session_terminal_reason"] == "task_failed_after_cpu_fallback"
    assert len(notices) >= 2
    assert len({n["id"] for n in notices}) == 1
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["reason"] == "task_failed_after_cpu_fallback"
    assert notices[-1]["meta"]["upstream_error_type"] == "ValueError"
    assert not any(n["state"] == "resolved" for n in notices)
    assert [e["op"] for e in real_worker.events()].count("model_load") == 1


def test_session_prepare_poison_is_typed_source_error_without_fake_gpu_fallback(real_worker, monkeypatch):
    # No GPU operation or failure happened yet.  Discovering tampering while
    # pinning the source is a typed source error, not a ROCm failure: it must
    # not emit a fallback notice or permanently close the reusable session.
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    notices, evidence = [], {}
    session = ACW.AsrCpuFallbackSession(
        preset_name=PRESET, budgets=_budgets(), snapshot_path=str(real_worker.snapshot),
    )
    with notice_scope(notices.append):
        pin = session.prepare_before_gpu()
        assert pin is not None and pin.fingerprint
        (real_worker.snapshot / "weights.txt").write_text("poisoned after pin\n", encoding="utf-8")
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            asr.transcribe_slice(
                _audio(), preset=PRESET, device="auto", lyric_text="あいう",
                evidence_out=evidence, fallback_session=session,
            )

    failure = caught.value
    assert failure.stage == "cpu_prepare" and failure.reason_code == "cpu_prepare_failed"
    assert failure.cleanup is False and isinstance(failure.__cause__, ValueError)
    assert failure.source_failure is True and failure.gpu_failure_confirmed is False
    assert session.closed is False and session.cleanup_confirmed is False
    assert session.gpu_failure_confirmed is False and session.cpu_route_locked is False
    assert real_worker.events() == []
    reported = evidence["failure"]
    assert reported["type"] == "AsrCpuFallbackError"
    assert reported["stage"] == "cpu_prepare" and reported["reason_code"] == "cpu_prepare_failed"
    assert reported["cleanup"] is False and reported["cause_type"] == "ValueError"
    assert reported["model_snapshot"] == pin.path
    assert reported["model_snapshot_fingerprint"] == pin.fingerprint
    assert "fallback_session_closed" not in evidence
    assert "fallback_session_terminal_reason" not in evidence
    assert notices == []
    # The caller can still dispose the never-started job-scoped session cleanly.
    session.close()
    assert session.closed is True and session.cleanup_confirmed is True


def test_session_missing_source_is_typed_source_error_and_never_spawns(real_worker, tmp_path, monkeypatch):
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", lambda: False)
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    notices, evidence = [], {}
    missing = tmp_path / "missing-snapshot"
    session = ACW.AsrCpuFallbackSession(
        preset_name=PRESET, budgets=_budgets(), snapshot_path=str(missing),
    )
    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            asr.transcribe_slice(
                _audio(), preset=PRESET, device="cuda:0", lyric_text="あいう",
                evidence_out=evidence, fallback_session=session,
            )

    failure = caught.value
    assert failure.stage == "cpu_setup" and failure.reason_code == "cpu_source_unavailable"
    assert failure.cleanup is False and isinstance(failure.__cause__, FileNotFoundError)
    assert failure.source_failure is True and failure.gpu_failure_confirmed is False
    assert session.closed is False and session.cleanup_confirmed is False
    assert session.gpu_failure_confirmed is False and session.cpu_route_locked is False
    assert real_worker.events() == []
    reported = evidence["failure"]
    assert reported["type"] == "AsrCpuFallbackError"
    assert reported["stage"] == "cpu_setup" and reported["reason_code"] == "cpu_source_unavailable"
    assert reported["cleanup"] is False and reported["cause_type"] == "FileNotFoundError"
    assert "fallback_session_closed" not in evidence
    assert "fallback_session_terminal_reason" not in evidence
    assert notices == []
    session.close()
    assert session.closed is True and session.cleanup_confirmed is True


def _connected_tcp_session():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    try:
        client = socket.create_connection(listener.getsockname(), timeout=2)
        server, _ = listener.accept()
    finally:
        listener.close()
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    session._sock = server
    session._worker = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None))
    return session, client


def _send_parts(client, parts):
    errors = []

    def send():
        try:
            for data, pause_s in parts:
                client.sendall(data)
                if pause_s:
                    time.sleep(pause_s)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    return thread, errors


def test_recv_until_keeps_partial_frames_across_real_tcp_poll_timeouts():
    """A length or JSON fragment arriving after poll_s must not be discarded."""
    session, client = _connected_tcp_session()
    header = {"type": "status", "phase": "inferencing", "meta": "きょうの運命" * 8}
    raw = json.dumps(header, ensure_ascii=False).encode("utf-8")
    payload_len = ACW._IPC_LENGTH.pack(0)
    parts = [
        (ACW._IPC_LENGTH.pack(len(raw))[:2], 0),
        (ACW._IPC_LENGTH.pack(len(raw))[2:], 0.09),
        (raw[:3], 0.04),
        (raw[3:11], 0.04),
        (raw[11:], 0.04),
        (payload_len[:1], 0.05),
        (payload_len[1:3], 0.05),
        (payload_len[3:], 0),
    ]
    thread, errors = _send_parts(client, parts)
    try:
        received = session._recv_until(time.monotonic() + 2.0, None)
        thread.join(timeout=2.0)
    finally:
        session._close_socket()
        client.close()
    assert not errors
    assert received == header


def test_recv_until_retains_complete_tail_frames_in_same_tcp_read():
    """One socket read may contain multiple frames; leftovers stay buffered."""
    session, client = _connected_tcp_session()
    headers = [
        {"type": "status", "phase": "loading", "progress": 0.5},
        {"type": "result", "call_index": 3, "text": "この運命を"},
    ]
    wire = b"".join(
        ACW._IPC_LENGTH.pack(len(raw)) + raw + ACW._IPC_LENGTH.pack(0)
        for raw in (json.dumps(item, ensure_ascii=False).encode("utf-8") for item in headers)
    )
    thread, errors = _send_parts(client, [(wire, 0)])
    try:
        first = session._recv_until(time.monotonic() + 1.0, None)
        second = session._recv_until(time.monotonic() + 1.0, None)
        thread.join(timeout=1.0)
    finally:
        session._close_socket()
        client.close()
    assert not errors
    assert [first, second] == headers


def test_recv_frame_retains_length_json_payload_and_tail_across_timeouts():
    """The blocking worker-side reader survives short socket.timeout periods."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    try:
        client = socket.create_connection(listener.getsockname(), timeout=2)
        server, _ = listener.accept()
    finally:
        listener.close()
    server.settimeout(0.02)
    header = {"type": "transcribe", "call_index": 7}
    raw = json.dumps(header).encode("utf-8")
    payload = b"\x00\x01pinned-audio-payload\xfe\xff"
    wire = ACW._IPC_LENGTH.pack(len(raw)) + raw + ACW._IPC_LENGTH.pack(len(payload)) + payload
    splits = [2, 4, 8, len(raw) + 6, len(raw) + 9, len(wire) - 3, len(wire)]
    parts = []
    start = 0
    for end in splits:
        parts.append((wire[start:end], 0.05))
        start = end
    thread, errors = _send_parts(client, parts)
    try:
        got_header, got_payload = ACW._recv_frame(server, max_payload=1024)
        thread.join(timeout=2.0)
    finally:
        server.close()
        client.close()
    assert not errors
    assert got_header == header
    assert got_payload == payload


def _audio_reading_project(tmp_path):
    root = tmp_path / "session-reading-project"
    h = S.create_dir(root, "song", mode="lrc")
    wav = tmp_path / "session-reading.wav"
    duration_s, sr = 3.2, 16000
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    pcm = np.clip(
        0.2 * np.sin(2 * np.pi * 440.0 * t) * 32767.0, -32768, 32767,
    ).astype(np.int16)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    S.add_media(h, wav, "original", filename="session-reading.wav")
    pv = S.parse_lyrics(
        h, "[00:00.20]この運命を\n[00:01.45]あの奇跡を\n", mode="lrc",
    )
    S.apply_lyrics(h, pv["preview_id"])
    S.calibration_op(h, "confirm-zero")
    return h


def test_audio_reading_run_reuses_real_worker_across_rocm_lines_and_one_notice(
    real_worker, tmp_path, monkeypatch,
):
    """The production reader hosts one prepared lazy session for the whole run."""
    h = _audio_reading_project(tmp_path)
    tripped = {"value": False}
    gpu_calls = []

    def rocm_broken():
        return tripped["value"]

    def failing_gpu(_preset, _audio, device, _cancel, evidence=None):
        gpu_calls.append(str(device))
        tripped["value"] = True
        raise asr.AsrGpuError(
            "injected ROCm forward failure", stage="gpu_forward",
            requested_device="auto", actual_device=str(device), cause_type="RuntimeError",
        )

    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(asr, "rocm_process_requires_recovery", rocm_broken)
    monkeypatch.setattr(
        asr, "_record_rocm_process_failure",
        lambda _device, _exc: tripped.__setitem__("value", True),
    )
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(
        asr, "canonical_cuda_device", lambda device, *, torch=None: device,
    )
    monkeypatch.setattr(asr, "_transcribe_whisper", failing_gpu)
    notices = []
    with notice_scope(notices.append):
        out = analyze_audio_readings(
            h, preset=PRESET, device="auto", use_ctc_verify=False,
            cancel=CancelToken(),
        )

    assert gpu_calls == ["cuda:0"]
    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1
    assert len(forwards) >= 2
    worker_pids = {e["pid"] for e in events if e["op"] in {"model_load", "model_forward"}}
    assert len(worker_pids) == 1 and os.getpid() not in worker_pids
    assert all(e["worker"] == "1" for e in loads + forwards)
    assert {n["id"] for n in notices} and len({n["id"] for n in notices}) == 1
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    assert any(n["state"] == "active" for n in notices)
    assert notices[-1]["meta"]["reaped"] is True
    assert notices[-1]["meta"]["slices_completed"] == len(forwards)
    assert out["audio_meta"]["requested_device"] == "auto"


def _install_rocm_reading_runtime(monkeypatch):
    """Use a real fallback worker while injecting only the parent GPU fault."""
    tripped = {"value": False}
    gpu_calls = []

    def failing_gpu(_preset, _audio, device, _cancel, evidence=None):
        gpu_calls.append(str(device))
        tripped["value"] = True
        raise asr.AsrGpuError(
            "injected ROCm forward failure", stage="gpu_forward",
            requested_device="auto", actual_device=str(device), cause_type="RuntimeError",
        )

    monkeypatch.setattr(asr, "_ASR_CACHE", {})
    monkeypatch.setattr(asr, "_import_ml", lambda: (SimpleNamespace(), object()))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: True)
    monkeypatch.setattr(
        asr, "rocm_process_requires_recovery", lambda: tripped["value"],
    )
    monkeypatch.setattr(
        asr, "_record_rocm_process_failure",
        lambda _device, _exc: tripped.__setitem__("value", True),
    )
    monkeypatch.setattr(asr, "resolve_device", lambda _device: "cuda:0")
    monkeypatch.setattr(
        asr, "canonical_cuda_device", lambda device, *, torch=None: device,
    )
    monkeypatch.setattr(asr, "_transcribe_whisper", failing_gpu)
    return gpu_calls


def _capture_real_fallback_sessions(monkeypatch):
    sessions = []
    original_session_class = ACW.AsrCpuFallbackSession

    def capturing_session(*args, **kwargs):
        session = original_session_class(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(ACW, "AsrCpuFallbackSession", capturing_session)
    return sessions


def test_audio_reading_validation_failure_after_cpu_fallback_never_resolves_and_reaps(
    real_worker, tmp_path, monkeypatch,
):
    """P1 notice ordering: a throwing post-ASR validator must fail the notice."""
    h = _audio_reading_project(tmp_path)
    gpu_calls = _install_rocm_reading_runtime(monkeypatch)
    sessions = _capture_real_fallback_sessions(monkeypatch)
    previews_before = set(h.previews)

    def reject_patch(_lyrics, _patch, _extra):
        raise ValueError("final reading validation rejected")

    monkeypatch.setattr(audio_reading_module.reading_ai, "validate_patch", reject_patch)
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(ValueError, match="final reading validation rejected"):
            analyze_audio_readings(
                h, preset=PRESET, device="auto", use_ctc_verify=False,
                cancel=CancelToken(),
            )

    assert gpu_calls == ["cuda:0"]
    assert len(sessions) == 1
    session = sessions[0]
    assert session.closed is True and session.cleanup_confirmed is True
    assert session.worker_pid is not None and session.worker_pid != os.getpid()
    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) >= 2
    assert {e["pid"] for e in loads + forwards} == {session.worker_pid}
    assert session.slices_completed == len(forwards)
    assert set(h.previews) == previews_before

    fallback_notices = [n for n in notices if n["kind"] == "rocm_cpu_fallback"]
    assert fallback_notices and len(fallback_notices) == len(notices)
    assert len({n["id"] for n in fallback_notices}) == 1
    assert fallback_notices[0]["state"] == "pending"
    assert not any(n["state"] == "resolved" for n in fallback_notices)
    terminal = fallback_notices[-1]
    assert terminal["state"] == "failed" and terminal["stage"] == "cpu_job_failed"
    assert terminal["reason"] == "task_failed_after_cpu_fallback"
    assert terminal["meta"]["outcome"] == "failed_after_cpu_fallback"
    assert terminal["meta"]["upstream_error_type"] == "ValueError"
    assert terminal["meta"]["reaped"] is True


def test_audio_reading_cancellation_during_validation_never_resolves_and_reaps(
    real_worker, tmp_path, monkeypatch,
):
    """P1 notice ordering: cancellation after worker inference is not resolved."""
    h = _audio_reading_project(tmp_path)
    gpu_calls = _install_rocm_reading_runtime(monkeypatch)
    sessions = _capture_real_fallback_sessions(monkeypatch)
    previews_before = set(h.previews)
    cancel = CancelToken()
    original_validate = audio_reading_module.reading_ai.validate_patch

    def validate_then_cancel(*args, **kwargs):
        report = original_validate(*args, **kwargs)
        cancel.cancel()
        return report

    monkeypatch.setattr(
        audio_reading_module.reading_ai, "validate_patch", validate_then_cancel,
    )
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            analyze_audio_readings(
                h, preset=PRESET, device="auto", use_ctc_verify=False,
                cancel=cancel,
            )

    assert gpu_calls == ["cuda:0"]
    assert len(sessions) == 1
    session = sessions[0]
    assert session.closed is True and session.cleanup_confirmed is True
    assert session.worker_pid is not None and session.worker_pid != os.getpid()
    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) >= 2
    assert {e["pid"] for e in loads + forwards} == {session.worker_pid}
    assert session.slices_completed == len(forwards)
    assert set(h.previews) == previews_before

    fallback_notices = [n for n in notices if n["kind"] == "rocm_cpu_fallback"]
    assert fallback_notices and len(fallback_notices) == len(notices)
    assert len({n["id"] for n in fallback_notices}) == 1
    assert fallback_notices[0]["state"] == "pending"
    assert not any(n["state"] == "resolved" for n in fallback_notices)
    terminal = fallback_notices[-1]
    assert terminal["state"] == "cancelled" and terminal["stage"] == "cpu_cancelled"
    assert terminal["reason"] == "user_cancelled"
    assert terminal["meta"]["outcome"] == "cancelled"
    assert terminal["meta"]["reaped"] is True
