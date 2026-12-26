"""Business-entry regressions for audio reading recovery order and publication.

P1-1: a reading operation may enter with healthy metadata and only later trip
the first real GPU load through ``sample_rate``.  A pre-existing emission from
the old GPU path must not short-circuit the confirmed-fallback CPU worker.

P2-6: listening previews and 100% completion are committed only after the
run-scoped CPU worker session has been reclaimed and cancellation re-checked.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from kara_align.project import store
from kara_align.align import backends as align_backends
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.backends.rocm_fallback import CpuFallbackError
from kara_align.align.emission_cache import EmissionCache, emission_cache_key
from kara_align.interfaces import Cancelled, CancelToken, Emission
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.reading.audio_reading import analyze_audio_readings
from kara_align.runtime_notices import notice_scope
from kara_align.timebase import FrameMap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_asr_cpu_fallback import PRESET  # noqa: E402
from test_rocm_cpu_fallback import (  # noqa: E402
    BLANK, HOP, SR, VOCAB_SIZE, _new_backend, _write_snapshot, fake_ml,
)
from test_asr_cpu_fallback_session import (  # noqa: E402
    _audio_reading_project, _capture_real_fallback_sessions,
    _install_rocm_reading_runtime, real_worker,
)


@pytest.fixture(autouse=True)
def _isolated_reading_state(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    W._reset_rocm_recovery_state_for_tests()
    monkeypatch.setattr(W, "_MODEL_CACHE", {})
    asr._reset_asr_snapshot_pins_for_tests()
    yield
    W._reset_rocm_recovery_state_for_tests()
    asr._reset_asr_snapshot_pins_for_tests()


def _install_old_gpu_cache(h, backend):
    """Populate a byte-identical cache entry while metadata is still healthy."""
    info_before = backend.info()
    assert info_before.extra.get("gpu_recovery_pending") is not True
    asset = h.project.asset("original")
    key = emission_cache_key(
        asset.sha256, "original", asset.origin_offset_samples, info_before,
        h.project.config.chunk_s, h.project.config.context_s,
        f"resample_poly->{SR}",
    )
    cache = EmissionCache(store.cache_dir("emissions"))
    stale = Emission(
        logp=np.log(np.full((80, VOCAB_SIZE), 0.25, dtype=np.float32)),
        frame_map=FrameMap(SR, HOP, 0, 0),
        blank_id=BLANK,
    )
    cache.put(key, stale, info_before, complete=True)
    assert cache.get_with_meta(key) is not None
    return info_before, key, cache


def test_listen_preflight_success_then_sample_rate_hip_failure_runs_cpu_not_old_cache(
    fake_ml, tmp_path, monkeypatch,
):
    """P1-1: ``info()`` success, ``sample_rate`` HIP load failure, stale cache hit.

    Uses the production Wav2Vec2 backend with only the ML runtime faked:
    ``info()`` only probes the device, while the first load happens inside
    ``sample_rate`` and fails on ``.to("cuda")``.  The independent CPU worker
    then really loads the CPU copy and decodes the audio.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_load_launch")
    h = _audio_reading_project(tmp_path)
    backend = _new_backend(snapshot)
    info_before, key, cache = _install_old_gpu_cache(h, backend)
    assert info_before.sample_rate == SR
    # Return the real backend from the production factory path, so the entry
    # treats it as the run's own backend rather than a caller-injected opaque
    # double whose placement evidence must not be trusted.
    monkeypatch.setattr(align_backends, "get_backend", lambda _config: backend)
    previews_before = set(h.previews)
    progress: list[tuple[float, str]] = []
    notices: list[dict] = []

    with notice_scope(notices.append):
        out = analyze_audio_readings(
            h, preset="mms-dict", device="auto",
            cancel=CancelToken(), progress=lambda f, m="": progress.append((f, m)),
        )

    events = fake_ml.events()
    parent_pid = os.getpid()
    parent_loads = [e for e in events if e["pid"] == parent_pid and e["op"] == "model_from_pretrained"]
    parent_to_cuda = [
        e for e in events if e["pid"] == parent_pid and e["op"] == "model_to"
        and str(e.get("target", "")).startswith("cuda")
    ]
    parent_forwards = [e for e in events if e["pid"] == parent_pid and e["op"] == "model_forward"]
    worker_loads = [e for e in events if e["pid"] != parent_pid and e["op"] == "model_from_pretrained"]
    worker_to_cpu = [
        e for e in events if e["pid"] != parent_pid and e["op"] == "model_to" and e.get("target") == "cpu"
    ]
    worker_forwards = [
        e for e in events if e["pid"] != parent_pid and e["op"] == "model_forward" and e.get("device") == "cpu"
    ]
    # The healthy preflight did not load weights; sample_rate really attempted
    # the GPU load in the parent and failed there (no parent emission).
    assert len(parent_loads) == 1 and len(parent_to_cuda) == 1
    assert parent_forwards == []
    # The independent worker actually executed the fallback emission on CPU.
    assert len(worker_loads) == 1
    assert Path(worker_loads[0]["source"]).resolve() == snapshot.resolve()
    assert worker_loads[0]["worker_flag"] == "1"
    assert len(worker_to_cpu) == 1 and worker_to_cpu[0]["worker_flag"] == "1"
    assert worker_to_cpu[0]["hip_visible"] == ""
    assert len(worker_forwards) >= 1
    assert all(e["worker_flag"] == "1" and e["device"] == "cpu" and e["hip_visible"] == "" for e in worker_forwards)
    assert {e["pid"] for e in worker_loads + worker_to_cpu + worker_forwards} == {worker_to_cpu[0]["pid"]}
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 1
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1

    # Full, single-identity user notification for the confirmed GPU failure.
    assert notices, "the confirmed GPU fault must be reported at the business boundary"
    assert len({n["id"] for n in notices}) == 1
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["state"] == "pending"
    assert any(n["state"] == "active" for n in notices)
    terminal = notices[-1]
    assert terminal["state"] == "resolved" and terminal["stage"] == "cpu_completed"
    assert terminal["meta"]["outcome"] == "fallback_succeeded"
    assert terminal["meta"]["device"] == "cpu"
    assert terminal["meta"]["cpu_forward_calls"] >= 1
    assert terminal["meta"]["completed_segments"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] >= 1

    # The invocation reports computed, CPU-executed evidence (never a cache hit).
    audio_meta = out["audio_meta"]
    assert audio_meta["cache_hit"] is False and audio_meta["fallback_used"] is True
    ctc_component = next(c for c in audio_meta["execution_evidence"]["components"] if c["kind"] == "ctc_emission")
    assert ctc_component["state"] == "computed"
    assert ctc_component["executed"] is True and ctc_component["fallback_used"] is True
    assert ctc_component["effective_device"] == "cpu" and ctc_component["cache_hit"] is False

    # The old GPU emission was superseded by the real CPU execution receipt.
    stored = cache.get_with_meta(key)
    assert stored is not None
    assert stored[0].logp.shape != (80, VOCAB_SIZE)
    assert stored[1]["execution"]["fallback_used"] is True
    assert stored[1]["execution"]["effective_device"] == "cpu"

    assert any(f == 1.0 for f, _m in progress)
    assert set(h.previews) == previews_before | {out["report_id"]}


def test_listen_cleanup_failure_never_publishes_preview_or_reports_complete(
    real_worker, tmp_path, monkeypatch,
):
    """P2-6: a real worker runs, but unconfirmed reclamation keeps results private."""
    h = _audio_reading_project(tmp_path)
    gpu_calls = _install_rocm_reading_runtime(monkeypatch)
    original_reap = ACW.AsrCpuFallbackSession._reap_worker
    reaped: list[tuple[bool, int]] = []

    def reap_for_real_but_lose_confirmation(self):
        confirmed, pid, reap_exc = original_reap(self)
        reaped.append((bool(confirmed), int(pid)))
        # The OS child was really reaped; simulate only the unconfirmed
        # reclamation result that close() must treat as an unsafe outcome.
        return False, int(pid), RuntimeError("injected unconfirmed cleanup")

    monkeypatch.setattr(ACW.AsrCpuFallbackSession, "_reap_worker", reap_for_real_but_lose_confirmation)
    sessions = _capture_real_fallback_sessions(monkeypatch)
    previews_before = set(h.previews)
    progress: list[tuple[float, str]] = []
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            analyze_audio_readings(
                h, preset=PRESET, device="auto", use_ctc_verify=False,
                cancel=CancelToken(), progress=lambda f, m="": progress.append((f, m)),
            )

    exc = caught.value
    assert exc.stage == "cpu_cleanup" and exc.reason_code == "cleanup_unconfirmed"
    assert exc.cleanup is True
    assert isinstance(exc.__cause__, RuntimeError)
    assert gpu_calls == ["cuda:0"]
    assert len(reaped) == 1 and reaped[0][0] is True and reaped[0][1] != os.getpid()
    assert len(sessions) == 1 and sessions[0].cleanup_confirmed is False
    assert sessions[0].worker_pid == reaped[0][1]

    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) >= 2
    assert {e["pid"] for e in loads + forwards} == {reaped[0][1]}
    assert reaped[0][1] != os.getpid() and all(e["worker"] == "1" for e in loads + forwards)

    # No preview leak and no completed progress report on a failed reclamation.
    assert set(h.previews) == previews_before
    assert all(f < 1.0 for f, _m in progress)
    assert not any(m == "完成" for _f, m in progress)

    # The same already-pending identity reaches a failed terminal state.
    assert notices and len({n["id"] for n in notices}) == 1
    assert notices[0]["state"] == "pending"
    assert any(n["state"] == "active" for n in notices)
    assert not any(n["state"] == "resolved" for n in notices)
    terminal = notices[-1]
    assert terminal["state"] == "failed" and terminal["stage"] == "cpu_cleanup_failed"
    assert terminal["reason"] == "cleanup_unconfirmed"
    assert terminal["meta"]["reaped"] is False and terminal["meta"]["cleanup_unconfirmed"] is True
    assert terminal["meta"]["worker_pid"] == reaped[0][1]


def test_listen_cancel_during_cleanup_never_publishes_preview_or_reports_complete(
    real_worker, tmp_path, monkeypatch,
):
    """P2-6: cancel arriving while closing/reaping wins before publication."""
    h = _audio_reading_project(tmp_path)
    gpu_calls = _install_rocm_reading_runtime(monkeypatch)
    cancel = CancelToken()
    original_close = ACW.AsrCpuFallbackSession.close
    close_calls: list[dict] = []

    def close_for_real_then_cancel_late(self, error=None, *, cancel=None):
        result = original_close(self, error=error, cancel=cancel)
        close_calls.append({"error": error, "cleanup_confirmed": self.cleanup_confirmed, "closed": self.closed})
        cancel.cancel()
        return result

    monkeypatch.setattr(ACW.AsrCpuFallbackSession, "close", close_for_real_then_cancel_late)
    sessions = _capture_real_fallback_sessions(monkeypatch)
    previews_before = set(h.previews)
    progress: list[tuple[float, str]] = []
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            analyze_audio_readings(
                h, preset=PRESET, device="auto", use_ctc_verify=False,
                cancel=cancel, progress=lambda f, m="": progress.append((f, m)),
            )

    # close() was reached once by the business entry, after the real worker ran,
    # with no error argument, and reclamation was confirmed before cancellation.
    assert gpu_calls == ["cuda:0"]
    assert len(close_calls) == 1 and close_calls[0]["error"] is None
    assert close_calls[0]["closed"] is True and close_calls[0]["cleanup_confirmed"] is True
    assert len(sessions) == 1 and sessions[0].closed is True
    assert sessions[0].cleanup_confirmed is True
    worker_pid = sessions[0].worker_pid
    assert worker_pid is not None and worker_pid != os.getpid()

    events = real_worker.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) >= 2
    assert {e["pid"] for e in loads + forwards} == {worker_pid}
    assert all(e["worker"] == "1" for e in loads + forwards)

    # The late cancellation suppresses both the preview and the 100% report.
    assert set(h.previews) == previews_before
    assert all(f < 1.0 for f, _m in progress)
    assert not any(m == "完成" for _f, m in progress)

    # The worker really completed CPU inference and was reclaimed; the notice
    # records the factual cleanup and never claims more than that.
    assert notices and len({n["id"] for n in notices}) == 1
    assert notices[0]["state"] == "pending"
    terminal = notices[-1]
    assert terminal["state"] == "resolved" and terminal["stage"] == "cpu_completed"
    assert terminal["meta"]["reaped"] is True and terminal["meta"]["worker_pid"] == worker_pid
    assert terminal["meta"]["executed"] is True


@pytest.mark.parametrize(
    "metadata_error",
    [ValueError("injected corrupt metadata during CPU preparation"),
     FileNotFoundError("injected missing snapshot during CPU preparation")],
    ids=["corrupt-metadata", "missing-snapshot"],
)
def test_ctc_metadata_preparation_failure_notifies_only_at_the_business_boundary(
    fake_ml, tmp_path, monkeypatch, metadata_error,
):
    """P2-2: a real GPU fault followed by failed CPU metadata preparation.

    ``sample_rate`` is the first real weight load and fails on the GPU.  The
    pinned-source metadata preparation for the fallback then fails and raises a
    typed error.  That pure reading stays silent (no attempt, no notice); the
    executed listening boundary publishes the same-identity pending -> failed
    terminal without starting or claiming a CPU worker.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_load_launch")

    def broken_metadata(*_args, **_kwargs):
        raise metadata_error

    # ``_load_gpu_strict`` instantiates the faked weights directly; only the
    # no-download recovery metadata reader is replaced here.
    monkeypatch.setattr(W, "load_metadata", broken_metadata)
    h = _audio_reading_project(tmp_path)
    backend = _new_backend(snapshot)
    monkeypatch.setattr(align_backends, "get_backend", lambda _config: backend)
    previews_before = set(h.previews)
    progress: list[tuple[float, str]] = []
    notices: list[dict] = []

    with notice_scope(notices.append):
        # First real GPU load fails; preparing metadata for CPU fallback fails.
        with pytest.raises(CpuFallbackError) as probe_error:
            _ = backend.sample_rate
        assert isinstance(probe_error.value.__cause__, type(metadata_error))
        assert probe_error.value.stage == "cpu_setup"
        assert probe_error.value.reason_code == "cpu_metadata_invalid"
        # A pure metadata query still makes no concrete fallback attempt and
        # emits nothing, even though the confirmed GPU fault is pending.
        pure_evidence = backend.execution_evidence()
        assert pure_evidence["gpu_recovery_pending"] is True
        assert pure_evidence["cpu_fallback_attempts"] == 0
        assert pure_evidence["cpu_fallback_active"] is False
        assert pure_evidence["last_notice_state"] == "idle"
        assert notices == []

        # Querying metadata through the public property keeps the same typed
        # error and remains silent outside a real business execution.
        with pytest.raises(CpuFallbackError) as queried_error:
            _ = backend.info().sample_rate
        assert queried_error.value.stage == "cpu_setup"
        assert queried_error.value.reason_code == "cpu_metadata_invalid"
        assert notices == []
        assert backend.execution_evidence()["cpu_fallback_attempts"] == 0

        with pytest.raises(CpuFallbackError) as execution_error:
            analyze_audio_readings(
                h, preset="mms-dict", device="auto", cancel=CancelToken(),
                progress=lambda f, m="": progress.append((f, m)),
            )

    assert isinstance(execution_error.value, CpuFallbackError)
    assert execution_error.value.stage == "cpu_setup"
    assert execution_error.value.reason_code == "cpu_metadata_invalid"
    assert isinstance(execution_error.value.__cause__, type(metadata_error))

    # Same notification identity, first pending on the real GPU fault, then a
    # factual failed terminal for the metadata-preparation failure.
    assert [n["state"] for n in notices] == ["pending", "failed"]
    assert len({n["id"] for n in notices}) == 1
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["stage"] == "gpu_load"
    assert notices[0]["reason"] in {"hip_launch_failure", "rocm_runtime_failure"}
    terminal = notices[-1]
    assert terminal["stage"] == "cpu_setup"
    assert terminal["reason"] == "cpu_metadata_invalid"
    meta = terminal["meta"]
    assert meta["outcome"] == "failed" and meta["failed_stage"] == "cpu_setup"
    assert meta["reason_code"] == "cpu_metadata_invalid"
    assert meta["failure_class"] == "cpu_fallback_metadata_failed"
    assert meta["gpu_stage"] == "gpu_load"
    assert meta["device"] == "cpu" and meta["completed_segments"] == 0
    assert meta["worker_spawned"] is False and "worker_pid" not in meta
    assert meta["reaped"] is False
    assert meta["cleanup_confirmed"] is True and meta["cleanup_unconfirmed"] is False

    evidence = backend.execution_evidence()
    assert evidence["gpu_recovery_pending"] is True
    assert evidence["cpu_fallback_attempts"] == 1
    assert evidence["cpu_fallback_active"] is False
    assert evidence["cpu_fallback_completed_segments"] == 0
    assert evidence["last_notice_id"] == terminal["id"]
    assert evidence["last_notice_state"] == "failed"

    # No CPU worker was started or simulated: the only fake-runtime events are
    # the parent's failed GPU load and its CUDA transfer.
    events = fake_ml.events()
    parent_pid = os.getpid()
    assert {e["pid"] for e in events} == {parent_pid}
    assert [e["op"] for e in events] == ["model_from_pretrained", "model_to"]
    assert str(events[-1].get("target", "")).startswith("cuda")

    # Nothing is committed as a finished/previewed listening result.
    assert set(h.previews) == previews_before
    assert all(f < 1.0 for f, _m in progress)


def test_listen_asr_gpu_fault_then_lost_snapshot_notifies_failed_without_a_worker(
    real_worker, tmp_path, monkeypatch,
):
    """P2-2 on the listening ASR path: real GPU fault, then CPU prep fails.

    The pinned snapshot exists when the GPU forward is attempted and is lost
    before the CPU fallback can prepare its metadata.  ASR raises its typed
    fallback error; the listening boundary must surface a same-identity failed
    terminal and must not spawn a worker, publish a preview or report 100%.
    """
    h = _audio_reading_project(tmp_path)
    gpu_calls = []

    def fails_then_loses_snapshot(_preset, _audio, device, _cancel, evidence=None):
        gpu_calls.append(str(device))
        pin = asr._existing_asr_snapshot_pin(asr.get_preset(PRESET))
        assert pin is not None and Path(pin.path) == real_worker.snapshot
        shutil.rmtree(real_worker.snapshot)
        raise asr.AsrGpuError(
            "injected ROCm forward failure", stage="gpu_forward",
            requested_device="auto", actual_device=str(device),
            cause_type="RuntimeError",
        )

    # Only the parent GPU fault is injected; the production ASR fallback
    # preparation, session and notification code all run for real.
    _install_rocm_reading_runtime(monkeypatch)
    monkeypatch.setattr(asr, "_transcribe_whisper", fails_then_loses_snapshot)
    sessions = _capture_real_fallback_sessions(monkeypatch)
    previews_before = set(h.previews)
    progress: list[tuple[float, str]] = []
    notices: list[dict] = []

    # Pure preset/metadata queries carry no GPU work and stay silent.
    metadata_notices: list[dict] = []
    with notice_scope(metadata_notices.append):
        assert asr.get_preset(PRESET).name == PRESET
        assert isinstance(asr.info_hint(), str) and asr.info_hint()
    assert metadata_notices == []
    assert gpu_calls == []

    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            analyze_audio_readings(
                h, preset=PRESET, device="auto", use_ctc_verify=False,
                cancel=CancelToken(),
                progress=lambda f, m="": progress.append((f, m)),
            )

    assert gpu_calls == ["cuda:0"]
    assert not real_worker.snapshot.exists()
    assert not real_worker.log.exists(), "CPU preparation failure must not start a worker"
    failure = caught.value
    assert failure.stage in {"cpu_setup", "cpu_prepare"}
    assert failure.reason_code in {"cpu_source_unavailable", "cpu_prepare_failed"}
    assert isinstance(failure.__cause__, ValueError)

    # One identity: pending on the confirmed GPU fault, then a failed terminal
    # reported by the ASR entry point itself for the preparation failure.
    assert len(notices) == 2 and len({n["id"] for n in notices}) == 1
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["state"] == "pending"
    terminal = notices[-1]
    assert terminal["state"] == "failed"
    assert terminal["stage"] == "cpu_failed"
    assert terminal["reason"] == failure.reason_code == "cpu_prepare_failed"
    meta = terminal["meta"]
    assert meta["outcome"] == "failed"
    assert meta["failed_stage"] == failure.stage
    assert meta["reason_code"] == failure.reason_code
    assert meta["worker_spawned"] is False
    assert meta["reaped"] is False
    assert meta["cleanup_unconfirmed"] is False
    assert meta["cleanup_confirmed"] is True
    assert "worker_pid" not in meta
    assert meta["isolated_process"] is True

    # The one run-scoped session is really closed without a worker and the
    # terminal is idempotent: closing it again with the same typed failure
    # cannot emit a duplicate or replace the typed error.
    assert len(sessions) == 1
    assert sessions[0].closed is True and sessions[0].cleanup_confirmed is True
    assert sessions[0].worker_pid is None
    repeated: list[dict] = []
    with notice_scope(repeated.append):
        sessions[0].close(error=failure)
    assert repeated == []

    # The failure is terminal at the listening boundary: nothing private was
    # committed and completion was never reported.
    assert set(h.previews) == previews_before
    assert all(f < 1.0 for f, _m in progress)
    assert not any(m == "完成" for _f, m in progress)
