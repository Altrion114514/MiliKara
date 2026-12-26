"""Round-5 regressions for legacy MPS records and ROCm worker progress."""

from __future__ import annotations

import contextlib
import json
import math
import os
import types
from pathlib import Path

import numpy as np
import pytest

from kara_align.align.backends import rocm_fallback as FB
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.backends.chunking import conv_output_length
from kara_align.align.emission_cache import EmissionCache, emission_cache_key
from kara_align.service import _cache_execution_record


SR = 16000
KERNELS = [4]
STRIDES = [2]
VOCAB = {"<pad>": 0, "a": 1, "|": 2, "[UNK]": 3}
SPECIAL = {"<pad>", "[UNK]"}
BLANK = 0
DELIM = 2


class _Tensor:
    def __init__(self, array, device=None):
        self.array = np.asarray(array)
        self.device = device

    def unsqueeze(self, axis=0):
        return _Tensor(np.expand_dims(self.array, axis), self.device)

    def to(self, device):
        return _Tensor(self.array, device)

    def float(self):
        return _Tensor(self.array.astype(np.float32, copy=False), self.device)

    def cpu(self):
        return _Tensor(self.array, "cpu")

    def numpy(self):
        return self.array

    def __getitem__(self, key):
        return _Tensor(self.array[key], self.device)


def _log_softmax(values):
    a = np.asarray(values, dtype=np.float32)
    m = np.max(a, axis=-1, keepdims=True)
    return (a - m - np.log(np.sum(np.exp(a - m), axis=-1, keepdims=True))).astype(np.float32)


class _FakeTorch:
    """Enough of the torch surface for Wav2Vec2's local CPU/MPS branch."""

    def __init__(self):
        self.version = types.SimpleNamespace(hip=None, cuda="12.8-test")
        self.backends = types.SimpleNamespace(mps=None)
        self.cuda = types.SimpleNamespace(is_available=lambda: False)

    @contextlib.contextmanager
    def inference_mode(self):
        yield

    def from_numpy(self, array):
        assert array.dtype == np.float32 and array.flags.c_contiguous
        return _Tensor(array.copy(), "cpu")

    def log_softmax(self, tensor, dim=-1):
        return _Tensor(_log_softmax(tensor.array), tensor.device)


class _ScriptedModel:
    def __init__(self, label, *, fail_at_calls=()):
        self.label = label
        self.fail_at_calls = set(fail_at_calls)
        self.calls = 0
        self.devices = []

    def __call__(self, inp):
        self.calls += 1
        self.devices.append(inp.device)
        if self.calls in self.fail_at_calls:
            raise RuntimeError(f"{self.label}: MPS op unsupported")
        t = conv_output_length(int(inp.array.shape[-1]), KERNELS, STRIDES)
        base = np.array([0.2, 1.5, 0.7, -0.4], dtype=np.float32)
        offsets = (np.arange(max(0, t), dtype=np.float32) * 0.01)[:, None]
        logits = (base[None, :] + offsets)[None, :, :]
        return types.SimpleNamespace(logits=_Tensor(logits, inp.device))

    def parameters(self):
        return []

    def buffers(self):
        return []


def _entry(model):
    return {
        "model": model,
        "vocab": dict(VOCAB),
        "blank_id": BLANK,
        "word_delimiter": "|",
        "special": set(SPECIAL),
        "sample_rate": SR,
        "do_normalize": False,
        "kernels": list(KERNELS),
        "strides": list(STRIDES),
        "vocab_size": len(VOCAB),
    }


def _backend(entry, *, chunk_s=20.0, context_s=3.0):
    be = W.Wav2Vec2CTCBackend(
        model_id="org/fake-model",
        revision="rev-test",
        device="mps",
        chunk_s=chunk_s,
        context_s=context_s,
    )
    be.device = "mps"
    be._entry = entry
    return be


def _install_local_torch(monkeypatch):
    monkeypatch.setattr(W, "_import_ml", lambda: (_FakeTorch(), types.SimpleNamespace()))


def test_single_chunk_mps_failure_records_actual_cpu_everywhere(monkeypatch, tmp_path):
    _install_local_torch(monkeypatch)
    mps_model = _ScriptedModel("mps", fail_at_calls={1})
    cpu_model = _ScriptedModel("cpu")
    mps_entry, cpu_entry = _entry(mps_model), _entry(cpu_model)
    be = _backend(mps_entry)
    load_calls = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append((model_id, revision, device))
        assert device == "cpu"
        return cpu_entry

    monkeypatch.setattr(W, "load_model", fake_load_model)
    rng = np.random.default_rng(5001)
    audio = rng.standard_normal(SR // 4).astype(np.float32)
    result = be.emissions(audio, origin_samples=123)

    # This is a retry inside the normal MPS backend (not cancellation and not
    # the ROCm isolated fallback): the MPS call failed, CPU completed the run.
    assert mps_model.calls == 1 and mps_model.devices == ["mps"]
    assert cpu_model.calls == 1 and cpu_model.devices == ["cpu"]
    assert load_calls == [("org/fake-model", "rev-test", "cpu")]
    assert result.logp.shape[0] == conv_output_length(audio.size, KERNELS, STRIDES)
    assert np.isfinite(result.logp).all()
    assert be.device == "cpu" and be.requested_device == "mps"
    assert len(be.notes) == 1 and "MPS" in be.notes[0] and "CPU" in be.notes[0]

    info = be.info()
    evidence = be.execution_evidence()
    assert len(load_calls) == 1, "reading metadata/evidence must not load another model"
    assert info.extra["device"] == "cpu"
    assert info.extra["actual_device"] == "cpu"
    assert evidence["actual_device"] == "cpu"
    assert be._runtime_evidence["actual_device"] == "cpu"
    assert be._last_actual_device == "cpu"
    assert "actual_devices" not in evidence, "a single-device CPU run is not mixed"

    key = emission_cache_key("a" * 64, "original", int(audio.size), info,
                             be.chunk_s, be.context_s, "pcm16->float32:16000")
    record = _cache_execution_record(info, evidence)
    assert record is not None and record["requested_device"] == "mps"
    cache = EmissionCache(tmp_path / "emissions")
    cache.put(key, result, info, complete=True, execution=record)
    loaded = cache.get_with_meta(key)
    assert loaded is not None
    cached, meta = loaded
    np.testing.assert_array_equal(cached.logp, result.logp)
    assert meta["execution"]["effective_device"] == "cpu"
    assert meta["execution"]["requested_device"] == "mps"
    assert meta["execution"]["evidence"]["actual_device"] == "cpu"


def test_pure_mps_success_still_records_mps(monkeypatch, tmp_path):
    _install_local_torch(monkeypatch)
    mps_model = _ScriptedModel("mps")
    be = _backend(_entry(mps_model))

    def unexpected_load(*args, **kwargs):
        raise AssertionError("a successful MPS run must not reload the model")

    monkeypatch.setattr(W, "load_model", unexpected_load)
    result = be.emissions(np.zeros(64, dtype=np.float32), origin_samples=64)
    info, evidence = be.info(), be.execution_evidence()
    assert mps_model.calls == 1 and mps_model.devices == ["mps"]
    assert be.device == "mps"
    assert info.extra["device"] == "mps" and info.extra["actual_device"] == "mps"
    assert evidence["actual_device"] == "mps"
    assert be._runtime_evidence["actual_device"] == "mps"
    assert "actual_devices" not in evidence
    key = emission_cache_key("b" * 64, "original", 64, info, be.chunk_s, be.context_s, "pcm16->float32:16000")
    cache = EmissionCache(tmp_path / "mps-cache")
    cache.put(key, result, info, complete=True, execution=_cache_execution_record(info, evidence))
    loaded = cache.get_with_meta(key)
    assert loaded is not None and loaded[1]["execution"]["effective_device"] == "mps"


def test_multi_chunk_mps_failure_marks_mixed_execution_honestly(monkeypatch, tmp_path):
    _install_local_torch(monkeypatch)
    mps_model = _ScriptedModel("mps", fail_at_calls={2})
    cpu_model = _ScriptedModel("cpu")
    cpu_entry = _entry(cpu_model)
    be = _backend(_entry(mps_model), chunk_s=0.01, context_s=0.0)
    load_calls = []

    def fake_load_model(model_id, revision, device, *, source_hint=None):
        load_calls.append(device)
        assert device == "cpu"
        return cpu_entry

    monkeypatch.setattr(W, "load_model", fake_load_model)
    rng = np.random.default_rng(5002)
    audio = rng.standard_normal(640).astype(np.float32)
    result = be.emissions(audio, origin_samples=567)

    assert mps_model.calls == 2 and mps_model.devices == ["mps", "mps"]
    assert cpu_model.calls > 0 and set(cpu_model.devices) == {"cpu"}
    # One completed MPS chunk is not erased by the later CPU fallback.
    assert result.logp.shape[0] == conv_output_length(audio.size, KERNELS, STRIDES)
    assert load_calls == ["cpu"]
    assert be.device == "cpu"
    info, evidence = be.info(), be.execution_evidence()
    assert info.extra["device"] == "cpu" and info.extra["actual_device"] == "mixed"
    assert evidence["actual_device"] == "mixed"
    assert evidence["actual_devices"] == ["mps", "cpu"]
    assert be._runtime_evidence["actual_device"] == "mixed"
    assert be._last_actual_devices == ("mps", "cpu")
    # Repeated successful CPU chunks do not inflate the device history.
    chunk_count = int(math.ceil(
        conv_output_length(audio.size, KERNELS, STRIDES) / (int(0.01 * SR) // STRIDES[0])
    ))
    assert chunk_count > 1
    assert mps_model.calls == 2  # one completed chunk + one failed chunk
    assert cpu_model.calls == chunk_count - 1  # retry failed chunk, then remaining chunks
    key = emission_cache_key("c" * 64, "original", int(audio.size), info,
                             be.chunk_s, be.context_s, "pcm16->float32:16000")
    cache = EmissionCache(tmp_path / "mixed-cache")
    cache.put(key, result, info, complete=True, execution=_cache_execution_record(info, evidence))
    loaded = cache.get_with_meta(key)
    assert loaded is not None
    assert loaded[1]["execution"]["effective_device"] == "mixed"
    assert loaded[1]["execution"]["evidence"]["actual_devices"] == ["mps", "cpu"]


# ---------------------------------------------------------------------------
# P3-1: ROCm worker progress cannot announce completion before the parent does.


def _write_worker_progress(path: Path, request_id: str, worker_pid: str, phase: str, fraction: float):
    path.write_text(json.dumps({
        "protocol": FB.CPU_FALLBACK_PROTOCOL,
        "request_id": request_id,
        "worker_pid": int(worker_pid),
        "phase": phase,
        "fraction": fraction,
    }), encoding="utf-8")


def test_worker_writer_caps_every_phase_below_completion(tmp_path):
    progress = tmp_path / "writer-progress.json"
    for phase in ("starting", "loading", "inferencing", "committing", "done"):
        FB._write_progress(progress, "round5-request", phase, 1.0)
        state = FB._read_progress(progress, "round5-request", os.getpid())
        assert state is not None
        assert state["phase"] == phase
        assert 0.0 <= state["fraction"] <= 0.94 < 1.0
    FB._write_progress(progress, "round5-request", "inferencing", 0.33)
    assert FB._read_progress(progress, "round5-request", os.getpid())["fraction"] == pytest.approx(0.33)


REQUEST_ID = "0123456789abcdef0123456789abcdef"
WORKER_PID = 424242


def _write_hostile_progress(path: Path, phase: str, fraction: float):
    """Simulate a compromised/buggy worker bypassing its own writer clamp."""
    _write_worker_progress(path, REQUEST_ID, str(WORKER_PID), phase, fraction)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class _Proc:
    def __init__(self, actions):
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


class Cancelled(Exception):
    pass


class _TrackingCancel:
    def __init__(self, events):
        self.events = events
        self.requested = False

    def check(self):
        self.events.append("cancel")
        if self.requested:
            raise Cancelled()


def _drive_parent(monkeypatch, tmp_path, *, phases, final_rc, validation_error=None,
                  cancel_during_validation=False):
    """Run the real workspace parent with scripted progress and worker exit."""
    directory = tmp_path / "workspace"
    directory.mkdir()
    events = []
    progress_calls = []
    progress_path = directory / "progress.json"

    def publish_hostile(phase):
        def action():
            _write_hostile_progress(progress_path, phase, 1.0)
        return action

    worker = types.SimpleNamespace(
        pid=WORKER_PID,
        proc=_Proc([publish_hostile(phase) for phase in phases] + [final_rc]),
        job_used=False,
        job_status="scripted",
    )
    clock = _Clock()
    monkeypatch.setattr(FB, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))
    monkeypatch.setattr(FB, "spawn_worker", lambda *a, **k: worker)

    def fake_reap(target, timeout_s):
        events.append(("reap", target.pid))
        return types.SimpleNamespace(complete=True, pid=target.pid)

    monkeypatch.setattr(FB, "terminate_and_reap", fake_reap)
    cancel = _TrackingCancel(events)
    validated = []

    def fake_validate(*args, **kwargs):
        events.append(("validate", args[3]))
        if cancel_during_validation:
            cancel.requested = True
        if validation_error is not None:
            raise validation_error
        validated.append(True)
        return np.zeros((2, len(VOCAB)), dtype=np.float32), 1

    monkeypatch.setattr(FB, "_validate_result", fake_validate)

    def on_progress(fraction, message, stage=None):
        progress_calls.append((fraction, stage, message))
        events.append(("progress", fraction, stage, message))

    backend = types.SimpleNamespace(
        model_id="fixture-model",
        revision=None,
        delimiter_as_blank=True,
        _runtime_evidence={},
    )
    expected = {
        "source_identity": "round5-snapshot",
        "source_fingerprint": "f" * 64,
        "chunk_s": 20.0,
        "context_s": 3.0,
        "sample_rate": SR,
        "hop_samples": 2,
        "blank_id": BLANK,
        "metadata_digest": "d" * 64,
    }
    budgets = FB.CpuFallbackBudgets(
        startup_s=10.0, load_s=10.0, inference_s=10.0, commit_s=10.0,
        cleanup_s=0.1, total_s=30.0, poll_s=0.01,
    )

    def invoke():
        return FB._run_in_workspace(
            backend, np.zeros(64, dtype=np.float32), {}, expected,
            str(tmp_path / "snapshot"), 123, REQUEST_ID, directory,
            cancel, on_progress, budgets,
        )

    return invoke, events, progress_calls, validated, backend, cancel


@pytest.mark.parametrize("phase", ["loading", "inferencing", "committing"])
def test_parent_caps_malicious_non_done_fraction_and_never_reports_success(
    monkeypatch, tmp_path, phase,
):
    invoke, events, progress_calls, validated, backend, _ = _drive_parent(
        monkeypatch, tmp_path, phases=[phase], final_rc=1,
    )
    with pytest.raises(FB.CpuFallbackError) as caught:
        invoke()

    assert caught.value.stage != "completed"
    assert validated == [] and "validate" not in repr(events)
    assert progress_calls, "hostile intermediate progress should still be visible, capped"
    assert len(progress_calls) == 1
    fraction, stage, message = progress_calls[0]
    assert stage == phase and 0.0 <= fraction <= 0.94 < 1.0
    assert "完成" not in message and "成功" not in message
    assert not any(fraction >= 1.0 for fraction, _, _ in progress_calls)
    assert not any(stage == "done" for _, stage, _ in progress_calls)
    assert events.count("cancel") >= 1
    assert any(isinstance(event, tuple) and event[0] == "reap" for event in events)
    assert backend._runtime_evidence == {}, "failed worker must not publish completed evidence"


def test_parent_caps_full_hostile_progress_sequence_before_error_exit(monkeypatch, tmp_path):
    phases = ["loading", "inferencing", "committing"]
    invoke, events, progress_calls, validated, backend, _ = _drive_parent(
        monkeypatch, tmp_path, phases=phases, final_rc=1,
    )
    with pytest.raises(FB.CpuFallbackError):
        invoke()

    assert validated == []
    assert [stage for _, stage, _ in progress_calls] == phases
    assert all(0.0 <= fraction <= 0.94 < 1.0 for fraction, _, _ in progress_calls)
    assert all("完成" not in message and "成功" not in message for _, _, message in progress_calls)
    assert progress_calls[-1][1] == "committing"
    assert any(isinstance(event, tuple) and event[0] == "reap" for event in events)
    assert backend._runtime_evidence == {}


def test_parent_does_not_publish_one_for_done_marker_with_error_exit(monkeypatch, tmp_path):
    invoke, events, progress_calls, validated, backend, _ = _drive_parent(
        monkeypatch, tmp_path, phases=["done"], final_rc=1,
    )
    with pytest.raises(FB.CpuFallbackError):
        invoke()

    assert validated == []
    assert len(progress_calls) == 1
    fraction, stage, message = progress_calls[0]
    assert stage == "done" and 0.0 <= fraction <= 0.94 < 1.0
    assert "完成" not in message and "成功" not in message
    assert all(item[0] < 1.0 for item in progress_calls)
    assert any(isinstance(event, tuple) and event[0] == "reap" for event in events)
    assert backend._runtime_evidence == {}


def test_parent_reaches_one_only_after_reap_validation_and_final_cancel_check(
    monkeypatch, tmp_path,
):
    invoke, events, progress_calls, validated, backend, _ = _drive_parent(
        monkeypatch, tmp_path, phases=["done"], final_rc=0,
    )
    result = invoke()

    assert result.actual_device == "cpu" and result.final_phase == "done"
    assert result.logp.shape == (2, len(VOCAB))
    assert validated == [True]
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1

    # The hostile raw done=1.0 is visible only as an advisory capped update.
    assert progress_calls[0][1] == "done"
    assert 0.0 <= progress_calls[0][0] <= 0.94
    assert "完成" not in progress_calls[0][2] and "成功" not in progress_calls[0][2]
    # Exactly one 1.0 is published: the parent's post-validation event.
    ones = [call for call in progress_calls if call[0] == 1.0]
    assert len(ones) == 1
    assert ones[0][1] == "done" and ones[0][2] == "CPU 回退结果已校验"
    assert progress_calls[-1] == ones[0]
    assert all(0.0 <= fraction <= 0.94 for fraction, _, _ in progress_calls[:-1])

    reap_index = next(i for i, event in enumerate(events)
                      if isinstance(event, tuple) and event[0] == "reap")
    validate_index = next(i for i, event in enumerate(events)
                          if isinstance(event, tuple) and event[0] == "validate")
    final_index = events.index(("progress", 1.0, "done", "CPU 回退结果已校验"))
    assert reap_index < validate_index < final_index
    assert events[final_index - 1] == "cancel"
    assert events[final_index + 1] == "cancel"


@pytest.mark.parametrize("failure", ["validation", "cancel"])
def test_parent_never_publishes_one_if_post_reap_checks_fail(monkeypatch, tmp_path, failure):
    invoke, events, progress_calls, validated, backend, _ = _drive_parent(
        monkeypatch, tmp_path, phases=["done"], final_rc=0,
        validation_error=ValueError("bad payload") if failure == "validation" else None,
        cancel_during_validation=(failure == "cancel"),
    )
    expected_error = FB.CpuFallbackError if failure == "validation" else Cancelled
    with pytest.raises(expected_error):
        invoke()

    assert not any(fraction >= 1.0 for fraction, _, _ in progress_calls)
    assert not any(stage == "done" and fraction > 0.94 for fraction, stage, _ in progress_calls)
    if failure == "validation":
        assert validated == []
        assert backend._runtime_evidence == {}
    else:
        # Reaping and validation occurred, but the final cancellation check
        # still wins before the parent publishes completion.
        assert validated == [True]
        assert any(isinstance(event, tuple) and event[0] == "validate" for event in events)
        assert "CPU 回退结果已校验" not in [message for _, _, message in progress_calls]
        assert backend._runtime_evidence == {}
