"""Round-5 ASR CPU worker regressions (source provenance, close, preprocessed, progress).

These tests are standalone fixtures.  They deliberately exercise the real worker
subprocess for source/preprocess coverage and a socketpair-backed real
``AsrCpuFallbackSession`` for close/reaping semantics.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import socket
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.interfaces import CancelToken
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.reading.asr_cpu_worker import (
    AsrCpuFallbackBudgets,
    AsrCpuFallbackError,
    AsrSnapshotPin,
    build_snapshot_pin,
    run_asr_cpu_fallback,
)
PRESET = "kana-whisper"


def _existing_fallback_helpers():
    """Reuse the isolated fake dependency site without editing legacy tests."""
    path = Path(__file__).with_name("test_asr_cpu_fallback.py")
    spec = importlib.util.spec_from_file_location("_round5_existing_fallback", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_LEGACY = _existing_fallback_helpers()
_FAKE_SITE = _LEGACY._FAKE_SITE


_ROUND5_EXT = r'''
import importlib
import shutil
from pathlib import Path as _Path

_ROUND5_FORWARD_COUNT = 0

def _round5_swap_snapshot(source):
    target = os.environ.get("MILIKARA_TEST_ASR_SWAP_TO", "")
    if not target:
        return
    dst = _Path(source)
    src = _Path(target)
    for item in list(dst.iterdir()):
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in src.iterdir():
        if item.is_dir():
            shutil.copytree(item, dst / item.name)
        else:
            shutil.copy2(item, dst / item.name)
    _log("snapshot_swapped", source=str(dst), replacement=str(src))

def _round5_maybe_poison():
    global _ROUND5_FORWARD_COUNT
    _ROUND5_FORWARD_COUNT += 1
    target = os.environ.get("MILIKARA_TEST_ASR_POISON_CALL", "")
    if not target or str(_ROUND5_FORWARD_COUNT) != str(target):
        return
    asr_mod = sys.modules.get("kara_align.reading.asr")
    cache = getattr(asr_mod, "_ASR_CACHE", None)
    count = 0
    if isinstance(cache, dict):
        fp = os.environ.get("MILIKARA_TEST_ASR_POISON_FINGERPRINT", "poisoned")
        path = os.environ.get("MILIKARA_TEST_ASR_POISON_PATH", "/poisoned")
        for entry in list(cache.values()):
            if isinstance(entry, dict):
                entry["_source_snapshot"] = path
                entry["_source_snapshot_fingerprint"] = fp
                count += 1
    _log("cache_poisoned", call=_ROUND5_FORWARD_COUNT, entries=count)

def _round5_shape(self):
    return self.data.shape

Tensor.shape = property(_round5_shape)

def _round5_float(self):
    return self.dtype in ("float32", "float16", "bfloat16")

Tensor.is_floating_point = _round5_float

def _round5_getitem(self, key):
    return Tensor(self.data[key], device=self.device, dtype=str(self.data.dtype))

Tensor.__getitem__ = _round5_getitem

_round5_orig_generate = Model.generate

def _round5_generate(self, input_features, **kwargs):
    out = _round5_orig_generate(self, input_features, **kwargs)
    _round5_maybe_poison()
    return out

Model.generate = _round5_generate

_round5_orig_whisper_load = WhisperModel.from_pretrained

@classmethod
def _round5_whisper_load(cls, source, **kwargs):
    _round5_swap_snapshot(source)
    return _round5_orig_whisper_load(source, **kwargs)

WhisperModel.from_pretrained = _round5_whisper_load

class _Round5QwenModel(Model):
    def generate(self, input_features=None, input_ids=None, **kwargs):
        _log("model_forward", device=self._device, shape=list(input_features.data.shape))
        _round5_maybe_poison()
        _log("forward_returned")
        return Tensor(np.zeros((1, 8), dtype=np.int64), device=self._device, dtype="int64")

class _Round5QwenProcessor:
    def __init__(self, source):
        self.source = str(source)

    def apply_chat_template(self, conversations, **kwargs):
        return "round5-chat-template"

    def __call__(self, text=None, audio=None, **kwargs):
        samples = audio[0] if isinstance(audio, (list, tuple)) else audio
        _log("feature_extract", samples=int(np.asarray(samples).size))
        return {
            "input_ids": Tensor(np.zeros((1, 5), dtype=np.int64), device="cpu", dtype="int64"),
            "input_features": Tensor(np.zeros((1, 128), dtype=np.float32), device="cpu", dtype="float32"),
        }

    def batch_decode(self, ids, **kwargs):
        _log("decode")
        return ["language Japanese<asr_text>あいう"]

class _Round5AutoProcessor:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        if os.environ.get("MILIKARA_TEST_ASR_QWEN") == "1":
            _log("qwen_processor_load", source=str(source))
            return _Round5QwenProcessor(source)
        return _orig_auto_processor_from_pretrained(source, **kwargs)

_orig_auto_processor_from_pretrained = AutoProcessor.from_pretrained
AutoProcessor.from_pretrained = _Round5AutoProcessor.from_pretrained

class _Round5AutoModel:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        if os.environ.get("MILIKARA_TEST_ASR_QWEN") == "1":
            _log("qwen_model_load", source=str(source))
            _round5_swap_snapshot(source)
            return _Round5QwenModel(source)
        return _Round5QwenModel(source)

transformers.AutoModel = _Round5AutoModel

# The real qwen3_asr backend requires modeling/torch kernels just to register
# its Auto* classes.  The subprocess fixture only needs the forward contract,
# so register a tiny backend module before asr imports it.
_qwen3_backend_stub = types.ModuleType("kara_align.reading.qwen3_asr_backend")
_qwen3_backend_stub.__path__ = []
_qwen3_backend_stub.ensure_registered = lambda: None
sys.modules["kara_align.reading.qwen3_asr_backend"] = _qwen3_backend_stub
'''

_ROUND5_SITE = _FAKE_SITE + "\n" + _ROUND5_EXT


def _budgets(**overrides):
    values = dict(startup_s=10.0, load_s=10.0, inference_s=20.0, commit_s=5.0,
                  cleanup_s=5.0, total_s=60.0, poll_s=0.01)
    values.update(overrides)
    return AsrCpuFallbackBudgets(**values)


def _make_snapshot(root: Path, tag: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "whisper", "tag": tag}), encoding="utf-8")
    (root / "model.bin").write_text(f"round5-snapshot-{tag}-payload\n", encoding="utf-8")
    return root


def _copy_snapshot(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        shutil.copy2(item, dst / item.name)
    return dst


def _audio(seconds=0.4, freq=440.0, amplitude=0.25):
    t = np.arange(int(16000 * seconds), dtype=np.float32) / 16000.0
    return (np.sin(2 * np.pi * freq * t) * amplitude).astype(np.float32)


def _events(log: Path):
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_round5_site(site: Path):
    site.mkdir(parents=True, exist_ok=True)
    (site / "sitecustomize.py").write_text(_ROUND5_SITE, encoding="utf-8")


@pytest.fixture
def round5_env(tmp_path, monkeypatch):
    from kara_align.reading import asr

    asr._reset_cache()
    site = tmp_path / "round5_site"
    _write_round5_site(site)
    snapshot = _make_snapshot(tmp_path / "snapshot-a", "A")
    replacement = _make_snapshot(tmp_path / "snapshot-b", "B")
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("MILIKARA_TEST_ASR_LOG", str(log))
    monkeypatch.setenv("MILIKARA_TEST_ASR_TEXT", "あいう")
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "ok")
    for key in ("MILIKARA_TEST_ASR_DELAY", "MILIKARA_TEST_ASR_SWAP_TO",
                "MILIKARA_TEST_ASR_POISON_CALL", "MILIKARA_TEST_ASR_QWEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda _model_id: snapshot)
    original_env = ACW._worker_environment

    def child_env():
        env = original_env()
        env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
        return env

    monkeypatch.setattr(ACW, "_worker_environment", child_env)
    events = []
    monkeypatch.setattr(ACW, "publish_runtime_notice",
                        lambda kind, **kwargs: events.append({"kind": kind, **kwargs}))
    yield SimpleNamespace(
        snapshot=snapshot, replacement=replacement, pin=build_snapshot_pin(snapshot),
        replacement_pin=build_snapshot_pin(replacement), log=log, events=events,
        events_json=_events, root=tmp_path,
    )
    asr._reset_cache()


def _notice_terminal(events):
    return [event for event in events if event.get("state") in ("resolved", "failed", "cancelled")]


def _terminal_outcomes(events):
    return [event.get("state") for event in _notice_terminal(events)]


# ---------------------------------------------------------------------------
# P3-2: progress PID binding and bounded Windows replace retry
# ---------------------------------------------------------------------------

def test_progress_observation_requires_matching_worker_pid(tmp_path):
    request_id = "a" * 32
    path = tmp_path / "progress.json"
    ACW._write_progress(path, request_id, 4201, "loading", 0.25)
    assert ACW._read_progress(path, request_id, worker_pid=4201) == ("loading", 0.25)
    assert ACW._read_progress(path, request_id, worker_pid=4202) is None
    assert ACW._read_progress(path, request_id) == ("loading", 0.25)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["worker_pid"] = 4202
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert ACW._read_progress(path, request_id, worker_pid=4201) is None
    assert ACW._read_progress(path, request_id, worker_pid=4202) == ("loading", 0.25)


def test_supervise_ignores_progress_from_another_pid_even_with_same_request_id(tmp_path, monkeypatch):
    request_id = "b" * 32
    progress = tmp_path / "progress.json"

    class Poll:
        def __init__(self):
            self.calls = 0

        def poll(self):
            self.calls += 1
            return 0

    worker = SimpleNamespace(pid=5101, proc=Poll())
    seen = []

    def wrong_pid_milestone():
        ACW._write_progress(progress, request_id, 5102, "inferencing", 0.75)

    real_read = ACW._read_progress
    wrong_written = []

    def read_and_advance(path, rid, worker_pid=None):
        if not wrong_written:
            wrong_written.append(True)
            wrong_pid_milestone()
        return real_read(path, rid, worker_pid=worker_pid)

    monkeypatch.setattr(ACW, "_read_progress", read_and_advance)
    rc = ACW._supervise(
        worker, request_id=request_id, progress_path=progress,
        budgets=_budgets(), cancel=None, on_phase=seen.append,
    )
    assert rc == 0
    assert seen == []
    # The same on-disk phase is accepted once it carries the actual worker PID.
    ACW._write_progress(progress, request_id, 5101, "inferencing", 0.75)
    seen.clear()
    worker2 = SimpleNamespace(pid=5101, proc=Poll())
    rc = ACW._supervise(
        worker2, request_id=request_id, progress_path=progress,
        budgets=_budgets(), cancel=None, on_phase=seen.append,
    )
    assert rc == 0
    assert seen == ["inferencing"]


def test_atomic_progress_replace_retries_bounded_windows_sharing_violation(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    real_replace = ACW.os.replace
    attempts = []

    def flaky_replace(src, dst):
        attempts.append(Path(src).name)
        if len(attempts) <= 2:
            raise PermissionError("reader holds progress file open")
        return real_replace(src, dst)

    sleeps = []
    monkeypatch.setattr(ACW.os, "replace", flaky_replace)
    monkeypatch.setattr(ACW.time, "sleep", lambda seconds: sleeps.append(seconds))
    ACW._write_progress(path, "c" * 32, 777, "done", 1.0)
    assert len(attempts) == 3
    assert sleeps == [0.002, 0.002]
    assert json.loads(path.read_text(encoding="utf-8"))["phase"] == "done"
    assert not list(tmp_path.glob("progress.json.*.tmp"))


def test_atomic_progress_propagates_exhausted_replace_failure_and_keeps_previous_milestone(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    ACW._write_progress(path, "d" * 32, 777, "loading", 0.5)
    before = path.read_bytes()
    attempts = []
    sleeps = []

    def always_busy(_src, _dst):
        attempts.append(1)
        raise PermissionError("persistent sharing violation")

    monkeypatch.setattr(ACW.os, "replace", always_busy)
    monkeypatch.setattr(ACW.time, "sleep", lambda seconds: sleeps.append(seconds))
    with pytest.raises(PermissionError):
        ACW._write_progress(path, "d" * 32, 777, "done", 1.0)
    assert len(attempts) == 12
    assert len(sleeps) == 11
    assert all(delay == 0.002 for delay in sleeps)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("progress.json.*.tmp"))


# ---------------------------------------------------------------------------
# P1-3 unit: typed source binding validation
# ---------------------------------------------------------------------------

def _binding_fixture(tmp_path):
    root = _make_snapshot(tmp_path / "binding-snapshot", "bind")
    pin = build_snapshot_pin(root)
    other = build_snapshot_pin(_make_snapshot(tmp_path / "binding-other", "other"))
    good_evidence = {
        "model_snapshot": pin.path, "model_snapshot_fingerprint": pin.fingerprint,
        "loaded_model_snapshot": pin.path, "loaded_model_snapshot_fingerprint": pin.fingerprint,
    }
    good_entry = {
        "_source_snapshot": pin.path, "_source_snapshot_fingerprint": pin.fingerprint,
        "device": "cpu",
    }
    torch_mod = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))

    def fake_asr(entry=None, lock=None):
        return SimpleNamespace(
            _LOCK=lock or threading.Lock(),
            _ASR_CACHE={("whisper", "m", "cpu"): dict(entry or good_entry)},
            _import_ml=lambda: (torch_mod, None),
            _verify_model_placement=lambda e, t: (True, {}),
        )

    return pin, other, good_evidence, good_entry, fake_asr


def test_worker_source_binding_returns_actual_entry_fingerprint(tmp_path):
    pin, _other, evidence, _entry, fake_asr = _binding_fixture(tmp_path)
    assert ACW._validate_worker_source_binding(fake_asr(), pin, evidence) == pin.fingerprint


@pytest.mark.parametrize("bad_field,value,reason", [
    ("_source_snapshot_fingerprint", "f" * 64, "cpu_source_mismatch"),
    ("_source_snapshot", "E:/other/snapshot", "cpu_source_mismatch"),
    ("_source_snapshot_fingerprint", "", "cpu_source_missing"),
])
def test_worker_source_binding_rejects_cache_entry_not_from_pin(tmp_path, bad_field, value, reason):
    pin, _other, evidence, entry, fake_asr = _binding_fixture(tmp_path)
    entry[bad_field] = value
    with pytest.raises(ACW._WorkerSourceFailure) as caught:
        ACW._validate_worker_source_binding(fake_asr(entry), pin, evidence)
    assert caught.value.reason_code == reason


@pytest.mark.parametrize("key", [
    "model_snapshot", "model_snapshot_fingerprint",
    "loaded_model_snapshot", "loaded_model_snapshot_fingerprint",
])
def test_worker_source_binding_rejects_evidence_not_matching_pin(tmp_path, key):
    pin, other, evidence, _entry, fake_asr = _binding_fixture(tmp_path)
    evidence[key] = other.fingerprint if "fingerprint" in key else other.path
    with pytest.raises(ACW._WorkerSourceFailure) as caught:
        ACW._validate_worker_source_binding(fake_asr(), pin, evidence)
    assert caught.value.reason_code == "cpu_source_mismatch"


def test_worker_source_binding_rejects_missing_evidence_and_empty_cache(tmp_path):
    pin, _other, evidence, entry, fake_asr = _binding_fixture(tmp_path)
    partial = dict(evidence)
    partial.pop("loaded_model_snapshot_fingerprint")
    with pytest.raises(ACW._WorkerSourceFailure) as caught:
        ACW._validate_worker_source_binding(fake_asr(), pin, partial)
    assert caught.value.reason_code == "cpu_source_missing"
    empty = fake_asr()
    empty._ASR_CACHE.clear()
    with pytest.raises(ACW._WorkerSourceFailure) as caught:
        ACW._validate_worker_source_binding(empty, pin, evidence)
    assert caught.value.reason_code == "cpu_source_missing"


def test_worker_source_binding_rechecks_files_under_pin(tmp_path):
    pin, _other, evidence, _entry, fake_asr = _binding_fixture(tmp_path)
    Path(pin.path, "model.bin").write_text("tampered after pin\n", encoding="utf-8")
    with pytest.raises(ACW._WorkerSourceFailure) as caught:
        ACW._validate_worker_source_binding(fake_asr(), pin, evidence)
    assert caught.value.reason_code == "cpu_source_mismatch"


# ---------------------------------------------------------------------------
# P1-3 integration: swapped after the final pin check but before actual load
# ---------------------------------------------------------------------------

def test_single_worker_rejects_snapshot_swapped_after_precheck_before_load(round5_env, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_SWAP_TO", str(round5_env.replacement))
    with pytest.raises(AsrCpuFallbackError) as caught:
        run_asr_cpu_fallback(
            preset_name=PRESET, audio_16k=_audio(), lyric_text="あいう",
            failure_stage="gpu_forward", failure_type="AsrGpuError",
            budgets=_budgets(),
        )
    assert caught.value.reason_code in {
        "cpu_load_failed", "cpu_source_mismatch", "cpu_source_missing",
    }
    events = round5_env.events
    terminals = _notice_terminal(events)
    assert _terminal_outcomes(events) == ["failed"]
    assert len({event["notice_id"] for event in terminals}) == 1
    assert terminals[0].get("state") == "failed"
    assert not any(event.get("state") == "resolved" for event in events)
    log = round5_env.events_json(round5_env.log)
    assert any(event.get("op") == "snapshot_swapped" for event in log)
    # Real forward never ran on the swapped source.
    assert not [event for event in log if event.get("op") == "model_forward"]
    # The worker was confirmed reaped and the terminal is a failure.
    assert terminals[0]["meta"].get("reaped") is True
    assert terminals[0]["meta"].get("cleanup_unconfirmed") is False


def test_session_rejects_snapshot_swapped_after_precheck_before_load(round5_env, monkeypatch):
    from kara_align.reading.asr_cpu_worker import AsrCpuFallbackSession

    monkeypatch.setenv("MILIKARA_TEST_ASR_SWAP_TO", str(round5_env.replacement))
    session = AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with pytest.raises(AsrCpuFallbackError) as caught:
        session.transcribe(_audio(), lyric_text="あいう")
    assert caught.value.reason_code in {
        "cpu_load_failed", "cpu_source_mismatch", "cpu_source_missing",
    }
    assert session.closed is True
    assert session.cleanup_confirmed is True
    events = round5_env.events
    terminals = _notice_terminal(events)
    assert _terminal_outcomes(events) == ["failed"]
    assert len({event["notice_id"] for event in terminals}) == 1
    assert terminals[0].get("state") == "failed"
    assert terminals[0].get("meta", {}).get("worker_pid") == session.worker_pid
    log = round5_env.events_json(round5_env.log)
    assert any(event.get("op") == "snapshot_swapped" for event in log)
    assert not [event for event in log if event.get("op") == "model_forward"]


def test_session_rejects_cache_entry_source_change_before_evidence_commit(round5_env, monkeypatch):
    from kara_align.reading.asr_cpu_worker import AsrCpuFallbackSession

    monkeypatch.setenv("MILIKARA_TEST_ASR_POISON_CALL", "2")
    monkeypatch.setenv("MILIKARA_TEST_ASR_POISON_PATH", round5_env.replacement_pin.path)
    monkeypatch.setenv("MILIKARA_TEST_ASR_POISON_FINGERPRINT", round5_env.replacement_pin.fingerprint)
    first = session = AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    try:
        result = session.transcribe(_audio(), lyric_text="あいう")
        assert result.text == "あいう"
        assert result.worker_pid == session.worker_pid
        with pytest.raises(AsrCpuFallbackError) as caught:
            session.transcribe(_audio(), lyric_text="あいう")
    finally:
        if not session.closed:
            session.close()
    assert caught.value.reason_code == "cpu_source_mismatch"
    assert session.closed is True
    assert session.cleanup_confirmed is True
    log = round5_env.events_json(round5_env.log)
    assert any(event.get("op") == "cache_poisoned" for event in log)
    terminals = _notice_terminal(round5_env.events)
    # A failure after an earlier successful slice is terminal failure, never a
    # resolved terminal for the poisoned slice.
    assert _terminal_outcomes(round5_env.events) == ["failed"]
    failed = [event for event in terminals if event.get("state") == "failed"]
    assert len(failed) == 1
    assert failed[0].get("meta", {}).get("worker_pid") == session.worker_pid


# ---------------------------------------------------------------------------
# P2-2: parent-validated small and long slices reach real forward once
# ---------------------------------------------------------------------------

def test_single_worker_short_resampled_valid_slice_is_not_rejected_as_silent(round5_env, monkeypatch):
    from kara_align.reading import asr

    raw = _audio(seconds=0.2, amplitude=0.0016)
    parent_audio = asr._prep_slice(raw, min_s=0.5)
    assert parent_audio is not None
    assert parent_audio.size == 8000
    assert float(np.sqrt(np.mean(raw.astype(np.float64) ** 2))) > 1e-3
    assert 0 < float(np.sqrt(np.mean(parent_audio.astype(np.float64) ** 2))) < 1e-3
    monkeypatch.setenv("MILIKARA_TEST_ASR_QWEN", "1")
    result = run_asr_cpu_fallback(
        preset_name="qwen3-asr", audio_16k=parent_audio, lyric_text="あいう",
        failure_stage="gpu_forward", failure_type="AsrGpuError",
        budgets=_budgets(),
    )
    assert result.text == "あいう"
    log = round5_env.events_json(round5_env.log)
    extracts = [event for event in log if event.get("op") == "feature_extract"]
    forwards = [event for event in log if event.get("op") == "model_forward"]
    assert len(extracts) == 1 and extracts[0]["samples"] == 8000
    assert len(forwards) == 1


def test_session_worker_short_resampled_valid_slice_runs_forward_once(round5_env, monkeypatch):
    from kara_align.reading import asr
    from kara_align.reading.asr_cpu_worker import AsrCpuFallbackSession

    parent_audio = asr._prep_slice(_audio(seconds=0.2, amplitude=0.0016), min_s=0.5)
    assert parent_audio is not None and parent_audio.size == 8000
    monkeypatch.setenv("MILIKARA_TEST_ASR_QWEN", "1")
    session = AsrCpuFallbackSession(preset_name="qwen3-asr", budgets=_budgets())
    try:
        result = session.transcribe(parent_audio, lyric_text="あいう")
    finally:
        if not session.closed:
            session.close()
    assert result.text == "あいう"
    log = round5_env.events_json(round5_env.log)
    extracts = [event for event in log if event.get("op") == "feature_extract"]
    forwards = [event for event in log if event.get("op") == "model_forward"]
    assert len(extracts) == 1 and extracts[0]["samples"] == 8000
    assert len(forwards) == 1


def test_single_worker_long_resampled_valid_slice_is_not_rejected_as_silent(round5_env, monkeypatch):
    from kara_align.reading import asr

    raw = np.concatenate([
        np.zeros(28 * 16000, dtype=np.float32),
        _audio(seconds=1.0, amplitude=0.25),
    ])
    parent_audio = asr._prep_slice(raw, min_s=0.5)
    assert parent_audio is not None
    assert parent_audio.size == 448000
    assert float(np.max(np.abs(parent_audio))) == 0.0
    monkeypatch.setenv("MILIKARA_TEST_ASR_QWEN", "1")
    result = run_asr_cpu_fallback(
        preset_name="qwen3-asr", audio_16k=parent_audio, lyric_text="あいう",
        failure_stage="gpu_forward", failure_type="AsrGpuError",
        budgets=_budgets(),
    )
    assert result.text == "あいう"
    log = round5_env.events_json(round5_env.log)
    extracts = [event for event in log if event.get("op") == "feature_extract"]
    forwards = [event for event in log if event.get("op") == "model_forward"]
    assert len(extracts) == 1 and extracts[0]["samples"] == 448000
    assert len(forwards) == 1


# ---------------------------------------------------------------------------
# P1-4: close semantics (ACK + natural exit + confirmed reap + cancel boundary)
# ---------------------------------------------------------------------------

class _CloseHarness:
    """Drive the real session close over a real socketpair worker channel."""

    def __init__(self, monkeypatch, *, budgets=None):
        self.monkeypatch = monkeypatch
        self.client, self.server = socket.socketpair()
        self.session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=budgets or _budgets())
        self.notices = []
        self.reap_calls = []
        self.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=False, pid=42, error="")
        self.rc = None
        self.poll_after = None
        self.worker = SimpleNamespace(pid=42, proc=SimpleNamespace(poll=lambda: self.rc), last_returncode=None)
        self.session._sock = self.server
        self.session._worker = self.worker
        self.session._worker_pid = 42
        self.session._ever_started = True
        self.session._fallback_attempted = True
        self.session._slices_completed = 1

        def fake_reap(worker, timeout_s=5.0):
            self.reap_calls.append((worker.pid, timeout_s))
            return self.reap_result

        monkeypatch.setattr(self.session, "_reap_worker", lambda: self._fake_reap())
        monkeypatch.setattr(ACW, "publish_runtime_notice",
                            lambda kind, **kwargs: self.notices.append({"kind": kind, **kwargs}))
        self.client.settimeout(1.0)

    def _fake_reap(self):
        self.reap_calls.append((self.worker.pid, self.session._budgets.cleanup_s))
        result = self.reap_result
        self.session._worker = None
        self.session._last_reap_complete = bool(result.complete)
        self.session._last_reap_returncode = (
            int(result.returncode) if type(result.returncode) is int else None
        )
        self.session._last_reap_terminated = (
            bool(result.terminated) if type(result.terminated) is bool else None
        )
        self.session._last_reap_pid = int(result.pid)
        self.session._cleanup_confirmed = bool(result.complete)
        return bool(result.complete), int(result.pid), None

    def emit_pending(self, text="ASR CPU"):
        self.session._notice.emit("pending", "cpu_starting", "rocm_asr_cpu_fallback", text)

    def peer_mode(self, mode, *, ack_overrides=None, rc_after_ack=None):
        """Run a peer loop in a thread; return (thread, received_shutdown)."""
        received = {}
        thread_error = {}

        def run():
            try:
                frame, _payload = ACW._recv_frame(self.client, max_payload=0)
                received.update(frame)
                if mode == "silent":
                    self.client.settimeout(2.0)
                    try:
                        self.client.recv(1)
                    except OSError:
                        pass
                    return
                if mode == "ack_then_exit":
                    ack = dict(type="shutdown_ack", protocol=ACW.ASR_CPU_SESSION_PROTOCOL,
                               session_id=self.session.session_id, worker_pid=42)
                    if ack_overrides:
                        ack.update(ack_overrides)
                    ACW._send_frame(self.client, ack)
                    # The real worker writes ACK before its process exits; the
                    # parent must consume that buffered frame before poll()
                    # observes the natural return code.
                    time.sleep(0.03)
                    self.rc = rc_after_ack
                    return
                if mode == "ack_never_exit":
                    ack = dict(type="shutdown_ack", protocol=ACW.ASR_CPU_SESSION_PROTOCOL,
                               session_id=self.session.session_id, worker_pid=42)
                    if ack_overrides:
                        ack.update(ack_overrides)
                    ACW._send_frame(self.client, ack)
                    return
            except BaseException as exc:  # thread diagnostic only
                thread_error["exc"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, received, thread_error

    def finish_peer(self, thread):
        thread.join(timeout=2.0)
        assert not thread.is_alive(), "peer did not finish"
        try:
            self.client.close()
        except OSError:
            pass


def _terminal(notices):
    return [notice for notice in notices if notice.get("state") in ("resolved", "failed", "cancelled")]


def _harness(monkeypatch, **budget_overrides):
    return _CloseHarness(monkeypatch, budgets=_budgets(**budget_overrides))


def test_close_bad_ack_marks_failed_and_never_resolved(monkeypatch):
    h = _harness(monkeypatch, commit_s=2.0, cleanup_s=2.0)
    h.emit_pending()
    thread, received, errors = h.peer_mode("ack_then_exit", ack_overrides={"worker_pid": 43}, rc_after_ack=0)
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=True, pid=42, error="")
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close()
    h.finish_peer(thread)
    assert not errors
    assert received["type"] == "shutdown"
    assert caught.value.reason_code == "cpu_session_invalid"
    outcomes = [n.get("state") for n in _terminal(h.notices)]
    assert outcomes == ["failed"]
    assert "resolved" not in outcomes
    assert h.session.closed is True
    assert h.session.cleanup_confirmed is True
    assert h.session._last_reap_terminated is True


def test_close_graceful_ack_and_natural_zero_exit_resolves_once(monkeypatch):
    h = _harness(monkeypatch, commit_s=2.0, cleanup_s=2.0)
    h.emit_pending()
    thread, received, errors = h.peer_mode("ack_then_exit", rc_after_ack=0)
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=False, pid=42, error="")
    h.session.close()
    h.finish_peer(thread)
    assert not errors
    assert received["type"] == "shutdown" and received["session_id"] == h.session.session_id
    terminals = _terminal(h.notices)
    assert [notice.get("state") for notice in terminals] == ["resolved"]
    data = terminals[0].get("meta", {})
    assert data.get("worker_pid") == 42
    assert data.get("shutdown_ack") is True
    assert data.get("reaped") is True
    assert data.get("slices_completed") == 1
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert h.session._last_reap_terminated is False
    assert len(h.reap_calls) == 1


@pytest.mark.parametrize("rc_after_ack,expected_reason", [(17, "cpu_worker_exited"), (3, "cpu_worker_exited")])
def test_close_nonzero_exit_after_ack_is_failure_even_when_cleanup_reaped(monkeypatch, rc_after_ack, expected_reason):
    h = _harness(monkeypatch, commit_s=2.0, cleanup_s=2.0)
    h.emit_pending()
    thread, received, errors = h.peer_mode("ack_then_exit", rc_after_ack=rc_after_ack)
    h.reap_result = SimpleNamespace(complete=True, returncode=rc_after_ack, terminated=True, pid=42, error="")
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close()
    h.finish_peer(thread)
    assert not errors
    assert caught.value.reason_code == expected_reason
    assert [n.get("state") for n in _terminal(h.notices)] == ["failed"]
    assert h.session.closed is True and h.session.cleanup_confirmed is True


def test_close_shutdown_ack_timeout_forces_reap_and_is_failure(monkeypatch):
    h = _harness(monkeypatch, commit_s=0.12, cleanup_s=2.0)
    h.emit_pending()
    thread, received, errors = h.peer_mode("silent")
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=True, pid=42, error="")
    started = time.monotonic()
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close()
    elapsed = time.monotonic() - started
    h.finish_peer(thread)
    assert not errors
    assert 0.08 <= elapsed < 1.5
    assert caught.value.reason_code == "cpu_timeout"
    assert [n.get("state") for n in _terminal(h.notices)] == ["failed"]
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert len(h.reap_calls) == 1


def test_close_ack_but_never_natural_exit_times_out_even_if_forced_cleanup_succeeds(monkeypatch):
    h = _harness(monkeypatch, commit_s=0.2, cleanup_s=0.12)
    h.emit_pending()
    h.rc = None
    thread, received, errors = h.peer_mode("ack_never_exit")
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=True, pid=42, error="")
    started = time.monotonic()
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close()
    elapsed = time.monotonic() - started
    h.finish_peer(thread)
    assert not errors
    assert 0.07 <= elapsed < 1.5
    assert caught.value.reason_code == "cpu_timeout"
    assert [n.get("state") for n in _terminal(h.notices)] == ["failed"]
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert h.session._last_reap_terminated is True


def test_close_abnormal_exit_cleanup_success_is_not_reported_as_normal(monkeypatch):
    h = _harness(monkeypatch, commit_s=0.2, cleanup_s=0.2)
    h.emit_pending()
    h.rc = 17
    h.reap_result = SimpleNamespace(complete=True, returncode=17, terminated=False, pid=42, error="")
    started = time.monotonic()
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close()
    assert time.monotonic() - started < 0.3
    assert caught.value.reason_code == "cpu_worker_exited"
    assert [n.get("state") for n in _terminal(h.notices)] == ["failed"]
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert h.session._last_reap_returncode == 17
    assert h.session._last_reap_terminated is False


def test_close_unconfirmed_reap_has_priority_over_cancel_and_failure(monkeypatch):
    h = _harness(monkeypatch, commit_s=0.15, cleanup_s=0.2)
    h.emit_pending()
    token = CancelToken()
    h.reap_result = SimpleNamespace(complete=False, returncode=17, terminated=True, pid=42, error="reap timeout")
    original_reap = h.session._reap_worker

    def reap_then_cancel():
        token.cancel()
        return original_reap()

    monkeypatch.setattr(h.session, "_reap_worker", reap_then_cancel)
    with pytest.raises(AsrCpuFallbackError) as caught:
        h.session.close(cancel=token)
    assert caught.value.reason_code == "cleanup_unconfirmed"
    assert caught.value.cleanup is True
    assert [n.get("state") for n in _terminal(h.notices)] == ["failed"]
    failed = _terminal(h.notices)[0]
    assert failed["meta"].get("outcome") == "cleanup_unconfirmed"
    assert failed["meta"].get("cleanup_unconfirmed") is True
    assert h.session.closed is True and h.session.cleanup_confirmed is False


def test_close_cancel_during_confirmed_reap_is_cancelled_not_resolved(monkeypatch):
    h = _harness(monkeypatch, commit_s=2.0, cleanup_s=2.0)
    h.emit_pending()
    token = CancelToken()
    thread, received, errors = h.peer_mode("ack_then_exit", rc_after_ack=0)
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=False, pid=42, error="")
    original_reap = h.session._reap_worker

    def reap_then_cancel():
        confirmed, pid, error = original_reap()
        token.cancel()
        return confirmed, pid, error

    monkeypatch.setattr(h.session, "_reap_worker", reap_then_cancel)
    with pytest.raises(Exception) as caught:
        h.session.close(cancel=token)
    h.finish_peer(thread)
    assert not errors
    assert caught.type.__name__ == "Cancelled"
    terminals = _terminal(h.notices)
    assert len(terminals) == 1
    assert terminals[0].get("state") == "cancelled"
    assert not any(n.get("state") == "resolved" for n in h.notices)
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert h.session._last_reap_terminated is False


def test_close_cancel_while_waiting_for_ack_reaps_and_reports_cancelled(monkeypatch):
    h = _harness(monkeypatch, commit_s=2.0, cleanup_s=0.5)
    h.emit_pending()
    token = CancelToken()
    thread, received, errors = h.peer_mode("silent")
    h.reap_result = SimpleNamespace(complete=True, returncode=0, terminated=True, pid=42, error="")

    def cancel_soon():
        time.sleep(0.04)
        token.cancel()

    canceller = threading.Thread(target=cancel_soon, daemon=True)
    canceller.start()
    with pytest.raises(Exception) as caught:
        h.session.close(cancel=token)
    canceller.join(timeout=1.0)
    h.finish_peer(thread)
    assert not errors
    assert caught.type.__name__ == "Cancelled"
    terminals = _terminal(h.notices)
    assert [n.get("state") for n in terminals] == ["cancelled"]
    assert not any(n.get("state") == "resolved" for n in h.notices)
    assert h.session.closed is True and h.session.cleanup_confirmed is True
    assert len(h.reap_calls) == 1
