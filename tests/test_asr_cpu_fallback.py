"""Real-subprocess contract tests for an isolated ASR CPU retry.

Fake torch/transformers modules are installed only in the short-lived child by
its test-site ``sitecustomize.py``.  No accelerator or model download is used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import textwrap
import contextlib
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.interfaces import Cancelled, CancelToken
from kara_align.align.backends import rocm_recovery as RR
from kara_align.align.backends.rocm_process import WorkerJobUnavailable
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.runtime_notices import notice_scope

PRESET = "kana-whisper"
TEXT = "あいう"


_FAKE_SITE = r'''
import contextlib
import json
import os
import sys
import time
import types
from types import SimpleNamespace
import numpy as np

def _log(op, **fields):
    path = os.environ.get("MILIKARA_TEST_ASR_LOG")
    if not path:
        return
    row = {"pid": os.getpid(), "ppid": os.getppid(), "op": op,
           "worker": os.environ.get("MILIKARA_ASR_CPU_FALLBACK_WORKER", ""),
           "hip": os.environ.get("HIP_VISIBLE_DEVICES"), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    row.update(fields)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")

def _mode():
    return os.environ.get("MILIKARA_TEST_ASR_MODE", "ok")

class Tensor:
    def __init__(self, data, device="cpu", dtype="float32"):
        self.data = np.asarray(data)
        self.device = str(device)
        self.dtype = str(dtype)
    def to(self, device=None, dtype=None):
        return Tensor(self.data, self.device if device is None else str(device), self.dtype if dtype is None else str(dtype))

class Module:
    pass

class Param:
    def __init__(self, device):
        self.device = str(device)

class Model(Module):
    def __init__(self, source):
        self.source = str(source)
        self._device = "cpu"
        self.generation_config = SimpleNamespace(forced_decoder_ids="drop-me", lang_to_id=None)
    def eval(self):
        return self
    def to(self, device=None, dtype=None):
        target = str(device)
        _log("model_to", target=target, source=self.source)
        if target == "cpu" and _mode() == "cpu_load_fail":
            raise RuntimeError("simulated isolated CPU load failure")
        self._device = target
        return self
    def parameters(self):
        return [Param(self._device)]
    def generate(self, input_features, **kwargs):
        _log("model_forward", device=self._device, shape=list(input_features.data.shape))
        if _mode() == "cpu_forward_fail":
            raise RuntimeError("simulated isolated CPU forward failure")
        if _mode() == "slow":
            time.sleep(float(os.environ.get("MILIKARA_TEST_ASR_DELAY", "3")))
        _log("forward_returned")
        return Tensor([[1, 2, 3]], device=self._device, dtype="int64")

class Processor:
    def __init__(self, source):
        self.feature_extractor = self
    def __call__(self, audio, **kwargs):
        _log("feature_extract", samples=int(np.asarray(audio).size))
        return SimpleNamespace(input_features=Tensor(np.zeros((1, 80), dtype=np.float32)))
    def batch_decode(self, ids, **kwargs):
        _log("decode")
        return [os.environ.get("MILIKARA_TEST_ASR_TEXT", "あいう")]

class WhisperModel:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("model_load", source=str(source), local_files_only=kwargs.get("local_files_only"))
        return Model(source)

class AutoProcessor:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("processor_load", source=str(source))
        return Processor(source)

class StoppingCriteria:
    pass

torch = types.ModuleType("torch")
torch.float32 = "float32"
torch.float16 = "float16"
torch.bfloat16 = "bfloat16"
torch.device = lambda value="cpu": str(value)
torch.nn = SimpleNamespace(Module=Module)
torch.Tensor = Tensor
torch.cuda = SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False)
torch.version = SimpleNamespace(hip=None, cuda=None)
torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
torch.inference_mode = contextlib.contextmanager(lambda: (yield))
sys.modules["torch"] = torch

transformers = types.ModuleType("transformers")
transformers.WhisperForConditionalGeneration = WhisperModel
transformers.AutoModelForSpeechSeq2Seq = WhisperModel
transformers.AutoProcessor = AutoProcessor
transformers.StoppingCriteria = StoppingCriteria
transformers.StoppingCriteriaList = list
sys.modules["transformers"] = transformers
'''


@pytest.fixture
def fake_asr(tmp_path, monkeypatch):
    asr._reset_asr_snapshot_pins_for_tests()
    site = tmp_path / "fake_site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(textwrap.dedent(_FAKE_SITE), encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("tiny local fixture\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("MILIKARA_TEST_ASR_LOG", str(log))
    monkeypatch.setenv("MILIKARA_TEST_ASR_TEXT", TEXT)
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "ok")
    monkeypatch.delenv("MILIKARA_TEST_ASR_DELAY", raising=False)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda model_id: snapshot)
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


def _audio(seconds=0.4):
    x = np.arange(int(16000 * seconds), dtype=np.float32)
    return (0.1 * np.sin(2 * np.pi * 440.0 * x / 16000.0)).astype(np.float32)


def _run(notices, audio=None, cancel=None, budgets=None):
    with notice_scope(notices.append):
        return ACW.run_asr_cpu_fallback(
            preset_name=PRESET, audio_16k=_audio() if audio is None else audio,
            lyric_text="あいう", failure_stage="gpu_forward",
            failure_type="AsrGpuError", cancel=cancel, budgets=budgets,
        )


def test_success_is_fresh_verified_cpu_subprocess_and_notice_resolves(fake_asr):
    notices = []
    evidence = {"executed": False, "requested_device": "cuda:0", "resolved_device": "cuda:0",
                "attempts": [{"device": "cuda:0", "verified": True, "outcome": "failed"}],
                "failure": {"type": "AsrGpuError"}}
    with notice_scope(notices.append):
        result = ACW.run_asr_cpu_fallback(
            preset_name=PRESET, audio_16k=_audio(), lyric_text="あいう",
            failure_stage="gpu_forward", failure_type="AsrGpuError", evidence=evidence,
        )
    assert result.text == TEXT
    assert result.worker_pid != os.getpid()
    events = fake_asr.events()
    loads = [e for e in events if e["op"] == "model_load"]
    forwards = [e for e in events if e["op"] == "model_forward"]
    assert len(loads) == 1 and len(forwards) == 1
    assert all(e["pid"] == result.worker_pid != os.getpid() for e in loads + forwards)
    assert all(e["worker"] == "1" and e["hip"] == "" and e["cuda_visible"] == "" for e in loads + forwards)
    assert forwards[0]["device"] == "cpu"
    assert not [e for e in events if e["pid"] == os.getpid()]
    assert evidence["executed"] is True and evidence["effective_device"] == "cpu"
    assert evidence["fallback_used"] is True and evidence["fallback_isolated_process"] is True
    assert evidence["fallback_worker_pid"] == result.worker_pid
    assert evidence["fallback_worker_reaped"] is True and evidence["device_verified"] is True
    assert evidence["attempts"][-1]["isolated_process"] is True
    assert evidence["attempts"][-1]["outcome"] == "succeeded"
    assert "failure" not in evidence
    json.dumps(notices)
    assert {n["id"] for n in notices} == {result.notice_id}
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    assert notices[-1]["stage"] == "cpu_completed"
    assert notices[-1]["meta"]["isolated_process"] is True and notices[-1]["meta"]["reaped"] is True
    assert notices[-1]["meta"]["device_verified"] is True
    assert notices[-1]["meta"]["model_cache_hit"] is False


def test_child_cpu_forward_failure_is_truthfully_failed_without_retry(fake_asr, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "cpu_forward_fail")
    notices = []
    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        _run(notices)
    assert caught.value.reason_code == "cpu_forward_failed"
    assert caught.value.cleanup is False
    events = fake_asr.events()
    assert len([e for e in events if e["op"] == "model_load"]) == 1
    assert len([e for e in events if e["op"] == "model_forward"]) == 1
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["stage"] == "cpu_failed"
    assert notices[-1]["reason"] == "cpu_forward_failed"
    assert notices[-1]["meta"]["reaped"] is True
    assert "resolved" not in [n["state"] for n in notices]


def test_timeout_after_inference_start_reaps_and_never_resolves(fake_asr, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "slow")
    monkeypatch.setenv("MILIKARA_TEST_ASR_DELAY", "8")
    budgets = ACW.AsrCpuFallbackBudgets(startup_s=10, load_s=10, inference_s=0.25,
                                        commit_s=2, cleanup_s=2, total_s=10, poll_s=0.02)
    notices = []
    started = time.monotonic()
    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        _run(notices, budgets=budgets)
    elapsed = time.monotonic() - started
    assert caught.value.reason_code == "cpu_timeout"
    assert caught.value.stage == "cpu_inferencing"
    assert elapsed < 4.0
    assert notices[-1]["state"] == "failed" and notices[-1]["reason"] == "cpu_timeout"
    assert notices[-1]["meta"]["reaped"] is True
    assert any(n["stage"] == "cpu_inferencing" for n in notices)
    assert not any(n["state"] == "resolved" for n in notices)
    assert not [e for e in fake_asr.events() if e["op"] == "forward_returned"]


def test_cancel_while_inferencing_is_reaped_and_not_resolved(fake_asr, monkeypatch):
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "slow")
    monkeypatch.setenv("MILIKARA_TEST_ASR_DELAY", "8")
    token = CancelToken()
    notices = []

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
    with pytest.raises(Cancelled):
        _run(notices, cancel=token)
    elapsed = time.monotonic() - started
    thread.join(1)
    assert elapsed < 4.0
    assert notices[-1]["state"] == "cancelled"
    assert notices[-1]["stage"] == "cpu_cancelled"
    assert notices[-1]["meta"]["reaped"] is True
    assert not any(n["state"] == "resolved" for n in notices)


def test_unconfirmed_cleanup_is_non_soft_failure(fake_asr, monkeypatch):
    pid_box = {}

    def fake_spawn(command, **kwargs):
        pid_box["pid"] = os.getpid() + 100000
        return SimpleNamespace(pid=pid_box["pid"], proc=SimpleNamespace(poll=lambda: 0))

    def unconfirmed(worker, timeout_s=0):
        return SimpleNamespace(complete=False, pid=worker.pid)

    monkeypatch.setattr(ACW, "spawn_worker", fake_spawn)
    monkeypatch.setattr(ACW, "terminate_and_reap", unconfirmed)
    notices = []
    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        _run(notices)
    assert caught.value.cleanup is True
    assert caught.value.reason_code == "cleanup_unconfirmed"
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["stage"] == "cpu_cleanup_failed"
    assert notices[-1]["reason"] == "cleanup_unconfirmed"
    assert notices[-1]["meta"]["reaped"] is False
    assert not any(n["state"] == "resolved" for n in notices)


@pytest.mark.parametrize("stage", ["create", "assign", "resume"])
def test_windows_job_unavailable_propagates_unchanged_with_truthful_failed_notice(
    fake_asr, monkeypatch, stage,
):
    assert ACW.WorkerJobUnavailable is WorkerJobUnavailable
    failure = WorkerJobUnavailable(
        f"injected Windows Job {stage} infrastructure failure", stage=stage,
    )
    spawn_calls = []

    def refused(*args, **kwargs):
        spawn_calls.append((args, kwargs))
        raise failure

    monkeypatch.setattr(ACW, "spawn_worker", refused)
    notices = []
    with pytest.raises(WorkerJobUnavailable) as caught:
        _run(notices)
    assert caught.value is failure
    assert failure.stage == stage and failure.reason_code == "windows_job_unavailable"
    assert len(spawn_calls) == 1
    assert {n["id"] for n in notices} == {notices[0]["id"]}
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


def test_worker_rejects_non_cpu_and_exposes_no_recursive_fallback(monkeypatch):
    monkeypatch.setenv("MILIKARA_ASR_CPU_FALLBACK_WORKER", "1")
    with pytest.raises(RuntimeError, match="explicit device='cpu'"):
        asr.transcribe_slice(_audio(), preset=PRESET, device="cuda:0")
    monkeypatch.delenv("MILIKARA_ASR_CPU_FALLBACK_WORKER")
    with pytest.raises(RuntimeError, match="restricted to the CPU worker"):
        asr._set_asr_worker_phase_sink(lambda _phase: None)


def test_result_validation_rejects_non_normalized_and_unverified(fake_asr):
    payload = {
        "protocol": ACW.ASR_CPU_FALLBACK_PROTOCOL, "request_id": "a" * 32, "worker_pid": 123,
        "preset": PRESET, "engine": "whisper", "actual_device": "cpu", "executed": True,
        "device_verified": True, "model_cache_hit": False, "normalized": True,
        "audio_samples": 16000, "model_manifest_digest": "digest", "text": TEXT,
    }
    import hashlib
    payload["transcript_sha256"] = hashlib.sha256(payload["text"].encode()).hexdigest()
    kwargs = dict(request_id="a" * 32, pid=123, expected_manifest_digest="digest",
                  expected_samples=16000, expected_preset=PRESET, expected_engine="whisper")
    assert ACW._validate_result_payload(payload, **kwargs)["text"] == TEXT
    for key, value in (("actual_device", "cuda"), ("device_verified", False),
                       ("model_cache_hit", True), ("normalized", False)):
        bad = dict(payload, **{key: value})
        with pytest.raises(ValueError):
            ACW._validate_result_payload(bad, **kwargs)
    bad = dict(payload, text=" " + TEXT)
    bad["transcript_sha256"] = hashlib.sha256(bad["text"].encode()).hexdigest()
    with pytest.raises(ValueError, match="normalized"):
        ACW._validate_result_payload(bad, **kwargs)


class _ParentTensor:
    def __init__(self, data, device="cpu"):
        self.data = np.asarray(data)
        self.device = str(device)
    def to(self, device=None, dtype=None):
        return _ParentTensor(self.data, self.device if device is None else device)


class _ParentModel:
    def __init__(self, fail_forward, to_log):
        self._device = "cpu"
        self._fail_forward = fail_forward
        self._to_log = to_log
        self.generation_config = SimpleNamespace(forced_decoder_ids="x", lang_to_id=None)
    def eval(self):
        return self
    def to(self, device=None, dtype=None):
        target = str(device)
        self._to_log.append(target)
        self._device = target
        return self
    def parameters(self):
        return [SimpleNamespace(device=self._device)]
    def generate(self, input_features, **kwargs):
        if self._fail_forward:
            raise RuntimeError("HIP error: simulated parent GPU forward fault")
        return _ParentTensor([[1]], self._device)


class _ParentProcessor:
    feature_extractor = None
    def __init__(self):
        self.feature_extractor = self
    def __call__(self, audio, **kwargs):
        return SimpleNamespace(input_features=_ParentTensor(np.zeros((1, 4))))
    def batch_decode(self, ids, **kwargs):
        return [TEXT]


def _install_parent_fake_ml(monkeypatch, *, rocm, fail_forward=True):
    to_log = []
    torch = SimpleNamespace(
        float32="float32", float16="float16", bfloat16="bfloat16",
        device=lambda value="cpu": str(value),
        nn=SimpleNamespace(Module=object),
        cuda=SimpleNamespace(is_initialized=lambda: False),
        inference_mode=contextlib.contextmanager(lambda: (yield)),
    )
    torch.Tensor = _ParentTensor

    class ParentWhisper(_ParentModel):
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            return cls(fail_forward, to_log)

    class ParentProcessorFactory:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            return _ParentProcessor()

    tf = SimpleNamespace(
        WhisperForConditionalGeneration=ParentWhisper, AutoProcessor=ParentProcessorFactory,
        StoppingCriteria=object, StoppingCriteriaList=list,
    )
    monkeypatch.setattr(asr, "_import_ml", lambda: (torch, tf))
    monkeypatch.setattr(asr, "is_rocm", lambda _torch: rocm)
    monkeypatch.setattr(asr, "resolve_device", lambda device: "cuda:0")
    monkeypatch.setattr(asr, "canonical_cuda_device", lambda device, torch=None: "cuda:0")
    return to_log


def test_rocm_forward_fault_automatically_retries_complete_slice_in_worker(fake_asr, monkeypatch):
    to_log = _install_parent_fake_ml(monkeypatch, rocm=True)
    asr._ASR_CACHE.clear()
    RR._reset_rocm_recovery_state_for_tests()
    notices, evidence = [], {}
    try:
        with notice_scope(notices.append):
            text = asr.transcribe_slice(
                _audio(), preset=PRESET, device="cuda:0", lyric_text="あいう", evidence_out=evidence,
            )
        assert text == TEXT
        assert not any(d == "cpu" for d in to_log), to_log
        assert asr._ASR_CACHE == {}
        assert RR.rocm_process_requires_recovery() is True
        assert evidence["executed"] is True and evidence["effective_device"] == "cpu"
        assert evidence["fallback_used"] is True and evidence["fallback_isolated_process"] is True
        assert evidence["fallback_primary_failure_stage"] == "gpu_forward"
        assert evidence["model_cache_hit"] is False and "failure" not in evidence
        events = fake_asr.events()
        loads = [e for e in events if e["op"] == "model_load"]
        forwards = [e for e in events if e["op"] == "model_forward"]
        assert len(loads) == 1 and len(forwards) == 1
        assert loads[0]["pid"] == forwards[0]["pid"] != os.getpid()
        assert forwards[0]["device"] == "cpu" and forwards[0]["worker"] == "1"
        assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
        assert notices[-1]["meta"]["cpu_rerun_complete"] is True
    finally:
        asr._ASR_CACHE.clear()
        RR._reset_rocm_recovery_state_for_tests()


def test_rocm_retry_pins_the_snapshot_that_failed_not_a_newer_lookup(fake_asr, monkeypatch, tmp_path):
    updated = tmp_path / "snapshot-updated"
    updated.mkdir()
    (updated / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (updated / "weights.txt").write_text("newer fixture weights\n", encoding="utf-8")
    lookups = []

    def find_snapshot(model_id):
        lookups.append(model_id)
        return fake_asr.snapshot if len(lookups) == 1 else updated

    monkeypatch.setattr(asr, "find_local_snapshot", find_snapshot)
    _install_parent_fake_ml(monkeypatch, rocm=True)
    asr._ASR_CACHE.clear()
    RR._reset_rocm_recovery_state_for_tests()
    notices = []
    try:
        with notice_scope(notices.append):
            assert asr.transcribe_slice(_audio(), preset=PRESET, device="cuda:0") == TEXT
        loads = [e for e in fake_asr.events() if e["op"] == "model_load"]
        assert len(loads) == 1
        assert Path(loads[0]["source"]).resolve() == fake_asr.snapshot.resolve()
        # The failed GPU attempt resolved once.  The child receives that exact
        # path and must not ask find_local_snapshot for whatever is latest.
        assert lookups == ["sbintuitions/kana-whisper"]
        assert notices[-1]["state"] == "resolved"
    finally:
        asr._ASR_CACHE.clear()
        RR._reset_rocm_recovery_state_for_tests()


def test_non_rocm_ordinary_forward_error_keeps_old_propagation_without_spawn(fake_asr, monkeypatch):
    to_log = _install_parent_fake_ml(monkeypatch, rocm=False)
    asr._ASR_CACHE.clear()
    RR._reset_rocm_recovery_state_for_tests()
    spawned = []
    monkeypatch.setattr(ACW, "spawn_worker", lambda *a, **k: spawned.append((a, k)))
    notices = []
    try:
        with notice_scope(notices.append):
            with pytest.raises(RuntimeError, match="simulated parent GPU forward fault"):
                asr.transcribe_slice(_audio(), preset=PRESET, device="cuda:0")
        assert spawned == [] and notices == []
        assert to_log == ["cuda:0"], to_log
        assert RR.rocm_process_requires_recovery() is False
    finally:
        asr._ASR_CACHE.clear()
        RR._reset_rocm_recovery_state_for_tests()
