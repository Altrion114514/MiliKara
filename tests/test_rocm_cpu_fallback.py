"""Contract tests for ROCm -> isolated CPU fallback.

These tests use a tiny local model snapshot and fake ML modules in real
subprocesses.  They do not need a GPU, a real model download, or the network.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.align.backends import rocm_fallback as RF
from kara_align.align.backends import rocm_recovery as RR
from kara_align.align.backends import wav2vec2_ctc as W
from kara_align import gpu as GPU
from kara_align.interfaces import Cancelled, CancelToken
from kara_align.runtime_notices import merge_notice, notice_scope
from kara_align.timebase import FrameMap

KERNELS = [10, 3, 3, 2]
STRIDES = [5, 2, 2, 2]
HOP = 40  # product of convolution strides; frame hop in input samples
SR = 16000
BLANK = 0
VOCAB_SIZE = 4
VOCAB = {"<pad>": 0, "a": 1, "|": 2, "<unk>": 3}

_FAKE_ML = r'''
import contextlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np


def _log(op, **fields):
    target = os.environ.get("KARA_FAKE_ML_LOG")
    if not target:
        return
    record = {"pid": os.getpid(), "ppid": os.getppid(), "op": op}
    record.update(fields)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def _mode():
    return os.environ.get("KARA_FAKE_MODE", "")


def _delay(kind):
    if kind != "cpu":
        return
    raw = os.environ.get("KARA_FAKE_CPU_DELAY_S")
    if raw:
        time.sleep(max(0.0, min(2.0, float(raw))))


def _context():
    return {
        "worker_flag": os.environ.get("KARA_ALIGN_ROCM_CPU_FALLBACK_WORKER", ""),
        "hip_visible": os.environ.get("HIP_VISIBLE_DEVICES"),
    }


class FakeTensor:
    def __init__(self, array, device="cpu"):
        self.array = np.asarray(array)
        self.device = str(device)

    def unsqueeze(self, axis):
        return FakeTensor(np.expand_dims(self.array, axis), self.device)

    def __getitem__(self, index):
        return FakeTensor(self.array[index], self.device)

    def to(self, device):
        target = str(device)
        _log("tensor_to", source=self.device, target=target, shape=list(self.array.shape), **_context())
        return FakeTensor(self.array, target)

    def float(self):
        return FakeTensor(np.asarray(self.array, dtype=np.float32), self.device)

    def cpu(self):
        _log("tensor_cpu", source=self.device, shape=list(self.array.shape), **_context())
        return FakeTensor(self.array, "cpu")

    def numpy(self):
        return self.array


class FakeParameter:
    def __init__(self, device):
        self.device = str(device)


@contextlib.contextmanager
def inference_mode():
    yield


def from_numpy(array):
    if not isinstance(array, np.ndarray):
        raise TypeError("from_numpy expects ndarray")
    _log("from_numpy", shape=list(array.shape), dtype=str(array.dtype), **_context())
    return FakeTensor(array, "cpu")


def log_softmax(tensor, dim=-1):
    # torch.log_softmax on a float32 logits tensor returns float32; the fake
    # must preserve that production contract for raw-emission validation.
    values = np.asarray(tensor.array, dtype=np.float32)
    high = np.max(values, axis=dim, keepdims=True)
    shifted = values - high
    result = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
    _log("log_softmax", device=tensor.device, shape=list(values.shape), **_context())
    mode = _mode()
    bad = ""
    if mode.startswith("gpu_bad_logp_") and tensor.device.startswith("cuda"):
        bad = mode.removeprefix("gpu_bad_logp_")
    elif mode.startswith("cpu_bad_logp_") and tensor.device == "cpu":
        bad = mode.removeprefix("cpu_bad_logp_")
    result = result.astype(np.float32)
    if bad == "float64":
        result = result.astype(np.float64)
    elif bad == "nonfinite":
        result[0, 0] = np.nan
    elif bad == "positive":
        result[0, 0] = 0.25
    elif bad == "short_frames":
        result = result[:1]
    return FakeTensor(result, tensor.device)


class FakeCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_count():
        return 2

    @staticmethod
    def current_device():
        return 0


class FakeMps:
    @staticmethod
    def is_available():
        return False


version = SimpleNamespace(hip=os.environ.get("KARA_FAKE_HIP", "6.2-test"))
cuda = FakeCuda()
backends = SimpleNamespace(mps=FakeMps())


def _read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class FakeConfig:
    def __init__(self, raw):
        self.conv_kernel = list(raw["conv_kernel"])
        self.conv_stride = list(raw["conv_stride"])
        self.vocab_size = int(raw["vocab_size"])
        self.pad_token_id = int(raw.get("pad_token_id", 0))


class FakeTokenizer:
    def __init__(self, raw):
        self._vocab = {str(k): int(v) for k, v in raw.items()}
        self.pad_token_id = 0
        self.word_delimiter_token = "|"
        self.all_special_tokens = ["<pad>", "<unk>"]

    def get_vocab(self):
        return dict(self._vocab)


class FakeFeatureExtractor:
    def __init__(self, raw):
        self.sampling_rate = int(raw["sampling_rate"])
        self.do_normalize = bool(raw.get("do_normalize", True))


class AutoConfig:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("config_from_pretrained", source=str(source), **_context())
        return FakeConfig(_read_json(Path(source) / "config.json"))


class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("tokenizer_from_pretrained", source=str(source), **_context())
        return FakeTokenizer(_read_json(Path(source) / "vocab.json"))


class AutoFeatureExtractor:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("feature_extractor_from_pretrained", source=str(source), **_context())
        return FakeFeatureExtractor(_read_json(Path(source) / "preprocessor_config.json"))


class FakeModel:
    def __init__(self, config, source):
        self.config = config
        self.source = str(source)
        self._device = "cpu"

    def eval(self):
        return self

    def to(self, device):
        target = str(device)
        mode = _mode()
        _log("model_to", source=self.source, target=target, **_context())
        if target.startswith("cuda") and mode in {"gpu_load_launch", "gpu_load_launch_cpu_load"}:
            raise RuntimeError("HIP error: unspecified launch failure")
        if target.startswith("cuda") and mode == "gpu_load_misplace":
            # The load succeeds, but the model stays on CPU and the real
            # placement verifier must reject it as a recoverable GPU fault.
            return self
        if target == "cpu" and mode == "gpu_load_launch_cpu_load":
            raise RuntimeError("CPU model load exploded")
        if target == "cpu":
            _delay("cpu")
        self._device = target
        return self

    def parameters(self):
        return [FakeParameter(self._device)]

    def buffers(self):
        return []

    def __call__(self, inp):
        device = str(inp.device)
        mode = _mode()
        _log("model_forward", source=self.source, device=device, model_device=self._device,
             shape=list(inp.array.shape), **_context())
        if device.startswith("cuda") and mode.startswith("cpu_bad_logp_"):
            raise RuntimeError("HIP error: unspecified launch failure")
        if device.startswith("cuda") and mode in {
            "gpu_forward_launch", "gpu_forward_launch_cpu_forward",
            "gpu_forward_launch_cpu_load", "gpu_forward_generic",
        }:
            if mode == "gpu_forward_generic":
                raise RuntimeError("HIP device-side assert triggered")
            raise RuntimeError("HIP error: unspecified launch failure")
        if device == "cpu" and mode == "gpu_forward_launch_cpu_forward":
            raise RuntimeError("CPU model forward exploded")
        if device == "cpu":
            _delay("cpu")
        wave = np.asarray(inp.array, dtype=np.float64)
        if wave.ndim == 2:
            wave = wave[0]
        frames = int(wave.size)
        for kernel, stride in zip(self.config.conv_kernel, self.config.conv_stride):
            frames = (frames - int(kernel)) // int(stride) + 1
        if frames <= 0:
            raise RuntimeError("audio is shorter than the model receptive field")
        mean = float(np.mean(wave)) if wave.size else 0.0
        logits = np.empty((1, frames, self.config.vocab_size), dtype=np.float32)
        for t in range(frames):
            rows = [
                0.25 + 0.10 * math.sin(mean + t),
                -0.15 + 0.20 * math.cos(mean * 2.0 + t * 0.5),
                0.05 + 0.10 * math.sin(t * 0.7),
                -0.20 + 0.30 * math.cos(t * 0.3),
            ]
            logits[0, t, :] = rows[: self.config.vocab_size]
        return SimpleNamespace(logits=FakeTensor(logits, self._device))


class Wav2Vec2ForCTC:
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        _log("model_from_pretrained", source=str(source), kwargs_keys=sorted(kwargs), **_context())
        return FakeModel(FakeConfig(_read_json(Path(source) / "config.json")), source)
'''

_TORCH = """from _kara_fake_ml import (version, cuda, backends, FakeTensor, from_numpy,
                           inference_mode, log_softmax)
"""
_TRANSFORMERS = """from _kara_fake_ml import (AutoConfig, AutoTokenizer, AutoFeatureExtractor,
                           Wav2Vec2ForCTC)
"""


@pytest.fixture(autouse=True)
def _isolated_backend_state(monkeypatch):
    """Prevent the process-wide ROCm breaker/cache from leaking between tests."""
    W._reset_rocm_recovery_state_for_tests()
    monkeypatch.setattr(W, "_MODEL_CACHE", {})
    yield
    W._reset_rocm_recovery_state_for_tests()


@pytest.fixture
def fake_ml(tmp_path, monkeypatch):
    fake_dir = tmp_path / "fake_ml"
    fake_dir.mkdir()
    (fake_dir / "_kara_fake_ml.py").write_text(_FAKE_ML, encoding="utf-8")
    (fake_dir / "torch.py").write_text(_TORCH, encoding="utf-8")
    (fake_dir / "transformers.py").write_text(_TRANSFORMERS, encoding="utf-8")

    log_path = tmp_path / "fake_ml_events.jsonl"
    monkeypatch.setenv("KARA_FAKE_ML_LOG", str(log_path))
    monkeypatch.setenv("KARA_FAKE_HIP", "6.2-test")
    monkeypatch.delenv("KARA_FAKE_MODE", raising=False)
    monkeypatch.delenv("KARA_FAKE_CPU_DELAY_S", raising=False)
    monkeypatch.delenv(RF.CPU_FALLBACK_ENV_FLAG, raising=False)

    saved = {name: sys.modules.get(name) for name in ("torch", "transformers", "_kara_fake_ml")}
    monkeypatch.syspath_prepend(str(fake_dir))
    for name in saved:
        sys.modules.pop(name, None)
    importlib.import_module("torch")
    importlib.import_module("transformers")

    # The production worker intentionally rebuilds PYTHONPATH from the package
    # root.  Append only the fixture directory of fake torch/transformers.
    original_worker_env = RF._worker_environment

    def worker_env_with_fakes():
        env = original_worker_env()
        env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + str(fake_dir)
        return env

    monkeypatch.setattr(RF, "_worker_environment", worker_env_with_fakes)

    def events():
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        yield SimpleNamespace(directory=fake_dir, log=log_path, events=events)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def _write_snapshot(root: Path, *, weights: bytes = b"fake-weights-v1") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "wav2vec2", "conv_kernel": KERNELS, "conv_stride": STRIDES,
        "vocab_size": VOCAB_SIZE, "pad_token_id": BLANK,
    }), encoding="utf-8")
    (root / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Wav2Vec2CTCTokenizer", "word_delimiter_token": "|",
    }), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps({
        "sampling_rate": SR, "do_normalize": True,
    }), encoding="utf-8")
    (root / "pytorch_model.bin").write_bytes(weights)
    return root


def _audio(samples: int = 700) -> np.ndarray:
    positions = np.arange(samples, dtype=np.float32)
    return (0.35 * np.sin(positions * 0.11) + 0.2 * np.cos(positions * 0.037)).astype(np.float32)


def _frame_count(samples: int) -> int:
    frames = samples
    for kernel, stride in zip(KERNELS, STRIDES):
        frames = (frames - kernel) // stride + 1
    return frames


def _new_backend(snapshot: Path, **kwargs) -> W.Wav2Vec2CTCBackend:
    return W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device="cuda:1", source_hint=str(snapshot), **kwargs,
    )


def _new_auto_backend(snapshot: Path) -> W.Wav2Vec2CTCBackend:
    return W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device="auto", source_hint=str(snapshot),
    )


def _install_no_runnable_card_probe(monkeypatch) -> dict[str, list[int]]:
    """Exercise production resolve_torch_device through its ROCm probe."""
    import torch

    observed = {"properties": [], "runs": []}

    def get_device_properties(index: int):
        observed["properties"].append(index)
        return SimpleNamespace(is_integrated=False, total_memory=8 << 30)

    def no_card_runs(index: int) -> bool:
        observed["runs"].append(index)
        return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties, raising=False)
    monkeypatch.setattr(GPU, "_card_runs", no_card_runs)
    return observed


def _install_rocm_availability_failure(monkeypatch) -> None:
    import torch

    def fail_availability():
        raise RuntimeError("HIP error: unspecified launch failure")

    monkeypatch.setattr(torch.cuda, "is_available", fail_availability)


def _forbid_worker_spawn(monkeypatch) -> list[tuple]:
    spawned: list[tuple] = []

    def unexpected_spawn(*args, **kwargs):
        spawned.append((args, kwargs))
        raise AssertionError("this path must not spawn a CPU fallback worker")

    monkeypatch.setattr(RF, "spawn_worker", unexpected_spawn)
    return spawned


def _assert_success_flow(notices: list[dict]) -> None:
    json.dumps(notices)  # runtime notices must remain serializable
    assert notices, "fallback must publish progress notices"
    assert {n["id"] for n in notices} == {notices[0]["id"]}
    assert notices[0]["id"]
    assert all(n["kind"] == "rocm_cpu_fallback" for n in notices)
    states = [n["state"] for n in notices]
    assert states[0] == "pending"
    assert states[-1] == "resolved"
    assert "active" in states[1:-1], states
    assert "failed" not in states and "cancelled" not in states


def _assert_worker_loaded_cpu(events: list[dict], parent_pid: int, snapshot: Path) -> list[dict]:
    loads = [e for e in events if e["op"] == "model_from_pretrained"]
    assert len(loads) == 2, loads
    assert all(Path(e["source"]).resolve() == snapshot.resolve() for e in loads)
    worker_loads = [e for e in loads if e["pid"] != parent_pid]
    assert len(worker_loads) == 1 and worker_loads[0]["worker_flag"] == "1"

    parent_events = [e for e in events if e["pid"] == parent_pid]
    assert not [e for e in parent_events if e["op"] == "model_to" and e["target"] == "cpu"]
    assert not [e for e in parent_events if e["op"] == "model_forward" and e["device"] == "cpu"]

    worker_events = [e for e in events if e["pid"] != parent_pid]
    worker_cpu_loads = [e for e in worker_events if e["op"] == "model_to" and e["target"] == "cpu"]
    worker_cpu_forwards = [e for e in worker_events if e["op"] == "model_forward" and e["device"] == "cpu"]
    assert worker_cpu_loads, worker_events
    assert worker_cpu_forwards, worker_events
    assert all(e["worker_flag"] == "1" and e["hip_visible"] == "" for e in worker_cpu_loads)
    assert all(e["worker_flag"] == "1" and e["hip_visible"] == "" for e in worker_cpu_forwards)
    return worker_events


def _assert_probe_fallback_used_one_cpu_worker(
    events: list[dict], snapshot: Path,
) -> list[dict]:
    """The parent only read metadata; one isolated worker loaded CPU weights."""
    parent_pid = os.getpid()
    loads = [e for e in events if e["op"] == "model_from_pretrained"]
    assert len(loads) == 1, loads
    worker_load = loads[0]
    assert worker_load["pid"] != parent_pid
    assert worker_load["worker_flag"] == "1"
    assert Path(worker_load["source"]).resolve() == snapshot.resolve()

    parent_events = [e for e in events if e["pid"] == parent_pid]
    assert not [e for e in parent_events if e["op"] == "model_from_pretrained"]
    assert not [e for e in parent_events if e["op"] in {"model_to", "model_forward"}]

    worker_events = [e for e in events if e["pid"] != parent_pid]
    worker_cpu_loads = [
        e for e in worker_events if e["op"] == "model_to" and e["target"] == "cpu"
    ]
    worker_cpu_forwards = [
        e for e in worker_events if e["op"] == "model_forward" and e["device"] == "cpu"
    ]
    assert worker_cpu_loads, worker_events
    assert worker_cpu_forwards, worker_events
    assert all(e["worker_flag"] == "1" and e["hip_visible"] == "" for e in worker_cpu_loads)
    assert all(e["worker_flag"] == "1" and e["hip_visible"] == "" for e in worker_cpu_forwards)
    return worker_events


# ---------------------------------------------------------------------------
# ROCm device-probe failures after metadata-only resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metadata_entry", ["info", "sample_rate"])
@pytest.mark.parametrize(
    "probe_failure",
    ["no_runnable_card", "availability_raises"],
)
def test_rocm_probe_failure_after_metadata_read_uses_worker_and_resolves (
    fake_ml, tmp_path, monkeypatch, metadata_entry, probe_failure,
):
    """A resolved-looking metadata entry cannot mask a failed ROCm probe."""
    snapshot = _write_snapshot(tmp_path / "model")
    expected_probe_stage = "launch_probe"
    observed = None
    if probe_failure == "no_runnable_card":
        observed = _install_no_runnable_card_probe(monkeypatch)
    else:
        _install_rocm_availability_failure(monkeypatch)
        expected_probe_stage = "availability"

    backend = _new_auto_backend(snapshot)
    notices: list[dict] = []
    with notice_scope(notices.append):
        if metadata_entry == "info":
            info = backend.info()
            assert info.sample_rate == SR
            assert info.frame_hop_samples == HOP
            assert info.extra["device"] == "cpu"
        else:
            assert backend.sample_rate == SR
        assert notices == []
        assert backend._cpu_fallback_attempts == 0
        pre_events = fake_ml.events()
        assert not [
            e for e in pre_events
            if e["op"] in {"model_from_pretrained", "model_to", "model_forward"}
        ]

        wave = _audio()
        emission = backend.emissions(
            wave, origin_samples=4321, cancel=CancelToken(),
        )

    assert emission.logp.dtype == np.float32
    assert emission.logp.shape == (_frame_count(wave.size), VOCAB_SIZE)
    assert np.isfinite(emission.logp).all()
    np.testing.assert_allclose(
        np.exp(emission.logp).sum(axis=1), 1.0, atol=1e-4, rtol=0,
    )
    assert emission.frame_map == FrameMap(SR, HOP, 0, 4321)
    assert emission.blank_id == BLANK

    _assert_success_flow(notices)
    first = notices[0]
    assert first["stage"] == "gpu_device_probe"
    assert first["reason"] == "rocm_device_probe_failed"
    assert first["meta"]["attempt"] == 1
    assert first["meta"]["probe_stage"] == expected_probe_stage
    assert notices[-1]["stage"] == "cpu_completed"
    assert notices[-1]["meta"]["outcome"] == "fallback_succeeded"

    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 1
    assert backend._cpu_fallback_notice_state == "resolved"
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1

    events = fake_ml.events()
    _assert_probe_fallback_used_one_cpu_worker(events, snapshot)
    if observed is not None:
        # The result came from the production probe walking the one local card.
        assert observed == {"properties": [0], "runs": [0]}


@pytest.mark.parametrize("metadata_entry", ["info", "sample_rate"])
@pytest.mark.parametrize("prep_failure", ["missing_snapshot", "malformed_tokenizer"])
def test_probe_failure_with_unavailable_recovery_metadata_raises_without_notice_or_worker (
    fake_ml, tmp_path, monkeypatch, metadata_entry, prep_failure,
):
    """A metadata read never starts recovery or claims a CPU fallback attempt."""
    snapshot = _write_snapshot(tmp_path / "model")
    if prep_failure == "missing_snapshot":
        (snapshot / "pytorch_model.bin").unlink()
    else:
        (snapshot / "vocab.json").write_text("{not-json", encoding="utf-8")
    _install_no_runnable_card_probe(monkeypatch)
    spawned = _forbid_worker_spawn(monkeypatch)
    backend = _new_auto_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as caught:
            if metadata_entry == "info":
                backend.info()
            else:
                _ = backend.sample_rate

    assert caught.value.stage == "cpu_setup"
    assert caught.value.reason_code in {"cpu_source_unavailable", "cpu_metadata_invalid"}
    assert caught.value.__cause__ is not None
    assert spawned == []
    assert notices == []

    assert backend._cpu_fallback_attempts == 0
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state in {None, "idle"}
    assert backend._runtime_evidence.get("cpu_fallback_attempts", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_segments", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_child_forward_calls", 0) == 0

    events = fake_ml.events()
    assert all(e["pid"] == os.getpid() for e in events)
    assert not [
        e for e in events
        if e["op"] in {"model_from_pretrained", "model_to", "model_forward"}
    ]


def test_rocm_fallback_metadata_failure_is_typed_and_never_soft_swallowed(
    fake_ml, tmp_path, monkeypatch,
):
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model")
    cause = RR.GpuInferenceError("corrupt metadata fixture")

    def fail_load_metadata(*_args, **_kwargs):
        raise cause

    monkeypatch.setattr(W, "load_metadata", fail_load_metadata)
    _install_no_runnable_card_probe(monkeypatch)
    spawned = _forbid_worker_spawn(monkeypatch)
    backend = _new_auto_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as caught:
            backend.emissions(_audio(360), origin_samples=29, cancel=CancelToken())

    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert exc.reason_code == "cpu_metadata_invalid"
    assert exc.__cause__ is cause
    assert exc.cleanup is False
    assert pipeline_must_not_degrade(exc) is True
    assert reading_must_not_degrade(exc) is True
    assert spawned == []
    states = [notice["state"] for notice in notices]
    assert states == ["pending", "failed"]
    assert len({notice["id"] for notice in notices}) == 1
    final = notices[-1]
    assert final["stage"] == "cpu_failed"
    assert final["reason"] == "cpu_metadata_invalid"
    assert final["meta"]["failed_stage"] == "cpu_setup"
    assert final["meta"]["cleanup_unconfirmed"] is False
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state == "failed"
    assert backend._runtime_evidence.get("cpu_fallback_child_forward_calls", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_workers_reaped", 0) == 0


def test_rocm_fallback_pinned_source_mismatch_fails_the_attempt_without_worker(
    fake_ml, tmp_path, monkeypatch,
):
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model", weights=b"weights-original")
    backend = _new_auto_backend(snapshot)
    backend._pin_model_source(allow_download=True)
    (snapshot / "pytorch_model.bin").write_bytes(b"weights-replaced-during-gpu-fault")
    _install_no_runnable_card_probe(monkeypatch)
    spawned = _forbid_worker_spawn(monkeypatch)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as caught:
            backend.emissions(_audio(360), origin_samples=29, cancel=CancelToken())

    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert exc.reason_code == "cpu_source_mismatch"
    assert exc.cleanup is False
    assert pipeline_must_not_degrade(exc) is True
    assert reading_must_not_degrade(exc) is True
    assert spawned == []
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["stage"] == "cpu_failed"
    assert notices[-1]["reason"] == "cpu_source_mismatch"
    assert notices[-1]["meta"]["failed_stage"] == "cpu_setup"
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._runtime_evidence.get("cpu_fallback_child_forward_calls", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_workers_reaped", 0) == 0


@pytest.mark.parametrize(
    ("tamper", "expected_reason", "expected_cause"),
    [
        ("missing_binding", "cpu_source_unavailable", None),
        ("identity_mismatch", "cpu_source_mismatch", None),
        ("fingerprint_mismatch", "cpu_source_mismatch", None),
        ("zero_kernels", "cpu_contract_invalid", None),
        ("bad_sample_rate", "cpu_metadata_invalid", ValueError),
        ("malformed_fingerprint", "cpu_source_invalid", None),
        ("missing_vocab", "cpu_metadata_invalid", RR.GpuInferenceError),
    ],
)
def test_rocm_cpu_contract_preparation_failures_are_typed_cpu_fallback_errors(
    fake_ml, tmp_path, monkeypatch, tamper, expected_reason, expected_cause,
):
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model")
    meta = W.load_metadata(str(snapshot), None, source_hint=str(snapshot))
    if tamper == "missing_binding":
        meta["model_source"] = None
    elif tamper == "identity_mismatch":
        meta["source_identity"] = str(snapshot.resolve()) + "-other"
    elif tamper == "fingerprint_mismatch":
        meta["source_fingerprint"] = "0" * 64
    elif tamper == "zero_kernels":
        meta["kernels"] = []
    elif tamper == "bad_sample_rate":
        meta["sample_rate"] = "not-an-int"
    elif tamper == "malformed_fingerprint":
        meta["source_fingerprint"] = "not-a-sha"
    elif tamper == "missing_vocab":
        meta["vocab"] = None
    else:  # pragma: no cover - guards the parametrization itself
        raise AssertionError(tamper)
    assert meta["vocab_size"] == VOCAB_SIZE

    spawned = _forbid_worker_spawn(monkeypatch)
    with pytest.raises(RF.CpuFallbackError) as caught:
        RF.run_cpu_fallback_in_fresh_process(
            _direct_backend_from_meta(meta, snapshot),
            _audio(320),
            origin_samples=21,
            cancel=CancelToken(),
        )

    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert exc.reason_code == expected_reason
    assert exc.cleanup is False
    if expected_cause is None:
        assert exc.__cause__ is None
    else:
        assert isinstance(exc.__cause__, expected_cause)
    assert pipeline_must_not_degrade(exc) is True
    assert reading_must_not_degrade(exc) is True
    assert spawned == []


def test_custom_backend_plain_metadata_failure_is_wrapped_as_cpu_fallback_failure(
    fake_ml, tmp_path, monkeypatch,
):
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model")
    meta = W.load_metadata(str(snapshot), None, source_hint=str(snapshot))
    backend = _direct_backend_from_meta(meta, snapshot)
    cause = RR.GpuInferenceError("custom backend metadata preparation failed")

    def fail_recovery_metadata():
        raise cause

    backend._recovery_metadata = fail_recovery_metadata
    spawned = _forbid_worker_spawn(monkeypatch)
    with pytest.raises(RF.CpuFallbackError) as caught:
        RF.run_cpu_fallback_in_fresh_process(
            backend, _audio(320), origin_samples=21, cancel=CancelToken(),
        )

    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert exc.reason_code == "cpu_fallback_failed"
    assert exc.__cause__ is cause
    assert exc.cleanup is False
    assert pipeline_must_not_degrade(exc) is True
    assert reading_must_not_degrade(exc) is True
    assert spawned == []


@pytest.mark.parametrize(
    ("case", "expected_reason", "expect_cause"),
    [
        ("bad_origin", "cpu_origin_invalid", True),
        ("float64_audio", "cpu_audio_invalid", False),
        ("nan_audio", "cpu_audio_invalid", False),
        ("two_dimensional_audio", "cpu_audio_invalid", False),
    ],
)
def test_rocm_cpu_fallback_input_validation_is_typed_before_spawn(
    fake_ml, tmp_path, monkeypatch, case, expected_reason, expect_cause,
):
    snapshot = _write_snapshot(tmp_path / "model")
    audio = _audio(320)
    origin: object = 21
    if case == "bad_origin":
        origin = "not-an-integer-origin"
    elif case == "float64_audio":
        audio = audio.astype(np.float64)
    elif case == "nan_audio":
        audio = audio.copy()
        audio[10] = np.nan
    elif case == "two_dimensional_audio":
        audio = audio.reshape(1, -1)
    else:  # pragma: no cover - guards the parametrization itself
        raise AssertionError(case)
    spawned = _forbid_worker_spawn(monkeypatch)

    with pytest.raises(RF.CpuFallbackError) as caught:
        RF.run_cpu_fallback_in_fresh_process(
            _direct_backend(snapshot), audio, origin_samples=origin, cancel=CancelToken(),
        )

    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert exc.reason_code == expected_reason
    assert exc.cleanup is False
    assert (exc.__cause__ is not None) is expect_cause
    assert spawned == []


def test_non_rocm_optional_failures_keep_plain_error_and_info_contract(
    fake_ml, tmp_path, monkeypatch,
):
    import torch
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setattr(torch.version, "hip", "")
    metadata_cause = RR.GpuInferenceError("optional non-ROCm metadata unavailable")

    def fail_load_metadata(*_args, **_kwargs):
        raise metadata_cause

    monkeypatch.setattr(W, "load_metadata", fail_load_metadata)
    spawned = _forbid_worker_spawn(monkeypatch)
    notices: list[dict] = []
    auto_backend = W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device="auto", source_hint=str(snapshot),
    )
    with notice_scope(notices.append):
        info = auto_backend.info()
    # A non-recovering metadata-only info() read keeps its descriptive fallback
    # contract and never starts ROCm CPU recovery or claims an attempt.
    assert info.sample_rate == 16000
    assert auto_backend._cpu_fallback_attempts == 0
    assert auto_backend._cpu_fallback_segments == 0
    assert notices == []
    assert spawned == []

    model_cause = RR.GpuInferenceError("optional non-ROCm model unavailable")

    def fail_load_model(*_args, **_kwargs):
        raise model_cause

    monkeypatch.setattr(W, "load_model", fail_load_model)
    cpu_backend = W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device="cpu", source_hint=str(snapshot),
    )
    with notice_scope(notices.append):
        with pytest.raises(RR.GpuInferenceError) as caught:
            cpu_backend.emissions(_audio(320), origin_samples=21, cancel=CancelToken())

    exc = caught.value
    assert exc is model_cause
    assert not isinstance(exc, RF.CpuFallbackError)
    assert pipeline_must_not_degrade(exc) is False
    assert reading_must_not_degrade(exc) is False
    assert cpu_backend._cpu_fallback_attempts == 0
    assert cpu_backend._cpu_fallback_segments == 0
    assert notices == []
    assert spawned == []


# ---------------------------------------------------------------------------
# Explicit/non-ROCm devices stay on their normal path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested_device", "hip_version", "availability_fails", "mode",
     "expected_error", "expected_target"),
    [
        ("cpu", "6.2-test", True, "gpu_forward_launch", None, "cpu"),
        ("mps", "6.2-test", True, "gpu_forward_launch", None, "mps"),
        ("auto", "", False, None, None, "cuda"),
        ("auto", "", False, "gpu_forward_launch", "unspecified launch failure", "cuda"),
        ("auto", "", True, None, "HIP runtime query failed", None),
    ],
    ids=[
        "explicit_cpu_ignores_unavailable_gpu",
        "explicit_mps_ignores_unavailable_gpu",
        "non_rocm_auto_loads_gpu",
        "non_rocm_gpu_runtime_error_stays_plain_error",
        "non_rocm_availability_error_stays_plain_error",
    ],
)
def test_explicit_and_non_rocm_devices_never_publish_cpu_fallback_notice (
    fake_ml, tmp_path, monkeypatch, requested_device, hip_version,
    availability_fails, mode, expected_error, expected_target,
):
    import torch

    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setattr(torch.version, "hip", hip_version)
    if availability_fails:
        def fail_availability():
            raise RuntimeError("HIP runtime query failed")

        monkeypatch.setattr(torch.cuda, "is_available", fail_availability)
    if mode is not None:
        monkeypatch.setenv("KARA_FAKE_MODE", mode)
    else:
        monkeypatch.delenv("KARA_FAKE_MODE", raising=False)
    spawned = _forbid_worker_spawn(monkeypatch)
    backend = W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device=requested_device,
        source_hint=str(snapshot),
    )
    notices: list[dict] = []

    with notice_scope(notices.append):
        if expected_error is None:
            wave = _audio()
            emission = backend.emissions(
                wave, origin_samples=31, cancel=CancelToken(),
            )
            assert np.isfinite(emission.logp).all()
            assert emission.frame_map == FrameMap(SR, HOP, 0, 31)
        else:
            with pytest.raises(RuntimeError, match=expected_error):
                backend.emissions(
                    _audio(), origin_samples=31, cancel=CancelToken(),
                )

    assert spawned == []
    assert notices == []
    assert backend._cpu_fallback_attempts == 0
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_id is None
    assert backend._cpu_fallback_notice_state == "idle"
    assert backend._runtime_evidence.get("cpu_fallback_attempts", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_segments", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_child_forward_calls", 0) == 0

    events = fake_ml.events()
    assert all(e["pid"] == os.getpid() for e in events)
    assert not [e for e in events if e.get("worker_flag") == "1"]
    if expected_target is None:
        assert not [
            e for e in events
            if e["op"] in {"model_from_pretrained", "model_to", "model_forward"}
        ]
    else:
        loads = [e for e in events if e["op"] == "model_from_pretrained"]
        assert len(loads) == 1
        assert [e["target"] for e in events if e["op"] == "model_to"] == [expected_target]
        forwards = [e for e in events if e["op"] == "model_forward"]
        assert len(forwards) == 1 and forwards[0]["device"] == expected_target


# ---------------------------------------------------------------------------
# End-to-end real subprocess fallback
# ---------------------------------------------------------------------------


def test_rocm_forward_failure_uses_clean_cpu_worker_with_one_argument_progress(
    fake_ml, tmp_path, monkeypatch,
):
    """The public progress contract is progress(fraction); list.append must work."""
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.12")  # lets the supervisor observe active progress
    backend = _new_backend(snapshot)
    wave = _audio()
    token = CancelToken()
    notices: list[dict] = []
    progress: list[float] = []

    with notice_scope(notices.append):
        emission = backend.emissions(
            wave, origin_samples=4321, cancel=token,
            progress=progress.append,
        )

    assert emission.logp.dtype == np.float32
    assert emission.logp.shape == (_frame_count(wave.size), VOCAB_SIZE)
    assert np.isfinite(emission.logp).all()
    np.testing.assert_allclose(np.exp(emission.logp).sum(axis=1), 1.0, atol=1e-4, rtol=0)
    assert emission.frame_map == FrameMap(SR, HOP, 0, 4321)
    assert emission.blank_id == BLANK
    assert progress
    assert all(isinstance(fraction, (int, float)) and 0.0 <= fraction <= 1.0 for fraction in progress)
    assert progress[-1] == pytest.approx(1.0)
    assert progress == sorted(progress)

    events = fake_ml.events()
    worker_events = _assert_worker_loaded_cpu(events, os.getpid(), snapshot)
    assert [e for e in worker_events if e["op"] == "model_forward" and e["device"] == "cpu"]
    parent_forwards = [
        e for e in events
        if e["pid"] == os.getpid() and e["op"] == "model_forward" and e["device"] == "cuda:1"
    ]
    assert len(parent_forwards) == 1
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1
    _assert_success_flow(notices)


def test_real_cpu_fallback_keeps_legacy_two_argument_progress_callback(
    fake_ml, tmp_path, monkeypatch,
):
    """A callback with two required parameters keeps receiving both values."""
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.12")
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    observations: list[tuple[float, str]] = []

    def legacy_two_argument_progress(fraction, message):
        observations.append((fraction, message))

    with notice_scope(notices.append):
        emission = backend.emissions(
            _audio(), origin_samples=4323, cancel=CancelToken(),
            progress=legacy_two_argument_progress,
        )

    assert np.isfinite(emission.logp).all()
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert observations
    assert all(
        isinstance(fraction, (int, float))
        and math.isfinite(fraction)
        and 0.0 <= fraction <= 1.0
        and isinstance(message, str)
        for fraction, message in observations
    )
    fractions = [fraction for fraction, _message in observations]
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)
    _assert_success_flow(notices)


def test_real_cpu_fallback_phase_aware_progress_receives_loading_then_inferencing(
    fake_ml, tmp_path, monkeypatch,
):
    """The wav2vec2 relay must forward worker phases to new-style callbacks."""
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    # Leave enough time for the supervisor (50 ms poll interval) to observe
    # both the model-loading and forward phases without flakiness.
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.25")
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    observations: list[tuple[float, str, str | None]] = []

    def phase_aware_progress(fraction, message="", phase=None):
        observations.append((fraction, message, phase))

    with notice_scope(notices.append):
        emission = backend.emissions(
            _audio(), origin_samples=4325, cancel=CancelToken(),
            progress=phase_aware_progress,
        )

    assert np.isfinite(emission.logp).all()
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert observations
    assert all(
        isinstance(fraction, (int, float))
        and math.isfinite(fraction)
        and 0.0 <= fraction <= 1.0
        and isinstance(message, str)
        for fraction, message, _phase in observations
    )
    fractions = [fraction for fraction, _message, _phase in observations]
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)

    phases = [phase for _fraction, _message, phase in observations]
    assert "loading" in phases, observations
    assert "inferencing" in phases, observations
    assert phases.index("loading") < phases.index("inferencing")
    assert phases[-1] == "done"

    active_stages = [notice["stage"] for notice in notices if notice["state"] == "active"]
    assert active_stages[0] == "cpu_loading"
    assert "cpu_inferencing" in active_stages
    _assert_success_flow(notices)


def test_progress_callback_body_type_error_is_not_misread_as_legacy_signature():
    calls: list[tuple[float, str]] = []

    def broken_callback(fraction, message=""):
        calls.append((fraction, message))
        raise TypeError("fixture callback body bug")

    with pytest.raises(TypeError, match="fixture callback body bug"):
        RF._call_progress(broken_callback, 0.5, "supervisor detail", "inferencing")

    # The probe must not retry the callback with a different signature.
    assert calls == [(0.5, "supervisor detail")]


@pytest.mark.parametrize(
    ("second_mode", "second_succeeds"),
    [
        ("gpu_forward_launch", True),
        ("gpu_forward_launch_cpu_forward", False),
    ],
    ids=["two_real_successes", "success_then_cpu_failure"],
)
def test_repeated_cpu_fallback_attempts_keep_distinct_notices(
    fake_ml, tmp_path, monkeypatch, second_mode, second_succeeds,
):
    """Each real fallback attempt needs its own notice, even on one backend.

    A sink that merges updates by id models the frontend's view.  In
    particular, the second attempt's pending update must remain visible beside
    the first attempt's terminal update rather than being masked by it.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    merged_live: list[dict] = []
    merged_after_each_notice: list[list[dict]] = []

    def mixed_like_sink(notice: dict) -> None:
        notices.append(notice)
        merged_live[:] = merge_notice(merged_live, notice)
        merged_after_each_notice.append([dict(item) for item in merged_live])

    with notice_scope(mixed_like_sink):
        first = backend.emissions(_audio(), origin_samples=31, cancel=CancelToken())
        assert np.isfinite(first.logp).all()
        assert first.frame_map == FrameMap(SR, HOP, 0, 31)
        assert backend._cpu_fallback_attempts == 1
        assert backend._cpu_fallback_segments == 1
        assert backend._cpu_fallback_notice_state == "resolved"

        monkeypatch.setenv("KARA_FAKE_MODE", second_mode)
        if second_succeeds:
            second = backend.emissions(_audio(440), origin_samples=47, cancel=CancelToken())
            assert np.isfinite(second.logp).all()
            assert second.logp.shape == (_frame_count(440), VOCAB_SIZE)
            assert second.frame_map == FrameMap(SR, HOP, 0, 47)
            expected_end_state = "resolved"
            expected_segments = 2
        else:
            with pytest.raises(RF.CpuFallbackError) as raised:
                backend.emissions(_audio(440), origin_samples=47, cancel=CancelToken())
            assert raised.value.stage == "inferencing"
            assert raised.value.cleanup is False
            expected_end_state = "failed"
            expected_segments = 1

    ids = list(dict.fromkeys(notice["id"] for notice in notices))
    assert len(ids) == 2, notices
    first_id, second_id = ids
    first_notices = [notice for notice in notices if notice["id"] == first_id]
    second_notices = [notice for notice in notices if notice["id"] == second_id]

    assert first_notices[0]["state"] == "pending"
    assert first_notices[-1]["state"] == "resolved"
    assert "active" in [notice["state"] for notice in first_notices]
    assert all(notice["meta"]["attempt"] == 1 for notice in first_notices)
    assert second_notices[0]["state"] == "pending"
    assert second_notices[-1]["state"] == expected_end_state
    assert "active" in [notice["state"] for notice in second_notices]
    assert all(notice["meta"]["attempt"] == 2 for notice in second_notices)

    assert backend._cpu_fallback_attempts == 2
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 2
    assert backend._cpu_fallback_segments == expected_segments
    assert backend._runtime_evidence["cpu_fallback_segments"] == expected_segments
    assert backend._cpu_fallback_notice_id == second_id
    assert backend._cpu_fallback_notice_state == expected_end_state

    first_terminal_at = next(
        index for index, notice in enumerate(notices)
        if notice["id"] == first_id and notice["state"] == "resolved"
    )
    second_pending_at = next(
        index for index, notice in enumerate(notices)
        if notice["id"] == second_id and notice["state"] == "pending"
    )
    assert first_terminal_at < second_pending_at
    while_second_pending = {
        notice["id"]: notice["state"] for notice in merged_after_each_notice[second_pending_at]
    }
    assert while_second_pending == {first_id: "resolved", second_id: "pending"}
    assert {
        notice["id"]: notice["state"] for notice in merged_live
    } == {first_id: "resolved", second_id: expected_end_state}

    # Both attempts really ran in CPU fallback worker processes, never by
    # loading a CPU model inside this parent process.
    events = fake_ml.events()
    parent_pid = os.getpid()
    worker_loads = [
        event for event in events
        if event["op"] == "model_from_pretrained" and event["pid"] != parent_pid
    ]
    assert len(worker_loads) == 2
    assert all(Path(event["source"]).resolve() == snapshot.resolve() for event in worker_loads)
    assert all(event["worker_flag"] == "1" for event in worker_loads)
    worker_pids = {event["pid"] for event in worker_loads}
    for worker_pid in worker_pids:
        worker_events = [event for event in events if event["pid"] == worker_pid]
        cpu_loads = [
            event for event in worker_events
            if event["op"] == "model_to" and event["target"] == "cpu"
        ]
        cpu_forwards = [
            event for event in worker_events
            if event["op"] == "model_forward" and event["device"] == "cpu"
        ]
        assert cpu_loads and all(event["hip_visible"] == "" for event in cpu_loads)
        assert cpu_forwards and all(event["hip_visible"] == "" for event in cpu_forwards)
    assert not [
        event for event in events
        if event["pid"] == parent_pid
        and event["op"] == "model_to" and event["target"] == "cpu"
    ]
    assert not [
        event for event in events
        if event["pid"] == parent_pid
        and event["op"] == "model_forward" and event["device"] == "cpu"
    ]


@pytest.mark.parametrize("failure_mode", ["gpu_load_launch", "gpu_forward_launch"])
def test_rocm_load_or_forward_failure_still_falls_back(
    fake_ml, tmp_path, monkeypatch, failure_mode,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", failure_mode)
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    with notice_scope(notices.append):
        emission = backend.emissions(_audio(), origin_samples=17, cancel=CancelToken())
    assert emission.frame_map == FrameMap(SR, HOP, 0, 17)
    assert np.isfinite(emission.logp).all()
    _assert_worker_loaded_cpu(fake_ml.events(), os.getpid(), snapshot)
    _assert_success_flow(notices)


def test_cpu_forward_failure_fails_honestly_without_an_emission(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch_cpu_forward")
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.12")
    backend = _new_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as raised:
            backend.emissions(_audio(), origin_samples=9)

    exc = raised.value
    assert exc.cleanup is False
    assert exc.stage == "inferencing"
    assert exc.reason_code
    # The real child did run a CPU forward and it is the child that failed.
    events = fake_ml.events()
    _assert_worker_loaded_cpu(events, os.getpid(), snapshot)
    assert [e for e in events if e["op"] == "model_forward" and e["pid"] != os.getpid() and e["device"] == "cpu"]
    assert [n["state"] for n in notices][0] == "pending"
    assert [n["state"] for n in notices][-1] == "failed"
    assert "active" in [n["state"] for n in notices]
    assert len({n["id"] for n in notices}) == 1
    assert notices[-1]["meta"]["failed_stage"] == "inferencing"
    assert notices[-1]["meta"]["cleanup_unconfirmed"] is False
    assert backend._runtime_evidence["cpu_fallback_segments"] == 0
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1


def test_cpu_load_failure_fails_honestly_with_cleanup_confirmed(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_load_launch_cpu_load")
    backend = _new_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as raised:
            backend.emissions(_audio(400), origin_samples=3)

    exc = raised.value
    assert exc.cleanup is False
    assert exc.stage == "loading"
    assert exc.reason_code
    states = [n["state"] for n in notices]
    assert states[0] == "pending" and states[-1] == "failed"
    assert "active" in states
    assert len({n["id"] for n in notices}) == 1
    assert notices[-1]["meta"]["failed_stage"] == "loading"
    assert backend._runtime_evidence["cpu_fallback_segments"] == 0
    events = fake_ml.events()
    worker_cpu_loads = [
        e for e in events
        if e["pid"] != os.getpid() and e["op"] == "model_to" and e["target"] == "cpu"
    ]
    assert len(worker_cpu_loads) == 1
    assert worker_cpu_loads[0]["worker_flag"] == "1"
    assert worker_cpu_loads[0]["hip_visible"] == ""
    assert not [e for e in events if e["op"] == "model_forward" and e["pid"] != os.getpid()]


@pytest.mark.parametrize(
    "options",
    [{"cpu_fallback": False}, {"strict_gpu_worker": True}],
    ids=["cpu_fallback_false", "strict_gpu_worker"],
)
def test_strict_opt_out_never_starts_cpu_fallback(
    fake_ml, tmp_path, monkeypatch, options,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    backend = _new_backend(snapshot, **options)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RR.GpuExecutionFailure):
            backend.emissions(_audio(), origin_samples=5)

    assert notices == []
    assert backend._cpu_fallback_attempts == 0
    events = fake_ml.events()
    assert all(e["pid"] == os.getpid() for e in events)
    assert len([e for e in events if e["op"] == "model_from_pretrained"]) == 1
    assert not [e for e in events if e["op"] == "model_to" and e["target"] == "cpu"]
    assert not [e for e in events if e["op"] == "model_forward" and e["device"] == "cpu"]


def test_cancellation_stops_fallback_and_updates_same_notice_to_cancelled(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.2")
    backend = _new_backend(snapshot)
    token = CancelToken()

    def cancel_as_soon_as_fallback_starts(_fraction):
        token.cancel()

    notices: list[dict] = []
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            backend.emissions(
                _audio(), origin_samples=11, cancel=token, progress=cancel_as_soon_as_fallback_starts,
            )

    states = [n["state"] for n in notices]
    assert states[0] == "pending" and states[-1] == "cancelled"
    assert "active" in states and "resolved" not in states and "failed" not in states
    assert len({n["id"] for n in notices}) == 1
    assert backend._runtime_evidence["cpu_fallback_segments"] == 0
    assert not [
        e for e in fake_ml.events()
        if e["pid"] == os.getpid() and e["op"] == "model_forward" and e["device"] == "cpu"
    ]


def test_cancel_from_final_cpu_progress_does_not_publish_resolved(
    fake_ml, tmp_path, monkeypatch,
):
    """Cancellation requested by the last progress relay must win over result."""
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    monkeypatch.setenv("KARA_FAKE_CPU_DELAY_S", "0.06")
    backend = _new_backend(snapshot)
    token = CancelToken()
    observed: list[float] = []

    def cancel_on_final(fraction: float) -> None:
        observed.append(fraction)
        if fraction == pytest.approx(1.0):
            token.cancel()

    notices: list[dict] = []
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            backend.emissions(
                _audio(), origin_samples=17, cancel=token, progress=cancel_on_final,
            )

    assert observed and observed[-1] == pytest.approx(1.0)
    assert observed == sorted(observed)
    states = [n["state"] for n in notices]
    assert states[0] == "pending" and states[-1] == "cancelled"
    assert "active" in states and "resolved" not in states and "failed" not in states
    assert len({n["id"] for n in notices}) == 1
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._last_actual_device is None
    assert backend._gpu_recovery_resolved is False
    events = fake_ml.events()
    worker_events = _assert_worker_loaded_cpu(events, os.getpid(), snapshot)
    assert [e for e in worker_events if e["op"] == "model_forward" and e["device"] == "cpu"]
    assert not [
        e for e in events
        if e["pid"] == os.getpid() and e["op"] == "model_forward" and e["device"] == "cpu"
    ]


def test_cancel_after_cpu_worker_returns_does_not_publish_resolved(
    fake_ml, tmp_path, monkeypatch,
):
    """A cancellation arriving after worker completion still cancels the notice."""
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    backend = _new_backend(snapshot)
    token = CancelToken()
    real_run = RF.run_cpu_fallback_in_fresh_process
    completed: list[RF.CpuFallbackResult] = []

    def cancel_after_worker_returns(*args, **kwargs):
        result = real_run(*args, **kwargs)
        completed.append(result)
        token.cancel()
        return result

    monkeypatch.setattr(RF, "run_cpu_fallback_in_fresh_process", cancel_after_worker_returns)
    notices: list[dict] = []
    wave = _audio()
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            backend.emissions(wave, origin_samples=19, cancel=token)

    assert len(completed) == 1
    result = completed[0]
    assert result.actual_device == "cpu" and result.final_phase == "done"
    assert result.logp.shape == (_frame_count(wave.size), VOCAB_SIZE)
    assert np.isfinite(result.logp).all()
    assert result.forward_calls >= 1
    states = [n["state"] for n in notices]
    assert states[0] == "pending" and states[-1] == "cancelled"
    assert "active" in states and "resolved" not in states and "failed" not in states
    assert len({n["id"] for n in notices}) == 1
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._last_actual_device is None
    assert backend._gpu_recovery_resolved is False
    events = fake_ml.events()
    _assert_worker_loaded_cpu(events, os.getpid(), snapshot)
    assert not [
        e for e in events
        if e["pid"] == os.getpid() and e["op"] == "model_forward" and e["device"] == "cpu"
    ]


# ---------------------------------------------------------------------------
# Timeout and reaping invariants with a deterministic local worker double
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(self, rc=None):
        self.rc = rc
        self.returncode = rc

    def poll(self):
        return self.rc


class _FakeManagedWorker:
    def __init__(self, pid, rc=None):
        self.pid = pid
        self.proc = _FakeProc(rc)
        self.job_status = "fake-local"
        self.job_used = False


def _direct_backend(snapshot: Path):
    meta = W.load_metadata(str(snapshot), None, source_hint=str(snapshot))
    return _direct_backend_from_meta(meta, snapshot)


def _direct_backend_from_meta(meta: dict, snapshot: Path):
    return SimpleNamespace(
        _recovery_metadata=lambda: meta, model_id=str(snapshot), revision=None,
        chunk_s=20.0, context_s=3.0, delimiter_as_blank=True,
    )


def _install_fake_worker(monkeypatch, *, rc, reap):
    spawned = []
    reaped = []

    def fake_spawn(command, **kwargs):
        request_path = Path(command[-1])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        Path(kwargs["stdout_path"]).write_text("", encoding="utf-8")
        Path(kwargs["stderr_path"]).write_text("", encoding="utf-8")
        spawned.append({"command": command, **request})
        return _FakeManagedWorker(424200 + len(spawned), rc=rc)

    def fake_terminate(worker, timeout_s=0.0):
        reaped.append((worker.pid, timeout_s))
        return reap(worker)

    monkeypatch.setattr(RF, "spawn_worker", fake_spawn)
    monkeypatch.setattr(RF, "terminate_and_reap", fake_terminate)
    return spawned, reaped


def test_timeout_raises_typed_failure_and_reaps_before_returning(fake_ml, tmp_path, monkeypatch):
    snapshot = _write_snapshot(tmp_path / "model")

    def confirmed(worker):
        return RF.ProcessReapResult(worker.pid, True, -15, True, False, "")

    spawned, reaped = _install_fake_worker(monkeypatch, rc=None, reap=confirmed)
    budgets = RF.CpuFallbackBudgets(
        startup_s=0.04, load_s=1.0, inference_s=1.0, commit_s=1.0,
        cleanup_s=0.05, total_s=1.0, poll_s=0.005,
    )

    with pytest.raises(RF.CpuFallbackError) as raised:
        RF.run_cpu_fallback_in_fresh_process(
            _direct_backend(snapshot), _audio(320), origin_samples=21,
            budgets=budgets, cancel=CancelToken(),
        )

    exc = raised.value
    assert exc.reason_code == "cpu_timeout"
    assert exc.cleanup is False
    assert exc.stage.startswith("cpu_")
    assert len(spawned) == 1
    assert len(reaped) == 1 and reaped[0][0] == 424201 and reaped[0][1] == 0.05
    assert not Path(spawned[0]["result"]).exists()


@pytest.mark.parametrize("reap_mode", ["incomplete", "raises"])
def test_unconfirmed_reap_is_an_explicit_cleanup_failure(
    fake_ml, tmp_path, monkeypatch, reap_mode,
):
    snapshot = _write_snapshot(tmp_path / "model")

    def incomplete(worker):
        if reap_mode == "raises":
            raise RuntimeError("reap API failed")
        return RF.ProcessReapResult(worker.pid, False, None, False, True, "still running")

    spawned, reaped = _install_fake_worker(monkeypatch, rc=0, reap=incomplete)
    budgets = RF.CpuFallbackBudgets(
        startup_s=0.2, load_s=0.2, inference_s=0.2, commit_s=0.2,
        cleanup_s=0.07, total_s=0.5, poll_s=0.005,
    )

    with pytest.raises(RF.CpuFallbackError) as raised:
        RF.run_cpu_fallback_in_fresh_process(
            _direct_backend(snapshot), _audio(320), origin_samples=21,
            budgets=budgets, cancel=CancelToken(),
        )

    exc = raised.value
    assert exc.cleanup is True
    assert exc.stage == "cpu_cleanup"
    assert exc.reason_code == "cpu_cleanup_unconfirmed"
    assert spawned and reaped, "a worker that returned rc=0 must still be reaped and its cleanup checked"
    assert all(timeout == 0.07 for _, timeout in reaped)


# ---------------------------------------------------------------------------
# Source snapshot pin and cache provenance
# ---------------------------------------------------------------------------


def test_pinned_snapshot_drift_is_rejected_before_recovery_uses_metadata(
    fake_ml, tmp_path,
):
    snapshot = _write_snapshot(tmp_path / "model", weights=b"weights-original")
    backend = _new_backend(snapshot)

    binding = backend._pin_model_source(allow_download=True)
    assert Path(binding.snapshot).resolve() == snapshot.resolve()
    assert re.fullmatch(r"[0-9a-f]{64}", binding.fingerprint)
    original_fingerprint = binding.fingerprint

    # Simulate the source being replaced after the GPU model was pinned.
    (snapshot / "pytorch_model.bin").write_bytes(b"weights-replaced-and-different-size")

    with pytest.raises(RF.CpuFallbackError) as caught:
        backend._recovery_metadata()
    assert caught.value.reason_code == "cpu_source_mismatch"
    assert caught.value.stage == "cpu_setup"
    assert backend._pinned_source is not None
    assert backend._pinned_source.fingerprint == original_fingerprint
    assert backend._pinned_source.fingerprint != W._source_fingerprint(str(snapshot))


def test_model_cache_is_snapshot_bound_and_invalidates_on_changed_source(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot_a = _write_snapshot(tmp_path / "model-a", weights=b"weights-A")
    snapshot_b = _write_snapshot(tmp_path / "model-b", weights=b"weights-B-different")
    model_id = "local-fixture/private-cache-model"

    entry_a1 = W.load_model(model_id, "rev-1", "cpu", source_hint=str(snapshot_a))
    entry_a2 = W.load_model(model_id, "rev-1", "cpu", source_hint=str(snapshot_a))
    assert entry_a1["model"] is entry_a2["model"]
    assert Path(entry_a1["snapshot"]).resolve() == snapshot_a.resolve()

    entry_b = W.load_model(model_id, "rev-1", "cpu", source_hint=str(snapshot_b))
    assert entry_b["model"] is not entry_a1["model"]
    assert Path(entry_b["snapshot"]).resolve() == snapshot_b.resolve()
    assert entry_b["source_fingerprint"] != entry_a1["source_fingerprint"]
    assert len(W._MODEL_CACHE) == 1

    # A stale snapshot must not be reused after its content changes; the old
    # entry for this same logical model/device is evicted rather than retained.
    changed_a = W.load_model(model_id, "rev-1", "cpu", source_hint=str(snapshot_a))
    old_fingerprint = changed_a["source_fingerprint"]
    (snapshot_a / "pytorch_model.bin").write_bytes(b"weights-A-revised-after-fallback")
    refreshed_a = W.load_model(model_id, "rev-1", "cpu", source_hint=str(snapshot_a))
    assert refreshed_a["model"] is not changed_a["model"]
    assert refreshed_a["source_fingerprint"] != old_fingerprint
    assert len(W._MODEL_CACHE) == 1
    assert next(iter(W._MODEL_CACHE.values())) is refreshed_a
    assert old_fingerprint not in {key[4] for key in W._MODEL_CACHE}

    loads = [e for e in fake_ml.events() if e["op"] == "model_from_pretrained"]
    assert [Path(e["source"]).resolve() for e in loads] == [
        snapshot_a.resolve(), snapshot_b.resolve(), snapshot_a.resolve(), snapshot_a.resolve(),
    ]


# ---------------------------------------------------------------------------
# Concurrent ROCm failure registration and backend serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure_kind",
    ["forward_recoverable", "placement_recoverable"],
)
def test_recoverable_gpu_failure_registers_under_guard_before_other_forward(
    fake_ml, tmp_path, monkeypatch, failure_kind,
):
    """The breaker is recorded while the HIP execution guard is still held.

    Another backend in the same process (sharing the process-global ROCm
    guard) may not start its model forward during the registration window.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    wave_a, wave_b = _audio(640), _audio(500)

    # Preload a second backend while the fake GPU is healthy, so its later
    # emissions() reaches the process-global forward guard directly.
    backend_b = _new_backend(snapshot, cpu_fallback=False)
    entry_b = backend_b._load_gpu_strict()
    assert backend_b._entry is entry_b

    if failure_kind == "placement_recoverable":
        # Force backend A to build a fresh model whose real placement check
        # fails.  Backend B keeps its already verified entry.
        monkeypatch.setenv("KARA_FAKE_MODE", "gpu_load_misplace")
        W._MODEL_CACHE.clear()
    else:
        monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")

    backend_a = _new_backend(snapshot, cpu_fallback=False)
    real_register = backend_a._register_runtime_failure
    registration_entered = threading.Event()
    allow_registration = threading.Event()
    registration_finished = threading.Event()
    registration_calls: list[tuple] = []
    order: list[str] = []
    order_lock = threading.Lock()

    def observed_register(device, product, original):
        registration_calls.append((device, product, original))
        registration_entered.set()
        if not allow_registration.wait(10):
            raise AssertionError("test did not release GPU failure registration")
        real_register(device, product, original)
        with order_lock:
            order.append("registered")
        registration_finished.set()

    monkeypatch.setattr(backend_a, "_register_runtime_failure", observed_register)

    a_out: dict = {}
    b_out: dict = {}
    b_ids: dict[str, int] = {}
    b_in_chunked = threading.Event()
    b_done = threading.Event()
    real_chunked_forward = W.chunked_forward

    def observed_chunked_forward(*args, **kwargs):
        if threading.get_ident() == b_ids.get("tid"):
            b_in_chunked.set()
        return real_chunked_forward(*args, **kwargs)

    monkeypatch.setattr(W, "chunked_forward", observed_chunked_forward)

    def run_a():
        try:
            a_out["emission"] = backend_a.emissions(
                wave_a, origin_samples=23, cancel=CancelToken(),
            )
        except BaseException as exc:
            a_out["error"] = exc

    def run_b():
        b_ids["tid"] = threading.get_ident()
        try:
            b_out["emission"] = backend_b.emissions(
                wave_b, origin_samples=31, cancel=CancelToken(),
            )
        except BaseException as exc:
            b_out["error"] = exc
        finally:
            b_done.set()

    probe_started = threading.Event()
    probe_acquired = threading.Event()

    def run_guard_probe():
        probe_started.set()
        with RR.rocm_execution_guard():
            with order_lock:
                order.append("probe_acquired")
            probe_acquired.set()

    thread_a = threading.Thread(target=run_a, name="rocm-failure-owner", daemon=True)
    thread_b = threading.Thread(target=run_b, name="rocm-concurrent-forward", daemon=True)
    thread_probe = threading.Thread(target=run_guard_probe, name="rocm-guard-probe", daemon=True)
    try:
        thread_a.start()
        assert registration_entered.wait(5), "backend A did not reach failure registration"
        assert not registration_finished.is_set()
        assert RR.rocm_failure_state() is None, "test needs the breaker registration to still be pending"
        assert len(registration_calls) == 1

        thread_probe.start()
        assert probe_started.wait(2)
        assert not probe_acquired.wait(0.2), (
            "rocm_execution_guard was not held while _register_runtime_failure was pending"
        )

        forwards_before_b = len([
            event for event in fake_ml.events() if event["op"] == "model_forward"
        ])
        thread_b.start()
        assert b_in_chunked.wait(5), "backend B did not reach forward chunking"
        assert not b_done.wait(0.2), "backend B bypassed the held execution guard"
        assert not probe_acquired.is_set()
        assert len(registration_calls) == 1
        assert len([
            event for event in fake_ml.events() if event["op"] == "model_forward"
        ]) == forwards_before_b, "backend B entered model forward before breaker registration"

        allow_registration.set()
        thread_a.join(timeout=15)
        thread_b.join(timeout=15)
        thread_probe.join(timeout=15)
    finally:
        allow_registration.set()
        for thread in (thread_a, thread_b, thread_probe):
            if thread.is_alive():
                thread.join(timeout=5)

    assert not thread_a.is_alive() and not thread_b.is_alive() and not thread_probe.is_alive()
    assert "emission" not in a_out and "emission" not in b_out
    product = registration_calls[0][1]
    assert registration_calls[0][0] == "cuda:1"
    assert isinstance(product, RR.GpuExecutionFailure)
    assert getattr(product, "rocm_recoverable", False) is True
    assert a_out.get("error") is product
    assert isinstance(b_out.get("error"), RR.GpuLaunchFailure)
    assert RR.rocm_failure_state() is not None

    assert order.index("registered") < order.index("probe_acquired")
    assert probe_acquired.is_set()
    assert backend_b._entry is entry_b
    assert backend_b._runtime_evidence["forward_calls"] == 0
    assert len([
        event for event in fake_ml.events() if event["op"] == "model_forward"
    ]) == forwards_before_b
    assert backend_a._runtime_evidence["forward_calls"] == (
        0 if failure_kind == "placement_recoverable" else 1
    )


def test_two_concurrent_emissions_on_one_backend_are_serialized_per_attempt(
    fake_ml, tmp_path, monkeypatch,
):
    """A blocked first fallback keeps the backend lock until its notice resolves.

    The waiter must not enter the critical section, spawn a second worker, or
    publish a notice until the first attempt has finished.  Its own attempt
    then gets a distinct notice id and complete state isolation.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    backend = _new_backend(snapshot)
    wave_first = _audio()
    wave_second = _audio(460)
    token_first, token_second = CancelToken(), CancelToken()

    observations: list[dict] = []
    merged_live: list[dict] = []
    merged_snapshots: list[dict] = []
    observations_lock = threading.Lock()

    def sink(raw_notice: dict) -> None:
        notice = json.loads(json.dumps(raw_notice))
        tid = threading.get_ident()
        with observations_lock:
            observations.append({"tid": tid, "notice": notice})
            merged_live[:] = merge_notice(merged_live, notice)
            merged_snapshots.append({
                "tid": tid,
                "id": notice["id"],
                "state": notice["state"],
                "merged": {item["id"]: item["state"] for item in merged_live},
            })

    critical_order: list[tuple[str, int]] = []
    critical_lock = threading.Lock()
    waiter_in_critical = threading.Event()
    real_under_lock = backend._emissions_under_lock

    def observed_under_lock(*args, **kwargs):
        tid = threading.get_ident()
        with critical_lock:
            critical_order.append(("enter", tid))
            if len([entry for entry in critical_order if entry[0] == "enter"]) >= 2:
                waiter_in_critical.set()
        try:
            return real_under_lock(*args, **kwargs)
        finally:
            with critical_lock:
                critical_order.append(("exit", tid))

    monkeypatch.setattr(backend, "_emissions_under_lock", observed_under_lock)

    first_worker_progress = threading.Event()
    allow_first_finish = threading.Event()
    run_calls: list[dict] = []
    run_calls_lock = threading.Lock()
    real_run = RF.run_cpu_fallback_in_fresh_process

    def observed_run(
        backend_arg, audio, *, origin_samples, cancel=None, progress=None, budgets=None,
    ):
        tid = threading.get_ident()
        with run_calls_lock:
            index = len(run_calls)
            run_calls.append({
                "tid": tid,
                "origin_samples": int(origin_samples),
                "samples": int(np.asarray(audio).size),
            })
        if index == 0:
            def gated_progress(fraction: float, message: str = "") -> None:
                if progress is not None:
                    progress(fraction, message)
                if not first_worker_progress.is_set():
                    first_worker_progress.set()
                    if not allow_first_finish.wait(10):
                        raise AssertionError("test did not release the first CPU fallback")

            return real_run(
                backend_arg, audio, origin_samples=origin_samples, cancel=cancel,
                progress=gated_progress, budgets=budgets,
            )
        return real_run(
            backend_arg, audio, origin_samples=origin_samples, cancel=cancel,
            progress=progress, budgets=budgets,
        )

    monkeypatch.setattr(RF, "run_cpu_fallback_in_fresh_process", observed_run)

    spawn_calls: list[int] = []
    spawn_calls_lock = threading.Lock()
    real_spawn = RF.spawn_worker

    def observed_spawn(*args, **kwargs):
        with spawn_calls_lock:
            spawn_calls.append(threading.get_ident())
        return real_spawn(*args, **kwargs)

    monkeypatch.setattr(RF, "spawn_worker", observed_spawn)

    emissions: list = [None, None]
    errors: list = [None, None]
    done = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    thread_ids: list[int] = [0, 0]

    def run_emission(index: int, wave: np.ndarray, origin: int, token: CancelToken) -> None:
        thread_ids[index] = threading.get_ident()
        started[index].set()
        try:
            with notice_scope(sink):
                emissions[index] = backend.emissions(
                    wave, origin_samples=origin, cancel=token,
                )
        except BaseException as exc:
            errors[index] = exc
        finally:
            done[index].set()

    first_thread = threading.Thread(
        target=run_emission, args=(0, wave_first, 101, token_first),
        name="fallback-attempt-1", daemon=True,
    )
    second_thread = threading.Thread(
        target=run_emission, args=(1, wave_second, 77, token_second),
        name="fallback-attempt-2", daemon=True,
    )
    try:
        first_thread.start()
        assert first_worker_progress.wait(10), "first attempt did not reach its running fake worker"
        assert started[0].is_set()
        assert len(run_calls) == 1
        assert spawn_calls == [thread_ids[0]]
        assert not done[0].is_set()

        second_thread.start()
        assert started[1].wait(2)
        # The first attempt is deliberately paused inside its real CPU worker
        # supervision.  The waiter must remain outside the critical section.
        assert not waiter_in_critical.wait(0.25), (
            "second emissions() entered while the first fallback was still active"
        )
        assert not done[1].is_set()
        assert len(run_calls) == 1
        assert spawn_calls == [thread_ids[0]]
        assert not [entry for entry in observations if entry["tid"] == thread_ids[1]]

        allow_first_finish.set()
        first_thread.join(timeout=20)
        second_thread.join(timeout=20)
    finally:
        allow_first_finish.set()
        for thread in (first_thread, second_thread):
            if thread.is_alive():
                thread.join(timeout=5)

    assert not first_thread.is_alive() and not second_thread.is_alive()
    assert errors == [None, None]
    first, second = emissions
    assert first is not None and second is not None
    assert first is not second
    assert first.logp.shape == (_frame_count(wave_first.size), VOCAB_SIZE)
    assert second.logp.shape == (_frame_count(wave_second.size), VOCAB_SIZE)
    assert first.frame_map == FrameMap(SR, HOP, 0, 101)
    assert second.frame_map == FrameMap(SR, HOP, 0, 77)
    assert np.isfinite(first.logp).all() and np.isfinite(second.logp).all()
    np.testing.assert_allclose(np.exp(first.logp).sum(axis=1), 1.0, atol=1e-4, rtol=0)
    np.testing.assert_allclose(np.exp(second.logp).sum(axis=1), 1.0, atol=1e-4, rtol=0)

    assert critical_order == [
        ("enter", thread_ids[0]),
        ("exit", thread_ids[0]),
        ("enter", thread_ids[1]),
        ("exit", thread_ids[1]),
    ]
    assert run_calls == [
        {"tid": thread_ids[0], "origin_samples": 101, "samples": wave_first.size},
        {"tid": thread_ids[1], "origin_samples": 77, "samples": wave_second.size},
    ]
    assert spawn_calls == [thread_ids[0], thread_ids[1]]

    ids = list(dict.fromkeys(entry["notice"]["id"] for entry in observations))
    assert len(ids) == 2, observations
    first_id, second_id = ids
    assert first_id != second_id
    first_notices = [entry for entry in observations if entry["notice"]["id"] == first_id]
    second_notices = [entry for entry in observations if entry["notice"]["id"] == second_id]
    assert first_notices and second_notices
    assert all(entry["tid"] == thread_ids[0] for entry in first_notices)
    assert all(entry["tid"] == thread_ids[1] for entry in second_notices)

    # All notices for the first attempt precede every notice for the waiter.
    sequence = [entry["notice"]["id"] for entry in observations]
    assert max(index for index, value in enumerate(sequence) if value == first_id) < min(
        index for index, value in enumerate(sequence) if value == second_id
    )

    first_states = [entry["notice"]["state"] for entry in first_notices]
    second_states = [entry["notice"]["state"] for entry in second_notices]
    for states in (first_states, second_states):
        assert states[0] == "pending"
        assert states[-1] == "resolved"
        assert "active" in states
        assert set(states) <= {"pending", "active", "resolved"}
    assert {entry["notice"]["meta"]["attempt"] for entry in first_notices} == {1}
    assert {entry["notice"]["meta"]["attempt"] for entry in second_notices} == {2}
    assert first_notices[0]["notice"]["meta"]["completed_segments"] == 0
    assert first_notices[-1]["notice"]["meta"]["completed_segments"] == 1
    assert second_notices[0]["notice"]["meta"]["completed_segments"] == 1
    assert second_notices[-1]["notice"]["meta"]["completed_segments"] == 2

    while_second_pending = next(
        record for record in merged_snapshots
        if record["id"] == second_id and record["state"] == "pending"
    )
    assert while_second_pending["merged"] == {
        first_id: "resolved", second_id: "pending",
    }
    assert {item["id"]: item["state"] for item in merged_live} == {
        first_id: "resolved", second_id: "resolved",
    }

    assert backend._cpu_fallback_attempts == 2
    assert backend._cpu_fallback_segments == 2
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 2
    assert backend._runtime_evidence["cpu_fallback_segments"] == 2
    assert backend._cpu_fallback_notice_id == second_id
    assert backend._cpu_fallback_notice_state == "resolved"
    assert backend._gpu_recovery_resolved is True
    assert backend._last_actual_device == "cpu"
    assert backend._entry is None
    assert W._MODEL_CACHE == {}

    events = fake_ml.events()
    parent_pid = os.getpid()
    loads = [event for event in events if event["op"] == "model_from_pretrained"]
    parent_loads = [event for event in loads if event["pid"] == parent_pid]
    worker_loads = [event for event in loads if event["pid"] != parent_pid]
    assert len(parent_loads) == 1
    assert all(Path(event["source"]).resolve() == snapshot.resolve() for event in parent_loads)
    assert len(worker_loads) == 2
    worker_pids = {event["pid"] for event in worker_loads}
    assert parent_pid not in worker_pids and len(worker_pids) == 2
    for worker_pid in worker_pids:
        worker_events = [event for event in events if event["pid"] == worker_pid]
        cpu_loads = [
            event for event in worker_events
            if event["op"] == "model_to" and event["target"] == "cpu"
        ]
        cpu_forwards = [
            event for event in worker_events
            if event["op"] == "model_forward" and event["device"] == "cpu"
        ]
        assert cpu_loads and cpu_forwards
        assert all(event["worker_flag"] == "1" and event["hip_visible"] == "" for event in cpu_loads)
        assert all(event["worker_flag"] == "1" and event["hip_visible"] == "" for event in cpu_forwards)
        assert all(
            Path(event["source"]).resolve() == snapshot.resolve()
            for event in worker_events if event["op"] == "model_from_pretrained"
        )
    assert len([
        event for event in events
        if event["pid"] == parent_pid
        and event["op"] == "model_forward" and event["device"] == "cuda:1"
    ]) == 1
    assert not [
        event for event in events
        if event["pid"] == parent_pid
        and event["op"] == "model_to" and event["target"] == "cpu"
    ]
    assert not [
        event for event in events
        if event["pid"] == parent_pid
        and event["op"] == "model_forward" and event["device"] == "cpu"
    ]


# ---------------------------------------------------------------------------
# Typed worker cleanup outcomes vs unexpected runtime exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exception_kind",
    ["admission_blocked", "spawn_cleanup_unconfirmed"],
)
def test_worker_cleanup_exceptions_publish_unconfirmed_failure_and_propagate_unchanged(
    fake_ml, tmp_path, monkeypatch, exception_kind,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    if exception_kind == "admission_blocked":
        expected = RF.WorkerAdmissionBlocked({987654: "previous worker still running"})
    else:
        expected = RF.WorkerSpawnCleanupError(
            RuntimeError("fixture spawn failure"),
            unreaped={987654: "cleanup deadline expired"},
            detail="fixture cleanup unconfirmed",
        )

    spawn_attempts: list[tuple] = []

    def reject_spawn(*args, **kwargs):
        spawn_attempts.append((args, kwargs))
        raise expected

    monkeypatch.setattr(RF, "spawn_worker", reject_spawn)
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    with notice_scope(notices.append):
        with pytest.raises(type(expected)) as raised:
            backend.emissions(_audio(360), origin_samples=29, cancel=CancelToken())

    assert raised.value is expected
    assert expected.reason_code == "cleanup_unconfirmed"
    assert len(spawn_attempts) == 1
    assert len({notice["id"] for notice in notices}) == 1
    states = [notice["state"] for notice in notices]
    assert states[0] == "pending"
    assert states[-1] == "failed"
    assert "resolved" not in states and "cancelled" not in states
    final = notices[-1]
    assert final["stage"] == "cpu_cleanup_failed"
    assert final["reason"] == "cleanup_unconfirmed"
    assert final["meta"]["attempt"] == 1
    assert final["meta"]["cleanup_unconfirmed"] is True
    assert final["meta"]["reason_code"] == "cleanup_unconfirmed"
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state == "failed"
    assert backend._gpu_recovery_resolved is False
    assert backend._last_actual_device is None
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_segments"] == 0


def test_unexpected_cpu_fallback_exception_is_generic_failed_without_unconfirmed_claim(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_forward_launch")
    backend = _new_backend(snapshot)
    unexpected = RuntimeError("fixture unexpected fallback supervisor failure")
    run_attempts: list[tuple] = []

    def explode(*args, **kwargs):
        run_attempts.append((args, kwargs))
        raise unexpected

    monkeypatch.setattr(RF, "run_cpu_fallback_in_fresh_process", explode)
    notices: list[dict] = []
    with notice_scope(notices.append):
        with pytest.raises(RuntimeError) as raised:
            backend.emissions(_audio(360), origin_samples=29, cancel=CancelToken())

    assert raised.value is unexpected
    assert len(run_attempts) == 1
    assert len({notice["id"] for notice in notices}) == 1
    states = [notice["state"] for notice in notices]
    assert states[0] == "pending"
    assert states[-1] == "failed"
    assert "resolved" not in states and "cancelled" not in states
    final = notices[-1]
    assert final["stage"] == "cpu_failed"
    assert final["reason"] == "cpu_fallback_failed"
    assert final["meta"]["attempt"] == 1
    assert final["meta"].get("cleanup_unconfirmed", False) is False
    assert final["meta"].get("reason_code") != "cleanup_unconfirmed"
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state == "failed"
    assert backend._gpu_recovery_resolved is False
    assert backend._last_actual_device is None
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_segments"] == 0
    events = fake_ml.events()
    assert not [
        event for event in events
        if event["pid"] == os.getpid()
        and event["op"] == "model_to" and event["target"] == "cpu"
    ]
    assert not [
        event for event in events
        if event["pid"] == os.getpid()
        and event["op"] == "model_forward" and event["device"] == "cpu"
    ]


def test_rocm_explicit_bare_cuda_falls_back_without_querying_current_device(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", "gpu_load_launch")
    import torch

    queried: list[str] = []

    def poisoned_current_device():
        queried.append("current_device")
        raise RuntimeError("HIP error: current_device poisoned (explicit cuda fixture)")

    monkeypatch.setattr(torch.cuda, "current_device", poisoned_current_device)
    assert W.resolve_device("cuda") == "cuda"
    backend = W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device="cuda", source_hint=str(snapshot),
    )
    notices: list[dict] = []

    with notice_scope(notices.append):
        emission = backend.emissions(_audio(), origin_samples=123, cancel=CancelToken())

    assert queried == []
    assert backend.device == "cuda:0"
    assert emission.logp.shape == (_frame_count(700), VOCAB_SIZE)
    assert np.isfinite(emission.logp).all()
    assert emission.blank_id == BLANK
    _assert_success_flow(notices)
    assert notices[0]["stage"] == "gpu_load"
    events = fake_ml.events()
    _assert_worker_loaded_cpu(events, os.getpid(), snapshot)
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1


def test_rocm_canonical_device_failure_is_typed_recoverable_and_uses_cpu_worker(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    backend = _new_backend(snapshot)
    seen: list[str] = []

    def fail_canonical(device, *, torch=None):
        seen.append(device)
        raise RuntimeError("HIP canonical query exploded (canonical fixture)")

    monkeypatch.setattr(W, "canonical_cuda_device", fail_canonical)

    # Metadata-only entry points must classify this as recoverable ROCm runtime
    # failure instead of leaking a bare RuntimeError/GpuInferenceError.
    assert backend.sample_rate == SR
    assert backend.hop_samples == HOP
    failure = backend._pending_gpu_failure
    assert seen == ["cuda:1"]
    assert isinstance(failure, W.GpuExecutionFailure)
    assert isinstance(failure, W.GpuInferenceError)
    assert failure.stage == "gpu_device_probe"
    assert failure.rocm_stage == "gpu_device_probe"
    assert failure.rocm_recoverable is True
    assert failure.rocm_must_trip_breaker is True
    assert failure.device == "cuda:1"
    assert failure.cause_type == "RuntimeError"
    assert "HIP canonical query exploded" in str(failure)
    assert failure.__traceback__ is None
    assert failure.__cause__ is None and failure.__context__ is None
    state = W.rocm_failure_state()
    assert state is not None and state.device == "cuda:1"
    info = backend.info()
    assert info.extra["device"] == "cpu"

    notices: list[dict] = []
    with notice_scope(notices.append):
        emission = backend.emissions(_audio(), origin_samples=124, cancel=CancelToken())

    assert emission.logp.shape == (_frame_count(700), VOCAB_SIZE)
    assert np.isfinite(emission.logp).all()
    assert backend._pending_gpu_failure is failure
    assert failure.__traceback__ is None
    assert failure.__cause__ is None and failure.__context__ is None
    _assert_success_flow(notices)
    assert notices[0]["stage"] == "gpu_device_probe"
    assert notices[0]["reason"] == "rocm_runtime_failure"
    assert "resolved" in [notice["state"] for notice in notices]
    events = fake_ml.events()
    _assert_probe_fallback_used_one_cpu_worker(events, snapshot)
    assert backend._runtime_evidence["cpu_fallback_segments"] == 1
    assert backend._runtime_evidence["cpu_fallback_attempts"] == 1
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1


@pytest.mark.parametrize("requested", ["rocm", "cuda:bad"])
def test_rocm_wav_syntax_errors_remain_configuration_errors_without_notice(
    fake_ml, tmp_path, requested,
):
    snapshot = _write_snapshot(tmp_path / "model")
    backend = W.Wav2Vec2CTCBackend(
        model_id=str(snapshot), revision=None, device=requested, source_hint=str(snapshot),
    )
    notices: list[dict] = []
    with notice_scope(notices.append):
        with pytest.raises(W.GpuConfigurationError):
            _ = backend.sample_rate
        with pytest.raises(W.GpuConfigurationError):
            backend.emissions(_audio(), origin_samples=0, cancel=CancelToken())

    assert notices == []
    assert fake_ml.events() == []
    assert backend._pending_gpu_failure is None
    assert W.rocm_failure_state() is None


@pytest.mark.parametrize("stage", ["create", "assign", "resume"])
def test_rocm_wav_worker_job_unavailable_propagates_raw_with_truthful_failed_notice(
    fake_ml, tmp_path, monkeypatch, stage,
):
    from kara_align.pipeline import _must_not_degrade as pipeline_must_not_degrade
    from kara_align.reading.audio_reading import _must_not_degrade as reading_must_not_degrade

    snapshot = _write_snapshot(tmp_path / "model")
    backend = _new_auto_backend(snapshot)
    _install_no_runnable_card_probe(monkeypatch)
    failure = RF.WorkerJobUnavailable(
        f"injected Windows Job {stage} infrastructure failure", stage=stage,
    )
    spawn_calls: list[tuple] = []

    def refuse_spawn(*args, **kwargs):
        spawn_calls.append((args, kwargs))
        raise failure

    def must_not_reap(*_args, **_kwargs):
        pytest.fail("WorkerJobUnavailable must not trigger a fabricated cleanup")

    monkeypatch.setattr(RF, "spawn_worker", refuse_spawn)
    monkeypatch.setattr(RF, "terminate_and_reap", must_not_reap)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.WorkerJobUnavailable) as caught:
            backend.emissions(_audio(360), origin_samples=29, cancel=CancelToken())

    assert caught.value is failure
    assert failure.stage == stage
    assert failure.reason_code == "windows_job_unavailable"
    assert pipeline_must_not_degrade(failure) is True
    assert reading_must_not_degrade(failure) is True
    assert len(spawn_calls) == 1
    assert [notice["state"] for notice in notices] == ["pending", "failed"]
    assert len({notice["id"] for notice in notices}) == 1
    assert not any(notice["state"] in {"resolved", "cancelled"} for notice in notices)
    final = notices[-1]
    assert final["stage"] == "cpu_failed"
    assert final["reason"] == "windows_job_unavailable"
    meta = final["meta"]
    assert meta["outcome"] == "failed"
    assert meta["failure_class"] == "unsupported_managed_worker_failure"
    assert meta["unsupported_managed_worker_failure"] is True
    assert meta["managed_worker_failure"] is True
    assert meta["managed_worker_failure_type"] == "WorkerJobUnavailable"
    assert meta["worker_stage"] == stage
    assert meta["failed_stage"] == stage
    assert meta["windows_job_unavailable"] is True
    assert meta["reason_code"] == "windows_job_unavailable"
    assert meta["worker_spawned"] is (stage != "create")
    assert meta["cleanup_unconfirmed"] is False
    assert meta["cleanup_confirmed"] is True
    assert meta["reaped"] is True
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state == "failed"
    assert backend._runtime_evidence.get("cpu_fallback_child_forward_calls", 0) == 0
    assert backend._runtime_evidence.get("cpu_fallback_workers_reaped", 0) == 0


_RAW_ROCM_RUNTIME_FAILURES = [
    "HIPBLAS_STATUS_EXECUTION_FAILED",
    "MIOpen Unknown error",
    "hipErrorIllegalAddress",
]


@pytest.mark.parametrize("raw_message", _RAW_ROCM_RUNTIME_FAILURES)
def test_raw_rocm_placement_runtime_error_is_typed_and_registers_breaker(
    fake_ml, tmp_path, monkeypatch, raw_message,
):
    snapshot = _write_snapshot(tmp_path / "model")
    first = _new_backend(snapshot, cpu_fallback=False)
    cached = first._load_gpu_strict()

    def fail_parameters(_self):
        raise RuntimeError(raw_message)

    monkeypatch.setattr(type(cached["model"]), "parameters", fail_parameters)
    second = _new_backend(snapshot, cpu_fallback=False)
    with pytest.raises(RR.GpuExecutionFailure) as caught:
        second._load_gpu_strict()

    failure = caught.value
    assert failure.stage == failure.rocm_stage == "gpu_load"
    assert failure.rocm_recoverable is True
    assert failure.rocm_must_trip_breaker is True
    assert failure.cause_type == "RuntimeError"
    assert raw_message in str(failure)
    assert second._entry is None
    assert second._pending_gpu_failure is failure
    assert W._MODEL_CACHE == {}
    assert W.rocm_failure_state() is not None


@pytest.mark.parametrize("raw_message", _RAW_ROCM_RUNTIME_FAILURES)
def test_raw_rocm_forward_runtime_error_is_typed_and_registers_breaker(
    fake_ml, tmp_path, monkeypatch, raw_message,
):
    snapshot = _write_snapshot(tmp_path / "model")
    backend = _new_backend(snapshot, cpu_fallback=False)
    entry = backend._load_gpu_strict()

    def fail_forward(_self, _inp):
        raise RuntimeError(raw_message)

    monkeypatch.setattr(type(entry["model"]), "__call__", fail_forward)
    with pytest.raises(RR.GpuExecutionFailure) as caught:
        backend.emissions(_audio(), origin_samples=17, cancel=CancelToken())

    failure = caught.value
    assert failure.stage == failure.rocm_stage == "gpu_forward"
    assert failure.rocm_recoverable is True
    assert failure.rocm_must_trip_breaker is True
    assert failure.cause_type == "RuntimeError"
    assert raw_message in str(failure)
    assert backend._entry is None
    assert backend._pending_gpu_failure is failure
    assert W._MODEL_CACHE == {}
    assert W.rocm_failure_state() is not None
    assert backend._runtime_evidence["forward_calls"] >= 1


@pytest.mark.parametrize(
    "ordinary",
    [
        RuntimeError("input tensor has an invalid shape for this request"),
        RuntimeError("configuration option is malformed"),
        ValueError("bad caller value"),
        TypeError("bad caller type"),
    ],
)
def test_non_rocm_runtime_errors_are_not_reclassified_as_gpu_failures(
    fake_ml, tmp_path, ordinary,
):
    snapshot = _write_snapshot(tmp_path / "model")
    backend = _new_backend(snapshot, cpu_fallback=False)
    assert backend._product_failure("cuda:1", ordinary, stage="gpu_forward") is None
    assert W.rocm_failure_state() is None


def test_gpu_forward_preserves_value_error_instead_of_claiming_gpu_fault(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    backend = _new_backend(snapshot, cpu_fallback=False)
    entry = backend._load_gpu_strict()

    def bad_call(_self, _inp):
        raise ValueError("caller supplied invalid input")

    monkeypatch.setattr(type(entry["model"]), "__call__", bad_call)
    with pytest.raises(ValueError, match="caller supplied invalid input"):
        backend.emissions(_audio(), origin_samples=17, cancel=CancelToken())
    assert W.rocm_failure_state() is None


def test_metadata_preparation_failure_publishes_one_failed_notice_at_business_boundary(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    (snapshot / "vocab.json").write_text("{not-json", encoding="utf-8")
    _install_no_runnable_card_probe(monkeypatch)
    spawned = _forbid_worker_spawn(monkeypatch)
    backend = _new_auto_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as caught:
            backend.info()  # metadata-only readers remain silent
    exc = caught.value
    assert exc.stage == "cpu_setup"
    assert notices == []
    assert spawned == []
    assert backend._pending_gpu_failure is not None
    assert backend._cpu_fallback_notice_id is None
    assert backend._cpu_fallback_notice_state == "idle"
    assert backend._cpu_fallback_attempts == 0

    with notice_scope(notices.append):
        # The real execution boundary caught ``exc`` and reports the failed
        # preparation attempt using one stable notice identity.
        assert backend.publish_cpu_fallback_metadata_failure(exc) is True
        assert backend.publish_cpu_fallback_metadata_failure(exc) is False

    assert [n["state"] for n in notices] == ["pending", "failed"]
    assert len({n["id"] for n in notices}) == 1
    assert notices[0]["stage"] == "gpu_device_probe"
    final = notices[-1]
    assert final["stage"] == "cpu_setup"
    assert final["reason"] == exc.reason_code
    assert final["meta"]["attempt"] == 1
    assert final["meta"]["outcome"] == "failed"
    assert final["meta"]["failed_stage"] == "cpu_setup"
    assert final["meta"]["reason_code"] == exc.reason_code
    assert final["meta"]["failure_class"] == "cpu_fallback_metadata_failed"
    assert final["meta"]["gpu_stage"] == "gpu_device_probe"
    assert final["meta"]["worker_spawned"] is False
    assert final["meta"]["reaped"] is False
    assert final["meta"]["cleanup_confirmed"] is True
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    assert backend._cpu_fallback_notice_state == "failed"
    assert spawned == []


def test_metadata_failure_publisher_requires_pending_fault_and_matching_identity(
    fake_ml, tmp_path, monkeypatch,
):
    snapshot = _write_snapshot(tmp_path / "model")
    no_pending = _new_backend(snapshot, cpu_fallback=False)
    exc = RF.CpuFallbackError("not a real fault", stage="cpu_setup", reason_code="cpu_metadata_invalid")
    notices: list[dict] = []
    with notice_scope(notices.append):
        assert no_pending.publish_cpu_fallback_metadata_failure(exc) is False
        assert no_pending.publish_cpu_fallback_metadata_failure(RuntimeError("not typed")) is False
    assert notices == []
    assert no_pending._cpu_fallback_attempts == 0
    assert no_pending._cpu_fallback_notice_state == "idle"

    (snapshot / "vocab.json").write_text("{not-json", encoding="utf-8")
    _install_no_runnable_card_probe(monkeypatch)
    backend = _new_auto_backend(snapshot)
    with pytest.raises(RF.CpuFallbackError) as caught:
        backend.info()
    with notice_scope(notices.append):
        assert backend.publish_cpu_fallback_metadata_failure(
            caught.value, identity="some-other-notice",
        ) is False
    assert notices == []
    assert backend._cpu_fallback_attempts == 0
    assert backend._cpu_fallback_notice_state == "idle"


@pytest.mark.parametrize("bad", ["float64", "nonfinite", "positive", "short_frames"])
def test_rocm_bad_raw_segment_contract_enters_recovery_before_stitching(
    fake_ml, tmp_path, monkeypatch, bad,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", f"gpu_bad_logp_{bad}")
    backend = _new_backend(snapshot)
    notices: list[dict] = []
    progress: list[tuple[str | None, float]] = []

    def record(fraction, message="", phase=None):
        progress.append((phase, fraction))

    with notice_scope(notices.append):
        emission = backend.emissions(
            _audio(), origin_samples=41, cancel=CancelToken(), progress=record,
        )

    assert emission.logp.dtype == np.float32
    assert emission.logp.shape == (_frame_count(700), VOCAB_SIZE)
    assert np.isfinite(emission.logp).all()
    assert notices[0]["state"] == "pending"
    assert notices[-1]["state"] == "resolved"
    assert "failed" not in [n["state"] for n in notices]
    assert len({n["id"] for n in notices}) == 1
    # The parent may observe the CPU worker's starting phase at 0.0 or
    # poll later. No progress from the rejected GPU segment may leak out.
    assert progress and progress[-1] == ("done", 1.0)
    assert any(0 < value < 1 for _, value in progress[:-1])
    for phase, value in progress[:-1]:
        assert phase in {"starting", "loading", "inferencing", "committing", "done"}
        assert 0 <= value < 1 and (value > 0 or phase == "starting")
    assert backend._last_actual_device == "cpu"
    events = fake_ml.events()
    gpu_forwards = [
        e for e in events if e["pid"] == os.getpid()
        and e["op"] == "model_forward" and e["device"].startswith("cuda")
    ]
    assert len(gpu_forwards) == 1
    assert [e for e in events if e["pid"] != os.getpid()
            and e["op"] == "model_forward" and e["device"] == "cpu"]


@pytest.mark.parametrize("bad", ["float64", "nonfinite", "positive", "short_frames"])
def test_cpu_fallback_worker_rejects_bad_raw_segment_and_finishes_failed(
    fake_ml, tmp_path, monkeypatch, bad,
):
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setenv("KARA_FAKE_MODE", f"cpu_bad_logp_{bad}")
    backend = _new_backend(snapshot)
    notices: list[dict] = []

    with notice_scope(notices.append):
        with pytest.raises(RF.CpuFallbackError) as caught:
            backend.emissions(_audio(), origin_samples=41, cancel=CancelToken())

    exc = caught.value
    assert exc.stage == "inferencing"
    assert exc.reason_code == "cpu_forward_failed"
    assert exc.cleanup is False
    assert notices[0]["state"] == "pending"
    assert notices[-1]["state"] == "failed"
    assert "resolved" not in [n["state"] for n in notices]
    assert len({n["id"] for n in notices}) == 1
    final = notices[-1]
    assert final["stage"] == "cpu_failed"
    assert final["reason"] == "cpu_forward_failed"
    assert final["meta"]["failed_stage"] == "inferencing"
    assert backend._cpu_fallback_notice_state == "failed"
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 0
    events = fake_ml.events()
    worker_forwards = [
        e for e in events if e["pid"] != os.getpid() and e["op"] == "model_forward"
    ]
    assert worker_forwards and all(e["worker_flag"] == "1" for e in worker_forwards)


def test_cached_auto_cpu_never_bypasses_tripped_rocm_breaker(fake_ml, tmp_path, monkeypatch):
    """An auto choice cached before a HIP fault is not permanent immunity.

    A normal no-card-at-all auto resolution may use parent CPU.  Once any ROCm
    operation in this process trips the breaker, however, that same backend
    must abandon its cached CPU execution path and route through the noticed,
    isolated CPU fallback rather than silently continuing in the poisoned
    parent interpreter.
    """
    snapshot = _write_snapshot(tmp_path / "model")
    monkeypatch.setattr(W, "resolve_torch_device", lambda _torch, _requested: "cpu")
    backend = _new_auto_backend(snapshot)

    first = backend.emissions(_audio(), origin_samples=13)
    assert backend.device == "cpu"
    assert backend._runtime_evidence["actual_device"] == "cpu"
    # forward_calls counts verified ROCm GPU forwards, not the initial
    # no-GPU auto CPU execution.  The event log below proves that real work.
    assert backend._runtime_evidence["forward_calls"] == 0
    assert backend._cpu_fallback_attempts == 0
    assert RR.rocm_process_requires_recovery() is False

    RR.enter_rocm_failure(
        "cuda:0", RuntimeError("HIP error: an illegal memory access was encountered"),
    )
    assert RR.rocm_process_requires_recovery() is True

    notices: list[dict] = []
    with notice_scope(notices.append):
        second = backend.emissions(_audio(), origin_samples=13)

    assert second.logp.dtype == np.float32 and second.logp.shape == first.logp.shape
    assert np.isfinite(second.logp).all()
    assert backend._cpu_fallback_attempts == 1
    assert backend._cpu_fallback_segments == 1
    assert backend._runtime_evidence["actual_device"] == "cpu"
    assert backend._runtime_evidence["cpu_fallback_child_forward_calls"] == 1
    assert backend._runtime_evidence["cpu_fallback_workers_reaped"] == 1
    assert len({notice["id"] for notice in notices}) == 1
    assert notices[0]["state"] == "pending" and notices[-1]["state"] == "resolved"
    assert notices[-1]["meta"]["attempt"] == 1

    events = fake_ml.events()
    parent_forwards = [
        event for event in events
        if event["pid"] == os.getpid() and event["op"] == "model_forward"
    ]
    isolated_forwards = [
        event for event in events
        if event["pid"] != os.getpid() and event["op"] == "model_forward"
        and event["device"] == "cpu" and event["worker_flag"] == "1"
    ]
    assert len(parent_forwards) == 1
    assert len(isolated_forwards) == 1
