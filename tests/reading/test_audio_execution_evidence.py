"""Execution evidence for audio readings must describe this invocation only."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kara_align import service as S
from kara_align.align import backends
from kara_align.align.backends.fake import ScriptedBackend
from kara_align.gpu import GpuDeviceSelectionFailure
from kara_align.reading import asr
from kara_align.reading import audio_reading as AR


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))


def _write_wav(path: Path, duration_s: float = 2.8, sr: int = 16000) -> Path:
    n = int(duration_s * sr)
    t = np.linspace(0, duration_s, n, endpoint=False)
    sig = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _project(tmp_path: Path):
    h = S.create_dir(tmp_path / "proj_evidence", "song", mode="lrc")
    wav = _write_wav(tmp_path / "evidence.wav")
    S.add_media(h, wav, "original", filename="evidence.wav")
    pv = S.parse_lyrics(h, "[00:00.40]この運命を\n", mode="lrc")
    S.apply_lyrics(h, pv["preview_id"])
    S.calibration_op(h, "confirm-zero")
    return h


_COUNTERS = (
    "recovery_used",
    "recovery_forward_calls",
    "forward_calls",
    "placement_checks",
    "input_transfer_checks",
    "logits_device_checks",
    "log_softmax_device_checks",
    "host_transfers",
    "cpu_fallback_segments",
    "cpu_fallback_child_forward_calls",
    "cpu_fallback_workers_reaped",
)


class _TensorStub:
    def __init__(self, device: str) -> None:
        self.device = device


class _ModelStub:
    def __init__(self, devices: list[str]) -> None:
        self._devices = list(devices)

    def parameters(self):
        return iter([_TensorStub(d) for d in self._devices])

    def buffers(self):
        return iter(())


class _EvidenceBackend(ScriptedBackend):
    """Deterministic backend whose counters model the real GPU/CPU evidence."""

    def __init__(
        self,
        script,
        *,
        claimed: str = "cpu",
        mode: str = "cpu",
        devices: list[str] | None = None,
    ) -> None:
        super().__init__(script)
        self.device = claimed
        self.mode = mode
        self.notes: list[str] = []
        self._entry: dict[str, Any] | None = {
            "model": _ModelStub(devices if devices is not None else [claimed]),
        }
        self._runtime_evidence: dict[str, Any] = {
            name: 0 for name in _COUNTERS
        }
        self._runtime_evidence.update({
            "model_device_verified": mode in {"direct", "fallback", "recovery", "stale"},
            "cpu_fallback_model_device_verified": False,
        })

    def emissions(self, audio, origin_samples: int = 0, cancel=None, progress=None):
        if self.mode == "raise":
            raise GpuDeviceSelectionFailure(
                "no runnable GPU", stage="device_probe", attempted=(0,),
            )
        emission = super().emissions(
            audio, origin_samples=origin_samples, cancel=cancel, progress=progress,
        )
        if self.mode == "direct":
            for name in (
                "forward_calls", "placement_checks", "input_transfer_checks",
                "logits_device_checks", "log_softmax_device_checks", "host_transfers",
            ):
                self._runtime_evidence[name] += 1
        elif self.mode == "fallback":
            self._runtime_evidence.update({
                "cpu_fallback_segments": 1,
                "cpu_fallback_child_forward_calls": 1,
                "cpu_fallback_workers_reaped": 1,
                "cpu_fallback_model_device_verified": True,
                "model_device_verified": True,
            })
        elif self.mode == "recovery":
            self._runtime_evidence.update({
                "recovery_used": 1,
                "recovery_forward_calls": 1,
                "forward_calls": 1,
                "model_device_verified": True,
            })
        return emission


_SCRIPT = [("konosadameo", 400, 2000)]


def _install_backend(monkeypatch, backend: ScriptedBackend, seen: list[str] | None = None) -> None:
    def factory(config):
        if seen is not None:
            seen.append(str(config.device))
        return backend

    monkeypatch.setattr(backends, "get_backend", factory)


def _receipt(backend: ScriptedBackend, *, requested: str = "auto") -> dict[str, Any]:
    before = {
        "runtime": AR._runtime_snapshot(backend),
        "notes": [str(n) for n in (getattr(backend, "notes", None) or [])],
    }
    backend.emissions(np.zeros(int(2.8 * 16000), dtype=np.float32))
    after = {"runtime": AR._runtime_snapshot(backend)}
    return AR._ctc_execution_receipt(
        backend, before, after, requested_backend_device=requested, injected=False,
    )


@pytest.mark.parametrize(
    ("claimed", "mode", "devices", "effective", "verified", "fallback", "source", "method"),
    [
        ("cpu", "cpu", None, "cpu", True, False, "ctc_cpu_parent", "torch_model_parameter_placement"),
        ("cuda:0", "cpu", None, "cuda:0", True, False, "ctc_torch_cuda_parent", "torch_model_parameter_placement"),
        ("mps", "cpu", None, "mps", True, False, "ctc_mps_parent", "torch_model_parameter_placement"),
        ("cuda:0", "direct", None, "cuda:0", True, False, "ctc_rocm_in_process_gpu", "runtime_counters_and_model_placement"),
        ("cuda:0", "fallback", None, "cpu", True, True, "ctc_rocm_cpu_fallback_worker", "runtime_evidence_isolated_cpu_worker"),
        ("cuda:0", "recovery", None, "cuda:0", True, False, "ctc_rocm_recovery_worker", "runtime_evidence_isolated_recovery_worker"),
    ],
)
def test_ctc_receipt_accepts_only_matching_successful_evidence(
    claimed, mode, devices, effective, verified, fallback, source, method,
):
    backend = _EvidenceBackend(_SCRIPT, claimed=claimed, mode=mode, devices=devices)
    receipt = _receipt(backend)
    assert receipt["schema"] == 1
    assert receipt["executed"] is True
    assert receipt["cache_hit"] is False
    assert receipt["device_verified"] is verified
    assert receipt["effective_device"] == effective
    assert receipt["fallback_used"] is fallback
    assert receipt["source"] == source
    assert receipt["verification"]["method"] == method
    assert receipt["evidence"]["runtime_evidence_present"] is True


def test_ctc_receipt_rejects_opaque_injected_and_bad_placement_backends():
    opaque = ScriptedBackend(_SCRIPT)
    assert _receipt(opaque)["device_verified"] is False

    injected = ScriptedBackend(_SCRIPT)
    injected.device = "cpu"
    injected._entry = {"model": _ModelStub(["cpu"])}
    before = {"runtime": None, "notes": []}
    injected.emissions(np.zeros(int(2.8 * 16000), dtype=np.float32))
    receipt = AR._ctc_execution_receipt(
        injected, before, {"runtime": None},
        requested_backend_device="cpu", injected=True,
    )
    assert receipt["device_verified"] is False
    assert receipt["effective_device"] is None
    assert receipt["source"] == "injected_backend_without_verifiable_placement"

    mixed = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu", devices=["cpu", "cuda:0"])
    assert _receipt(mixed)["device_verified"] is False

    wrong_gpu = _EvidenceBackend(_SCRIPT, claimed="cuda:0", mode="direct", devices=["cuda:1"])
    assert _receipt(wrong_gpu)["device_verified"] is False


def test_ctc_receipt_rejects_stale_rocm_load_flag_without_forward_counters():
    backend = _EvidenceBackend(_SCRIPT, claimed="cuda:0", mode="stale")
    assert backend._runtime_evidence["model_device_verified"] is True
    receipt = _receipt(backend)
    assert receipt["device_verified"] is False
    assert receipt["effective_device"] is None
    assert receipt["source"] == "backend_without_verifiable_placement"
    assert receipt["verification"]["method"] == "unavailable"

    # A missing pre-run snapshot cannot turn the same stale GPU load flag
    # into an ordinary torch CUDA success after the run.
    late = _EvidenceBackend(_SCRIPT, claimed="cuda:0", mode="stale")
    late.emissions(np.zeros(int(2.8 * 16000), dtype=np.float32))
    late_receipt = AR._ctc_execution_receipt(
        late,
        {"runtime": None, "notes": []},
        {"runtime": AR._runtime_snapshot(late)},
        requested_backend_device="auto",
        injected=False,
    )
    assert late_receipt["device_verified"] is False
    assert late_receipt["effective_device"] is None
    assert late_receipt["source"] == "backend_without_verifiable_placement"


def test_execution_summary_requires_all_executed_components_verified_and_no_failure():
    cpu_ok = {"executed": True, "device_verified": True, "effective_device": "cpu"}
    gpu_ok = {"executed": True, "device_verified": True, "effective_device": "cuda:0"}
    unverified = {"executed": True, "device_verified": False, "effective_device": None}
    cache_only = {"kind": "ctc_emission", "executed": False, "cache_hit": True}
    failed = {
        "kind": "asr", "executed": False, "device_verified": False,
        "effective_device": None, "failure": {"type": "AsrGpuError"},
    }
    assert AR._execution_summary("auto", [cpu_ok])["effective_device"] == "cpu"
    assert AR._execution_summary("auto", [cpu_ok, gpu_ok])["effective_device"] == "mixed"
    assert AR._execution_summary("auto", [cpu_ok, unverified])["device_verified"] is False
    assert AR._execution_summary("auto", [cpu_ok, failed])["device_verified"] is False
    assert AR._execution_summary("auto", [cpu_ok, failed])["effective_device"] is None
    assert AR._execution_summary("auto", [cache_only])["executed"] is False


def test_audio_metadata_uses_successful_run_then_cache_is_historical(tmp_path, monkeypatch):
    h = _project(tmp_path)
    backend = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")
    _install_backend(monkeypatch, backend)
    first = AR.analyze_audio_readings(
        h, preset="mms-dict", use_ctc_verify=True,
    )
    meta = first["audio_meta"]
    evidence = meta["execution_evidence"]
    assert meta["requested_device"] == "auto"
    assert meta["effective_device"] == "cpu"
    assert meta["device_verified"] is True
    assert meta["cache_hit"] is False
    assert meta["model_cache_hit"] is False
    assert meta["fallback_used"] is False
    assert evidence["schema"] == 1
    assert evidence["scope"] == "analyze_audio_readings"
    assert evidence["executed"] is True
    assert evidence["components"][0]["kind"] == "ctc_emission"
    assert evidence["components"][0]["state"] == "computed"
    assert evidence["components"][0]["source"] == "ctc_cpu_parent"

    _install_backend(monkeypatch, ScriptedBackend(_SCRIPT))
    second = AR.analyze_audio_readings(
        h, preset="mms-dict", use_ctc_verify=True,
    )
    meta2 = second["audio_meta"]
    evidence2 = meta2["execution_evidence"]
    receipt = evidence2["components"][0]
    assert meta2["cache_hit"] is True
    assert meta2["executed"] is False if "executed" in meta2 else evidence2["executed"] is False
    assert meta2["device_verified"] is False
    assert meta2["effective_device"] is None
    assert meta2["model_cache_hit"] is False
    assert meta2["fallback_used"] is False
    assert receipt["state"] == "cache_hit"
    assert receipt["stored_receipt_available"] is True
    assert receipt["stored_receipt"]["device_verified"] is True
    assert receipt["stored_receipt"]["effective_device"] == "cpu"
    assert receipt["effective_device"] is None
    assert receipt["executed"] is False


def test_audio_reading_passes_asr_evidence_and_marks_mixed_verified(tmp_path, monkeypatch):
    h = _project(tmp_path)
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _name: True)
    backend = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")
    _install_backend(monkeypatch, backend)
    calls: list[dict[str, Any]] = []

    def fake_transcribe(audio_16k, *, preset="", device="auto", lyric_text="", cancel=None, evidence_out=None):
        calls.append({"preset": preset, "device": device, "lyric_text": lyric_text})
        assert evidence_out is not None
        evidence_out.update({
            "schema": 1, "requested_device": str(device), "resolved_device": "cuda:0",
            "executed": True, "effective_device": "cuda:0", "device_verified": True,
            "model_cache_hit": True, "fallback_used": False, "attempts": [],
        })
        return "このさだめを"

    monkeypatch.setattr(asr, "transcribe_slice", fake_transcribe)
    out = AR.analyze_audio_readings(
        h, preset="kana-whisper", device="auto", use_ctc_verify=True,
    )
    meta = out["audio_meta"]
    evidence = meta["execution_evidence"]
    assert calls == [{"preset": "kana-whisper", "device": "auto", "lyric_text": "この運命を"}]
    assert evidence["device_verified"] is True
    assert evidence["effective_device"] == "mixed"
    assert evidence["model_cache_hit"] is True
    assert evidence["cache_hit"] is False
    assert evidence["fallback_used"] is False
    asr_component = next(c for c in evidence["components"] if c["kind"] == "asr")
    assert asr_component["requested_device"] == "auto"
    assert asr_component["effective_device"] == "cuda:0"
    assert asr_component["executed"] is True
    assert meta["model_cache_hit"] is True


def test_explicit_cpu_device_constrains_both_ctc_backend_and_asr(tmp_path, monkeypatch):
    h = _project(tmp_path)
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _name: True)
    assert h.project.config.device == "auto"
    seen_config_devices: list[str] = []
    backend = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")

    def fake_get_backend(config):
        seen_config_devices.append(str(config.device))
        return backend

    calls: list[str] = []

    def fake_transcribe(audio_16k, *, preset="", device="auto", lyric_text="", cancel=None, evidence_out=None):
        calls.append(str(device))
        evidence_out.update({
            "schema": 1, "requested_device": str(device), "resolved_device": "cpu",
            "executed": True, "effective_device": "cpu", "device_verified": True,
            "model_cache_hit": False, "fallback_used": False, "attempts": [],
        })
        return "このさだめを"

    monkeypatch.setattr(backends, "get_backend", fake_get_backend)
    monkeypatch.setattr(asr, "transcribe_slice", fake_transcribe)
    out = AR.analyze_audio_readings(
        h, preset="kana-whisper", device="CPU", use_ctc_verify=True,
    )
    evidence = out["audio_meta"]["execution_evidence"]
    assert seen_config_devices == ["cpu"]
    assert calls == ["cpu"]
    assert evidence["requested_device"] == "cpu"
    assert evidence["effective_device"] == "cpu"
    assert evidence["device_verified"] is True
    assert evidence["fallback_used"] is False
    assert evidence["cache_hit"] is False
    assert evidence["model_cache_hit"] is False
    assert all(c["requested_device"] == "cpu" for c in evidence["components"])


def test_asr_gpu_failure_keeps_typed_error_and_attaches_current_summary(tmp_path, monkeypatch):
    h = _project(tmp_path)
    monkeypatch.setattr(asr, "is_preset_downloaded", lambda _name: True)
    backend = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")
    _install_backend(monkeypatch, backend)

    def fail_transcribe(audio_16k, *, preset="", device="auto", lyric_text="", cancel=None, evidence_out=None):
        error = asr.AsrGpuError(
            "placement mismatch", stage="model_placement", requested_device=str(device),
            actual_device="cpu", cause_type="AsrPlacementMismatch",
        )
        evidence_out.update({
            "schema": 1, "requested_device": str(device), "resolved_device": "cuda:0",
            "executed": False, "effective_device": None, "device_verified": False,
            "model_cache_hit": False, "fallback_used": False, "attempts": [],
            "failure": {
                "type": "AsrGpuError", "stage": "model_placement", "reason": str(error),
            },
        })
        raise error

    monkeypatch.setattr(asr, "transcribe_slice", fail_transcribe)
    with pytest.raises(asr.AsrGpuError) as caught:
        AR.analyze_audio_readings(
            h, preset="kana-whisper", use_ctc_verify=True,
        )
    attached = caught.value.execution_evidence
    assert attached["requested_device"] == "auto"
    assert attached["executed"] is True
    assert attached["device_verified"] is False
    assert attached["effective_device"] is None
    assert attached["fallback_used"] is False
    ctc, asr_component = attached["components"]
    assert ctc["kind"] == "ctc_emission" and ctc["device_verified"] is True
    assert asr_component["kind"] == "asr"
    assert asr_component["failure"]["type"] == "AsrGpuError"


def test_ctc_gpu_failure_is_attached_not_swallowed_for_mms_dict(tmp_path, monkeypatch):
    h = _project(tmp_path)
    backend = _EvidenceBackend(_SCRIPT, claimed="cuda:0", mode="raise")
    _install_backend(monkeypatch, backend)
    with pytest.raises(GpuDeviceSelectionFailure) as caught:
        AR.analyze_audio_readings(
            h, preset="mms-dict", use_ctc_verify=True,
        )
    attached = caught.value.execution_evidence
    assert attached["requested_device"] == "auto"
    assert attached["executed"] is False
    assert attached["device_verified"] is False
    assert attached["effective_device"] is None
    assert attached["fallback_used"] is False
    component = attached["components"][0]
    assert component["kind"] == "ctc_emission"
    assert component["state"] == "failed"
    assert component["source"] == "roc_accelerator_failure"
    assert component["failure"]["type"] == "GpuDeviceSelectionFailure"
    assert component["failure"]["stage"] == "device_probe"


class _PendingRecoveryBackend(_EvidenceBackend):
    """Pending backend that resolves through isolated CPU evidence on one run."""

    def __init__(self, script, *, pending: bool) -> None:
        super().__init__(script, claimed="cuda:0", mode="fallback")
        self.pending = pending
        self.emissions_calls = 0

    def info(self):
        base = super().info()
        extra = dict(base.extra)
        if self.pending:
            extra.update({
                "device": "cpu",
                "gpu_recovery_pending": True,
                "gpu_recovery_stage": "gpu_forward",
            })
        return base.model_copy(update={"extra": extra})

    def emissions(self, audio, origin_samples: int = 0, cancel=None, progress=None):
        self.emissions_calls += 1
        emission = super().emissions(
            audio, origin_samples=origin_samples, cancel=cancel, progress=progress,
        )
        self.pending = False
        return emission


def test_pending_rocm_recovery_bypasses_cached_emission_and_stores_cpu_receipt(tmp_path, monkeypatch):
    h = _project(tmp_path)
    baseline = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")
    _install_backend(monkeypatch, baseline)
    first = AR.analyze_audio_readings(h, preset="mms-dict", use_ctc_verify=True)
    assert first["audio_meta"]["cache_hit"] is False

    # A cached earlier emission exists, but a pending recovery must run.
    pending = _PendingRecoveryBackend(_SCRIPT, pending=True)
    _install_backend(monkeypatch, pending)
    recovered = AR.analyze_audio_readings(h, preset="mms-dict", use_ctc_verify=True)
    assert pending.emissions_calls == 1
    meta = recovered["audio_meta"]
    assert meta["cache_hit"] is False
    assert meta["effective_device"] == "cpu"
    assert meta["device_verified"] is True
    assert meta["fallback_used"] is True
    receipt = meta["execution_evidence"]["components"][0]
    assert receipt["state"] == "computed"
    assert receipt["source"] == "ctc_rocm_cpu_fallback_worker"
    assert receipt["effective_device"] == "cpu"
    assert receipt["evidence"]["runtime_counters_delta"]["cpu_fallback_segments"] == 1

    # The final completed CPU result is now reusable, with its stored receipt
    # remaining historical provenance rather than fresh execution evidence.
    fresh = _EvidenceBackend(_SCRIPT, claimed="cpu", mode="cpu")
    _install_backend(monkeypatch, fresh)
    reused = AR.analyze_audio_readings(h, preset="mms-dict", use_ctc_verify=True)
    meta = reused["audio_meta"]
    assert meta["cache_hit"] is True
    assert meta["device_verified"] is False
    stored = meta["execution_evidence"]["components"][0]
    assert stored["state"] == "cache_hit"
    assert stored["stored_receipt"]["source"] == "ctc_rocm_cpu_fallback_worker"
