"""Round-6 MPS execution receipts use ordered facts, not final placement."""

from __future__ import annotations

import hashlib
import json
import types
from typing import Any

import numpy as np
import pytest

from kara_align.align.backends import wav2vec2_ctc as W
from kara_align.align.emission_cache import EmissionCache, emission_cache_key
from kara_align.reading import audio_reading as AR
from kara_align.service import _cache_execution_record
from tests.reading.test_audio_execution_evidence import _project
from tests.test_round5_ctc_fallback import (
    SR,
    _backend,
    _entry,
    _FakeTorch,
    _ScriptedModel,
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))


class _ModelWithRealisticParameterLabels(_ScriptedModel):
    """Keep scripted forward calls while exposing torch-style parameter labels."""

    def __init__(self, label: str, parameter_device: str, **kwargs: Any) -> None:
        super().__init__(label, **kwargs)
        self.parameter_device = parameter_device

    def parameters(self):
        return [types.SimpleNamespace(device=self.parameter_device)]


def _install_fake_torch(monkeypatch) -> None:
    monkeypatch.setattr(W, "_import_ml", lambda: (_FakeTorch(), types.SimpleNamespace()))


def _compute_and_receipt(
    monkeypatch,
    *,
    scenario: str,
):
    """Call the real CTC backend, listening receipt and summary functions."""
    _install_fake_torch(monkeypatch)
    if scenario == "pure_mps":
        _model = _ModelWithRealisticParameterLabels("mps", "mps:0")
        be = _backend(_entry(_model), chunk_s=20.0, context_s=3.0)
        requested, audio = "mps", np.zeros(64, dtype=np.float32)
    elif scenario == "pure_cpu":
        _model = _ModelWithRealisticParameterLabels("cpu", "cpu")
        be = W.Wav2Vec2CTCBackend(
            model_id="org/fake-model",
            revision="rev-test",
            device="cpu",
            chunk_s=20.0,
            context_s=3.0,
        )
        be._entry = _entry(_model)
        requested, audio = "cpu", np.zeros(64, dtype=np.float32)
    elif scenario == "full_mps_fallback":
        _model = _ModelWithRealisticParameterLabels("mps", "mps:0", fail_at_calls={1})
        cpu_model = _ModelWithRealisticParameterLabels("cpu", "cpu")
        cpu_entry = _entry(cpu_model)
        be = _backend(_entry(_model), chunk_s=20.0, context_s=3.0)
        monkeypatch.setattr(W, "load_model", lambda *args, **kwargs: cpu_entry)
        requested, audio = "mps", np.zeros(64, dtype=np.float32)
    elif scenario == "mixed_mps_cpu":
        _model = _ModelWithRealisticParameterLabels("mps", "mps:0", fail_at_calls={2})
        cpu_model = _ModelWithRealisticParameterLabels("cpu", "cpu")
        cpu_entry = _entry(cpu_model)
        be = _backend(_entry(_model), chunk_s=0.01, context_s=0.0)
        monkeypatch.setattr(W, "load_model", lambda *args, **kwargs: cpu_entry)
        requested = "mps"
        audio = np.random.default_rng(6002).standard_normal(640).astype(np.float32)
    else:
        raise AssertionError(scenario)

    before = {
        "runtime": AR._runtime_snapshot(be),
        "notes": [str(n) for n in (getattr(be, "notes", None) or [])],
    }
    emission = be.emissions(audio, origin_samples=64)
    after = {"runtime": AR._runtime_snapshot(be)}
    receipt = AR._ctc_execution_receipt(
        be, before, after, requested_backend_device=requested, injected=False,
    )
    component = {**receipt, "kind": "ctc_emission", "state": "computed"}
    summary = AR._execution_summary(requested, [component])
    return be, _model, audio, emission, receipt, summary


def _persist_and_reload(tmp_path, be, audio, emission, execution_record):
    info = be.info()
    key = emission_cache_key(
        hashlib.sha256(audio.tobytes()).hexdigest(),
        "original",
        int(audio.size),
        info,
        be.chunk_s,
        be.context_s,
        "pcm16->float32:16000",
    )
    cache = EmissionCache(tmp_path / "emissions")
    cache.put(key, emission, info, complete=True, execution=execution_record)
    loaded = cache.get_with_meta(key)
    assert loaded is not None
    cached, meta = loaded
    np.testing.assert_array_equal(cached.logp, emission.logp)
    # Cache metadata is JSON; round-trip it to keep the persistence assertions explicit.
    return json.loads(json.dumps(meta["execution"]))


def _assert_no_rocm_fallback(be, receipt, service_record, summary):
    snapshot = AR._runtime_snapshot(be)
    assert snapshot is not None
    counters = snapshot["counters"]
    for name in (
        "cpu_fallback_attempts",
        "cpu_fallback_segments",
        "cpu_fallback_child_forward_calls",
        "cpu_fallback_workers_reaped",
        "recovery_used",
        "recovery_forward_calls",
    ):
        assert counters[name] == 0
    delta = receipt["evidence"]["runtime_counters_delta"]
    assert all(value == 0 for value in delta.values())
    assert receipt["mps_local_fallback"]["worker_isolated"] is False
    assert service_record["verification"]["cpu_fallback_completed_segments"] == 0
    assert service_record["mps_local_fallback"]["worker_isolated"] is False
    assert summary["mps_local_fallback"]["worker_isolated"] is False
    assert "rocm" not in receipt["source"]
    assert "rocm" not in service_record["source"]
    assert not any("ROCm" in note for note in getattr(be, "notes", []))


@pytest.mark.parametrize(
    ("scenario", "expected_device", "expected_source"),
    [
        ("pure_mps", "mps", "ctc_mps_parent"),
        ("pure_cpu", "cpu", "ctc_cpu_parent"),
    ],
)
def test_pure_device_evidence_and_successful_no_fallback(
    monkeypatch, tmp_path, scenario, expected_device, expected_source,
):
    be, _model, audio, emission, receipt, summary = _compute_and_receipt(
        monkeypatch, scenario=scenario,
    )
    assert receipt["effective_device"] == expected_device
    assert receipt["actual_devices"] == [expected_device]
    assert receipt["device_verified"] is True
    assert receipt["executed"] is True
    assert receipt["fallback_used"] is False
    assert receipt["mps_fallback_used"] is False
    assert receipt["mps_local_fallback"]["used"] is False
    assert receipt["mps_local_fallback"]["kind"] is None
    assert receipt["source"] == expected_source
    assert receipt["evidence"]["model_param_buffer_devices"] == [expected_device]
    assert receipt["evidence"]["ordered_executed_devices"] == [expected_device]

    assert summary["effective_device"] == expected_device
    assert summary["actual_devices"] == [expected_device]
    assert summary["device_verified"] is True
    assert summary["fallback_used"] is False
    assert summary["mps_fallback_used"] is False

    raw = be.execution_evidence()
    service_record = _cache_execution_record(be.info(), raw)
    assert service_record is not None
    assert service_record["effective_device"] == expected_device
    assert service_record["actual_devices"] == [expected_device]
    assert service_record["device_verified"] is True
    assert service_record["fallback_used"] is False
    assert service_record["mps_fallback_used"] is False
    assert service_record["mps_local_fallback"]["used"] is False
    persisted = _persist_and_reload(tmp_path, be, audio, emission, service_record)
    for key in (
        "requested_device", "effective_device", "actual_devices",
        "fallback_used", "mps_fallback_used", "mps_local_fallback",
    ):
        assert persisted[key] == service_record[key]
    _assert_no_rocm_fallback(be, receipt, service_record, summary)


def test_mixed_mps_then_cpu_uses_ordered_facts_not_final_cpu_parameter(
    monkeypatch, tmp_path,
):
    be, _model, audio, emission, receipt, summary = _compute_and_receipt(
        monkeypatch, scenario="mixed_mps_cpu",
    )
    # Final model placement is CPU, but completed forward calls span both.
    assert receipt["evidence"]["model_param_buffer_devices"] == ["cpu"]
    assert receipt["evidence"]["ordered_executed_devices"] == ["mps", "cpu"]
    assert receipt["effective_device"] == "mixed"
    assert receipt["actual_devices"] == ["mps", "cpu"]
    assert receipt["device_verified"] is True
    assert receipt["fallback_used"] is True
    assert receipt["mps_fallback_used"] is True
    assert receipt["mps_local_fallback"] == {
        "used": True,
        "partial": True,
        "kind": "partial_mixed_mps_cpu",
        "actual_devices": ["mps", "cpu"],
        "worker_isolated": False,
        "source": "ctc_mps_cpu_partial_fallback",
    }
    assert receipt["source"] == "ctc_mps_cpu_partial_fallback"

    assert summary["effective_device"] == "mixed"
    assert summary["device_verified"] is True
    assert summary["actual_devices"] == ["mps", "cpu"]
    assert summary["fallback_used"] is True
    assert summary["mps_fallback_used"] is True
    assert summary["mps_local_fallback"]["partial"] is True
    assert summary["mps_local_fallback"]["kind"] == "partial_mixed_mps_cpu"

    raw = be.execution_evidence()
    service_record = _cache_execution_record(be.info(), raw)
    assert service_record is not None
    assert service_record["effective_device"] == "mixed"
    assert service_record["actual_devices"] == ["mps", "cpu"]
    assert service_record["device_verified"] is True
    assert service_record["fallback_used"] is True
    assert service_record["mps_fallback_used"] is True
    assert service_record["mps_local_fallback"]["partial"] is True
    assert service_record["mps_local_fallback"]["kind"] == "partial_mixed_mps_cpu"
    persisted = _persist_and_reload(tmp_path, be, audio, emission, service_record)
    assert persisted["effective_device"] == "mixed"
    assert persisted["actual_devices"] == ["mps", "cpu"]
    assert persisted["fallback_used"] is True
    assert persisted["mps_local_fallback"]["partial"] is True
    assert persisted["evidence"]["actual_device"] == "mixed"
    assert persisted["evidence"]["actual_devices"] == ["mps", "cpu"]
    _assert_no_rocm_fallback(be, receipt, service_record, summary)


def test_full_mps_local_fallback_is_separate_from_rocm_fallback(monkeypatch, tmp_path):
    be, _model, audio, emission, receipt, summary = _compute_and_receipt(
        monkeypatch, scenario="full_mps_fallback",
    )
    assert receipt["effective_device"] == "cpu"
    assert receipt["actual_devices"] == ["cpu"]
    assert receipt["device_verified"] is True
    assert receipt["fallback_used"] is True
    assert receipt["mps_fallback_used"] is True
    assert receipt["mps_local_fallback"]["used"] is True
    assert receipt["mps_local_fallback"]["partial"] is False
    assert receipt["mps_local_fallback"]["kind"] == "full_mps_to_cpu"
    assert receipt["source"] == "ctc_mps_cpu_fallback"
    assert summary["effective_device"] == "cpu"
    assert summary["actual_devices"] == ["cpu"]
    assert summary["mps_local_fallback"]["kind"] == "full_mps_to_cpu"

    service_record = _cache_execution_record(be.info(), be.execution_evidence())
    assert service_record is not None
    assert service_record["requested_device"] == "mps"
    assert service_record["effective_device"] == "cpu"
    assert service_record["actual_devices"] == ["cpu"]
    assert service_record["device_verified"] is True
    assert service_record["fallback_used"] is True
    assert service_record["mps_fallback_used"] is True
    assert service_record["mps_local_fallback"]["used"] is True
    assert service_record["mps_local_fallback"]["partial"] is False
    assert service_record["mps_local_fallback"]["kind"] == "full_mps_to_cpu"
    _assert_no_rocm_fallback(be, receipt, service_record, summary)


def test_mixed_declaration_without_ordered_facts_stays_unverified():
    class AmbiguousBackend:
        device = "mps"
        notes: list[str] = []
        _entry = {"model": _ModelWithRealisticParameterLabels("cpu", "cpu")}

        def execution_evidence(self):
            return {
                "requested_device": "mps",
                "actual_device": "mixed",
                "model_device_verified": False,
                "cpu_fallback_active": False,
                "cpu_fallback_completed_segments": 0,
            }

        def info(self):
            return types.SimpleNamespace(extra={"device": "cpu"}, profile="fake")

    backend = AmbiguousBackend()
    before = {"runtime": AR._runtime_snapshot(backend), "notes": []}
    after = {"runtime": AR._runtime_snapshot(backend)}
    receipt = AR._ctc_execution_receipt(
        backend, before, after, requested_backend_device="mps", injected=False,
    )
    assert receipt["device_verified"] is False
    assert receipt["effective_device"] is None
    assert receipt["actual_devices"] == []
    assert receipt["fallback_used"] is False
    assert receipt["mps_fallback_used"] is False
    assert receipt["source"] == "backend_without_verifiable_placement"
    service_record = _cache_execution_record(backend.info(), backend.execution_evidence())
    assert service_record is not None
    assert service_record["device_verified"] is False
    assert service_record["effective_device"] == "mixed"
    assert service_record["actual_devices"] == []
    assert service_record["device_verified"] is False
    assert service_record["fallback_used"] is False
    assert service_record["mps_fallback_used"] is False


def test_listening_pipeline_exposes_mixed_mps_and_historical_cache_provenance(
    tmp_path, monkeypatch,
):
    from kara_align.align import backends

    h = _project(tmp_path)
    mps_model = _ModelWithRealisticParameterLabels("mps", "mps:0", fail_at_calls={2})
    cpu_model = _ModelWithRealisticParameterLabels("cpu", "cpu")
    cpu_entry = _entry(cpu_model)
    be = _backend(_entry(mps_model), chunk_s=0.01, context_s=0.0)
    monkeypatch.setattr(W, "_import_ml", lambda: (_FakeTorch(), types.SimpleNamespace()))
    monkeypatch.setattr(backends, "get_backend", lambda config: be)
    monkeypatch.setattr(W, "load_model", lambda *args, **kwargs: cpu_entry)

    first = AR.analyze_audio_readings(
        h, preset="mms-dict", device="mps", use_ctc_verify=True,
    )
    meta = first["audio_meta"]
    assert meta["requested_device"] == "mps"
    assert meta["effective_device"] == "mixed"
    assert meta["actual_devices"] == ["mps", "cpu"]
    assert meta["device_verified"] is True
    assert meta["fallback_used"] is True
    assert meta["mps_fallback_used"] is True
    assert meta["mps_local_fallback"]["partial"] is True
    assert meta["mps_local_fallback"]["kind"] == "partial_mixed_mps_cpu"
    assert meta["cache_hit"] is False
    assert mps_model.calls == 2 and mps_model.devices == ["mps", "mps"]
    assert cpu_model.calls > 0 and set(cpu_model.devices) == {"cpu"}
    component = meta["execution_evidence"]["components"][0]
    assert component["state"] == "computed"
    assert component["effective_device"] == "mixed"
    assert component["actual_devices"] == ["mps", "cpu"]
    assert component["source"] == "ctc_mps_cpu_partial_fallback"
    assert component["mps_local_fallback"]["worker_isolated"] is False
    assert component["evidence"]["runtime_counters_delta"]["cpu_fallback_segments"] == 0

    reused = AR.analyze_audio_readings(
        h, preset="mms-dict", device="mps", use_ctc_verify=True,
    )
    cached_meta = reused["audio_meta"]
    assert cached_meta["cache_hit"] is True
    assert cached_meta["effective_device"] is None
    assert cached_meta["actual_devices"] == []
    assert cached_meta["device_verified"] is False
    assert cached_meta["fallback_used"] is False
    assert cached_meta["mps_fallback_used"] is False
    assert cached_meta["mps_local_fallback"]["used"] is False
    cached_component = cached_meta["execution_evidence"]["components"][0]
    assert cached_component["state"] == "cache_hit"
    assert cached_component["executed"] is False
    assert cached_component["actual_devices"] == []
    assert cached_component["mps_fallback_used"] is False
    assert cached_component["source"] == "emission_cache"
    stored = cached_component["stored_receipt"]
    assert stored["effective_device"] == "mixed"
    assert stored["actual_devices"] == ["mps", "cpu"]
    assert stored["fallback_used"] is True
    assert stored["mps_local_fallback"]["partial"] is True
    assert stored["mps_local_fallback"]["worker_isolated"] is False


def test_service_alignment_persists_mps_local_fallback_without_rocm(
    tmp_path, monkeypatch,
):
    from kara_align import service as S
    from kara_align.project import store

    h = _project(tmp_path)
    mps_model = _ModelWithRealisticParameterLabels("mps", "mps:0", fail_at_calls={2})
    cpu_model = _ModelWithRealisticParameterLabels("cpu", "cpu")
    be = _backend(_entry(mps_model), chunk_s=0.01, context_s=0.0)
    monkeypatch.setattr(W, "_import_ml", lambda: (_FakeTorch(), types.SimpleNamespace()))
    monkeypatch.setattr(W, "load_model", lambda *args, **kwargs: _entry(cpu_model))

    result = S.run_align(h, backend=be)
    raw = result.stats["execution_evidence"]
    assert raw["actual_device"] == "mixed"
    assert raw["actual_devices"] == ["mps", "cpu"]

    metas = [
        json.loads(path.read_text("utf-8"))
        for path in store.cache_dir("emissions").rglob("*.json")
    ]
    execution_records = [meta["execution"] for meta in metas if "execution" in meta]
    assert len(execution_records) == 1
    stored = execution_records[0]
    assert stored["requested_device"] == "mps"
    assert stored["effective_device"] == "mixed"
    assert stored["actual_devices"] == ["mps", "cpu"]
    assert stored["device_verified"] is True
    assert stored["fallback_used"] is True
    assert stored["mps_fallback_used"] is True
    assert stored["mps_local_fallback"]["partial"] is True
    assert stored["mps_local_fallback"]["kind"] == "partial_mixed_mps_cpu"
    assert stored["verification"]["cpu_fallback_completed_segments"] == 0
    assert "rocm" not in stored["source"]
    assert raw["cpu_fallback_completed_segments"] == 0
    assert raw["cpu_fallback_active"] is False
