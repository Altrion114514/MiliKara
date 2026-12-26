"""P1-11 contract tests for persistent emission-cache provenance.

These are local, deterministic cache tests: no model files, GPUs, network or
worker processes are involved.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.align import emission_cache as ec
from kara_align.align.emission_cache import (
    CACHE_FORMAT,
    PROVENANCE_SCHEMA,
    EmissionCache,
    emission_cache_key,
    emission_cache_provenance,
)
from kara_align.interfaces import Cancelled, CancelToken, Emission
from kara_align.models import BackendInfo, stable_hash
from kara_align.timebase import FrameMap

FP_A = "a" * 64
FP_B = "b" * 64
SRC_A = "/snapshots/mms-ja/snapshot-a"
SRC_B = "/snapshots/mms-ja/snapshot-b"


def _info(**overrides) -> BackendInfo:
    extra = {
        "device": "cpu",
        "source_identity": SRC_A,
        "source_fingerprint": FP_A,
        "delimiter_as_blank": True,
        "chunk_s": 20.0,
        "context_s": 3.0,
        "normalization": "global_zero_mean_unit_variance",
    }
    extra.update(overrides)
    return BackendInfo(
        name="wav2vec2-ctc",
        model_id="org/mms-ja",
        model_revision="rev-1",
        profile="ja-hepburn",
        sample_rate=16000,
        frame_hop_samples=320,
        extra=extra,
    )


def _key(info: BackendInfo, **overrides) -> str:
    args = {
        "audio_sha256": "1" * 64,
        "role": "original",
        "origin_samples": 0,
        "backend_info": info,
        "chunk_s": 20.0,
        "context_s": 3.0,
        "resample_desc": "resample_poly->16000",
    }
    args.update(overrides)
    return emission_cache_key(**args)


def _emission(logp=None, *, blank_id=0, sample_rate=16000, hop_samples=320) -> Emission:
    if logp is None:
        logp = np.log(np.full((5, 4), 0.25, dtype=np.float32))
    return Emission(
        logp=logp,
        frame_map=FrameMap(sample_rate, hop_samples, 7, 11),
        blank_id=blank_id,
    )


def test_key_tracks_model_snapshot_identity_and_fingerprint():
    base = _key(_info())
    assert base == _key(_info())
    assert _key(_info(source_fingerprint=FP_B)) != base
    assert _key(_info(source_identity=SRC_B)) != base
    assert _key(_info(source_identity=SRC_B, source_fingerprint=FP_B)) != base
    assert _key(_info(source_fingerprint=FP_B)) != _key(_info(source_identity=SRC_B))

    # A structured copy of the model-cache binding carries the same stable
    # identity/fingerprint contract; mutable runtime fields on it are ignored.
    binding = SimpleNamespace(identity=SRC_A, fingerprint=FP_A, pid=12345, notice_id="n-9")
    carried = _info()
    carried.extra.pop("source_identity")
    carried.extra.pop("source_fingerprint")
    carried.extra["model_source"] = binding
    assert _key(carried) == base


@pytest.mark.parametrize("changes", [
    {"device": "cuda:0"}, {"notes": ["changed after attempt 2"]},
    {"worker_pid": 4321}, {"pid": 9876}, {"attempt": 3},
    {"attempt_id": "attempt-17"}, {"retry_count": 8}, {"fault_count": 4},
    {"notice": "fallback succeeded"}, {"notices": ["fault", "retry"]},
    {"notification_id": "notice-22"}, {"job_id": "job-xyz"},
    {"started_at": "later", "duration_ms": 991},
], ids=lambda item: next(iter(item)))
def test_execution_details_never_change_semantic_key(changes):
    assert _key(_info(**changes)) == _key(_info())


def test_nested_volatile_execution_details_are_stripped_recursively():
    one = _info(runtime={"phase": "decode", "worker_pid": 1, "attempt": 1, "notice_id": "a"})
    two = _info(runtime={"phase": "decode", "worker_pid": 2, "attempt": 9, "notice_id": "b"})
    assert _key(one) == _key(two)
    changed = _info(runtime={"phase": "different", "worker_pid": 2})
    assert _key(changed) != _key(one)


@pytest.mark.parametrize("overrides", [
    {"audio_sha256": "2" * 64},
    {"role": "vocals"},
    {"origin_samples": 160},
    {"chunk_s": 10.0},
    {"context_s": 2.0},
    {"resample_desc": "soxr->16000"},
])
def test_audio_identity_and_parameters_remain_in_key(overrides):
    assert _key(_info(), **overrides) != _key(_info())


@pytest.mark.parametrize("change", [
    lambda info: info.model_copy(update={"model_id": "org/other"}),
    lambda info: info.model_copy(update={"model_revision": "rev-2"}),
    lambda info: info.model_copy(update={"profile": "other"}),
    lambda info: info.model_copy(update={"name": "mms-ja"}),
    lambda info: info.model_copy(update={"frame_hop_samples": 160}),
    lambda info: _info(delimiter_as_blank=False),
    lambda info: _info(normalization="per_chunk"),
    lambda info: _info(chunk_s=10.0),
], ids=["model", "revision", "profile", "backend", "hop", "delimiter", "normalization", "extra-chunk"])
def test_model_and_stable_extra_config_remain_in_key(change):
    info = _info()
    assert _key(change(info)) != _key(info)


def test_partial_source_identifier_is_not_reported_as_bound():
    info = _info(source_fingerprint=None)
    provenance = emission_cache_provenance(info)
    assert provenance["source_identity"] == SRC_A
    assert provenance["source_fingerprint"] is None
    assert provenance["source_bound"] is False


def test_persisted_provenance_and_roundtrip(tmp_path):
    cache = EmissionCache(tmp_path / "emissions")
    info = _info()
    key = _key(info)
    original = _emission()
    cache.put(key, original, info, complete=True)

    assert original.cache_key == key
    assert cache.has(key)
    got = cache.get(key)
    assert got is not None and got.cache_key == key
    assert got.logp.dtype == np.float32
    assert got.blank_id == 0
    assert got.frame_map == original.frame_map
    np.testing.assert_array_equal(got.logp, original.logp)

    npz, meta_path = cache._paths(key)
    meta = json.loads(meta_path.read_text("utf-8"))
    assert CACHE_FORMAT == 2
    assert meta["format"] == CACHE_FORMAT and meta["complete"] is True
    assert meta["key"] == key
    assert meta["logp_dtype"] == "float32"
    assert meta["logp_sha256"] == hashlib.sha256(original.logp.tobytes()).hexdigest()
    assert meta["provenance"] == emission_cache_provenance(info)
    assert meta["provenance"]["schema"] == PROVENANCE_SCHEMA
    assert meta["provenance"]["source_identity"] == SRC_A
    assert meta["provenance"]["source_fingerprint"] == FP_A
    assert meta["provenance"]["source_bound"] is True
    assert meta["provenance_digest"] == stable_hash(
        {"key": key, "provenance": meta["provenance"]}, n=64,
    )
    # Runtime-only details are neither trusted in the key nor persisted in
    # the diagnostic backend copy.
    assert "device" not in meta["backend"]["extra"]
    assert not list(cache.root.rglob("*.tmp"))
    assert cache.size_bytes() == npz.stat().st_size + meta_path.stat().st_size


def test_format_1_legacy_entry_is_ignored_and_not_migrated(tmp_path):
    cache = EmissionCache(tmp_path / "emissions")
    key = "legacy-key-0123456789abcdef012345"
    npz, meta_path = cache._paths(key)
    npz.parent.mkdir(parents=True)
    emission = _emission()
    np.savez(npz, logp=emission.logp)
    # This is the shape written by the old cache: complete, but no source
    # binding, provenance signature or array digest.
    meta_path.write_text(json.dumps({
        "format": 1, "complete": True, "key": key,
        "num_frames": int(emission.logp.shape[0]), "vocab_size": int(emission.logp.shape[1]),
        "blank_id": 0,
        "frame_map": {"sample_rate": 16000, "hop_samples": 320,
                      "offset_samples": 7, "origin_samples": 11},
        "backend": None,
    }), "utf-8")
    assert cache.get(key) is None
    assert cache.has(key) is False
    npz.unlink()
    meta_path.unlink()


@pytest.mark.parametrize("complete", [False, None, 0, 1, "yes"])
def test_unconfirmed_or_cancelled_result_is_rejected(tmp_path, complete):
    cache = EmissionCache(tmp_path / "emissions")
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        token.check()
    emission = _emission()
    with pytest.raises(ValueError, match="不完整|未确认|取消"):
        cache.put("unconfirmed", emission, _info(), complete=complete or not token.cancelled)
    assert not cache.root.exists()
    assert emission.cache_key is None


@pytest.mark.parametrize("logp", [
    np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32),
    np.array([[np.inf, 0.0], [0.0, 0.0]], dtype=np.float32),
    np.array([[-np.inf, 0.0], [0.0, 0.0]], dtype=np.float32),
    np.empty((0, 4), dtype=np.float32),
    np.empty((4, 0), dtype=np.float32),
    np.ones(4, dtype=np.float32),
    np.ones((2, 2), dtype=np.int64),
    np.ones((2, 2), dtype=np.complex64),
], ids=["nan", "pos-inf", "neg-inf", "no-frames", "no-vocab", "not-2d", "integer", "complex"])
def test_nonfinite_empty_or_wrong_shape_emission_is_never_complete(tmp_path, logp):
    cache = EmissionCache(tmp_path / "emissions")
    emission = _emission(logp=logp)
    with pytest.raises(ValueError):
        cache.put("bad", emission, _info(), complete=True)
    assert not cache.root.exists()
    assert emission.cache_key is None


@pytest.mark.parametrize("emission", [
    _emission(blank_id=-1), _emission(blank_id=4),
    _emission(sample_rate=0), _emission(hop_samples=0),
], ids=["blank-negative", "blank-outside-vocab", "sample-rate-zero", "hop-zero"])
def test_invalid_emission_metadata_is_rejected(tmp_path, emission):
    cache = EmissionCache(tmp_path / "emissions")
    with pytest.raises(ValueError):
        cache.put("bad", emission, _info(), complete=True)
    assert not cache.root.exists()


def test_rejected_overwrite_preserves_existing_complete_entry(tmp_path):
    cache = EmissionCache(tmp_path / "emissions")
    key, info = _key(_info()), _info()
    good = _emission()
    cache.put(key, good, info, complete=True)
    _, meta_path = cache._paths(key)
    before = meta_path.read_bytes()

    invalid = _emission()
    invalid.logp[0, 0] = np.nan
    with pytest.raises(ValueError):
        cache.put(key, invalid, info, complete=True)
    with pytest.raises(ValueError):
        cache.put(key, _emission(), info, complete=False)

    assert meta_path.read_bytes() == before
    got = cache.get(key)
    assert got is not None
    np.testing.assert_array_equal(got.logp, good.logp)
    assert invalid.cache_key is None
    assert not list(cache.root.rglob("*.tmp"))


def test_tampered_metadata_or_swapped_provenance_is_rejected(tmp_path):
    cache = EmissionCache(tmp_path / "emissions")
    info = _info()
    key_a = _key(info)
    key_b = _key(info, audio_sha256="2" * 64)
    cache.put(key_a, _emission(), info, complete=True)
    cache.put(key_b, _emission(), info, complete=True)
    npz_a, meta_a = cache._paths(key_a)
    original_a = json.loads(meta_a.read_text("utf-8"))
    meta_b = json.loads(cache._paths(key_b)[1].read_text("utf-8"))

    def check_rejected(mutate):
        candidate = json.loads(json.dumps(original_a))
        mutate(candidate)
        meta_a.write_text(json.dumps(candidate), "utf-8")
        assert cache.get(key_a) is None
        assert cache.has(key_a) is False

    check_rejected(lambda m: m.update(complete=False))
    check_rejected(lambda m: m.update(format=1))
    check_rejected(lambda m: m.pop("provenance"))
    check_rejected(lambda m: m["provenance"].update(source_fingerprint=FP_B))
    check_rejected(lambda m: m["provenance"].update(source_bound=False))
    check_rejected(lambda m: m["provenance"].update(config_sha256="not-a-digest"))
    check_rejected(lambda m: m.update(provenance_digest="0" * 64))
    check_rejected(lambda m: m.update(key=key_b))
    check_rejected(lambda m: m.update(logp_sha256="0" * 64))
    check_rejected(lambda m: (m.update(provenance=meta_b["provenance"]),
                              m.update(provenance_digest=meta_b["provenance_digest"])))

    meta_a.write_text(json.dumps(original_a), "utf-8")
    assert cache.get(key_a) is not None
    with np.load(npz_a, allow_pickle=False) as z:
        changed = z["logp"].copy()
    changed[0, 0] = np.float32(0.123)
    np.savez(npz_a, logp=changed)
    assert cache.get(key_a) is None
    assert cache.has(key_a) is False


def test_publish_failure_never_leaves_complete_entry_or_tmp(tmp_path, monkeypatch):
    cache = EmissionCache(tmp_path / "emissions")
    key, info = _key(_info()), _info()
    emission = _emission()
    real_replace = ec.os.replace

    def fail_metadata_replace(src, dst):
        if str(dst).endswith(".json"):
            raise OSError("simulated disk failure before metadata publication")
        return real_replace(src, dst)

    monkeypatch.setattr(ec.os, "replace", fail_metadata_replace)
    with pytest.raises(OSError, match="simulated disk failure"):
        cache.put(key, emission, info, complete=True)
    assert cache.get(key) is None
    assert cache.has(key) is False
    assert not list(cache.root.rglob("*.tmp"))
    assert not list(cache.root.rglob("*.npz"))
    assert emission.cache_key is None
