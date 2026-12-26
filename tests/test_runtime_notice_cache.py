"""Service-level fail-closed cache behavior around pending ROCm recovery."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from kara_align import service as S
from kara_align.align.backends.fake import ScriptedBackend
from kara_align.align.emission_cache import EmissionCache, emission_cache_key
from kara_align.project import store
from kara_align.runtime_notices import (
    merge_notice,
    notice_scope,
    publish_runtime_notice,
)

SCRIPT = [
    ("ki", 1000, 1200), ("mi", 1200, 1400), ("to", 1400, 1700),
    ("a", 3000, 3200), ("ru", 3200, 3400), ("i", 3400, 3600), ("ta", 3600, 3900),
]
LRC = "[ti:test]\n[offset:500]\n[00:01.50]きみと\n[00:03.50]あるいた\n"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ScriptedBackend, "default_script", SCRIPT)


def _project(tmp_path):
    h = S.create_dir(tmp_path / "proj", "t", "plain")
    S.update_settings(h, config={"backend": "scripted"})
    preview = S.parse_lyrics(h, LRC, origin="paste")
    assert preview["error"] is None
    S.apply_lyrics(h, preview["preview_id"])
    path = tmp_path / "song.wav"
    rng = np.random.default_rng(0)
    sf.write(path, (rng.standard_normal(22050 * 6) * 0.05).astype(np.float32), 22050)
    S.add_audio(h, path, "original")
    return h


class RecoveryBackend(ScriptedBackend):
    """Fake backend matching Wav2Vec2's pending -> resolved evidence contract."""

    def __init__(self, mode: str):
        super().__init__(SCRIPT)
        assert mode in {"normal", "recover", "stuck", "fail"}
        self.mode = mode
        self.pending = mode in {"recover", "stuck", "fail"}
        self.had_fallback = False
        self.calls = 0

    def info(self):
        base = super().info()
        extra = dict(base.extra)
        extra["device"] = "cpu" if self.pending or self.had_fallback else "cuda:0"
        extra["source_identity"] = "fake://wav2vec2-rocm"
        extra["source_fingerprint"] = "a" * 64
        if self.pending:
            extra["gpu_recovery_pending"] = True
            extra["gpu_recovery_stage"] = "gpu_forward"
        elif self.had_fallback:
            extra.update({
                "gpu_recovery_pending": False,
                "actual_device": "cpu",
                "cpu_fallback_active": True,
                "cpu_fallback_attempts": 1,
                "cpu_fallback_completed_segments": 1,
                "cpu_fallback_workers_reaped": 1,
                "model_device_verified": True,
                "failed_device": "rocm:0",
            })
        return base.model_copy(update={"extra": extra})

    def execution_evidence(self):
        if self.pending:
            return {
                "requested_device": "rocm:0", "failed_device": "rocm:0", "actual_device": None,
                "gpu_recovery_pending": True, "cpu_fallback_active": False,
                "cpu_fallback_attempts": 1, "cpu_fallback_completed_segments": 0,
                "cpu_fallback_workers_reaped": 0, "last_notice_id": "rocm-fallback-1",
                "last_notice_state": "active", "model_device_verified": False,
            }
        if self.had_fallback:
            return {
                "requested_device": "rocm:0", "failed_device": "rocm:0", "actual_device": "cpu",
                "gpu_recovery_pending": False, "cpu_fallback_active": True,
                "cpu_fallback_attempts": 1, "cpu_fallback_completed_segments": 1,
                "cpu_fallback_workers_reaped": 1, "last_notice_id": "rocm-fallback-1",
                "last_notice_state": "resolved", "model_device_verified": True,
            }
        return {
            "requested_device": "rocm:0", "failed_device": None, "actual_device": "cuda:0",
            "gpu_recovery_pending": False, "cpu_fallback_active": False,
            "cpu_fallback_attempts": 0, "cpu_fallback_completed_segments": 0,
            "cpu_fallback_workers_reaped": 0, "last_notice_id": None,
            "last_notice_state": "idle", "model_device_verified": True,
        }

    def emissions(self, audio: np.ndarray, origin_samples: int = 0, cancel=None, progress=None):
        self.calls += 1
        if self.mode == "fail":
            publish_runtime_notice(
                "rocm_cpu_fallback", notice_id="rocm-fallback-1", stage="cpu_failed",
                reason="cpu_fallback_failed", state="failed",
                message="独立 CPU 回退也未完成；任务已失败",
            )
            raise RuntimeError("fallback failed")
        emission = super().emissions(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
        if self.mode == "recover":
            self.pending = False
            self.had_fallback = True
        return emission


class DelayedRecoveryBackend(RecoveryBackend):
    """Preflight looks healthy; reading sample_rate triggers the first GPU load."""

    def __init__(self):
        super().__init__("normal")
        self.triggered = False

    @property
    def sample_rate(self) -> int:
        if not self.triggered:
            self.triggered = True
            self.pending = True
            publish_runtime_notice(
                "rocm_cpu_fallback", notice_id="rocm-fallback-delayed",
                stage="gpu_load", reason="rocm_load_failure", state="pending",
                message="ROCm GPU 加速失败，正在启动独立 CPU 回退",
            )
        return self._sr

    def emissions(self, audio, origin_samples=0, cancel=None, progress=None):
        publish_runtime_notice(
            "rocm_cpu_fallback", notice_id="rocm-fallback-delayed",
            stage="cpu_loading", reason="rocm_load_failure", state="active",
            message="正在使用独立 CPU 进程继续任务",
        )
        emission = super().emissions(
            audio, origin_samples=origin_samples, cancel=cancel, progress=progress,
        )
        self.pending = False
        self.had_fallback = True
        publish_runtime_notice(
            "rocm_cpu_fallback", notice_id="rocm-fallback-delayed",
            stage="cpu_completed", reason="rocm_load_failure", state="resolved",
            message="已用 CPU 完成本次任务，无需重复操作",
        )
        return emission


def _cache_key(h, backend: RecoveryBackend, audio_role: str = "original") -> str:
    asset = h.project.asset(audio_role)
    info = backend.info()
    return emission_cache_key(
        asset.sha256, audio_role, asset.origin_offset_samples, info,
        h.project.config.chunk_s, h.project.config.context_s,
        f"resample_poly->{backend.sample_rate}",
    )


def _cache_entry(h, key: str):
    return EmissionCache(store.cache_dir("emissions")).get_with_meta(key)


def test_pending_recovery_bypasses_cache_and_stores_final_cpu_evidence(tmp_path):
    h = _project(tmp_path)
    normal = RecoveryBackend("normal")
    normal_result = S.run_align(h, backend=normal)
    assert normal.calls == 1
    key = _cache_key(h, normal)
    first = _cache_entry(h, key)
    assert first is not None
    assert first[1]["execution"]["fallback_used"] is False
    assert first[1]["execution"]["effective_device"] == "cuda:0"
    assert normal_result.stats["execution_evidence"]["actual_device"] == "cuda:0"

    # A pre-existing emission entry must not mask the pending recovery attempt.
    recovering = RecoveryBackend("recover")
    recovered = S.run_align(h, backend=recovering)
    assert recovering.calls == 1
    assert recovered.backend.extra["gpu_recovery_pending"] is False
    assert recovered.backend.extra["actual_device"] == "cpu"
    assert recovered.backend.extra["source_fingerprint"] == normal.info().extra["source_fingerprint"]
    evidence = recovered.stats["execution_evidence"]
    assert evidence["actual_device"] == "cpu" and evidence["cpu_fallback_active"] is True
    after = _cache_entry(h, key)
    assert after is not None
    receipt = after[1]["execution"]
    assert receipt["schema"] == 1 and receipt["cache_hit"] is False and receipt["executed"] is True
    assert receipt["effective_device"] == "cpu" and receipt["fallback_used"] is True
    assert receipt["device_verified"] is True
    assert receipt["requested_device"] == "rocm:0"
    assert receipt["source"] == "backend.execution_evidence"
    assert receipt["evidence"]["cpu_fallback_completed_segments"] == 1
    assert after[1]["provenance"] == first[1]["provenance"]

    # After recovery is resolved, the cached CPU evidence is reusable by the same snapshot.
    fresh = RecoveryBackend("normal")
    reused = S.run_align(h, backend=fresh)
    assert fresh.calls == 0
    assert reused.id != recovered.id


def test_delayed_sample_rate_gpu_failure_cannot_hit_preflight_cache(tmp_path):
    """Regression for the real service sequence: info() then first load via sample_rate."""
    h = _project(tmp_path)
    normal = RecoveryBackend("normal")
    S.run_align(h, backend=normal)
    assert normal.calls == 1
    key = _cache_key(h, normal)
    before = _cache_entry(h, key)
    assert before is not None

    delayed = DelayedRecoveryBackend()
    assert "gpu_recovery_pending" not in (delayed.info().extra or {})
    history: list[tuple[str, int]] = []
    bucket: list[dict] = []

    def sink(notice: dict) -> dict:
        merged = merge_notice(bucket, notice)
        bucket[:] = merged
        current = next(item for item in merged if item["id"] == notice["id"])
        history.append((current["state"], current["sequence"]))
        return current

    with notice_scope(sink):
        result = S.run_align(h, backend=delayed)

    assert delayed.triggered is True
    assert delayed.calls == 1, "cached preflight result bypassed the required CPU fallback"
    evidence = result.stats["execution_evidence"]
    assert evidence["actual_device"] == "cpu"
    assert evidence["cpu_fallback_active"] is True
    assert evidence["cpu_fallback_attempts"] == 1
    assert evidence["cpu_fallback_completed_segments"] == 1
    assert history == [("pending", 1), ("active", 2), ("resolved", 3)]
    after = _cache_entry(h, key)
    assert after is not None
    assert after[1]["execution"]["fallback_used"] is True
    assert after[1]["execution"]["effective_device"] == "cpu"


def test_pending_recovery_that_never_resolves_is_never_cached(tmp_path):
    h = _project(tmp_path)
    first = RecoveryBackend("stuck")
    result = S.run_align(h, backend=first)
    assert first.calls == 1
    assert result.backend.extra["gpu_recovery_pending"] is True
    assert result.stats["execution_evidence"]["gpu_recovery_pending"] is True
    key = _cache_key(h, first)
    assert _cache_entry(h, key) is None

    second = RecoveryBackend("stuck")
    S.run_align(h, backend=second)
    assert second.calls == 1
    assert _cache_entry(h, key) is None


def test_failed_recovery_preserves_cached_success_and_terminal_notice(tmp_path):
    h = _project(tmp_path)
    normal = RecoveryBackend("normal")
    good = S.run_align(h, backend=normal)
    key = _cache_key(h, normal)
    before = _cache_entry(h, key)
    assert before is not None
    assert before[1]["execution"]["fallback_used"] is False

    bucket: list[dict] = []

    def sink(notice: dict) -> dict:
        merged = merge_notice(bucket, notice)
        bucket[:] = merged
        return next((item for item in merged if item["id"] == notice["id"]), notice)

    failing = RecoveryBackend("fail")
    with notice_scope(sink):
        with pytest.raises(RuntimeError, match="fallback failed"):
            S.run_align(h, backend=failing)
        # A late/incorrect success for the same attempt cannot rewrite its failed terminal state.
        returned = publish_runtime_notice(
            "rocm_cpu_fallback", notice_id="rocm-fallback-1", stage="cpu_completed",
            reason="cpu_fallback_failed", state="resolved",
            message="独立 CPU 回退也未完成；任务已失败",
        )
    assert failing.calls == 1
    assert returned["state"] == "failed" and returned["stage"] == "cpu_failed"
    assert returned["reason"] == "cpu_fallback_failed" and returned["revision"] == 1
    assert [(n["state"], n["sequence"]) for n in bucket] == [("failed", 1)]
    assert h.project.active_result_id == good.id
    assert len(h.project.results) == 1
    after = _cache_entry(h, key)
    assert after is not None and after[1] == before[1]
