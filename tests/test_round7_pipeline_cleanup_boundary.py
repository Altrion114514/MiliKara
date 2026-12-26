"""Pipeline integration boundary for unconfirmed separation worker cleanup."""
from types import SimpleNamespace

import pytest

from kara_align import pipeline as P
from kara_align.audio.separation import SeparationCleanupError


def _task():
    return SimpleNamespace(
        mode="align",
        simple=SimpleNamespace(
            separate=True,
            separation_preset="melband-roformer",
            separation_device="auto",
        ),
    )


def _patch_optional_stage(monkeypatch, exc):
    task = _task()
    handle = SimpleNamespace()

    def fail(*args, **kwargs):
        raise exc

    monkeypatch.setattr(P, "_handle", lambda q, t: handle)
    monkeypatch.setattr(P, "_stems_match", lambda h: False)
    monkeypatch.setattr(P, "_holder", lambda t, role: object())
    monkeypatch.setattr(P, "_warn", lambda t, message: None)
    monkeypatch.setattr(P.S, "run_separation", fail)
    monkeypatch.setattr(P, "run_heavy", lambda action, report, cancel, holder: action())
    monkeypatch.setitem(
        __import__("sys").modules,
        "kara_align.audio.separation",
        SimpleNamespace(ensure_available=lambda: "available"),
    )
    return task


def test_unconfirmed_cleanup_is_marked_non_degradable():
    exc = SeparationCleanupError("worker tree not proven empty")
    assert exc.cleanup is True
    assert exc.reason_code == "cleanup_unconfirmed"
    assert P._must_not_degrade(exc) is True
    # Also survives an optional-stage wrapper exception.
    assert P._must_not_degrade(RuntimeError("outer")) is False
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = exc
    assert P._must_not_degrade(wrapped) is True


def test_optional_separation_stage_does_not_swallow_cleanup_failure(monkeypatch):
    task = _patch_optional_stage(
        monkeypatch, SeparationCleanupError("worker tree not proven empty"),
    )
    with pytest.raises(SeparationCleanupError, match="not proven empty"):
        P.stage_separate(None, task, task, None, lambda *a: None)


def test_optional_separation_stage_still_degrades_ordinary_failure(monkeypatch):
    task = _patch_optional_stage(monkeypatch, RuntimeError("model file is corrupt"))
    result = P.stage_separate(None, task, task, None, lambda *a: None)
    assert result == P.SKIPPED_ON_ERROR
