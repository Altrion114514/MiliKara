"""Backend-generic runtime notices: context isolation, merge rules and queue persistence."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from kara_align import pipeline as P
from kara_align.interfaces import CancelToken
from kara_align.project.jobs import Job, JobManager
from kara_align.runtime_notices import (
    DEFAULT_NOTICE_LIMIT,
    NOTICE_ACTIVE,
    NOTICE_CANCELLED,
    NOTICE_FAILED,
    NOTICE_PENDING,
    NOTICE_RESOLVED,
    current_notice_owner,
    current_notice_sink,
    is_notice_open,
    merge_notice,
    new_notice_id,
    notice_scope,
    notice_snapshot_revision,
    notifications_array,
    publish_runtime_notice,
    settle_open_notices,
)
from kara_align.service import Workspace

REQUIRED_FIELDS = {
    "id", "kind", "stage", "reason", "message", "state", "meta", "created_at", "updated_at",
}


def _raw(nid: str, message: str = "", **extra: Any) -> dict[str, Any]:
    return {"id": nid, "message": message, **extra}


def _assert_notice_schema(notice: dict[str, Any]) -> None:
    assert REQUIRED_FIELDS <= notice.keys()
    assert isinstance(notice["meta"], dict)
    assert json.dumps(notice, ensure_ascii=False, allow_nan=False)
    assert datetime.fromisoformat(notice["created_at"]) <= datetime.fromisoformat(notice["updated_at"])


def _wait_until(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


# ------------------------------------------------------------------ protocol and context isolation


def test_notice_scope_routes_nested_sinks_and_restores_on_errors():
    outer: list[dict[str, Any]] = []
    inner: list[dict[str, Any]] = []
    failing: list[dict[str, Any]] = []
    assert current_notice_sink() is None

    with notice_scope(outer.append):
        assert current_notice_sink() is not None
        first = publish_runtime_notice(
            "rocm_fallback", notice_id="startup", stage="load", reason="device_probe",
            message="正在尝试 ROCm", state=NOTICE_PENDING, meta={"attempt": 1},
        )
        _assert_notice_schema(first)
        assert first["id"] == "startup" and first["state"] == "pending"
        assert len(outer) == 1 and outer[0] == first

        # Sinks and publishers never share mutable payload containers.
        outer[0]["meta"]["attempt"] = 99
        assert first["meta"]["attempt"] == 1

        with notice_scope(inner.append):
            nested = publish_runtime_notice(
                "rocm_fallback", notice_id="startup", stage="forward", reason="hip_error",
                message="ROCm 前向失败，回退 CPU", state=NOTICE_ACTIVE,
                meta={"attempt": 2, "temperature": float("nan"), "cache": Path("缓存")},
            )
            assert isinstance(nested["meta"]["temperature"], str)
            _assert_notice_schema(nested)
            assert len(inner) == 1 and len(outer) == 1

        assert current_notice_sink() is not None
        publish_runtime_notice(
            "rocm_fallback", notice_id="startup", stage="forward", reason="hip_error",
            message="已回退 CPU 并继续", state=NOTICE_ACTIVE,
        )
        assert len(inner) == 1 and len(outer) == 2

        with pytest.raises(RuntimeError, match="scope exits by exception"):
            with notice_scope(failing.append):
                publish_runtime_notice(
                    "rocm_fallback", notice_id="nested-failure", stage="forward",
                    reason="hip_error", message="nested",
                )
                raise RuntimeError("scope exits by exception")
        assert len(failing) == 1
        assert current_notice_sink() is not None  # restored after the exceptional nested scope
        publish_runtime_notice(
            "rocm_fallback", notice_id="after-error", stage="forward", reason="hip_error", message="继续",
        )
        assert [n["id"] for n in outer] == ["startup", "startup", "after-error"]

    assert current_notice_sink() is None
    outside = publish_runtime_notice(
        "rocm_fallback", notice_id="no-sink", stage="load", reason="device_probe", message="仅构造载荷",
    )
    _assert_notice_schema(outside)
    assert len(outer) == 3 and len(inner) == 1 and len(failing) == 1
    assert new_notice_id("rocm") != new_notice_id("rocm")
    assert new_notice_id("rocm").startswith("rocm-")


def test_notice_scopes_are_isolated_across_threads_and_asyncio_tasks():
    thread_count, rounds = 4, 4
    barrier = threading.Barrier(thread_count)
    sinks: dict[int, list[dict[str, Any]]] = {}
    errors: list[BaseException] = []

    def work(index: int) -> None:
        local: list[dict[str, Any]] = []
        sinks[index] = local
        try:
            with notice_scope(local.append):
                assert current_notice_sink() is not None
                barrier.wait(timeout=5)
                for turn in range(rounds):
                    publish_runtime_notice(
                        "rocm_fallback", notice_id=f"thread-{index}-{turn}", stage="forward",
                        reason="hip_error", message=f"thread {index}, turn {turn}",
                        state=NOTICE_PENDING if turn % 2 == 0 else NOTICE_ACTIVE,
                    )
                    barrier.wait(timeout=5)
        except BaseException as exc:  # surface worker failures in the test thread
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,), name=f"notice-test-{i}") for i in range(thread_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    for index in range(thread_count):
        assert [n["id"] for n in sinks[index]] == [f"thread-{index}-{turn}" for turn in range(rounds)]
    assert current_notice_sink() is None

    async def run_async():
        async def worker(label: str) -> list[dict[str, Any]]:
            local: list[dict[str, Any]] = []
            with notice_scope(local.append):
                assert current_notice_sink() is not None
                publish_runtime_notice(
                    "rocm_fallback", notice_id=f"async-{label}-a", stage="load",
                    reason="device_probe", message="pending", state=NOTICE_PENDING,
                )
                await asyncio.sleep(0)
                publish_runtime_notice(
                    "rocm_fallback", notice_id=f"async-{label}-b", stage="forward",
                    reason="hip_error", message="active", state=NOTICE_ACTIVE,
                )
                await asyncio.sleep(0)
            return local

        return await asyncio.gather(*(worker(label) for label in ("x", "y", "z")))

    results = asyncio.run(run_async())
    for label, events in zip(("x", "y", "z"), results):
        assert [n["id"] for n in events] == [f"async-{label}-a", f"async-{label}-b"]
    assert current_notice_sink() is None


# ------------------------------------------------------------------ merge, cap and JSON payloads


def test_notifications_array_and_merge_keep_order_deduplicate_and_cap():
    first = _raw(
        "a", "one", meta={"attempt": 1},
        created_at="2026-01-01T00:00:00.000+00:00", updated_at="2026-01-01T00:00:00.000+00:00",
    )
    second = _raw("b", "other", meta={"attempt": 1})
    update = _raw(
        "a", "two", meta={"attempt": 2},
        created_at="2026-01-02T00:00:00.000+00:00", updated_at="2026-01-02T00:00:00.000+00:00",
    )

    merged = notifications_array([None, "junk", first, second, update])
    assert [n["id"] for n in merged] == ["a", "b"]
    assert merged[0]["message"] == "two" and merged[0]["meta"] == {"attempt": 2}
    assert merged[0]["created_at"] == first["created_at"]  # original creation time stays first
    assert merged[0]["updated_at"] == update["updated_at"]
    assert first["message"] == "one" and first["meta"]["attempt"] == 1  # inputs untouched
    merged[0]["meta"]["attempt"] = 99
    assert update["meta"]["attempt"] == 2

    many = [_raw(f"n{i}", str(i)) for i in range(70)]
    kept = notifications_array(many)
    assert DEFAULT_NOTICE_LIMIT == 64 and len(kept) == 64
    assert [n["id"] for n in kept] == [f"n{i}" for i in range(6, 70)]
    assert [n["id"] for n in notifications_array(many, limit=20)] == [f"n{i}" for i in range(50, 70)]
    assert len(notifications_array(many, limit=0)) == 0

    appended = merge_notice(notifications_array([first, second]), update)
    assert [n["id"] for n in appended] == ["a", "b"]
    assert appended[0]["message"] == "two"
    assert [n["id"] for n in notifications_array([first, second])] == ["a", "b"]
    assert merge_notice([first], update, limit=0) == []

    capped: list[dict[str, Any]] = []
    for i in range(70):
        capped = merge_notice(capped, _raw(f"m{i}", "v1"))
    assert [n["id"] for n in capped] == [f"m{i}" for i in range(6, 70)]
    capped = merge_notice(capped, _raw("m50", "v2"))
    assert [n["id"] for n in capped] == [f"m{i}" for i in range(6, 70)]
    assert capped[44]["message"] == "v2"  # updated in place, not moved to the newest position
    assert [n["id"] for n in merge_notice([first, second], _raw("c", "three"), limit=2)] == ["b", "c"]


def test_notice_revisions_and_sequences_never_regress_on_stale_snapshots():
    bucket: list[dict[str, Any]] = []

    def sink(payload: dict[str, Any]) -> dict[str, Any]:
        bucket[:] = merge_notice(bucket, payload, owner_kind="task", owner_id="task-version")
        return next(n for n in bucket if n["id"] == payload["id"])

    with notice_scope(sink, owner_kind="task", owner_id="task-version"):
        pending = publish_runtime_notice(
            "rocm_fallback", notice_id="rocm-1", stage="load", reason="device_probe",
            message="检测 ROCm", state=NOTICE_PENDING, meta={"attempt": 1},
        )
        assert (pending["revision"], pending["sequence"], pending["state"]) == (1, 1, "pending")
        pending_snapshot = json.loads(json.dumps(pending, ensure_ascii=False))

        active = publish_runtime_notice(
            "rocm_fallback", notice_id="rocm-1", stage="forward", reason="hip_error",
            message="ROCm 前向失败，回退 CPU", state=NOTICE_ACTIVE, meta={"attempt": 2},
        )
        assert (active["revision"], active["sequence"], active["state"]) == (2, 2, "active")
        assert active["created_at"] == pending["created_at"]
        assert pending_snapshot["state"] == "pending"

        # Stale snapshots arriving after a newer update are ignored in every merge path.
        assert merge_notice(bucket, pending_snapshot, owner_kind="task", owner_id="task-version") == bucket
        restamped_stale = {**active, "revision": 2, "sequence": 2, "message": "过期的重复快照"}
        assert merge_notice(bucket, restamped_stale, owner_kind="task", owner_id="task-version") == bucket
        assert notifications_array([active, pending_snapshot]) == [active]
        assert notifications_array([None, pending_snapshot, active]) == [active]

        # A different notice advances the owner-wide sequence without disturbing the first.
        second = publish_runtime_notice(
            "rocm_fallback", notice_id="rocm-2", stage="load", reason="device_probe",
            message="第二次尝试", state=NOTICE_PENDING,
        )
        assert (second["revision"], second["sequence"]) == (1, 3)
        second = publish_runtime_notice(
            "rocm_fallback", notice_id="rocm-2", stage="forward", reason="hip_error",
            message="再次回退 CPU", state=NOTICE_ACTIVE,
        )
        assert (second["revision"], second["sequence"]) == (2, 4)
        assert [(n["id"], n["revision"], n["sequence"]) for n in bucket] == [
            ("rocm-1", 2, 2), ("rocm-2", 2, 4),
        ]

        resolved = publish_runtime_notice(
            "rocm_fallback", notice_id="rocm-1", stage="cpu_completed", reason="cpu_completed",
            message="CPU 执行完成", state=NOTICE_RESOLVED, meta={"attempt": 3},
        )
        assert (resolved["revision"], resolved["sequence"], resolved["state"]) == (3, 5, "resolved")
        assert resolved["reason"] == "hip_error" and resolved["origin_reason"] == "device_probe"
        assert resolved["stage"] == "cpu_completed" and resolved["origin_stage"] == "load"
        frozen = json.loads(json.dumps(bucket, ensure_ascii=False))

        # Even a forged higher version cannot reopen a terminal notice.
        forged = {**pending_snapshot, "revision": 99, "sequence": 99, "message": "迟到的重开"}
        assert merge_notice(bucket, forged, owner_kind="task", owner_id="task-version") == frozen
        assert notifications_array([resolved, pending_snapshot, active]) == [resolved]
        assert notice_snapshot_revision(bucket) == 5
        assert merge_notice(bucket, bucket[0], owner_kind="task", owner_id="task-version") == frozen
        assert merge_notice(bucket, bucket[1], owner_kind="task", owner_id="task-version") == frozen


def test_capacity_evicts_oldest_sequence_and_evicted_snapshots_stay_stale():
    bucket: list[dict[str, Any]] = []
    for i in range(69):
        bucket = merge_notice(bucket, _raw(f"n{i}", f"m{i}"))
    assert len(bucket) == 64 and bucket[0]["id"] == "n5" and bucket[0]["sequence"] == 6
    evicted_snapshot = json.loads(json.dumps(bucket[0], ensure_ascii=False))

    bucket = merge_notice(bucket, _raw("n69", "m69"))
    assert [n["id"] for n in bucket] == [f"n{i}" for i in range(6, 70)]
    assert [n["sequence"] for n in bucket] == list(range(7, 71))

    # Re-importing an evicted old snapshot must not resurrect it as a new tail entry.
    assert merge_notice(bucket, evicted_snapshot) == bucket

    bucket = merge_notice(bucket, _raw("n10", "active update"))
    updated = bucket[4]
    assert updated["id"] == "n10" and updated["revision"] == 2 and updated["sequence"] == 71
    assert [n["id"] for n in bucket] == [f"n{i}" for i in range(6, 70)]
    assert merge_notice(bucket, {**evicted_snapshot, "id": "n10"}) == bucket

    bucket = merge_notice(bucket, _raw("n70", "newest"))
    assert len(bucket) == 64 and bucket[-1]["id"] == "n70" and bucket[-1]["sequence"] == 72
    assert bucket[0]["id"] == "n7"  # the oldest untouched sequence was evicted, not the updated notice
    assert next(n for n in bucket if n["id"] == "n10")["message"] == "active update"


def test_success_and_owner_fields_cannot_erase_or_spoof_runtime_cause():
    events: list[dict[str, Any]] = []

    def sink(payload: dict[str, Any]) -> dict[str, Any]:
        events[:] = merge_notice(events, payload, owner_kind="task", owner_id="task-owner-1")
        return next(n for n in events if n["id"] == payload["id"])

    with notice_scope(sink, owner_kind="task", owner_id="task-owner-1"):
        assert current_notice_owner() == ("task", "task-owner-1")
        first = publish_runtime_notice(
            "rocm_fallback", notice_id="owned", stage="load", reason="hip_error",
            message="检测失败", state=NOTICE_ACTIVE,
        )
        assert first["owner_kind"] == "task" and first["owner_id"] == "task-owner-1"

        # Blank updates may not erase the cause/stage.
        blank = publish_runtime_notice(
            "rocm_fallback", notice_id="owned", stage="", reason="",
            message="仍在尝试", state=NOTICE_ACTIVE,
        )
        assert (blank["stage"], blank["reason"], blank["revision"]) == ("load", "hip_error", 2)
        assert (blank["origin_stage"], blank["origin_reason"]) == ("load", "hip_error")

        # A success update may change the displayed stage, but not replace the root reason.
        success = publish_runtime_notice(
            "rocm_fallback", notice_id="owned", stage="cpu_completed", reason="cpu_completed",
            message="CPU 执行完成", state=NOTICE_RESOLVED,
        )
        assert success["state"] == NOTICE_RESOLVED and success["revision"] == 3
        assert success["stage"] == "cpu_completed" and success["reason"] == "hip_error"
        assert success["origin_stage"] == "load" and success["origin_reason"] == "hip_error"
        before = json.loads(json.dumps(events, ensure_ascii=False))

        for kind, state, stage, reason in (
            ("rocm_fallback", NOTICE_ACTIVE, "forward", "spoofed"),
            ("rocm_fallback", NOTICE_FAILED, "forward", "spoofed"),
            ("another_kind", NOTICE_ACTIVE, "forward", "spoofed"),
        ):
            late = publish_runtime_notice(
                kind, notice_id="owned", stage=stage, reason=reason,
                message="伪造状态", state=state, meta={"attempt": 99},
            )
            assert late == success
        assert events == before

    # The owner is supplied by scope, not by payload keys, and nested scopes inherit it.
    captured: list[dict[str, Any]] = []
    with notice_scope(captured.append, owner_kind="job", owner_id="job-safe_1"):
        publish_runtime_notice(
            "rocm_fallback", notice_id="nested-owner", stage="load", reason="device_probe",
            message="outer", meta={"owner_kind": "task", "owner_id": "task-victim"},
        )
        inner: list[dict[str, Any]] = []
        with notice_scope(inner.append):
            assert current_notice_owner() == ("job", "job-safe_1")
            publish_runtime_notice(
                "rocm_fallback", notice_id="nested-owner", stage="forward", reason="hip_error",
                message="inner",
            )
        assert current_notice_owner() == ("job", "job-safe_1")
        publish_runtime_notice(
            "rocm_fallback", notice_id="nested-owner", stage="forward", reason="hip_error",
            message="outer again",
        )
    assert all((n["owner_kind"], n["owner_id"]) == ("job", "job-safe_1") for n in captured)
    assert inner[0]["owner_kind"] == "job" and inner[0]["owner_id"] == "job-safe_1"
    assert current_notice_owner() == ("", "")

    unsafe_payload = dict(inner[0])
    with notice_scope(captured.append, owner_kind="task", owner_id="../../other"):
        assert current_notice_owner() == ("", "")
        unsafe = publish_runtime_notice(
            "rocm_fallback", notice_id="unsafe-owner", stage="load", reason="device_probe", message="x",
        )
    assert unsafe["owner_kind"] == "" and unsafe["owner_id"] == ""
    assert notifications_array([unsafe_payload], owner_kind="task", owner_id="task-canonical")[0][
        "owner_id"
    ] == "task-canonical"


def test_settle_open_notices_only_closes_open_without_claiming_success():
    open_items = notifications_array([
        _raw("p", "等待", kind="rocm_fallback", stage="load", reason="hip_error", state=NOTICE_PENDING),
        _raw("a", "回退中", kind="rocm_fallback", stage="forward", reason="hip_error", state=NOTICE_ACTIVE),
        _raw("done", "CPU 完成", kind="rocm_fallback", stage="cpu_completed", reason="hip_error",
             state=NOTICE_RESOLVED),
    ], owner_kind="task", owner_id="task-settle")
    before_done = open_items[2]
    with pytest.raises(ValueError, match="non-success"):
        settle_open_notices(open_items, state=NOTICE_RESOLVED, message="fake", terminal_reason="fake")

    closed = settle_open_notices(
        open_items, state=NOTICE_FAILED, message="任务已中断", terminal_reason="task_interrupted",
        meta={"lifecycle": "restart"}, owner_kind="task", owner_id="task-settle",
    )
    assert [n["id"] for n in closed] == ["p", "a", "done"]
    assert [n["revision"] for n in closed] == [2, 2, 1]
    assert [n["sequence"] for n in closed] == [4, 5, 3]
    for n, previous, previous_message in zip(closed[:2], ("pending", "active"), ("等待", "回退中")):
        assert n["state"] == NOTICE_FAILED and n["terminal_reason"] == "task_interrupted"
        assert n["reason"] == "hip_error" and n["origin_reason"] == "hip_error"
        assert n["message"] == "任务已中断"
        assert n["previous_state"] == previous and n["previous_message"] == previous_message
        assert n["meta"]["lifecycle"] == "restart"
        assert not is_notice_open(n)
    assert closed[2] == before_done and "terminal_reason" not in closed[2]
    assert open_items[0]["state"] == NOTICE_PENDING  # input untouched
    second = settle_open_notices(closed, state=NOTICE_CANCELLED, message="again", terminal_reason="again")
    assert second == closed


def test_publish_payload_is_json_safe_and_pipeline_task_serializes_detached_notices():
    events: list[dict[str, Any]] = []
    with notice_scope(events.append):
        payload = publish_runtime_notice(
            "rocm_fallback", notice_id="json", stage="load", reason="device_probe", message="回退 CPU",
            meta={"bad": float("inf"), "path": Path("缓存"), "items": {3, "x", None}, "nested": {"bad": float("nan")}},
        )
    _assert_notice_schema(payload)
    assert isinstance(payload["meta"]["bad"], str) and isinstance(payload["meta"]["nested"]["bad"], str)
    assert isinstance(payload["meta"]["path"], str)
    with notice_scope(events.append):
        publish_runtime_notice(
            "rocm_fallback", notice_id="invalid\x00id", stage="forward", reason="hip_error",
            message="safe", meta={"value": (1, 2)},
        )

    many = [_raw(f"n{i}", f"m{i}") for i in range(70)]
    task = P.PipelineTask(name="with-notices", notices=many + [_raw("n69", "newest")])
    assert len(task.notices) == 64
    assert [n["id"] for n in task.notices] == [f"n{i}" for i in range(6, 70)]
    assert task.notices[-1]["message"] == "newest"
    assert task.notices[-1]["revision"] == 2 and task.notices[-1]["sequence"] == 71
    assert task.notices_revision == 71
    assert all((n["owner_kind"], n["owner_id"]) == ("task", task.id) for n in task.notices)
    other = P.PipelineTask(name="other")
    assert task.notices is not other.notices and other.notices == []
    assert other.notices_revision == 0

    safe = P.PipelineTask(name="safe", notices=[_raw("x", "ok", meta={"bad": float("nan"), "path": Path("缓存")})])
    safe_json = safe.to_dict()
    assert isinstance(safe_json["notices"][0]["meta"]["bad"], str)
    assert (safe_json["notices"][0]["owner_kind"], safe_json["notices"][0]["owner_id"]) == ("task", safe.id)
    assert safe_json["notices_revision"] == 1
    assert json.dumps(safe_json, ensure_ascii=False, allow_nan=False)
    assert "notices" in safe.model_dump(mode="json")

    task.notices.append(_raw("extra", "last"))  # serializers still enforce their own detached cap
    dumped = task.to_dict()
    assert len(dumped["notices"]) == 64
    assert dumped["notices"][0]["id"] == "n7"
    assert dumped["notices"][-1]["id"] == "extra"
    assert dumped["notices_revision"] == dumped["notices"][-1]["sequence"] == 72
    dumped["notices"][-1]["message"] = "tampered"
    dumped["notices"].clear()
    assert len(task.notices) == 65 and task.notices[-1]["message"] == "last"


# ------------------------------------------------------------------ JobManager execution scope


def test_job_manager_binds_each_job_keeps_notices_on_success_and_exception():
    first_job, second_job = Job(id="one", kind="align", project_id=None), Job(id="two", kind="align", project_id=None)
    assert first_job.notices == [] and second_job.notices == []
    assert first_job.notices is not second_job.notices  # dataclass default_factory, not a shared list
    first_job.notices.append({"id": "local"})
    assert second_job.notices == []

    jm = JobManager(light_workers=2)
    try:
        barrier = threading.Barrier(2)

        def work(job):
            assert current_notice_sink() is not None
            nid = f"job-{job.id}-rocm"
            pending = publish_runtime_notice(
                "rocm_fallback", notice_id=nid, stage="load", reason="device_probe",
                message="检测 ROCm", state=NOTICE_PENDING, meta={"attempt": 1},
            )
            assert (pending["revision"], pending["sequence"], pending["state"]) == (1, 1, "pending")
            barrier.wait(timeout=5)  # both jobs must publish in separate worker-thread scopes
            active = publish_runtime_notice(
                "rocm_fallback", notice_id=nid, stage="forward", reason="hip_error",
                message="已回退到 CPU，正在继续", state=NOTICE_ACTIVE, meta={"attempt": 2},
            )
            assert pending["id"] == active["id"] and active["revision"] == 2 and active["sequence"] == 2
            assert (active["owner_kind"], active["owner_id"]) == ("job", job.id)
            assert job.to_dict()["notices"][0]["message"] == "已回退到 CPU，正在继续"
            resolved = publish_runtime_notice(
                "rocm_fallback", notice_id=nid, stage="cpu_completed", reason="cpu_completed",
                message="已回退到 CPU，继续执行", state=NOTICE_RESOLVED, meta={"attempt": 3},
            )
            assert resolved["state"] == NOTICE_RESOLVED and resolved["revision"] == 3
            assert resolved["reason"] == "hip_error" and resolved["origin_reason"] == "device_probe"
            assert resolved["stage"] == "cpu_completed" and resolved["origin_stage"] == "load"
            return {"backend": "cpu"}

        def on_success(job, out):
            assert current_notice_sink() is not None  # callbacks stay inside the job's scope too
            late = publish_runtime_notice(
                "rocm_fallback", notice_id=f"job-{job.id}-rocm", stage="forward", reason="spoofed",
                message="迟到的回调不应重开", state=NOTICE_ACTIVE, meta={"attempt": 4},
            )
            assert late["state"] == NOTICE_RESOLVED and late["revision"] == 3
            assert late["message"] == "已回退到 CPU，继续执行"
            assert late["reason"] == "hip_error" and late["meta"] == {"attempt": 3}
            return {**out, "completed": True}

        finished = jm.submit("align", work, heavy=False, on_success=on_success)
        plain = jm.submit("align", work, heavy=False)
        assert _wait_until(lambda: finished.status in ("succeeded", "failed")
                           and plain.status in ("succeeded", "failed"))
        for job in (finished, plain):
            assert job.status == "succeeded" and job.error is None
            payload = job.to_dict()
            assert payload["status"] == "succeeded"
            assert payload["notices_revision"] == 3
            assert len(payload["notices"]) == 1
            notice = payload["notices"][0]
            _assert_notice_schema(notice)
            assert notice["id"] == f"job-{job.id}-rocm"
            assert notice["kind"] == "rocm_fallback" and notice["state"] == NOTICE_RESOLVED
            assert notice["stage"] == "cpu_completed" and notice["origin_stage"] == "load"
            assert notice["reason"] == "hip_error" and notice["origin_reason"] == "device_probe"
            assert notice["message"] == "已回退到 CPU，继续执行" and notice["meta"] == {"attempt": 3}
            assert (notice["revision"], notice["sequence"]) == (3, 3)
            assert (notice["owner_kind"], notice["owner_id"]) == ("job", job.id)
            assert json.dumps(payload, ensure_ascii=False, allow_nan=False)
            payload["notices"][0]["message"] = "tampered"
            payload["notices"].clear()
            again = job.to_dict()["notices"]
            assert len(again) == 1 and again[0]["message"] == "已回退到 CPU，继续执行"
        assert finished.notices[0]["id"] != plain.notices[0]["id"]

        def broken(job):
            assert current_notice_sink() is not None
            publish_runtime_notice(
                "rocm_fallback", notice_id="failed-job-rocm", stage="forward", reason="hip_error",
                message="ROCm 前向失败，已回退 CPU", state=NOTICE_ACTIVE, meta={"attempt": 1},
            )
            publish_runtime_notice(
                "rocm_fallback", notice_id="failed-job-rocm", stage="forward", reason="hip_error",
                message="ROCm 仍失败", state=NOTICE_ACTIVE, meta={"attempt": 2},
            )
            raise RuntimeError("stage crashed after fallback")

        failed = jm.submit("align", broken)
        assert _wait_until(lambda: failed.status in ("failed", "succeeded"))
        assert failed.status == "failed" and "stage crashed after fallback" in (failed.error or "")
        assert failed.output is None
        failed_payload = failed.to_dict()
        assert failed_payload["notices_revision"] == 3
        assert len(failed_payload["notices"]) == 1
        notice = failed_payload["notices"][0]
        _assert_notice_schema(notice)
        assert notice["id"] == "failed-job-rocm" and notice["state"] == NOTICE_FAILED
        assert notice["terminal_reason"] == "job_failed"
        assert notice["message"] == "作业失败，未完成当前运行时步骤"
        assert notice["previous_state"] == "active" and notice["previous_message"] == "ROCm 仍失败"
        assert notice["stage"] == "forward" and notice["reason"] == "hip_error"
        assert notice["meta"] == {"attempt": 2}
        assert (notice["revision"], notice["sequence"]) == (3, 3)
        assert (notice["owner_kind"], notice["owner_id"]) == ("job", failed.id)
        assert json.dumps(failed_payload, ensure_ascii=False, allow_nan=False)

        def unresolved(job):
            publish_runtime_notice(
                "rocm_fallback", notice_id="unconfirmed-job-rocm", stage="forward", reason="hip_error",
                message="已切到 CPU", state=NOTICE_ACTIVE, meta={"attempt": 1},
            )
            return "done"

        unconfirmed = jm.submit("align", unresolved)
        assert _wait_until(lambda: unconfirmed.status in ("succeeded", "failed"))
        assert unconfirmed.status == "succeeded"
        u = unconfirmed.to_dict()["notices"][0]
        assert u["state"] == NOTICE_FAILED and u["terminal_reason"] == "job_completed_unconfirmed"
        assert u["reason"] == "hip_error" and u["previous_state"] == "active"
        assert u["previous_message"] == "已切到 CPU" and u["revision"] == 2
        assert current_notice_sink() is None
    finally:
        jm.shutdown()


# ------------------------------------------------------------------ TaskQueue execution and persistence


def test_task_queue_worker_publishes_notices_and_persists_them(tmp_path, monkeypatch):
    saw_active_on_disk = False

    def fake_run_task(q, task, token, keys):
        nonlocal saw_active_on_disk
        assert current_notice_sink() is not None
        pending = publish_runtime_notice(
            "rocm_fallback", notice_id="task-fallback", stage="load", reason="device_probe",
            message="检测 ROCm", state=NOTICE_PENDING, meta={"attempt": 1},
        )
        assert (pending["revision"], pending["sequence"]) == (1, 1)
        first = task.to_dict()["notices"][0]
        assert first["state"] == "pending"
        on_disk_pending = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id)
        assert on_disk_pending["notices"][0]["state"] == "pending"
        assert on_disk_pending["notices"][0]["revision"] == 1

        active = publish_runtime_notice(
            "rocm_fallback", notice_id="task-fallback", stage="forward", reason="hip_error",
            message="已回退到 CPU", state=NOTICE_ACTIVE, meta={"attempt": 2},
        )
        assert (active["revision"], active["sequence"]) == (2, 2)
        assert (active["owner_kind"], active["owner_id"]) == ("task", task.id)
        current = task.to_dict()["notices"]
        assert len(current) == 1 and current[0]["created_at"] == first["created_at"]
        assert current[0]["state"] == "active" and current[0]["meta"] == {"attempt": 2}
        on_disk_active = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id)
        assert on_disk_active["notices"][0]["state"] == "active"
        assert on_disk_active["notices"][0]["revision"] == 2
        saw_active_on_disk = True
        # Returning without a backend terminal confirmation must not leave the notice active.
        return "fake stage completed"

    monkeypatch.setattr(P, "run_task", fake_run_task)
    root = tmp_path / "projects"
    q = P.TaskQueue(Workspace(root))
    try:
        task = P.PipelineTask(name="notice-worker", status="queued", stages=[])
        with q._lock:
            q.tasks.append(task)
            q._wake.notify_all()
        assert _wait_until(lambda: task.status in ("succeeded", "failed"))
        assert saw_active_on_disk
        assert task.status == "succeeded", task.error
        listed = next(row for row in q.list() if row["id"] == task.id)
        assert listed["notices"] == task.to_dict()["notices"]
        assert listed["notices_revision"] == 3
        assert [n["id"] for n in listed["notices"]] == ["task-fallback"]
        settled = listed["notices"][0]
        assert settled["state"] == NOTICE_FAILED
        assert settled["terminal_reason"] == "task_completed_unconfirmed"
        assert settled["message"] == "任务已完成，但未收到该运行时步骤的完成确认"
        assert settled["previous_state"] == "active" and settled["previous_message"] == "已回退到 CPU"
        assert settled["stage"] == "forward" and settled["reason"] == "hip_error"
        assert (settled["revision"], settled["sequence"]) == (3, 3)
        assert (settled["owner_kind"], settled["owner_id"]) == ("task", task.id)
        _assert_notice_schema(settled)
        snap = next(s for s in q.snapshot() if s.id == task.id)
        assert snap.to_dict()["notices"] == listed["notices"]
        listed["notices"][0]["message"] = "tampered"
        assert next(row for row in q.list() if row["id"] == task.id)["notices"][0]["message"] == (
            "任务已完成，但未收到该运行时步骤的完成确认"
        )
    finally:
        q.shutdown()

    # A new queue process reads the field back from tasks.json with the normal model validation.
    assert _wait_until(lambda: (root / ".tasks" / "tasks.json").exists())
    on_disk = json.loads((root / ".tasks" / "tasks.json").read_text(encoding="utf-8"))
    stored = next(row for row in on_disk if row["id"] == task.id)
    assert [n["id"] for n in stored["notices"]] == ["task-fallback"]
    assert stored["notices"][0]["state"] == NOTICE_FAILED
    assert stored["notices"][0]["message"] == "任务已完成，但未收到该运行时步骤的完成确认"
    assert stored["notices_revision"] == 3

    q2 = P.TaskQueue(Workspace(root))
    try:
        loaded = q2.get(task.id)
        assert loaded.to_dict()["notices"] == stored["notices"]
        assert loaded.to_dict()["notices_revision"] == 3
    finally:
        q2.shutdown()


def test_task_queue_retry_keeps_notices_while_cleaning_warnings_and_removal_clears_task(tmp_path, monkeypatch):
    monkeypatch.setattr(P.TaskQueue, "_worker", lambda self: None)
    monkeypatch.setattr(P.TaskQueue, "_prepare", lambda self, task: None)
    attempts: list[int] = []

    def fake_run_task(q, task, token, keys):
        attempt = len(attempts) + 1
        attempts.append(attempt)
        assert current_notice_sink() is not None
        if attempt == 1:
            pending = publish_runtime_notice(
                "rocm_fallback", notice_id="retry-fallback-1", stage="forward", reason="hip_error",
                message="尝试 ROCm", state=NOTICE_PENDING, meta={"attempt": 1},
            )
            assert (pending["revision"], pending["sequence"]) == (1, 1)
            assert task.to_dict()["notices"][0]["state"] == "pending"
            disk_pending = next(
                row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id
            )
            assert disk_pending["notices"][0]["state"] == "pending"
            assert disk_pending["notices"][0]["revision"] == 1
            raise RuntimeError("模拟前向失败")

        assert [(n["id"], n["state"], n["revision"]) for n in task.notices] == [
            ("retry-fallback-1", "failed", 2),
        ]
        pending = publish_runtime_notice(
            "rocm_fallback", notice_id="retry-fallback-2", stage="forward", reason="hip_error",
            message="第二次尝试", state=NOTICE_PENDING, meta={"attempt": 2},
        )
        assert (pending["revision"], pending["sequence"]) == (1, 3)
        assert [(n["id"], n["state"]) for n in task.notices] == [
            ("retry-fallback-1", "failed"), ("retry-fallback-2", "pending"),
        ]
        disk_second_pending = next(
            row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id
        )
        assert disk_second_pending["notices"][1]["state"] == "pending"

        active = publish_runtime_notice(
            "rocm_fallback", notice_id="retry-fallback-2", stage="forward", reason="hip_error",
            message="已回退到 CPU，继续执行", state=NOTICE_ACTIVE, meta={"attempt": 3},
        )
        assert (active["revision"], active["sequence"]) == (2, 4)
        disk_second_active = next(
            row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id
        )
        assert disk_second_active["notices"][1]["state"] == "active"
        assert disk_second_active["notices"][1]["revision"] == 2

        resolved = publish_runtime_notice(
            "rocm_fallback", notice_id="retry-fallback-2", stage="cpu_completed", reason="cpu_completed",
            message="CPU 执行完成", state=NOTICE_RESOLVED, meta={"attempt": 4},
        )
        assert (resolved["revision"], resolved["sequence"]) == (3, 5)
        assert resolved["reason"] == "hip_error" and resolved["origin_reason"] == "hip_error"
        assert resolved["stage"] == "cpu_completed" and resolved["origin_stage"] == "forward"
        return "CPU 执行成功"

    monkeypatch.setattr(P, "run_task", fake_run_task)
    q = P.TaskQueue(Workspace(tmp_path / "projects"))
    try:
        task = P.PipelineTask(
            name="notice-retry", status="running", stages=[P.Stage(key="align", label="align", status="running")],
            warnings=["旧提示"], warning_stage={"旧提示": "align"}, current_stage="align",
        )
        q.tasks.append(task)

        q._run(task, CancelToken(), None, done_status="succeeded")
        assert task.status == "failed" and "模拟前向失败" in (task.error or "")
        assert task.stage("align").status == "failed"
        failed_notices = task.to_dict()["notices"]
        assert len(failed_notices) == 1 and failed_notices[0]["id"] == "retry-fallback-1"
        first = failed_notices[0]
        assert first["state"] == NOTICE_FAILED and first["terminal_reason"] == "task_failed"
        assert first["message"] == "任务失败，未完成当前运行时步骤"
        assert first["previous_state"] == "pending" and first["previous_message"] == "尝试 ROCm"
        assert first["reason"] == "hip_error" and first["stage"] == "forward"
        assert (first["revision"], first["sequence"], task.notices_revision) == (2, 2, 2)
        _assert_notice_schema(first)
        created_at = first["created_at"]
        disk_failed = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id)
        assert disk_failed["notices"] == failed_notices
        assert disk_failed["notices_revision"] == 2

        q.retry(task.id)
        assert task.status == "queued"
        assert task.warnings == [] and task.warning_stage == {}  # normal warning cleanup happened
        assert task.to_dict()["notices"] == failed_notices  # prior terminal notice is independent of warnings
        disk_retry = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id)
        assert disk_retry["notices"] == failed_notices

        q._run(task, CancelToken(), None, done_status="succeeded")
        assert task.status == "succeeded", task.error
        assert len(attempts) == 2
        completed = task.to_dict()["notices"]
        assert len(completed) == 2 and task.notices_revision == 5
        assert completed[0] == first and completed[0]["created_at"] == created_at
        second = completed[1]
        _assert_notice_schema(second)
        assert second["id"] == "retry-fallback-2" and second["state"] == NOTICE_RESOLVED
        assert (second["revision"], second["sequence"]) == (3, 5)
        assert second["reason"] == "hip_error" and second["origin_reason"] == "hip_error"
        assert second["stage"] == "cpu_completed" and second["origin_stage"] == "forward"
        assert second["message"] == "CPU 执行完成" and second["meta"] == {"attempt": 4}
        assert q.list()[0]["notices"] == completed
        disk_done = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == task.id)
        assert disk_done["notices"] == completed
        assert disk_done["notices_revision"] == 5

        # Dropping the project link keeps history (and its notices); deleting the task removes both.
        task.project_id = "project-gone"
        q.forget_project("project-gone")
        assert task.project_deleted and task.outputs == {}
        assert task.to_dict()["notices"] == completed
        assert json.loads(q._file().read_text(encoding="utf-8"))[0]["notices"] == completed

        q.remove(task.id)
        assert q.snapshot() == []
        assert all(row["id"] != task.id for row in json.loads(q._file().read_text(encoding="utf-8")))
        with pytest.raises(KeyError):
            q.get(task.id)
    finally:
        q.shutdown()


def test_http_task_and_job_payloads_expose_runtime_notices(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kara_align.web.server import create_app

    monkeypatch.setattr(P.TaskQueue, "_worker", lambda self: None)
    monkeypatch.setattr(P.TaskQueue, "_prepare", lambda self, task: None)

    def fake_run_task(q, task, token, keys):
        publish_runtime_notice(
            "rocm_fallback", notice_id="http-task-rocm", stage="forward", reason="hip_error",
            message="ROCm 前向失败，回退 CPU", state=NOTICE_ACTIVE, meta={"backend": "cpu"},
        )

    monkeypatch.setattr(P, "run_task", fake_run_task)
    client = TestClient(create_app(tmp_path / "projects"))
    tq, jm = client.app.state.tasks, client.app.state.jobs
    try:
        task = P.PipelineTask(name="http-notice", status="running", stages=[])
        tq.tasks.append(task)
        tq._run(task, CancelToken(), None, done_status="succeeded")
        response = client.get("/api/tasks")
        assert response.status_code == 200
        row = next(x for x in response.json() if x["id"] == task.id)
        assert len(row["notices"]) == 1 and row["notices"][0]["id"] == "http-task-rocm"
        assert row["notices"][0]["state"] == NOTICE_FAILED
        assert row["notices"][0]["terminal_reason"] == "task_completed_unconfirmed"
        assert row["notices"][0]["reason"] == "hip_error"
        assert row["notices"][0]["message"] == "任务已完成，但未收到该运行时步骤的完成确认"
        assert (row["notices"][0]["owner_kind"], row["notices"][0]["owner_id"]) == ("task", task.id)
        assert row["notices_revision"] == 2
        row["notices"][0]["message"] = "tampered"
        fresh = next(x for x in client.get("/api/tasks").json() if x["id"] == task.id)
        assert fresh["notices"][0]["message"] == "任务已完成，但未收到该运行时步骤的完成确认"

        def job_fn(job):
            publish_runtime_notice(
                "rocm_fallback", notice_id="http-job-rocm", stage="load", reason="device_probe",
                message="检测 ROCm", state=NOTICE_PENDING,
            )
            publish_runtime_notice(
                "rocm_fallback", notice_id="http-job-rocm", stage="load", reason="device_probe",
                message="已回退到 CPU", state=NOTICE_ACTIVE,
            )
            return "ok"

        job = jm.submit("align", job_fn, project_id="http-project", heavy=False)
        url = f"/api/jobs/{job.id}"
        assert _wait_until(lambda: client.get(url).json().get("status") == "succeeded")
        job_payload = client.get(url).json()
        assert len(job_payload["notices"]) == 1
        assert job_payload["notices"][0]["id"] == "http-job-rocm"
        assert job_payload["notices"][0]["state"] == NOTICE_FAILED
        assert job_payload["notices"][0]["terminal_reason"] == "job_completed_unconfirmed"
        assert job_payload["notices"][0]["message"] == "作业已结束，但未收到该运行时步骤的完成确认"
        assert job_payload["notices"][0]["reason"] == "device_probe"
        assert (job_payload["notices"][0]["owner_kind"], job_payload["notices"][0]["owner_id"]) == ("job", job.id)
        assert job_payload["notices_revision"] == 3
        listed = client.get("/api/projects/http-project/jobs").json()
        assert next(x for x in listed if x["id"] == job.id)["notices"] == job_payload["notices"]
        assert next(x for x in listed if x["id"] == job.id)["notices_revision"] == 3
        assert json.dumps(job_payload, ensure_ascii=False, allow_nan=False)
    finally:
        tq.shutdown()
        jm.shutdown()


def test_task_cancel_and_retry_close_lingering_open_notices(tmp_path, monkeypatch):
    monkeypatch.setattr(P.TaskQueue, "_worker", lambda self: None)
    monkeypatch.setattr(P.TaskQueue, "_prepare", lambda self, task: None)
    q = P.TaskQueue(Workspace(tmp_path / "projects-cancel"))
    try:
        queued = P.PipelineTask(
            name="cancel-notice", status="queued",
            stages=[P.Stage(key="align", label="align", status="pending")],
            notices=[_raw(
                "cancel-attempt", "等待回退", kind="rocm_fallback", stage="load",
                reason="device_probe", state=NOTICE_ACTIVE, meta={"attempt": 1},
            )],
        )
        q.tasks.append(queued)
        q._save()
        before = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == queued.id)
        assert before["notices"][0]["state"] == "active"

        q.cancel(queued.id)
        assert queued.status == "cancelled"
        cancelled = queued.to_dict()["notices"][0]
        _assert_notice_schema(cancelled)
        assert cancelled["state"] == NOTICE_CANCELLED
        assert cancelled["terminal_reason"] == "task_cancelled"
        assert cancelled["message"] == "任务已取消，未完成当前运行时步骤"
        assert cancelled["previous_state"] == "active" and cancelled["previous_message"] == "等待回退"
        assert cancelled["reason"] == "device_probe" and cancelled["stage"] == "load"
        assert (cancelled["revision"], cancelled["sequence"], queued.notices_revision) == (2, 2, 2)
        assert (cancelled["owner_kind"], cancelled["owner_id"]) == ("task", queued.id)
        after_cancel = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == queued.id)
        assert after_cancel["notices"] == queued.to_dict()["notices"]
        assert after_cancel["notices_revision"] == 2

        q.retry(queued.id)
        assert queued.status == "queued"
        assert queued.to_dict()["notices"][0] == cancelled  # retry does not reopen a settled cancellation

        # A legacy failed task that still has an open notice is closed before the new try starts.
        legacy = P.PipelineTask(
            name="retry-legacy-notice", status="failed",
            stages=[P.Stage(key="align", label="align", status="failed")],
            notices=[_raw(
                "late-attempt", "迟到的回退", kind="rocm_fallback", stage="forward",
                reason="hip_error", state=NOTICE_ACTIVE, meta={"attempt": 7},
            )],
        )
        q.tasks.append(legacy)
        q._save()
        q.retry(legacy.id)
        assert legacy.status == "queued"
        closed = legacy.to_dict()["notices"][0]
        _assert_notice_schema(closed)
        assert closed["state"] == NOTICE_FAILED and closed["terminal_reason"] == "task_retried"
        assert closed["message"] == "任务已重试，前一次运行时步骤未确认完成"
        assert closed["previous_state"] == "active" and closed["previous_message"] == "迟到的回退"
        assert closed["reason"] == "hip_error" and closed["stage"] == "forward"
        assert closed["meta"] == {"attempt": 7}
        assert (closed["revision"], closed["sequence"], legacy.notices_revision) == (2, 2, 2)
        disk_legacy = next(row for row in json.loads(q._file().read_text(encoding="utf-8")) if row["id"] == legacy.id)
        assert disk_legacy["notices"] == legacy.to_dict()["notices"]
        assert disk_legacy["notices_revision"] == 2
    finally:
        q.shutdown()


def test_restart_recovery_closes_unfinished_attempts_and_persists_immediately(tmp_path, monkeypatch):
    # Recovery must be persisted synchronously by TaskQueue.__init__ (_load -> _save), before any
    # API call or shutdown.  Keep the worker and preparation lanes idle for this test so their
    # independent background saves cannot race the strict on-disk reads on Windows; disabling
    # them also means a missing constructor save cannot be masked by later background writes.
    monkeypatch.setattr(P.TaskQueue, "_worker", lambda self: None)
    monkeypatch.setattr(P.TaskQueue, "_prepare", lambda self, task: None)
    root = tmp_path / "projects-restart"
    tasks_dir = root / ".tasks"
    tasks_dir.mkdir(parents=True)
    tasks_file = tasks_dir / "tasks.json"

    def active(nid: str, message: str, *, stage: str = "forward", reason: str = "hip_error") -> dict[str, Any]:
        return _raw(
            nid, message, kind="rocm_fallback", stage=stage, reason=reason,
            state=NOTICE_ACTIVE, meta={"attempt": 2},
        )

    raw_tasks = [
        P.PipelineTask(
            id="task-running", name="running", status="running", current_stage="align",
            stages=[P.Stage(key="align", label="align", status="running")],
            notices=[active("running-attempt", "ROCm 回退中")],
        ),
        P.PipelineTask(
            id="task-prep", name="preparing", status="running", current_stage="import",
            stages=[P.Stage(key="import", label="import", status="running")],
            notices=[active("prep-attempt", "导入后仍在回退", stage="load", reason="device_probe")],
        ),
        P.PipelineTask(
            id="task-legacy-success", name="legacy success", status="succeeded",
            stages=[P.Stage(key="align", label="align", status="done")],
            notices=[active("legacy-success-attempt", "旧版本遗留的 active", stage="load", reason="hip_error")],
        ),
        P.PipelineTask(
            id="task-waiting", name="waiting", status="waiting",
            stages=[P.Stage(key="audio_readings", label="audio_readings", status="waiting")],
            notices=[active("waiting-attempt", "等待时仍在回退")],
        ),
        P.PipelineTask(
            id="task-done", name="done", status="succeeded",
            stages=[P.Stage(key="align", label="align", status="done")],
            notices=[_raw(
                "done-attempt", "CPU 执行完成", kind="rocm_fallback", stage="cpu_completed",
                reason="hip_error", state=NOTICE_RESOLVED, meta={"attempt": 2},
            )],
        ),
    ]
    tasks_file.write_text(
        json.dumps([task.model_dump(mode="json") for task in raw_tasks], ensure_ascii=False),
        encoding="utf-8",
    )

    q = P.TaskQueue(Workspace(root))
    try:
        # _load -> _save happens during construction, before any later API call or shutdown.
        disk_rows = {row["id"]: row for row in json.loads(tasks_file.read_text(encoding="utf-8"))}
        expectations = {
            "task-running": ("interrupted", NOTICE_FAILED, "service_restarted",
                             "应用重启时任务中断，未完成当前运行时步骤"),
            "task-prep": ("preparing", NOTICE_FAILED, "service_restarted",
                          "应用重启，上一次运行时步骤未确认完成"),
            "task-legacy-success": ("succeeded", NOTICE_FAILED, "task_completed_unconfirmed",
                                    "任务已完成，但未收到该运行时步骤的完成确认"),
            "task-waiting": ("waiting", NOTICE_FAILED, "task_waiting_unconfirmed",
                             "任务等待用户处理，但未收到此前运行时步骤的完成确认"),
        }
        for task_id, (status, state, terminal_reason, message) in expectations.items():
            task = q.get(task_id)
            assert task.status == status
            notice = task.to_dict()["notices"][0]
            _assert_notice_schema(notice)
            assert notice["state"] == state and notice["terminal_reason"] == terminal_reason
            assert notice["message"] == message
            assert notice["previous_state"] == "active"
            assert notice["reason"] in ("hip_error", "device_probe")
            assert notice["owner_kind"] == "task" and notice["owner_id"] == task_id
            assert (notice["revision"], notice["sequence"]) == (2, 2)
            assert task.notices_revision == 2 and not is_notice_open(notice)
            assert disk_rows[task_id]["notices"] == task.to_dict()["notices"]
            assert disk_rows[task_id]["notices_revision"] == 2

        assert q.get("task-running").stage("align").status == "pending"
        assert q.get("task-prep").stage("import").status == "pending"
        waiting_notice = q.get("task-waiting").to_dict()["notices"][0]
        assert waiting_notice["previous_message"] == "等待时仍在回退"
        assert waiting_notice["reason"] == "hip_error" and waiting_notice["stage"] == "forward"

        done = q.get("task-done").to_dict()
        assert done["notices"][0]["state"] == NOTICE_RESOLVED
        assert done["notices"][0]["message"] == "CPU 执行完成"
        assert done["notices"][0]["revision"] == 1 and done["notices_revision"] == 1
        assert "terminal_reason" not in done["notices"][0]
        assert disk_rows["task-done"]["notices"] == done["notices"]

        stored = {row["id"]: row for row in json.loads(tasks_file.read_text(encoding="utf-8"))}
        before_shutdown = {
            task.id: (task.status, task.to_dict()["notices"], task.notices_revision) for task in q.tasks
        }
    finally:
        q.shutdown()

    # A second restart is idempotent: closed attempts keep their revision/sequence and are not duplicated.
    q2 = P.TaskQueue(Workspace(root))
    try:
        for task_id, (status, notices, revision) in before_shutdown.items():
            loaded = q2.get(task_id).to_dict()
            assert (loaded["status"], loaded["notices"], loaded["notices_revision"]) == (status, notices, revision)
            assert all(not is_notice_open(n) for n in loaded["notices"])
        again = {row["id"]: row for row in json.loads(tasks_file.read_text(encoding="utf-8"))}
        for task_id, row in stored.items():
            assert again[task_id]["notices"] == row["notices"]
            assert again[task_id]["notices_revision"] == row["notices_revision"]
    finally:
        q2.shutdown()


def test_non_degradable_cleanup_errors_are_classified_through_wrappers():
    class WorkerAdmissionBlocked(RuntimeError):
        pass

    class WorkerJobUnavailable(OSError):
        reason_code = "windows_job_unavailable"

    class CleanupFailure(RuntimeError):
        cleanup = True

    class CpuCleanupFailure(RuntimeError):
        reason_code = "cpu_cleanup_unconfirmed"

    wrapped_cause = RuntimeError("outer")
    wrapped_cause.__cause__ = WorkerAdmissionBlocked("worker ownership unresolved")
    wrapped_context = RuntimeError("outer")
    wrapped_context.__context__ = CleanupFailure("cleanup failed")
    grouped = ExceptionGroup("parallel cleanup", [ValueError("ordinary"), CpuCleanupFailure("still running")])
    cycle_a, cycle_b = RuntimeError("a"), RuntimeError("b")
    cycle_a.__cause__ = cycle_b
    cycle_b.__cause__ = cycle_a

    for fatal in (
        WorkerAdmissionBlocked("blocked"), WorkerJobUnavailable("job unavailable"),
        CleanupFailure("cleanup"), CpuCleanupFailure("cpu cleanup"),
        wrapped_cause, wrapped_context, grouped,
    ):
        assert P._must_not_degrade(fatal), repr(fatal)
    assert not P._must_not_degrade(RuntimeError("ordinary backend failure"))
    assert not P._must_not_degrade(cycle_a)


def test_optional_stages_rethrow_unconfirmed_cleanup_but_degrade_ordinary_errors(monkeypatch):
    class CleanupFailure(RuntimeError):
        cleanup = True

    def raiser(error: BaseException):
        def fail(*args, **kwargs):
            raise error
        return fail

    progress = lambda *_args, **_kwargs: None
    cancel = CancelToken()
    monkeypatch.setattr(P, "_handle", lambda q, task: SimpleNamespace(previews={}))

    # AI readings: a normal backend failure keeps its rule-reading fallback; unresolved cleanup must surface.
    readings_task = P.PipelineTask(name="optional-readings")
    cfg = SimpleNamespace(ai=SimpleNamespace(enabled=True, provider="auto"))
    fatal = CleanupFailure("worker cleanup not confirmed")
    monkeypatch.setattr(P.S, "ai_auto", raiser(fatal))
    with pytest.raises(CleanupFailure) as caught:
        P.stage_readings(None, readings_task, cfg, cancel, progress)
    assert caught.value is fatal
    assert readings_task.warnings == []
    monkeypatch.setattr(P.S, "ai_auto", raiser(RuntimeError("model unavailable")))
    assert P.stage_readings(None, readings_task, cfg, cancel, progress) == P.SKIPPED_ON_ERROR
    assert any("AI 注音失败" in warning for warning in readings_task.warnings)

    # Optional separation: both component admission and the actual run must not hide cleanup failure.
    sep_task = P.PipelineTask(name="optional-separation")
    sep_cfg = SimpleNamespace(
        simple=SimpleNamespace(separate=True, separation_preset="preset", separation_device="cpu"),
    )
    monkeypatch.setattr(P, "_stems_match", lambda h: False)
    fake_parent = ModuleType("kara_align.audio")
    fake_sep = ModuleType("kara_align.audio.separation")
    admission_error: list[BaseException | None] = [fatal]

    def ensure_available():
        if admission_error[0] is not None:
            raise admission_error[0]

    fake_sep.ensure_available = ensure_available
    fake_parent.separation = fake_sep
    monkeypatch.setitem(sys.modules, "kara_align.audio", fake_parent)
    monkeypatch.setitem(sys.modules, "kara_align.audio.separation", fake_sep)
    with pytest.raises(CleanupFailure) as caught:
        P.stage_separate(None, sep_task, sep_cfg, cancel, progress)
    assert caught.value is fatal

    admission_error[0] = RuntimeError("optional package missing")
    assert P.stage_separate(None, sep_task, sep_cfg, cancel, progress) == P.SKIPPED_ON_ERROR
    assert any("未安装人声分离组件" in warning for warning in sep_task.warnings)

    admission_error[0] = None
    monkeypatch.setattr(P, "run_heavy", lambda thunk, *_args, **_kwargs: thunk())
    monkeypatch.setattr(P.S, "run_separation", raiser(fatal))
    run_task = P.PipelineTask(name="optional-separation-run")
    with pytest.raises(CleanupFailure) as caught:
        P.stage_separate(None, run_task, sep_cfg, cancel, progress)
    assert caught.value is fatal
    monkeypatch.setattr(P.S, "run_separation", raiser(RuntimeError("separator failed")))
    assert P.stage_separate(None, run_task, sep_cfg, cancel, progress) == P.SKIPPED_ON_ERROR
    assert any("人声分离失败" in warning for warning in run_task.warnings)

    # Audio readings are optional too, but they must propagate an unresolved worker/CPU cleanup.
    audio_task = P.PipelineTask(name="optional-audio-readings")
    audio_cfg = SimpleNamespace(
        simple=SimpleNamespace(audio_readings=True, asr_preset="preset", asr_device="cpu"),
    )
    monkeypatch.setattr(P.S, "run_audio_readings", raiser(fatal))
    with pytest.raises(CleanupFailure) as caught:
        P.stage_audio_readings(None, audio_task, audio_cfg, cancel, progress)
    assert caught.value is fatal
    assert audio_task.warnings == []
    monkeypatch.setattr(P.S, "run_audio_readings", raiser(RuntimeError("asr model unavailable")))
    assert P.stage_audio_readings(None, audio_task, audio_cfg, cancel, progress) == P.SKIPPED_ON_ERROR
    assert any("听音注音已跳过" in warning for warning in audio_task.warnings)
