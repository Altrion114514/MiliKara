"""Context-bound runtime notifications shared by jobs, tasks and backends.

Backends publish notices without knowing whether they run under a detailed-mode
job, a simple-mode task, or outside either.  A :func:`notice_scope` binds the
sink and owning job/task identity for the current Python context (thread or
asyncio task), so notices cannot leak into another worker's result and a
publisher cannot spoof the owning task on its own.

Wire notices keep the original fields and add versioned, JSON-safe metadata:
``revision`` is monotonic per notice, ``sequence`` is monotonic per owner, and
``owner_kind``/``owner_id`` identify the owning job or task.  A terminal notice
is frozen; stale snapshots, late callbacks and snapshots from another owner
cannot reopen it or rewrite whom it belongs to.  The first non-empty
``reason`` and ``stage`` are also retained as ``origin_reason`` and
``origin_stage``; a success update cannot replace the recorded cause, and a
blank update cannot erase either field.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterator, Optional

# Large enough to retain the whole history of several ROCm CPU fallbacks in a
# normal task without unbounded growth.  Pipelines persist all notices in the
# existing tasks.json snapshot; this is a per-owner retention cap, not a claim
# of unlimited or cross-restart storage for detailed-mode jobs.
DEFAULT_NOTICE_LIMIT = 64

# Conventional wire states.  ``pending``/``active`` are open; the settled
# states are terminal and immutable once written.
NOTICE_PENDING = "pending"
NOTICE_ACTIVE = "active"
NOTICE_FALLBACK = "fallback"
NOTICE_RUNNING = "running"
NOTICE_RESOLVED = "resolved"
NOTICE_SUCCEEDED = "succeeded"
NOTICE_FAILED = "failed"
NOTICE_CANCELLED = "cancelled"
NOTICE_DISMISSED = "dismissed"
NOTICE_SUPERSEDED = "superseded"

OPEN_NOTICE_STATES = frozenset({NOTICE_PENDING, NOTICE_ACTIVE, NOTICE_FALLBACK, NOTICE_RUNNING})
SETTLED_NOTICE_STATES = frozenset({
    NOTICE_RESOLVED, NOTICE_SUCCEEDED, NOTICE_FAILED, NOTICE_CANCELLED, NOTICE_DISMISSED, NOTICE_SUPERSEDED,
})
_SUCCESS_NOTICE_STATES = frozenset({NOTICE_RESOLVED, NOTICE_SUCCEEDED})

NoticeSink = Callable[[dict[str, Any]], Any]
Notice = dict[str, Any]

_NOTICE_SINK: ContextVar[Optional[NoticeSink]] = ContextVar("kara_align_notice_sink", default=None)
_NOTICE_OWNER: ContextVar[tuple[str, str]] = ContextVar("kara_align_notice_owner", default=("", ""))
_MAX_JSON_DEPTH = 12
_MAX_NOTICE_ID_LENGTH = 192
_MAX_OWNER_ID_LENGTH = 128
_SAFE_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*\Z")
_REVISION_KEYS = ("revision", "sequence")
_OPTIONAL_WIRE_FIELDS = ("terminal_reason", "previous_state", "previous_message")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _text(value: Any) -> str:
    """Best-effort text that can always be encoded as UTF-8 (including lone surrogates)."""
    if value is None:
        return ""
    try:
        raw = value if isinstance(value, str) else str(value)
    except Exception:
        raw = f"<{type(value).__name__}>"
    return raw.encode("utf-8", errors="replace").decode("utf-8")


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _normalise_state(value: Any) -> str:
    state = _text(value).strip().lower()
    if state == "canceled":
        state = NOTICE_CANCELLED
    return state or NOTICE_ACTIVE


def is_notice_open(notice_or_state: Any) -> bool:
    state = notice_or_state.get("state") if isinstance(notice_or_state, Mapping) else notice_or_state
    return _normalise_state(state) in OPEN_NOTICE_STATES


def is_notice_settled(notice_or_state: Any) -> bool:
    state = notice_or_state.get("state") if isinstance(notice_or_state, Mapping) else notice_or_state
    return _normalise_state(state) in SETTLED_NOTICE_STATES


def _json_safe(value: Any, depth: int, seen: set[int]) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _text(value)
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Enum):
        return _json_safe(value.value, depth, seen)
    if isinstance(value, os.PathLike):
        return _text(os.fspath(value))
    if depth >= _MAX_JSON_DEPTH:
        return _text(value)
    if isinstance(value, Mapping):
        ident = id(value)
        if ident in seen:
            return "<recursive>"
        seen.add(ident)
        try:
            return {_text(k): _json_safe(v, depth + 1, seen) for k, v in value.items()}
        finally:
            seen.remove(ident)
    if isinstance(value, (list, tuple)):
        ident = id(value)
        if ident in seen:
            return "<recursive>"
        seen.add(ident)
        try:
            return [_json_safe(v, depth + 1, seen) for v in value]
        finally:
            seen.remove(ident)
    if isinstance(value, (set, frozenset)):
        ident = id(value)
        if ident in seen:
            return "<recursive>"
        seen.add(ident)
        try:
            items = [_json_safe(v, depth + 1, seen) for v in value]
            return sorted(items, key=lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True, default=_text))
        finally:
            seen.remove(ident)
    return _text(value)


def json_safe(value: Any) -> Any:
    """Return a detached JSON-safe copy (non-finite floats become text, cycles are marked)."""
    return _json_safe(value, 0, set())


def new_notice_id(prefix: str = "notice") -> str:
    """Return a fresh, collision-resistant notice id."""
    clean = _text(prefix).strip() or "notice"
    return f"{clean}-{uuid.uuid4().hex[:12]}"


def _notice_copy(value: Mapping[str, Any]) -> Notice:
    safe = json_safe(dict(value))
    return safe if isinstance(safe, dict) else {}


def _owner_pair(kind: Any, owner_id: Any) -> tuple[str, str]:
    """Return a canonical, allow-listed ``(kind, id)`` pair or two empty strings."""
    k = _text(kind).strip().lower()
    i = _text(owner_id).strip()
    if not k or not i or len(k) > 32 or len(i) > _MAX_OWNER_ID_LENGTH:
        return "", ""
    if not _SAFE_OWNER.fullmatch(k) or not _SAFE_OWNER.fullmatch(i):
        return "", ""
    return k, i


def _canonical_owner(kind: Any = None, owner_id: Any = None) -> Optional[tuple[str, str]]:
    if kind is None and owner_id is None:
        return None
    return _owner_pair(kind, owner_id)


def _coerce_notice(
    raw: Mapping[str, Any],
    canonical_owner: Optional[tuple[str, str]] = None,
) -> Notice:
    """Normalise one wire entry without deciding its version or merge order."""
    safe = _notice_copy(raw)
    nid = _text(safe.get("id")).strip()
    if len(nid) > _MAX_NOTICE_ID_LENGTH:
        nid = nid[:_MAX_NOTICE_ID_LENGTH]
    stage = _text(safe.get("stage"))
    reason = _text(safe.get("reason"))
    clean: Notice = {
        "id": nid,
        "kind": _text(safe.get("kind")).strip(),
        "stage": stage,
        "reason": reason,
        "message": _text(safe.get("message")),
        "state": _normalise_state(safe.get("state")),
        "meta": safe.get("meta") if isinstance(safe.get("meta"), dict) else {},
        "created_at": _text(safe.get("created_at")),
        "updated_at": _text(safe.get("updated_at")),
        "origin_stage": _text(safe.get("origin_stage")) or stage,
        "origin_reason": _text(safe.get("origin_reason")) or reason,
    }
    if canonical_owner is not None:
        owner_kind, owner_id = canonical_owner
    else:
        owner_kind, owner_id = _owner_pair(safe.get("owner_kind"), safe.get("owner_id"))
    clean["owner_kind"] = owner_kind
    clean["owner_id"] = owner_id
    for field in _OPTIONAL_WIRE_FIELDS:
        value = _text(safe.get(field))
        if value:
            clean[field] = value
    return clean


def _merge_into(old: Notice, incoming: Notice, *, revision: int, sequence: int) -> Optional[Notice]:
    """Apply one newer version to an open notice.

    ``kind`` and owner identity are immutable; a later writer cannot turn one
    notice into a different event or another task's notice.  Successful
    settlement cannot replace the recorded root ``reason``.  Blank stage/reason
    values in updates keep the previous non-empty text, and origin values are
    never rewritten.
    """
    if _normalise_state(old.get("state")) in SETTLED_NOTICE_STATES:
        return None
    if incoming.get("kind") and old.get("kind") and incoming["kind"] != old["kind"]:
        return None
    old_owner = (old.get("owner_kind") or "", old.get("owner_id") or "")
    new_owner = (incoming.get("owner_kind") or "", incoming.get("owner_id") or "")
    if old_owner != ("", "") and new_owner != ("", "") and old_owner != new_owner:
        return None
    owner_kind = old_owner[0] or new_owner[0]
    owner_id = old_owner[1] or new_owner[1]
    if (owner_kind and not owner_id) or (owner_id and not owner_kind):
        owner_kind, owner_id = "", ""

    new_state = _normalise_state(incoming.get("state"))
    old_reason = old.get("reason") or ""
    old_stage = old.get("stage") or ""
    reason = incoming.get("reason") or old_reason
    stage = incoming.get("stage") or old_stage
    if new_state in _SUCCESS_NOTICE_STATES and old_reason:
        # An update may report that CPU processing finished, but it must not
        # rewrite the ROCm failure reason into a success-sounding cause.
        reason = old_reason

    origin_stage = old.get("origin_stage") or old_stage or stage
    origin_reason = old.get("origin_reason") or old_reason or reason
    old_meta = old.get("meta") if isinstance(old.get("meta"), dict) else {}
    new_meta = incoming.get("meta") if isinstance(incoming.get("meta"), dict) else {}
    meta = json_safe({**old_meta, **new_meta})
    if not isinstance(meta, dict):
        meta = {}

    created_at = _text(old.get("created_at")) or _text(incoming.get("created_at")) or _now()
    old_updated = _text(old.get("updated_at"))
    candidate_updated = _text(incoming.get("updated_at")) or old_updated or _now()
    # Sequence/revision are authoritative; timestamps only stay non-regressing
    # for clients that still display or sort by them.
    updated_at = max(old_updated, candidate_updated) if old_updated else candidate_updated
    merged: Notice = {
        "id": old.get("id") or incoming.get("id") or "",
        "kind": old.get("kind") or incoming.get("kind") or "",
        "stage": stage,
        "reason": reason,
        "message": incoming.get("message") or old.get("message") or "",
        "state": new_state,
        "meta": meta,
        "created_at": created_at,
        "updated_at": updated_at,
        "revision": revision,
        "sequence": sequence,
        "owner_kind": owner_kind,
        "owner_id": owner_id,
        "origin_stage": origin_stage,
        "origin_reason": origin_reason,
    }
    if new_state in SETTLED_NOTICE_STATES:
        for field in _OPTIONAL_WIRE_FIELDS:
            value = incoming.get(field)
            if isinstance(value, str) and value:
                merged[field] = value
    return merged


def _cap_notices(out: list[Notice], cap: int) -> list[Notice]:
    if len(out) <= cap:
        return out
    if cap <= 0:
        return []
    # Evict the least recently updated notices, keeping list order stable for
    # the retained entries.  ``sequence`` advances on every accepted update.
    drop_count = len(out) - cap
    drop = set(sorted(range(len(out)), key=lambda idx: (out[idx]["sequence"], idx))[:drop_count])
    return [notice for idx, notice in enumerate(out) if idx not in drop]


def _normalise_entries(
    items: Iterable[Any],
    *,
    limit: int,
    owner_kind: Any = None,
    owner_id: Any = None,
) -> list[Notice]:
    cap = max(0, int(limit))
    if not cap:
        return []
    canonical_owner = _canonical_owner(owner_kind, owner_id)
    out: list[Notice] = []
    positions: dict[str, int] = {}
    next_sequence = 0
    for item in items:
        if not isinstance(item, Mapping):
            continue
        raw_revision = _positive_int(item.get("revision"))
        raw_sequence = _positive_int(item.get("sequence"))
        clean = _coerce_notice(item, canonical_owner)
        now = _now()
        if not clean["created_at"]:
            clean["created_at"] = now
        if not clean["updated_at"]:
            clean["updated_at"] = clean["created_at"]
        nid = clean["id"]
        if nid and nid in positions:
            pos = positions[nid]
            old = out[pos]
            if _normalise_state(old.get("state")) in SETTLED_NOTICE_STATES:
                continue
            if raw_revision is not None:
                if raw_revision <= old["revision"]:
                    continue
                revision = raw_revision
            else:
                revision = old["revision"] + 1
            if raw_sequence is not None:
                if raw_sequence <= old["sequence"]:
                    continue
                sequence = raw_sequence
            else:
                sequence = max(next_sequence, old["sequence"]) + 1
            merged = _merge_into(old, clean, revision=revision, sequence=sequence)
            if merged is not None:
                out[pos] = merged
                next_sequence = max(next_sequence, sequence)
            continue
        revision = raw_revision if raw_revision is not None else 1
        sequence = raw_sequence if raw_sequence is not None else next_sequence + 1
        clean["revision"] = revision
        clean["sequence"] = sequence
        out.append(clean)
        if nid:
            positions[nid] = len(out) - 1
        next_sequence = max(next_sequence, sequence)
    return _cap_notices(out, cap)


def notifications_array(
    notices: Any = None,
    *,
    limit: int = DEFAULT_NOTICE_LIMIT,
    owner_kind: Any = None,
    owner_id: Any = None,
) -> list[Notice]:
    """Return a detached, versioned JSON-safe notices list.

    Non-mapping entries are ignored.  Duplicate ids keep the highest revision
    (and highest sequence); an equal or older version never overwrites a newer
    one regardless of arrival order.  Terminal entries are never reopened.
    Missing versions on legacy entries are upgraded deterministically in list
    order, preserving the old last-write-wins behaviour for old persisted data.
    """
    if notices is None or isinstance(notices, (str, bytes, bytearray, memoryview)):
        return []
    if isinstance(notices, Mapping):
        items: Iterable[Any] = (notices,)
    else:
        try:
            items = iter(notices)
        except TypeError:
            return []
    return _normalise_entries(items, limit=limit, owner_kind=owner_kind, owner_id=owner_id)


def merge_notice(
    notices: Any,
    incoming: Mapping[str, Any],
    *,
    limit: int = DEFAULT_NOTICE_LIMIT,
    owner_kind: Any = None,
    owner_id: Any = None,
) -> list[Notice]:
    """Return a new list with ``incoming`` appended or merged by ``id``.

    ``incoming`` without version fields is a fresh publisher event and gets the
    next ``revision`` and ``sequence``.  An incoming snapshot carrying a
    revision/sequence is accepted only when both are newer; stale snapshots
    (including snapshots for an already evicted notice) are ignored.  Settled
    notices are immutable.  The input list is never mutated.
    """
    cap = max(0, int(limit))
    if not cap:
        return []
    out = notifications_array(notices, limit=cap, owner_kind=owner_kind, owner_id=owner_id)
    if not isinstance(incoming, Mapping):
        return out
    canonical_owner = _canonical_owner(owner_kind, owner_id)
    raw_revision = _positive_int(incoming.get("revision"))
    raw_sequence = _positive_int(incoming.get("sequence"))
    clean = _coerce_notice(incoming, canonical_owner)
    now = _now()
    if not clean["created_at"]:
        clean["created_at"] = now
    if not clean["updated_at"]:
        clean["updated_at"] = clean["created_at"]
    nid = clean["id"]
    max_sequence = max((n["sequence"] for n in out), default=0)
    existing_pos = next((idx for idx, n in enumerate(out) if nid and n.get("id") == nid), None)
    if existing_pos is not None:
        old = out[existing_pos]
        if _normalise_state(old.get("state")) in SETTLED_NOTICE_STATES:
            return out
        if raw_revision is not None:
            if raw_revision <= old["revision"]:
                return out
            revision = raw_revision
        else:
            revision = old["revision"] + 1
        if raw_sequence is not None:
            if raw_sequence <= old["sequence"]:
                return out
            sequence = raw_sequence
        else:
            sequence = max(max_sequence, old["sequence"]) + 1
        merged = _merge_into(old, clean, revision=revision, sequence=sequence)
        if merged is None:
            return out
        out[existing_pos] = merged
    else:
        if raw_revision is None and raw_sequence is None:
            revision = 1
            sequence = max_sequence + 1
        else:
            if raw_sequence is not None and raw_sequence <= max_sequence:
                return out
            revision = raw_revision if raw_revision is not None else 1
            sequence = raw_sequence if raw_sequence is not None else max_sequence + 1
        clean["revision"] = revision
        clean["sequence"] = sequence
        out.append(clean)
    return _cap_notices(out, cap)


def settle_open_notices(
    notices: Any,
    *,
    state: str,
    message: str,
    terminal_reason: str,
    meta: Optional[Mapping[str, Any]] = None,
    limit: int = DEFAULT_NOTICE_LIMIT,
    owner_kind: Any = None,
    owner_id: Any = None,
) -> list[Notice]:
    """Close pending/active notices when their owner scope ends or restarts.

    This never claims success: callers pass ``failed`` or ``cancelled`` (or a
    withdrawal state).  Original ``reason``, ``stage``, origin fields and the
    previous message are preserved; closure information is recorded in
    ``terminal_reason`` / ``previous_state`` / ``previous_message``.
    """
    target = _normalise_state(state)
    if target not in SETTLED_NOTICE_STATES or target in _SUCCESS_NOTICE_STATES:
        raise ValueError("settle_open_notices only accepts a non-success terminal state")
    out = notifications_array(notices, limit=limit, owner_kind=owner_kind, owner_id=owner_id)
    if not out:
        return out
    closure_meta = json_safe(dict(meta)) if isinstance(meta, Mapping) else {}
    if not isinstance(closure_meta, dict):
        closure_meta = {}
    now = _now()
    sequence = max((n["sequence"] for n in out), default=0)
    for pos, old in enumerate(list(out)):
        if _normalise_state(old.get("state")) not in OPEN_NOTICE_STATES:
            continue
        sequence += 1
        closing: Notice = {
            **old,
            "state": target,
            "message": _text(message) or old.get("message") or "",
            "updated_at": now,
            "meta": {**(old.get("meta") or {}), **closure_meta},
            "previous_state": old.get("state") or "",
            "previous_message": old.get("message") or "",
            "terminal_reason": _text(terminal_reason),
        }
        merged = _merge_into(old, closing, revision=int(old["revision"]) + 1, sequence=sequence)
        if merged is not None:
            out[pos] = merged
    return _cap_notices(out, max(0, int(limit)))


def notice_snapshot_revision(notices: Any) -> int:
    """Return the highest notice sequence in a snapshot (0 for none)."""
    if not isinstance(notices, (list, tuple)):
        return 0
    return max((_positive_int(n.get("sequence")) or 0 for n in notices if isinstance(n, Mapping)), default=0)


def publish_runtime_notice(
    kind: str,
    *,
    notice_id: str,
    stage: str,
    reason: str,
    message: str,
    state: str = NOTICE_ACTIVE,
    meta: Optional[dict[str, Any]] = None,
) -> Notice:
    """Publish one notice to the sink bound in this context and return its payload.

    With no active :func:`notice_scope` this is a safe no-op after building the
    payload.  A sink may return the canonical stored notice (including its
    assigned ``revision``/``sequence`` and canonical owner); JobManager and
    TaskQueue sinks do so.  Plain callback sinks such as ``list.append`` need
    no changes and receive the base payload.
    """
    now = _now()
    safe_meta = json_safe(meta) if meta is not None else {}
    if not isinstance(safe_meta, dict):
        safe_meta = {"value": safe_meta}
    clean_stage = _text(stage)
    clean_reason = _text(reason)
    owner_kind, owner_id = _NOTICE_OWNER.get()
    owner_kind, owner_id = _owner_pair(owner_kind, owner_id)
    payload: Notice = {
        "id": _text(notice_id).strip() or new_notice_id(),
        "kind": _text(kind).strip(),
        "stage": clean_stage,
        "reason": clean_reason,
        "message": _text(message),
        "state": _normalise_state(state),
        "meta": safe_meta,
        "created_at": now,
        "updated_at": now,
        "owner_kind": owner_kind,
        "owner_id": owner_id,
        "origin_stage": clean_stage,
        "origin_reason": clean_reason,
    }
    sink = _NOTICE_SINK.get()
    if sink is not None:
        canonical = sink(_notice_copy(payload))
        if isinstance(canonical, Mapping):
            return _notice_copy(canonical)
    return payload


def current_notice_sink() -> Optional[NoticeSink]:
    """Return the sink bound in the current context, if any."""
    return _NOTICE_SINK.get()


def current_notice_owner() -> tuple[str, str]:
    """Return the canonical ``(owner_kind, owner_id)`` bound in this context."""
    return _NOTICE_OWNER.get()


@contextmanager
def notice_scope(
    sink: Optional[NoticeSink],
    *,
    owner_kind: Any = None,
    owner_id: Any = None,
) -> Iterator[Optional[NoticeSink]]:
    """Bind a sink (and optional job/task owner) for this thread / asyncio task.

    The previous sink and owner are restored on every exit, including errors.
    Omitting owner arguments inherits an enclosing owner; passing them binds a
    new canonical allow-listed owner pair.
    """
    if sink is not None and not callable(sink):
        raise TypeError("notice sink must be callable or None")
    sink_token = _NOTICE_SINK.set(sink)
    owner_token = None
    if owner_kind is not None or owner_id is not None:
        owner_token = _NOTICE_OWNER.set(_owner_pair(owner_kind, owner_id))
    try:
        yield sink
    finally:
        if owner_token is not None:
            _NOTICE_OWNER.reset(owner_token)
        _NOTICE_SINK.reset(sink_token)
