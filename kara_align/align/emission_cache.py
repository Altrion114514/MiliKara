"""On-disk cache of acoustic emissions (design §6, "声学分数" layer).

The key binds the analysed audio, model identity *and the concrete model
snapshot that produced the result*.  A checkpoint with the same repository id
and revision but a different local snapshot therefore cannot reuse another
snapshot's scores.  Resolved device, worker/process ids, retry/attempt counts,
notices and notes describe an execution, not its semantic result, and are not
part of the key.

Only explicitly complete, finite, two-dimensional float emissions are written.
Format 2 records the stable provenance and an array digest in the metadata.
Format 1 entries have neither and are deliberately ignored (fail closed); they
are recomputed rather than migrated.  A temporary file is fully written and
synced before an atomic replace; metadata is published last.  ``logp`` is kept
as float32 in an ``.npz`` next to a ``.json`` meta file.  No user audio lives
here, so the cache can be cleared at any time.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..interfaces import Emission
from ..models import BackendInfo, stable_hash
from ..timebase import FrameMap

# Version 1 had no source provenance or content digest.  Its keys are also
# different because ``fmt`` is part of the key; never migrate an entry to 2.
CACHE_FORMAT = 2
PROVENANCE_SCHEMA = 1

# Keys that may change between two executions of the same model snapshot.
# They are removed recursively from backend extras before hashing and before
# diagnostic backend metadata is persisted.  Deliberately use an exact-name
# set (not a substring heuristic): real configuration such as
# ``delimiter_as_blank``, chunk/context sizes and normalization must stay
# significant.
_VOLATILE_FIELDS = frozenset({
    "device", "requested_device", "resolved_device", "selected_device",
    "actual_device", "execution_device", "runtime_device", "worker_device",
    "notes", "note", "notice", "notices", "notification", "notifications",
    "notice_id", "notification_id",
    "pid", "parent_pid", "ppid", "worker_pid", "process_id", "worker_id",
    "attempt", "attempts", "attempt_id", "attempt_number", "retry", "retries",
    "retry_count", "fault_count", "failure_count", "recovery_count",
    "job_id", "request_id", "cache_key", "cache_hit",
    "runtime_evidence", "recovery_evidence", "started_at", "finished_at",
    "elapsed_ms", "duration_ms",
    # Recovery/execution state is runtime evidence, not model semantics.  A
    # completed fallback must remain reusable by a later normal GPU execution
    # of the same immutable snapshot, and cache lookup before a fault must use
    # the same model key as the final backend info after recovery.
    "gpu_recovery_pending", "gpu_recovery_stage", "failed_device",
    "cpu_fallback_active", "cpu_fallback_attempts",
    "cpu_fallback_completed_segments", "cpu_fallback_workers_reaped",
    "model_device_verified", "last_notice_id", "last_notice_state",
    "execution_evidence",
})

# Canonical inputs for model provenance.  Other backends may leave them out;
# a model backend that has a concrete snapshot must supply identity and
# fingerprint (the names are also those used by its model-cache bindings).
_SOURCE_INPUT_FIELDS = frozenset({
    "source_identity", "source_fingerprint", "model_source", "source_provenance",
})

_HEX = frozenset("0123456789abcdef")


def _stable_value(value: Any) -> Any:
    """A deterministic JSON-like value without volatile execution details."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    elif isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            name = str(raw_key)
            if name.lower() in _VOLATILE_FIELDS:
                continue
            cleaned[name] = _stable_value(item)
        return {name: cleaned[name] for name in sorted(cleaned)}
    if isinstance(value, (list, tuple)):
        return [_stable_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # Keep canonical config deterministic even if a caller supplied NaN;
        # strict JSON output is handled separately before publishing metadata.
        return value if math.isfinite(value) else repr(value)
    # Do not leak reprs containing memory addresses into semantic keys.
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _binding_field(binding: Any, name: str) -> Any:
    if isinstance(binding, Mapping):
        return binding.get(name)
    return getattr(binding, name, None)


def _source_identifiers(extra: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Read the stable snapshot binding exposed by a backend's ``.info()``.

    Contract for the model backend: ``extra["source_identity"]`` is the
    canonical source binding identity and ``extra["source_fingerprint"]`` is
    its content-aware snapshot digest.  A structured ``model_source`` (or
    ``source_provenance``) binding with ``identity``/``fingerprint`` fields is
    accepted as well so callers can pass the model-cache binding directly.
    These identifiers are opaque here; execution device and worker data are
    never read from them.
    """
    binding = extra.get("model_source")
    if binding is None:
        binding = extra.get("source_provenance")
    identity = extra.get("source_identity")
    fingerprint = extra.get("source_fingerprint")
    if identity is None:
        identity = _binding_field(binding, "identity")
    if fingerprint is None:
        fingerprint = _binding_field(binding, "fingerprint")

    def clean(value: Any, label: str) -> Optional[str]:
        if value is None or value == "":
            return None
        if isinstance(value, os.PathLike):
            value = os.fspath(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"emission 缓存来源 {label} 必须是非空字符串")
        return value

    return clean(identity, "identity"), clean(fingerprint, "fingerprint")


def _config_parts(backend_info: Optional[BackendInfo]) -> tuple[dict[str, Any], Optional[str], Optional[str]]:
    if backend_info is None:
        return {"backend": None}, None, None
    extra = dict(backend_info.extra or {})
    identity, fingerprint = _source_identifiers(extra)
    # Source identifiers are represented once, in ``provenance``.  Their raw
    # carrier structures (for example a dataclass binding) must not leak
    # loader-private representation into the semantic key.
    stable_extra = _stable_value({
        key: value for key, value in extra.items() if str(key) not in _SOURCE_INPUT_FIELDS
    })
    if identity is None and fingerprint is None and not backend_info.model_revision:
        # Compatibility for a local model supplied without the new explicit
        # provenance API.  Bound model backends never take this path.  The
        # persisted provenance records ``source_bound=False`` so callers can
        # distinguish this conservative legacy fallback from a verified
        # snapshot binding.
        stamp = local_model_stamp(backend_info.model_id)
        if stamp is not None:
            stable_extra["local_model_files"] = stamp
    config = {
        "backend": backend_info.name,
        "model": backend_info.model_id,
        "rev": backend_info.model_revision,
        "profile": backend_info.profile,
        "sr": int(backend_info.sample_rate),
        "hop": backend_info.frame_hop_samples,
        "extra": stable_extra,
    }
    return config, identity, fingerprint


def _provenance_for(config: dict[str, Any], identity: Optional[str],
                    fingerprint: Optional[str]) -> dict[str, Any]:
    return {
        "schema": PROVENANCE_SCHEMA,
        "source_identity": identity,
        "source_fingerprint": fingerprint,
        "source_bound": identity is not None and fingerprint is not None,
        "config_sha256": stable_hash(config, n=64),
    }


def emission_cache_provenance(backend_info: Optional[BackendInfo]) -> dict[str, Any]:
    """Return the stable, JSON-persistable provenance used by the cache."""
    config, identity, fingerprint = _config_parts(backend_info)
    return _provenance_for(config, identity, fingerprint)


def local_model_stamp(model_id: Optional[str]) -> Optional[list]:
    """Legacy list of (name, size, mtime) for a local model path.

    Kept as a public helper for old diagnostics, but format-2 cache keys do not
    trust this partial, second-resolution stamp as provenance.  The backend's
    canonical source identity/fingerprint is the authority.
    """
    if not model_id:
        return None
    try:
        path = Path(model_id).expanduser()
        if not path.exists():
            return None
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        return [
            (str(p.relative_to(path)) if p != path else p.name,
             p.stat().st_size, int(p.stat().st_mtime))
            for p in files[:200]
        ]
    except OSError:
        return None


def emission_cache_key(audio_sha256: str, role: str, origin_samples: int, backend_info: BackendInfo,
                       chunk_s: float, context_s: float, resample_desc: str) -> str:
    """Semantic key: audio/parameters + stable model snapshot provenance."""
    config, identity, fingerprint = _config_parts(backend_info)
    provenance = _provenance_for(config, identity, fingerprint)
    return stable_hash({
        "fmt": CACHE_FORMAT,
        "audio": audio_sha256,
        "role": role,
        "origin": int(origin_samples),
        "config": config,
        "provenance": provenance,
        "chunk_s": float(chunk_s),
        "context_s": float(context_s),
        "resample": resample_desc,
    }, n=32)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX for ch in value)


def _valid_provenance(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("schema") != PROVENANCE_SCHEMA:
        return False
    identity = value.get("source_identity")
    fingerprint = value.get("source_fingerprint")
    for item in (identity, fingerprint):
        if item is not None and (not isinstance(item, str) or not item.strip()):
            return False
    bound = identity is not None and fingerprint is not None
    return type(value.get("source_bound")) is bool and value["source_bound"] == bound \
        and _is_sha256(value.get("config_sha256"))


def _valid_execution_record(value: Any) -> bool:
    """Validate optional runtime evidence without making it part of the key.

    Entries written before execution receipts existed remain readable.  A
    receipt is descriptive only: it never affects semantic provenance, and a
    cache hit must report this stored record as historical, not as a new run.
    """
    if not isinstance(value, dict) or value.get("schema") != 1:
        return False
    if not isinstance(value.get("requested_device"), str):
        return False
    effective = value.get("effective_device")
    if effective is not None and not isinstance(effective, str):
        return False
    if value.get("cache_hit") is not False or value.get("executed") is not True:
        return False
    for name in ("device_verified", "fallback_used"):
        if type(value.get(name)) is not bool:
            return False
    if not isinstance(value.get("source"), str):
        return False
    if not isinstance(value.get("evidence"), dict) or not isinstance(value.get("verification"), dict):
        return False
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False
    return len(encoded.encode("utf-8")) <= 32768


def _provenance_digest(key: str, provenance: dict[str, Any]) -> str:
    # Binding the key prevents copying another entry's otherwise valid
    # provenance into this metadata file.
    return stable_hash({"key": key, "provenance": provenance}, n=64)


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def _validated_logp(emission: Emission) -> np.ndarray:
    source = np.asarray(emission.logp)
    if source.ndim != 2 or not np.issubdtype(source.dtype, np.floating):
        raise ValueError("拒绝缓存非二维浮点声学分数")
    logp = np.ascontiguousarray(source, dtype=np.float32)
    if logp.shape[0] <= 0 or logp.shape[1] <= 0:
        raise ValueError("拒绝缓存空声学分数")
    if not np.isfinite(logp).all():
        raise ValueError("拒绝缓存含 NaN/Inf 的声学分数")
    return logp


def _validated_frame_map(emission: Emission) -> dict[str, int]:
    fm = emission.frame_map
    values: dict[str, int] = {}
    for name in ("sample_rate", "hop_samples", "offset_samples", "origin_samples"):
        value = getattr(fm, name, None)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"声学分数 FrameMap.{name} 必须为整数")
        values[name] = int(value)
    if values["sample_rate"] <= 0 or values["hop_samples"] <= 0:
        raise ValueError("声学分数 FrameMap 采样率与帧步长必须为正")
    return values


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _valid_frame_meta(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if set(value) != {"sample_rate", "hop_samples", "offset_samples", "origin_samples"}:
        return False
    if not all(type(value[name]) is int for name in value):
        return False
    return value["sample_rate"] > 0 and value["hop_samples"] > 0


class EmissionCache:
    def __init__(self, root_dir: str | os.PathLike) -> None:
        self.root = Path(root_dir)

    def _paths(self, key: str) -> tuple[Path, Path]:
        d = self.root / key[:2]
        return d / f"{key}.npz", d / f"{key}.json"

    def _read_meta(self, key: str, meta: Path) -> Optional[dict[str, Any]]:
        try:
            m = json.loads(meta.read_text("utf-8"))
        except (OSError, UnicodeError, ValueError):
            return None
        if not isinstance(m, dict):
            return None
        if m.get("format") != CACHE_FORMAT or m.get("complete") is not True or m.get("key") != key:
            return None
        if not _positive_int(m.get("num_frames")) or not _positive_int(m.get("vocab_size")):
            return None
        blank = m.get("blank_id")
        if type(blank) is not int or not 0 <= blank < m["vocab_size"]:
            return None
        if not _valid_frame_meta(m.get("frame_map")):
            return None
        if m.get("logp_dtype") != "float32" or not _is_sha256(m.get("logp_sha256")):
            return None
        provenance = m.get("provenance")
        if not _valid_provenance(provenance):
            return None
        if m.get("provenance_digest") != _provenance_digest(key, provenance):
            return None
        if "execution" in m and not _valid_execution_record(m["execution"]):
            return None
        return m

    def has(self, key: str) -> bool:
        """True only for a complete, self-consistent, readable entry."""
        return self.get(key) is not None

    def get(self, key: str) -> Optional[Emission]:
        record = self.get_with_meta(key)
        return record[0] if record is not None else None

    def get_with_meta(self, key: str) -> Optional[tuple[Emission, dict[str, Any]]]:
        """Return the validated emission and its metadata together, or None."""
        npz, meta = self._paths(key)
        if not (npz.is_file() and meta.is_file()):
            return None
        m = self._read_meta(key, meta)
        if m is None:
            return None
        try:
            with np.load(npz, allow_pickle=False) as z:
                if set(z.files) != {"logp"}:
                    return None
                stored = z["logp"]
                if stored.dtype != np.dtype("float32"):
                    return None
                if stored.shape != (m["num_frames"], m["vocab_size"]):
                    return None
                if not np.isfinite(stored).all():
                    return None
                if _array_sha256(stored) != m["logp_sha256"]:
                    return None
                logp = np.array(stored, dtype=np.float32, copy=True)
            fm = m["frame_map"]
            emission = Emission(
                logp=logp,
                frame_map=FrameMap(fm["sample_rate"], fm["hop_samples"],
                                   fm["offset_samples"], fm["origin_samples"]),
                blank_id=int(m["blank_id"]), cache_key=key,
            )
            return emission, m
        except (OSError, ValueError, KeyError, TypeError, EOFError,
                AttributeError, OverflowError, zipfile.BadZipFile):
            return None

    def put(self, key: str, emission: Emission, backend_info: Optional[BackendInfo] = None, *,
            complete: bool, execution: Optional[dict[str, Any]] = None) -> None:
        if complete is not True:
            raise ValueError("拒绝缓存未确认、不完整或已取消的声学分数")
        logp = _validated_logp(emission)
        frame_map = _validated_frame_map(emission)
        blank_id = emission.blank_id
        if isinstance(blank_id, bool) or not isinstance(blank_id, (int, np.integer)):
            raise ValueError("声学分数 blank_id 必须为整数")
        blank_id = int(blank_id)
        if not 0 <= blank_id < logp.shape[1]:
            raise ValueError("声学分数 blank_id 超出词表范围")

        provenance = emission_cache_provenance(backend_info)
        try:
            backend = None if backend_info is None else _stable_value(backend_info.model_dump())
            execution_record = None
            if execution is not None:
                if not _valid_execution_record(execution):
                    raise ValueError("execution 记录不符合 schema 1 或包含本次未实际执行的声明")
                # Round-trip through JSON so tuples/numpy scalars cannot leak
                # into the metadata or make a later get reject the whole entry.
                execution_record = json.loads(json.dumps(
                    execution, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
                ))
            m = {
                "format": CACHE_FORMAT,
                "complete": True,
                "key": key,
                "num_frames": int(logp.shape[0]),
                "vocab_size": int(logp.shape[1]),
                "logp_dtype": "float32",
                "logp_sha256": _array_sha256(logp),
                "blank_id": blank_id,
                "frame_map": frame_map,
                "provenance": provenance,
                "provenance_digest": _provenance_digest(key, provenance),
                "backend": backend,
            }
            if execution_record is not None:
                m["execution"] = execution_record
            # Serialize before touching either destination: a non-serializable
            # diagnostic value must not replace a valid cached array first.
            meta_bytes = json.dumps(
                m, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无法保存声学缓存 provenance：{exc}") from exc

        npz, meta = self._paths(key)
        npz.parent.mkdir(parents=True, exist_ok=True)
        npz_tmp: Optional[Path] = None
        meta_tmp: Optional[Path] = None
        try:
            fd, raw_tmp = tempfile.mkstemp(dir=npz.parent, suffix=".npz.tmp")
            npz_tmp = Path(raw_tmp)
            with os.fdopen(fd, "wb") as handle:
                np.savez(handle, logp=logp)
                handle.flush()
                os.fsync(handle.fileno())
            fd, raw_tmp = tempfile.mkstemp(dir=npz.parent, suffix=".json.tmp")
            meta_tmp = Path(raw_tmp)
            with os.fdopen(fd, "wb") as handle:
                handle.write(meta_bytes)
                handle.flush()
                os.fsync(handle.fileno())

            # Array first, metadata last.  Both replacements are checked
            # against the array digest and metadata signature on read.  If the
            # second replace fails, remove the destination pair rather than
            # leaving a new array under an older "complete" metadata file.
            os.replace(npz_tmp, npz)
            npz_tmp = None
            try:
                os.replace(meta_tmp, meta)
                meta_tmp = None
            except BaseException:
                npz.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                raise
        finally:
            if npz_tmp is not None:
                npz_tmp.unlink(missing_ok=True)
            if meta_tmp is not None:
                meta_tmp.unlink(missing_ok=True)
        emission.cache_key = key

    def delete(self, key: str) -> None:
        for p in self._paths(key):
            p.unlink(missing_ok=True)

    def clear(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)

    def size_bytes(self) -> int:
        if not self.root.exists():
            return 0
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
