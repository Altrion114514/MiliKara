"""Hugging Face wav2vec2 / MMS CTC backend.

Default weights: ``NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn`` pinned to
an exact commit (never "latest").  The model outputs per-frame logits over a
character vocabulary (``a``-``z``, ``'``, word delimiter ``|``, ``[UNK]``,
``[PAD]``); ``[PAD]`` is the CTC blank.

Design decisions
----------------
* Tokens: each unit text is lower-cased and mapped character by character.
  Whitespace is skipped (it is not a sound); any other character missing from
  the vocabulary is reported in ``TokenizedUnit.unknown`` – never silently
  dropped – and the caller decides how to flag the unit.
* The word delimiter ``|`` is **not** inserted between units: units are
  sub-word morae and the delimiter does not belong to any unit.  The default
  model does emit ``|`` between words (greedy decode of TTS speech gives
  ``kimi|to|aruitamichi``), so by default (``delimiter_as_blank=True``) the
  delimiter's probability mass is merged into the blank column
  (``logaddexp``) – frames spent on word gaps then behave like blank instead
  of being forced onto a neighbouring mora.  Recorded in ``BackendInfo.extra``.
* Normalisation: the feature extractor uses zero-mean / unit-variance over
  its input.  We normalise over the *whole analysed signal once* and then feed
  chunks unnormalised, so the chunked result only depends on the audio and the
  chunk context, not on chunk boundaries' statistics.
* Frames: frame ``t`` covers samples ``[t*hop, t*hop + rf)`` of the analysed
  16 kHz signal (hop = product of conv strides = 320, rf = 400 for this
  architecture).  ``FrameMap.offset_samples`` is 0, i.e. a frame's time is the
  start of its receptive field; all values come from the model config.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import gc
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ... import gpu as _gpu_contract
from ...gpu import (
    GpuFailureKind,
    GpuConfigurationError,
    GpuDeviceSelectionFailure,
    GpuInferenceError,
    GpuLaunchFailure,
    classify_rocm_boundary_failure,
    classify_rocm_runtime_failure,
    is_rocm,
    normalize_cuda_device,
    resolve_torch_device,
)
from ...interfaces import Cancelled, Emission, TokenizedUnit
from ...models import BackendInfo
from ...timebase import FrameMap
from .chunking import chunked_forward, conv_output_length, receptive_field
from .rocm_fallback import CpuFallbackError, EmissionLogpError, validate_emission_logp
from .rocm_process import WorkerAdmissionBlocked, WorkerJobUnavailable, WorkerSpawnCleanupError
from .rocm_recovery import (
    GpuExecutionFailure,
    canonical_cuda_device,
    enter_rocm_failure,
    remember_rocm_selection,
    require_canonical_cuda,
    rocm_execution_guard,
    rocm_failure_state,
    rocm_process_requires_recovery,
    rocm_selected_device,
)

DEFAULT_MODEL_ID = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
# commit sha verified via HfApi().model_info(...) on 2026-09-23
DEFAULT_REVISION = "2ab2b5f46539ee284703c281f286b01d2410ee12"
# from the model card metadata of that revision
DEFAULT_LICENSE = "cc-by-nc-sa-4.0"
ML_HINT = "CTC 对齐后端需要 torch 和 transformers：pip install 'milikara[ml]'"

_log = logging.getLogger(__name__)
_MODEL_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_LOCK = threading.Lock()
# Kept as a small compatibility surface for diagnostics/tests.  Model
# provenance is deliberately never cached by (model_id, revision) alone.
_SOURCE_CACHE: dict[tuple[Any, ...], tuple[str, dict[str, Any], Optional[str]]] = {}
_SOURCE_LOCK = threading.RLock()


@dataclass(frozen=True)
class ModelSource:
    """Immutable provenance shared by the normal loader and CPU fallback."""

    model_id: str
    revision: Optional[str]
    source: str
    snapshot: Optional[str]
    local_files_only: bool
    identity: str
    fingerprint: str
    loader_kwargs: tuple[tuple[str, Any], ...]

    def kwargs(self) -> dict[str, Any]:
        return dict(self.loader_kwargs)


def _reset_rocm_recovery_state_for_tests() -> None:
    """Clear the process-level breaker between isolated unit-test cases."""
    from .rocm_recovery import _reset_rocm_recovery_state_for_tests as reset
    reset()


def _import_ml():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise RuntimeError(ML_HINT) from exc
    import torch
    import transformers
    return torch, transformers


def _normalize_device_request(requested: Any) -> str:
    """Use the shared torch-device spelling before any ROCm decision.

    Whitespace-only or missing requests mean ``auto``; a concrete request is
    stripped and lower-cased exactly once.  Prefer the contract exported by
    ``gpu.py`` (the fallback is only for old trees during staged upgrades).
    """
    shared = getattr(_gpu_contract, "normalize_torch_device_request", None)
    if shared is not None:
        return shared(requested)
    if requested is None:
        return "auto"
    if not isinstance(requested, str):
        raise GpuConfigurationError("device 必须是字符串或 None")
    return requested.strip().lower() or "auto"


def resolve_device(device: str) -> str:
    requested = _normalize_device_request(device)
    if requested != "auto":
        return resolve_torch_device(None, requested)
    torch, _ = _import_ml()
    return resolve_torch_device(torch, requested)


def _repo_dir_name(model_id: str) -> str:
    return "models--" + model_id.replace("/", "--")


def _cache_targets_bundled(cache_dir: str | Path | None, model_id: str) -> bool:
    if not cache_dir:
        return False
    from ...project import store

    c = Path(cache_dir)
    repo_name = _repo_dir_name(model_id)
    return (
        store.is_bundled_models_path(c)
        or store.is_bundled_models_path(c / repo_name)
        or store.is_bundled_models_path(c / (repo_name + ".part"))
    )


def _writable_alignment_cache_dir(model_id: str) -> Optional[str]:
    if Path(model_id).expanduser().exists():
        return None
    from ...project import store

    name = _repo_dir_name(model_id)
    bundled_root = store._bundled_models_root_raw()
    candidate_fns = (
        lambda: store.models_dir("alignment"),
        lambda: store.home_dir() / "models" / "alignment",
        lambda: store._safe_fallback_home(bundled_root) / "models" / "alignment",
        lambda: Path(tempfile.gettempdir()) / "milikara-home" / "models" / "alignment",
    )
    d: Optional[Path] = None
    for cand_fn in candidate_fns:
        try:
            cand = cand_fn()
        except (OSError, RuntimeError):
            continue
        if bundled_root is not None and (
            store.is_bundled_models_path(cand)
            or store._overlaps_bundled_root(cand, bundled_root)
            or store.is_bundled_models_path(cand / name)
            or store.is_bundled_models_path(cand / (name + ".part"))
        ):
            continue
        d = cand
        break
    if d is None:
        raise RuntimeError("拒绝将只读内置模型目录作为可写对齐模型缓存")
    if not d.is_dir():
        d.mkdir(parents=True, exist_ok=True)
    if not (d / name).exists():
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        src = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub")) / name
        if src.is_dir():
            tmp = d / (name + ".part")
            try:
                store.assert_not_bundled_write_target(tmp, what="对齐模型缓存临时目录")
                store.assert_not_bundled_write_target(d / name, what="对齐模型缓存目录")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(src, tmp, symlinks=os.name != "nt")
                os.replace(tmp, d / name)
            except (OSError, RuntimeError):
                shutil.rmtree(tmp, ignore_errors=True)
    return str(d)


def _call_model_cache_dir(model_id: str, revision: Optional[str]) -> Optional[str]:
    try:
        return model_cache_dir(model_id, revision=revision)
    except TypeError as exc:
        if "revision" not in str(exc) and "keyword" not in str(exc) and "positional" not in str(exc):
            raise
        return model_cache_dir(model_id)


def _resolve_model_source(
    model_id: str,
    revision: Optional[str],
    *,
    allow_download: bool = True,
    source_hint: Optional[str] = None,
) -> tuple[str, dict[str, Any], Optional[str]]:
    """One resolution path used by weight loading and metadata-only recovery."""
    if source_hint:
        hinted = Path(source_hint)
        validated = _complete_snapshot(hinted)
        if validated is None:
            raise GpuInferenceError("指定的本地模型来源无效或已变化；不会改用其他来源或联网加载")
        return validated, {"local_files_only": True}, validated
    with _SOURCE_LOCK:
        from ...project import store

        # Resolution is intentionally not cached by (model_id, revision): a
        # mutable local snapshot may change, and a failed hint must never
        # silently resolve to a different cached model.
        cache = _call_model_cache_dir(model_id, revision)
        snapshot = _strict_local_snapshot_path(model_id, revision, cache)
        if snapshot is None and cache is not None and _cache_targets_bundled(cache, model_id):
            cache = _writable_alignment_cache_dir(model_id)
            snapshot = _strict_local_snapshot_path(model_id, revision, cache)
        if (
            snapshot is None and allow_download and cache is not None
            and os.environ.get("HF_HUB_OFFLINE") != "1"
            and os.environ.get("TRANSFORMERS_OFFLINE") != "1"
        ):
            snapshot = _download_hub_snapshot(model_id, revision, cache)
        if snapshot is not None:
            resolved = (snapshot, {"local_files_only": True}, snapshot)
        elif allow_download:
            where: dict[str, Any] = {"revision": revision}
            if cache:
                where["cache_dir"] = cache
            resolved = (model_id, where, None)
        else:
            # Offline metadata recovery may use an already-populated HF cache
            # but must never initiate a download after the GPU fault.
            where = {"revision": revision, "local_files_only": True}
            if cache:
                where["cache_dir"] = cache
            resolved = (model_id, where, None)
        return resolved[0], dict(resolved[1]), resolved[2]


def model_cache_dir(model_id: str, *, revision: Optional[str] = None) -> Optional[str]:
    """Where a Hub model is kept: ``<models>/alignment`` (store.models_dir), or the read-only bundled
    models directory of an installed desktop app when already shipped there, in the Hub's own layout,
    passed to the loader explicitly.  The first time, a copy already in the default Hugging Face
    cache is copied over (copied, not moved: other programs may use it).  A local folder given as
    the model is used as it is (None)."""
    if Path(model_id).expanduser().exists():
        return None
    from ...project import store
    from ...project.store import bundled_models_dir, models_dir

    d = models_dir("alignment")
    name = _repo_dir_name(model_id)
    if (d / name).exists() and not store.is_bundled_models_path(d / name):
        return str(d)
    bundled = bundled_models_dir("alignment")
    if bundled is not None and (bundled / name).is_dir():
        if _strict_local_snapshot_path(model_id, revision, str(bundled)) is not None:
            return str(bundled)
    return _writable_alignment_cache_dir(model_id)


def _is_safe_shard_name(shard: str) -> bool:
    if not isinstance(shard, str) or not shard or "\x00" in shard:
        return False
    if "/" in shard or "\\" in shard or ":" in shard or shard in (".", ".."):
        return False
    p = Path(shard)
    return p.name == shard and not p.is_absolute() and ".." not in p.parts


def _allowed_snapshot_roots(snap: Path) -> tuple[Path, ...]:
    res = snap.resolve()
    if res.parent.name == "snapshots" and (res.parent.parent / "blobs").is_dir():
        return (res, (res.parent.parent / "blobs").resolve())
    return (res,)


def _is_contained_file(path: Path, allowed_roots: tuple[Path, ...]) -> bool:
    try:
        if not path.is_file():
            return False
        real = path.resolve(strict=True)
        return any(real.is_relative_to(root) for root in allowed_roots)
    except (OSError, RuntimeError):
        return False


def _complete_snapshot(snap: Path) -> Optional[str]:
    """Validate a local directory as a complete, self-contained model snapshot."""
    try:
        if not snap.is_dir():
            return None
        if not (snap / "config.json").is_file():
            return None
        if not ((snap / "vocab.json").is_file() or (snap / "tokenizer.json").is_file()):
            return None
        allowed = _allowed_snapshot_roots(snap)
        canonical = str(snap.resolve(strict=True))
        for single in ("model.safetensors", "pytorch_model.bin"):
            wf = snap / single
            if wf.is_file():
                return canonical if _is_contained_file(wf, allowed) else None
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = snap / index_name
            if not index.is_file():
                continue
            try:
                weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            except (OSError, ValueError):
                continue
            if not isinstance(weight_map, dict) or not weight_map:
                continue
            shards = [str(v) for v in weight_map.values() if v]
            if not shards or any(not _is_safe_shard_name(shard) for shard in shards):
                return None
            if all(_is_contained_file(snap / shard, allowed) for shard in shards):
                return canonical
    except (OSError, RuntimeError, TypeError):
        return None
    return None


def _strict_local_snapshot_path(model_id: str, revision: Optional[str], cache_dir: Optional[str]) -> Optional[str]:
    """Return a complete local snapshot directory so an already-downloaded model never waits on the Hub."""
    local = Path(model_id).expanduser()
    if local.is_absolute():
        return _complete_snapshot(local)
    snap: Optional[Path] = None
    if cache_dir:
        repo_dir = Path(cache_dir) / _repo_dir_name(model_id)
        if revision:
            direct = repo_dir / "snapshots" / revision
            if direct.is_dir():
                snap = direct
        elif (repo_dir / "snapshots").is_dir():
            refs_main = repo_dir / "refs" / "main"
            if refs_main.is_file():
                try:
                    ref_rev = refs_main.read_text(encoding="utf-8").strip()
                    if ref_rev:
                        cand = repo_dir / "snapshots" / ref_rev
                        if cand.is_dir() and _complete_snapshot(cand) is not None:
                            snap = cand
                except OSError:
                    pass
            if snap is None:
                try:
                    for cand in sorted((repo_dir / "snapshots").iterdir()):
                        if cand.is_dir() and _complete_snapshot(cand) is not None:
                            snap = cand
                            break
                except OSError:
                    pass
    if snap is None:
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(model_id, revision=revision, cache_dir=cache_dir, local_files_only=True))
        except Exception:
            return None
    return _complete_snapshot(snap) if snap is not None else None


def _local_snapshot_path(
    model_id: str, revision: Optional[str], cache_dir: Optional[str],
) -> Optional[str]:
    """Historical ordinary-device resolution, without strict snapshot pinning.

    Direct absolute directories keep the old trusted-path behaviour even when
    they are not self-contained.  Hub/cache snapshots keep the historical
    config/tokenizer/weight/shard containment checks.  Strict ROCm and worker
    loads do not call this helper.
    """
    local = Path(model_id).expanduser()
    if local.is_absolute():
        try:
            if local.is_dir():
                return str(local)
        except OSError:
            return None
    snap: Optional[Path] = None
    if cache_dir and revision:
        direct = Path(cache_dir) / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
        if direct.is_dir():
            snap = direct
    if snap is None:
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(
                model_id, revision=revision, cache_dir=cache_dir, local_files_only=True,
            ))
        except Exception:
            return None
    if not (snap / "config.json").is_file():
        return None
    if not ((snap / "vocab.json").is_file() or (snap / "tokenizer.json").is_file()):
        return None
    allowed = _allowed_snapshot_roots(snap)
    for single in ("model.safetensors", "pytorch_model.bin"):
        wf = snap / single
        if wf.is_file():
            return str(snap) if _is_contained_file(wf, allowed) else None
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = snap / index_name
        if not index.is_file():
            continue
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        except (OSError, ValueError):
            continue
        if not isinstance(weight_map, dict) or not weight_map:
            continue
        shards = [str(v) for v in weight_map.values() if v]
        if not shards:
            continue
        if any(not _is_safe_shard_name(shard) for shard in shards):
            return None
        if all(_is_contained_file(snap / shard, allowed) for shard in shards):
            return str(snap)
    return None


def _source_files(snapshot: str) -> list[Path]:
    """Files whose identity determines a model load, without following outside the snapshot."""
    root = Path(snapshot)
    names = [
        "config.json", "vocab.json", "tokenizer.json", "tokenizer_config.json",
        "added_tokens.json", "special_tokens_map.json", "preprocessor_config.json",
        "feature_extractor_config.json", "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    ]
    files: list[Path] = []
    for name in names:
        candidate = root / name
        if candidate.is_file():
            files.append(candidate)
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = root / index_name
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(weight_map, dict):
            for shard in sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v}):
                if _is_safe_shard_name(shard) and (root / shard).is_file():
                    files.append(root / shard)
    return sorted(set(files), key=lambda p: p.name)


def _source_fingerprint(snapshot: str) -> str:
    """Content-aware manifest; cheap to verify in a fallback worker."""
    root = Path(snapshot)
    allowed = _allowed_snapshot_roots(root)
    digest = hashlib.sha256()
    files = _source_files(snapshot)
    if not files:
        raise GpuInferenceError("本地模型快照没有可验证的文件")
    for path in files:
        try:
            if not _is_contained_file(path, allowed):
                raise GpuInferenceError(f"模型文件不在受信任的快照内：{path.name}")
            resolved = path.resolve(strict=True)
            stat = resolved.stat()
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(b"\0")
            # Hash the bytes actually backing every config, tokenizer and weight
            # file.  Size/mtime, a path name, or a cached Hub "revision" are not
            # immutable identity: a local snapshot can be replaced in place
            # while retaining all three.  This runs only when a source is pinned
            # (and in the disposable fallback worker to verify that pin), never
            # for every emission segment.
            with resolved.open("rb") as handle:
                while chunk := handle.read(1_048_576):
                    digest.update(chunk)
        except GpuInferenceError:
            raise
        except (OSError, RuntimeError) as exc:
            raise GpuInferenceError(f"无法读取模型来源：{type(exc).__name__}") from exc
    return digest.hexdigest()


def _model_source_binding(
    model_id: str, revision: Optional[str], *, allow_download: bool = True,
    source_hint: Optional[str] = None,
) -> tuple[ModelSource, dict[str, Any], Optional[str]]:
    source, where, snapshot = _resolve_model_source(
        model_id, revision, allow_download=allow_download, source_hint=source_hint,
    )
    if snapshot is None and Path(source).expanduser().is_dir():
        snapshot = _complete_snapshot(Path(source).expanduser())
    identity_source = snapshot if snapshot is not None else source
    try:
        identity = os.path.normcase(str(Path(identity_source).expanduser().resolve()))
    except (OSError, RuntimeError):
        identity = os.path.normcase(os.path.abspath(identity_source))
    fingerprint = _source_fingerprint(snapshot) if snapshot is not None else hashlib.sha256(
        json.dumps({"source": source, "where": where}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    binding = ModelSource(
        model_id=model_id, revision=revision, source=source, snapshot=snapshot,
        local_files_only=bool(where.get("local_files_only")), identity=identity,
        fingerprint=fingerprint, loader_kwargs=tuple(sorted(where.items())),
    )
    return binding, where, snapshot


def _verify_snapshot_binding(
    snapshot: str, expected_identity: str, expected_fingerprint: str, *,
    what: str = "模型来源",
) -> str:
    """Re-resolve a pinned snapshot after a real load and rehash its contents.

    This is deliberately a content proof, not a second ``mtime`` or path-name
    comparison: an in-place A -> B replacement with equal size and timestamps
    fails, including one that happens while a loader is reading the files.
    """
    try:
        root = Path(snapshot).expanduser().resolve(strict=True)
        actual_snapshot = _complete_snapshot(root)
        if actual_snapshot is None:
            raise GpuInferenceError(f"{what}在加载后重验失败：快照不完整或不可读")
        if os.path.normcase(str(Path(actual_snapshot).resolve(strict=True))) != os.path.normcase(str(root)):
            raise GpuInferenceError(f"{what}在加载后重验失败：真实快照身份发生变化")
        if os.path.normcase(str(root)) != os.path.normcase(str(expected_identity)):
            raise GpuInferenceError(f"{what}在加载后重验失败：实际路径与加载前固定身份不一致")
        actual_fingerprint = _source_fingerprint(actual_snapshot)
    except (Cancelled, KeyboardInterrupt, SystemExit):
        raise
    except GpuInferenceError as exc:
        text = str(exc)
        if "加载后重验失败" in text or "加载期间发生变化" in text:
            raise
        raise GpuInferenceError(f"{what}在加载后重验失败：{text}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise GpuInferenceError(
            f"{what}在加载后重验失败：{type(exc).__name__}: {exc}"
        ) from exc
    if actual_fingerprint != expected_fingerprint:
        raise GpuInferenceError(
            f"{what}在加载期间发生变化：重算内容指纹与加载前固定的 manifest 不一致"
        )
    return actual_fingerprint


def _verify_loaded_model_source(
    entry: dict[str, Any], pinned: ModelSource, *,
    expected_identity: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    what: str = "模型来源",
) -> str:
    """Bind the object that was actually loaded to the pre-load content pin."""
    source = entry.get("model_source") if isinstance(entry, dict) else None
    snapshot = getattr(source, "snapshot", None)
    identity = getattr(source, "identity", None)
    fingerprint = getattr(source, "fingerprint", None)
    if not isinstance(snapshot, str) or not isinstance(identity, str) or not isinstance(fingerprint, str):
        raise GpuInferenceError(f"{what}在加载后重验失败：已加载对象缺少真实来源绑定")
    if (
        os.path.normcase(identity) != os.path.normcase(pinned.identity)
        or fingerprint != pinned.fingerprint
        or entry.get("source") != source.source
        or entry.get("snapshot") != source.snapshot
        or entry.get("source_identity") != source.identity
        or entry.get("source_fingerprint") != source.fingerprint
        or source.model_id != pinned.model_id
        or source.revision != pinned.revision
    ):
        raise GpuInferenceError(f"{what}在加载后重验失败：已加载对象不是加载前固定的快照")
    actual_fingerprint = _verify_snapshot_binding(
        snapshot, pinned.identity, pinned.fingerprint, what=what,
    )
    if expected_identity is not None and os.path.normcase(str(expected_identity)) != os.path.normcase(identity):
        raise GpuInferenceError(f"{what}在加载后重验失败：真实 entry 身份与调用方请求不一致")
    if expected_fingerprint is not None and str(expected_fingerprint) != actual_fingerprint:
        raise GpuInferenceError(f"{what}在加载后重验失败：真实 entry 指纹与调用方请求不一致")
    return actual_fingerprint


_PROTECTED_LOAD_REASON_CODES = frozenset({
    "cleanup_unconfirmed", "cpu_cleanup_unconfirmed", "windows_job_unavailable",
})


def _clear_implicit_context_chain(exc: BaseException) -> list[tuple[BaseException, BaseException]]:
    """Temporarily detach implicit ``__context__`` links along an explicit cause chain."""
    saved: list[tuple[BaseException, BaseException]] = []
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        ctx = getattr(cur, "__context__", None)
        if ctx is not None:
            try:
                cur.__context__ = None
                saved.append((cur, ctx))
            except Exception:
                pass
        cause = getattr(cur, "__cause__", None)
        cur = cause if isinstance(cause, BaseException) else None
    return saved


def _restore_implicit_context_chain(saved: list[tuple[BaseException, BaseException]]) -> None:
    for obj, ctx in saved:
        try:
            obj.__context__ = ctx
        except Exception:
            pass


def _must_propagate_load_exception(exc: BaseException, *, strict: bool) -> bool:
    """Whether a loader failure is a protected runtime failure/cancellation."""
    if isinstance(exc, (Cancelled, KeyboardInterrupt, SystemExit,
                        WorkerAdmissionBlocked, WorkerSpawnCleanupError, WorkerJobUnavailable)):
        return True
    if type(exc).__name__ == "Cancelled":
        return True
    if getattr(exc, "reason_code", None) in _PROTECTED_LOAD_REASON_CODES:
        return True
    if strict:
        if isinstance(exc, GpuInferenceError):
            return True
        saved = _clear_implicit_context_chain(exc)
        try:
            if classify_rocm_boundary_failure(exc) is not None:
                return True
        finally:
            _restore_implicit_context_chain(saved)
    return False


def _load_feature_extractor_config(
    transformers: Any, source: str, where: dict[str, Any], model_id: str, *, strict: bool,
) -> tuple[int, bool]:
    """Load the feature config; legacy compatibility defaults only for ordinary failures."""
    try:
        fe = transformers.AutoFeatureExtractor.from_pretrained(source, **where)
        return int(fe.sampling_rate), bool(getattr(fe, "do_normalize", True))
    except Exception as exc:
        if _must_propagate_load_exception(exc, strict=strict):
            raise
        _log.warning(
            "AutoFeatureExtractor load failed for %s (%s); defaulting to 16000 Hz normalized",
            model_id, exc,
        )
        return 16000, True


def _download_hub_snapshot(model_id: str, revision: Optional[str], cache_dir: str) -> Optional[str]:
    """Fetch an uncached Hub model via the configured fast/mirror endpoint so it never hangs 4 minutes."""
    from ... import settings as app_settings
    from ...project import store
    from ...reading import asr_download, hf_sources

    if cache_dir and _cache_targets_bundled(cache_dir, model_id):
        cache_dir = _writable_alignment_cache_dir(model_id) or ""
        if not cache_dir or _cache_targets_bundled(cache_dir, model_id):
            raise RuntimeError("拒绝向只读内置模型目录下载对齐模型")

    source, custom_ep = "auto", ""
    env_ep = (os.environ.get("HF_ENDPOINT") or "").strip()
    if env_ep:
        try:
            custom_ep = hf_sources.validate_custom_endpoint(env_ep)
            if custom_ep:
                source = "custom"
        except ValueError as exc:
            _log.warning("Invalid HF_ENDPOINT %r ignored (%s); falling back to saved download source", env_ep, exc)
            source, custom_ep = "auto", ""

    if source != "custom":
        try:
            s = app_settings.load().simple
            source = s.asr_download_source
            custom_ep = s.asr_custom_endpoint
        except Exception:
            pass
    if source == "custom" and not (custom_ep or "").strip():
        source, custom_ep = "auto", ""

    candidates, failures = hf_sources.resolve_endpoints(source, model_id, custom_endpoint=custom_ep, timeout=4.5)
    if not candidates:
        raise RuntimeError(hf_sources.format_download_error(model_id, failures))

    with hf_sources.mirror_xet_disabled(not hf_sources.is_official_endpoint(candidates[0][1])):
        from huggingface_hub import snapshot_download

    repo_cache = Path(cache_dir) / _repo_dir_name(model_id)
    store.assert_not_bundled_write_target(cache_dir, what="对齐模型下载目录")
    store.assert_not_bundled_write_target(repo_cache, what="对齐模型仓库目录")
    asr_download._prewarm_symlink_support(repo_cache)

    def _run_snap(ep: str) -> None:
        official = hf_sources.is_official_endpoint(ep)
        with hf_sources.mirror_xet_disabled(not official):
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=False,
                endpoint=ep,
                etag_timeout=5,
                token=None if official else False,
            )

    for idx, (src_key, ep) in enumerate(candidates):
        if idx > 0:
            ok, _dt, reason = hf_sources.probe_endpoint_bounded(
                ep, model_id, timeout=4.5, probe_fn=hf_sources.probe_endpoint
            )
            if not ok:
                failures.append((hf_sources.SOURCE_LABELS.get(src_key, src_key), reason))
                continue
        try:
            try:
                _run_snap(ep)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                asr_download._prewarm_symlink_support(repo_cache)
                _run_snap(ep)
            return _strict_local_snapshot_path(model_id, revision, cache_dir)
        except Exception as exc:
            if hf_sources.is_disk_full_error(exc):
                raise RuntimeError("磁盘空间不足，无法下载对齐模型，请清理磁盘空间后重试") from exc
            failures.append((hf_sources.SOURCE_LABELS.get(src_key, src_key), f"{type(exc).__name__}: {exc}"))
            if not hf_sources.is_retryable_download_error(exc):
                break
    raise RuntimeError(hf_sources.format_download_error(model_id, failures))


def _model_cache_key(
    model_id: str, revision: Optional[str], device: str, source: str,
    fingerprint: str = "",
) -> tuple[str, Optional[str], str, str, str]:
    """Keep caches isolated by the concrete local snapshot they loaded from."""
    local = Path(source).expanduser()
    if local.is_dir():
        try:
            identity = os.path.normcase(str(local.resolve()))
        except OSError:
            identity = os.path.normcase(os.path.abspath(str(local)))
    else:
        identity = source
    return (model_id, revision, device, identity, fingerprint)


def _load_model_strict(
    model_id: str, revision: Optional[str], device: str, *,
    source_hint: Optional[str] = None,
) -> dict[str, Any]:
    """Load (once per process) model + vocab; reused across calls."""
    with _LOCK:
        binding, where, snapshot = _model_source_binding(
            model_id, revision, allow_download=True, source_hint=source_hint,
        )
        source = binding.source
        key = _model_cache_key(model_id, revision, device, binding.identity, binding.fingerprint)
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        torch, transformers = _import_ml()
        model = transformers.Wav2Vec2ForCTC.from_pretrained(source, **where)
        model.eval().to(device)
        tok = transformers.AutoTokenizer.from_pretrained(source, **where)
        # Strict/ROCm loading never treats a HIP illegal-memory-access or
        # another protected runtime failure as a missing feature config.
        sr, do_norm = _load_feature_extractor_config(
            transformers, source, where, model_id, strict=True,
        )
        vocab = dict(tok.get_vocab())
        entry = {
            "model": model,
            "vocab": vocab,
            "blank_id": int(tok.pad_token_id if tok.pad_token_id is not None else model.config.pad_token_id),
            "word_delimiter": getattr(tok, "word_delimiter_token", "|"),
            "special": set(tok.all_special_tokens) | {"[UNK]", "[PAD]"},
            "sample_rate": sr,
            "do_normalize": do_norm,
            "kernels": list(model.config.conv_kernel),
            "strides": list(model.config.conv_stride),
            "vocab_size": int(model.config.vocab_size),
            "source": source,
            "snapshot": snapshot,
            "source_identity": binding.identity,
            "source_fingerprint": binding.fingerprint,
            "model_source": binding,
        }
        # The loader may have consumed A and left B at the same path.  Rehash
        # the real source after every artifact is in memory, before publishing
        # this object to the cache or allowing a forward on it.
        verified_fingerprint = _verify_loaded_model_source(
            entry, binding, what="严格 CTC 模型加载",
        )
        entry["source_fingerprint"] = verified_fingerprint
        # A changed mutable snapshot must not leave an older provenance entry
        # reachable for the same model/device.
        for stale in [k for k in _MODEL_CACHE if k[:3] == (model_id, revision, device) and k != key]:
            _MODEL_CACHE.pop(stale, None)
        _MODEL_CACHE[key] = entry
        return entry


def _legacy_model_source_binding(
    model_id: str, revision: Optional[str],
) -> tuple[ModelSource, dict[str, Any], Optional[str]]:
    """Historical ordinary-device resolution, including incomplete local dirs."""
    from ...project import store

    cache = _call_model_cache_dir(model_id, revision)
    snapshot = _local_snapshot_path(model_id, revision, cache)
    if snapshot is None and cache is not None and _cache_targets_bundled(cache, model_id):
        cache = _writable_alignment_cache_dir(model_id)
        snapshot = _local_snapshot_path(model_id, revision, cache)
    if (
        snapshot is None and cache is not None
        and os.environ.get("HF_HUB_OFFLINE") != "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") != "1"
    ):
        snapshot = _download_hub_snapshot(model_id, revision, cache)
    if snapshot is not None:
        source = snapshot
        where: dict[str, Any] = {"local_files_only": True}
    else:
        source = model_id
        where = {"revision": revision}
        if cache:
            where["cache_dir"] = cache
    identity_source = snapshot if snapshot is not None else source
    try:
        identity = os.path.normcase(str(Path(identity_source).expanduser().resolve()))
    except (OSError, RuntimeError):
        identity = os.path.normcase(os.path.abspath(identity_source))
    fallback_fingerprint = hashlib.sha256(json.dumps(
        {"source": source, "where": where}, sort_keys=True, default=str,
    ).encode("utf-8")).hexdigest()
    if snapshot is not None:
        try:
            fingerprint = _source_fingerprint(snapshot)
        except (GpuInferenceError, OSError, RuntimeError):
            fingerprint = fallback_fingerprint
    else:
        fingerprint = fallback_fingerprint
    binding = ModelSource(
        model_id=model_id, revision=revision, source=source, snapshot=snapshot,
        local_files_only=bool(where.get("local_files_only")), identity=identity,
        fingerprint=fingerprint, loader_kwargs=tuple(sorted(where.items())),
    )
    return binding, where, snapshot


def _load_model_legacy(model_id: str, revision: Optional[str], device: str) -> dict[str, Any]:
    """Ordinary-device loading with the historical source and cache identity."""
    key = (model_id, revision, device)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        torch, transformers = _import_ml()
        binding, where, snapshot = _legacy_model_source_binding(model_id, revision)
        source = binding.source

        model = transformers.Wav2Vec2ForCTC.from_pretrained(source, **where)
        model.eval().to(device)
        tok = transformers.AutoTokenizer.from_pretrained(source, **where)
        sr, do_norm = _load_feature_extractor_config(
            transformers, source, where, model_id, strict=False,
        )
        vocab = dict(tok.get_vocab())
        entry = {
            "model": model,
            "vocab": vocab,
            "blank_id": int(tok.pad_token_id if tok.pad_token_id is not None else model.config.pad_token_id),
            "word_delimiter": getattr(tok, "word_delimiter_token", "|"),
            "special": set(tok.all_special_tokens) | {"[UNK]", "[PAD]"},
            "sample_rate": sr,
            "do_normalize": do_norm,
            "kernels": list(model.config.conv_kernel),
            "strides": list(model.config.conv_stride),
            "vocab_size": int(model.config.vocab_size),
            "source": source,
            "snapshot": snapshot,
            "source_identity": binding.identity,
            "source_fingerprint": binding.fingerprint,
            "model_source": binding,
        }
        _MODEL_CACHE[key] = entry
        return entry


def load_model(
    model_id: str, revision: Optional[str], device: str, *,
    source_hint: Optional[str] = None,
) -> dict[str, Any]:
    """Load once per process; an explicit hint selects strict provenance loading."""
    if source_hint is not None:
        return _load_model_strict(model_id, revision, device, source_hint=source_hint)
    return _load_model_legacy(model_id, revision, device)


def load_metadata(
    model_id: str, revision: Optional[str], *,
    source_hint: Optional[str] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Tokenizer/model-config metadata only, with no model weights and no tensor compute.

    Recovery must never download new files or instantiate CPU weights.  This
    function resolves only the already-selected local snapshot; a missing
    snapshot raises instead of initiating network I/O.
    """
    _torch, transformers = _import_ml()
    if strict:
        binding, where, snapshot = _model_source_binding(
            model_id, revision, allow_download=False, source_hint=source_hint,
        )
    else:
        if source_hint is not None:
            raise ValueError("legacy metadata loading does not accept a strict source hint")
        binding, where, snapshot = _legacy_model_source_binding(model_id, revision)
    source = binding.source
    config = transformers.AutoConfig.from_pretrained(source, **where)
    tok = transformers.AutoTokenizer.from_pretrained(source, **where)
    sr, do_norm = _load_feature_extractor_config(
        transformers, source, where, model_id, strict=bool(strict),
    )
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(config, "pad_token_id", 0)
    entry = {
        "model": None, "metadata_only": True, "vocab": dict(tok.get_vocab()), "blank_id": int(pad),
        "word_delimiter": getattr(tok, "word_delimiter_token", "|"),
        "special": set(getattr(tok, "all_special_tokens", []) or []) | {"[UNK]", "[PAD]"},
        "sample_rate": sr, "do_normalize": do_norm, "kernels": list(config.conv_kernel),
        "strides": list(config.conv_stride), "vocab_size": int(config.vocab_size),
        "source": source,
        "snapshot": snapshot,
        "source_identity": binding.identity,
        "source_fingerprint": binding.fingerprint,
        "model_source": binding,
    }
    if strict:
        verified_fingerprint = _verify_loaded_model_source(
            entry, binding, what="ROCm 恢复元数据加载",
        )
        entry["source_fingerprint"] = verified_fingerprint
    return entry


class Wav2Vec2CTCBackend:
    name = "wav2vec2-ctc"
    default_model_id: Optional[str] = None
    default_revision: Optional[str] = None
    default_license: Optional[str] = None
    languages = ("ja",)
    profile = "ja-hepburn"

    def __init__(self, model_id: Optional[str] = None, revision: Optional[str] = None,
                 device: str = "auto", chunk_s: float = 20.0, context_s: float = 3.0,
                 delimiter_as_blank: bool = True, name: Optional[str] = None,
                 strict_gpu_worker: bool = False, source_hint: Optional[str] = None,
                 cpu_fallback: bool = True) -> None:
        self.model_id = model_id or self.default_model_id
        if not self.model_id:
            raise ValueError("后端 wav2vec2-ctc 需要指定 model_id（HF 仓库或本地路径）")
        if revision is None and self.model_id == DEFAULT_MODEL_ID:
            revision = DEFAULT_REVISION
        self.revision = revision
        # Normalize once at the boundary; every ROCm decision and info/report
        # reads this canonical spelling, never the raw stdin/config value.
        self.requested_device = _normalize_device_request(device)
        self.chunk_s = chunk_s
        self.context_s = context_s
        self.delimiter_as_blank = delimiter_as_blank
        if name:
            self.name = name
        # ``_entry`` is reserved for a real, fully loaded model in this
        # process.  Metadata-only recovery information is kept separately so a
        # CPU-only or fallback-mode instance can never masquerade as loaded.
        self._entry: Optional[dict[str, Any]] = None
        self._metadata_entry: Optional[dict[str, Any]] = None
        self.device: Optional[str] = None
        self._strict_gpu_worker = bool(strict_gpu_worker)
        self._cpu_fallback_enabled = bool(cpu_fallback) and not self._strict_gpu_worker
        self._cpu_fallback_worker = False
        self._cpu_fallback_notice_id: Optional[str] = None
        self._cpu_fallback_segments = 0
        self._cpu_fallback_attempts = 0
        self._cpu_fallback_notice_state = "idle"
        self._cpu_fallback_mode = False
        self._gpu_recovery_resolved = False
        self._failed_device: Optional[str] = None
        self._last_actual_device: Optional[str] = None
        # Ordered devices that really completed a forward in the last in-process
        # run.  Kept separately from ROCm evidence, which has its own contract.
        self._last_actual_devices: Optional[tuple[str, ...]] = None
        self._last_execution_devices_verified = False
        self._mps_fallback_used = False
        self._mps_fallback_partial = False
        self._mps_fallback_devices: list[str] = []
        self._fallback_lock = threading.RLock()
        self._pending_gpu_failure: Optional[BaseException] = None
        self._pending_gpu_stage: str = "gpu_forward"
        # A strict metadata read can itself enter the ROCm runtime (for
        # example a custom feature-extractor hook).  Once that happens the
        # parent PID is quarantined just like a weight-load/forward fault; a
        # later metadata property must not retry the poisoned runtime.
        self._metadata_runtime_failure: Optional[BaseException] = None
        self._fallback_started = False
        self._last_gpu_failure_kind: Optional[str] = None
        self._source_hint = str(source_hint) if source_hint else None
        # Pin the concrete local snapshot before the first ROCm load.  A later
        # CPU fallback must reproduce that same source, never re-resolve a
        # mutable "main" reference or fetch a newer download after the fault.
        self._pinned_source: Optional[ModelSource] = None
        # An automatic ROCm probe failure is a real GPU availability fault.
        # Remember it so metadata calls can succeed without ever loading CPU
        # weights in the parent; emissions() must enter the notified fallback.
        self._gpu_selection_failure: Optional[GpuDeviceSelectionFailure] = None
        self._gpu_selection_noted = False
        self._cpu_fallback_probe_meta: Optional[dict[str, Any]] = None
        self._runtime_evidence: dict[str, Any] = {
            "model_device_verified": False,
            "placement_checks": 0,
            "input_transfer_checks": 0,
            "logits_device_checks": 0,
            "log_softmax_device_checks": 0,
            "forward_calls": 0,
            "host_transfers": 0,
            "cpu_fallback_segments": 0,
            "cpu_fallback_attempts": 0,
            "cpu_fallback_child_forward_calls": 0,
            "cpu_fallback_workers_reaped": 0,
        }
        self.notes: list[str] = []
        self._rocm_retry_only = rocm_process_requires_recovery()
        self._rocm_retry_noted = False

    # -- loading -----------------------------------------------------------
    def _rocm_recovery_required(self) -> bool:
        """Check the process breaker dynamically: another instance may have failed first."""
        if rocm_process_requires_recovery():
            self._rocm_retry_only = True
        return self._rocm_retry_only

    @staticmethod
    def _request_is_rocm_candidate(requested: str) -> bool:
        return requested == "auto" or requested == "rocm" or requested.startswith("rocm:") \
            or requested == "cuda" or requested.startswith("cuda:")

    def _remember_gpu_failure(self, error: BaseException, stage: Optional[str] = None) -> None:
        """Remember only a scrubbed typed fault; never keep a traceback or tensor frame."""
        if self._pending_gpu_failure is None:
            self._pending_gpu_failure = error
            self._gpu_recovery_resolved = False
            self._pending_gpu_stage = stage or getattr(error, "stage", None) or (
                "gpu_device_probe" if isinstance(error, GpuDeviceSelectionFailure) else "gpu_forward"
            )
        self._rocm_retry_only = True
        self._scrub_failed_exception(error)

    def _breaker_failure(self, message: str, *, device: Optional[str] = None) -> GpuLaunchFailure:
        err = GpuLaunchFailure(message)
        err.rocm_failure_kind = GpuFailureKind.GPU_EXECUTION_FAILURE.value
        err.rocm_stage = "gpu_load"
        err.rocm_recoverable = True
        err.rocm_must_trip_breaker = False
        if device is not None:
            err.rocm_device = device
        return err

    @staticmethod
    def _make_contract_failure(message: str, device: str, *, stage: str) -> GpuExecutionFailure:
        """A failed real-placement/real-output check is a recoverable GPU fault."""
        err = GpuExecutionFailure(
            message, stage=stage, device=device, cause_type="GpuDeviceContractViolation",
        )
        err.rocm_failure_kind = GpuFailureKind.GPU_EXECUTION_FAILURE.value
        err.rocm_stage = stage
        err.rocm_recoverable = True
        err.rocm_must_trip_breaker = True
        return err

    @staticmethod
    def _product_failure(device: str, exc: BaseException, *, stage: str) -> Optional[GpuInferenceError]:
        """Apply the shared GPU classifier once at the true ROCm operation boundary."""
        decision = classify_rocm_boundary_failure(exc)
        if decision is None or not decision.is_rocm_recoverable:
            return None
        detail = f"ROCm 设备 {device} {stage} 失败：{type(exc).__name__}: {exc}"
        if decision.product_error_type == "GpuLaunchFailure":
            product: GpuInferenceError = GpuLaunchFailure(detail)
        else:
            product = GpuExecutionFailure(
                detail, stage=stage, device=device, cause_type=type(exc).__name__,
            )
        product.rocm_failure_kind = decision.kind.value
        product.rocm_stage = stage
        product.rocm_recoverable = True
        product.rocm_must_trip_breaker = bool(decision.must_trip_breaker)
        return product

    def _register_runtime_failure(
        self, device: str, product: GpuInferenceError, original: BaseException,
    ) -> None:
        """Record the PID breaker while the caller still owns the execution guard."""
        if getattr(product, "rocm_must_trip_breaker", True) and rocm_failure_state() is None:
            enter_rocm_failure(device, original)
        self._remember_gpu_failure(product, getattr(product, "rocm_stage", None))
        self._drop_failed_model()
        self._scrub_failed_exception(original)

    def _ensure_device(self) -> str:
        """Resolve the execution target without ever reusing a poisoned GPU context."""
        requested = _normalize_device_request(self.requested_device)
        if self.device is not None:
            if self._request_is_rocm_candidate(requested) and (
                rocm_process_requires_recovery() or self._pending_gpu_failure is not None
            ):
                # This also covers a cached automatic CPU choice.  An explicit
                # CPU request is safe, but an auto request must not silently
                # keep executing in the poisoned parent after another ROCm
                # execution tripped the process breaker: it goes through the
                # same typed, noticed, isolated CPU fallback as a new backend.
                err = self._pending_gpu_failure or self._breaker_failure(
                    "ROCm 进程保护已触发；自动设备不得在本进程继续执行 CPU 推断，需要隔离 CPU 回退",
                    device=self.device,
                )
                self._remember_gpu_failure(err, "gpu_load")
                raise err
            return self.device
        if self._pending_gpu_failure is not None:
            raise self._pending_gpu_failure
        if requested in ("cpu", "mps"):
            self.device = resolve_device(requested)
            return self.device
        # Validate explicit configuration syntax BEFORE checking the process
        # breaker: malformed/unsupported aliases (e.g. "rocm:0", "cuda:bad")
        # must always raise GpuConfigurationError, never trigger CPU fallback.
        if requested != "auto":
            normalize_cuda_device(requested, allow_bare=True)
        if self._request_is_rocm_candidate(requested) and rocm_process_requires_recovery():
            # The PID breaker is authoritative for a whitespace/auto or valid
            # CUDA request.  Reject before importing/inspecting torch so an
            # already poisoned HIP process cannot be touched.
            err = self._breaker_failure(
                f"ROCm 进程保护已触发；请求 {self.requested_device!r} 不能在本进程使用 GPU，需要隔离 CPU 回退",
            )
            self._remember_gpu_failure(err, "gpu_load")
            raise err
        torch, _ = _import_ml()
        if not is_rocm(torch):
            self.device = resolve_device(requested)
            return self.device
        if not self._request_is_rocm_candidate(requested):
            self.device = resolve_torch_device(torch, requested)
            return self.device
        # Phase 1: fast breaker check under lock (never hold lock across child probes).
        with rocm_execution_guard():
            if rocm_process_requires_recovery():
                err = self._breaker_failure(
                    f"ROCm 进程保护已触发；请求 {self.requested_device!r} 不能在本进程使用 GPU，需要隔离 CPU 回退",
                )
                self._remember_gpu_failure(err, "gpu_load")
                raise err
        # Phase 2: unlocked resolution (child _card_runs probes may take seconds).
        try:
            resolved = resolve_torch_device(torch, requested)
        except GpuDeviceSelectionFailure as exc:
            self._gpu_selection_failure = exc
            self._remember_gpu_failure(exc, "gpu_device_probe")
            raise
        # Phase 3: re-check breaker and canonicalise atomically under lock.
        with rocm_execution_guard():
            if rocm_process_requires_recovery():
                err = self._breaker_failure(
                    f"ROCm 进程保护已触发；请求 {self.requested_device!r} 不能在本进程使用 GPU，需要隔离 CPU 回退",
                )
                self._remember_gpu_failure(err, "gpu_load")
                raise err
            if not isinstance(resolved, str) or not resolved.startswith("cuda"):
                if requested != "auto" or self._strict_gpu_worker:
                    raise GpuInferenceError(f"ROCm 请求 {self.requested_device!r} 未解析到 GPU（得到 {resolved!r}）")
                self.device = resolved
                return resolved
            ambient = sys.exc_info()[1]
            try:
                if resolved == "cuda":
                    # A bare CUDA request already owned by the ROCm guard has
                    # logical index zero.  Never query a possibly poisoned HIP
                    # runtime just to canonicalise it.
                    canonical = normalize_cuda_device(resolved, allow_bare=True)
                else:
                    canonical = canonical_cuda_device(resolved, torch=torch)
            except GpuConfigurationError:
                raise
            except Exception as exc:
                try:
                    failure_device = normalize_cuda_device(resolved, allow_bare=True)
                except Exception:
                    failure_device = rocm_selected_device() or "cuda:0"
                saved = _gpu_contract._detach_ambient_context(exc, ambient)
                try:
                    product = self._product_failure(
                        failure_device, exc, stage="gpu_device_probe",
                    )
                finally:
                    _gpu_contract._restore_detached_context(saved)
                if product is None:
                    raise
                self.device = failure_device
                self._register_runtime_failure(failure_device, product, exc)
                raise product from None
            if self._strict_gpu_worker and requested != canonical:
                require_canonical_cuda(requested)
            remember_rocm_selection(canonical)
            self.device = canonical
            return canonical

    def _note_rocm_selection_failure(self, error: GpuDeviceSelectionFailure) -> None:
        """Record one human note when a real fallback attempt starts after a probe fault."""
        self._rocm_retry_only = True
        if not self._gpu_selection_noted:
            self._gpu_selection_noted = True
            _log.warning("ROCm 自动设备探测失败 (%s)，将使用独立 CPU 回退进程继续任务", error)
            self.notes.append("ROCm 自动设备探测失败；已隔离本次 GPU 尝试，改用独立 CPU 回退进程继续任务")
        self._remember_gpu_failure(error, "gpu_device_probe")
        self._scrub_failed_exception(error)

    def _drop_failed_model(self) -> None:
        """Drop this backend's model and cache references after a HIP fault."""
        had_model = bool(self._entry is not None and self._entry.get("model") is not None)
        with _LOCK:
            # A model id/revision/device may have entries for more than one
            # concrete snapshot after a local source changes in this process.
            # Remove every provenance variant so none can leak a failed GPU
            # model into the subsequent isolated recovery step.
            matching = [
                key for key in _MODEL_CACHE
                if key[:3] == (self.model_id, self.revision, self.device)
            ]
            popped = False
            for key in matching:
                _MODEL_CACHE.pop(key, None)
                popped = True
        self._entry = None
        self._runtime_evidence["model_device_verified"] = False
        if had_model or popped:
            gc.collect()

    def _enter_rocm_retry(self, error: BaseException) -> None:
        state = rocm_failure_state()
        self._failed_device = self.device if isinstance(self.device, str) else "auto"
        if state is None:
            if not isinstance(self.device, str) or not self.device.startswith("cuda:"):
                raise GpuInferenceError("ROCm 失败时没有规范化的 CUDA 设备") from error
            with rocm_execution_guard():
                state = enter_rocm_failure(self.device, error)
        else:
            if not isinstance(self.device, str) or not self.device.startswith("cuda:"):
                self.device = state.device
        self._rocm_retry_only = True
        if not self._rocm_retry_noted:
            self._rocm_retry_noted = True
            _log.warning("ROCm GPU 在本进程失败 (%s)，将改用独立 CPU 回退进程继续任务", error)
            self.notes.append("ROCm GPU 加载或前向失败；已隔离故障进程，改用独立 CPU 回退进程继续任务")
        self._remember_gpu_failure(error, getattr(error, "rocm_stage", None))
        self._drop_failed_model()
        self._scrub_failed_exception(error)

    @classmethod
    def _verify_model_placement(
        cls, model: Any, torch: Any, expected_device: str, *, stage: str = "gpu_load",
    ) -> None:
        expected = require_canonical_cuda(expected_device)
        ambient = sys.exc_info()[1]
        try:
            if model is None:
                raise cls._make_contract_failure(
                    "没有可验证的 PyTorch 模型（禁止以空模型代替 GPU 推理）", expected, stage=stage,
                )
            params_fn = getattr(model, "parameters", None)
            if not callable(params_fn):
                raise cls._make_contract_failure(
                    "模型缺少 parameters()，不能验证 GPU 实际放置位置", expected, stage=stage,
                )
            params = list(params_fn())
            if not params:
                raise cls._make_contract_failure(
                    "模型没有参数，不能验证其驻留在 ROCm GPU 上", expected, stage=stage,
                )
            buffers_fn = getattr(model, "buffers", None)
            buffers = list(buffers_fn()) if callable(buffers_fn) else []
            for tensor in [*params, *buffers]:
                actual = getattr(tensor, "device", None)
                if str(actual) != expected:
                    raise cls._make_contract_failure(
                        f"模型参数/缓冲区实际位于 {actual!r}，与所选 ROCm 设备 {expected} 不符",
                        expected, stage=stage,
                    )
        except GpuInferenceError:
            raise
        except (RuntimeError, NotImplementedError) as exc:
            saved = _gpu_contract._detach_ambient_context(exc, ambient)
            try:
                product = cls._product_failure(expected, exc, stage=stage)
            finally:
                _gpu_contract._restore_detached_context(saved)
            if product is None:
                raise
            raise product from None

    @classmethod
    def _verify_tensor_device(
        cls, tensor: Any, expected_device: str, label: str, *, stage: str = "gpu_forward",
    ) -> None:
        expected = require_canonical_cuda(expected_device)
        actual = getattr(tensor, "device", None)
        if str(actual) != expected:
            raise cls._make_contract_failure(
                f"{label} 张量位于 {actual!r}，不在所选 ROCm 设备 {expected} 上",
                expected, stage=stage,
            )

    def _load_gpu_strict(self) -> dict[str, Any]:
        """Load weights only on a canonical GPU; raise on the first GPU fault."""
        if self._strict_gpu_worker:
            selected_request = require_canonical_cuda(_normalize_device_request(self.requested_device))
        else:
            selected_request = None
        if self._entry is not None:
            if self._entry.get("model") is None:
                raise GpuInferenceError("内部状态错误：真实模型缓存不包含权重")
            bound = self._entry.get("model_source")
            if self._pinned_source is None:
                if isinstance(bound, ModelSource):
                    self._pinned_source = bound
            elif not self._entry_matches_pin(self._entry, self._pinned_source):
                # A cache hit is still a GPU publication boundary: an entry
                # loaded under another snapshot pin must never be reported as
                # this pin's GPU result or returned by an isolated worker.
                self._drop_failed_model()
                raise GpuInferenceError(
                    "GPU 缓存模型来源与预检固定快照不一致（identity/fingerprint/model_source 已变化）"
                )
            return self._entry
        binding = self._pinned_source or self._pin_model_source(allow_download=True)
        if binding.snapshot is None:
            raise GpuInferenceError("ROCm 模型加载必须绑定到可复现的本地完整快照")
        device = self._ensure_device()
        require_canonical_cuda(device)
        if selected_request is not None and selected_request != device:
            raise GpuInferenceError(f"恢复子进程请求 GPU {selected_request}，实际解析为 {device}")
        torch, _ = _import_ml()
        if not is_rocm(torch):
            raise GpuInferenceError("ROCm 严格加载路径未检测到 ROCm 版 PyTorch")
        pending: Optional[BaseException] = None
        entry: Optional[dict[str, Any]] = None
        with rocm_execution_guard():
            if rocm_process_requires_recovery():
                err = self._breaker_failure(
                    "ROCm 进程保护已触发；本进程禁止再次加载 GPU 模型", device=device,
                )
                self._remember_gpu_failure(err, "gpu_load")
                raise err
            ambient = sys.exc_info()[1]
            try:
                entry = load_model(
                    self.model_id, self.revision, device, source_hint=str(binding.snapshot),
                )
            except GpuInferenceError as exc:
                if getattr(exc, "rocm_recoverable", False):
                    self._register_runtime_failure(device, exc, exc)
                self._drop_failed_model()
                pending = exc
            except (RuntimeError, NotImplementedError) as exc:
                saved = _gpu_contract._detach_ambient_context(exc, ambient)
                try:
                    product = self._product_failure(device, exc, stage="gpu_load")
                finally:
                    _gpu_contract._restore_detached_context(saved)
                self._drop_failed_model()
                entry = None
                if product is None:
                    # Configuration/model/tokenizer/input failures are ordinary
                    # errors, not evidence that the GPU is unusable.
                    pending = exc
                else:
                    self._register_runtime_failure(device, product, exc)
                    pending = product
                    gc.collect()
            except BaseException as exc:
                # Loading can fail after weights were already moved to the
                # GPU (for example a tokenizer OSError or malformed config).
                # Never let that original traceback keep the model alive.
                self._drop_failed_model()
                pending = exc
            if pending is None:
                model = entry.get("model") if isinstance(entry, dict) else None
                if not self._entry_matches_pin(entry, binding):
                    # The second lookup may resolve a different directory than
                    # preflight. Never publish or retain it under the pinned A.
                    self._drop_failed_model()
                    entry = None
                    model = None
                    pending = GpuInferenceError(
                        "GPU 二次加载来源与预检固定快照不一致（identity/fingerprint/model_source 已变化）"
                    )
                else:
                    try:
                        # The loader already rehashed after reading every file;
                        # verify again at the publication boundary so an A->B
                        # swap during or just after the loader cannot publish
                        # B under A's preflight fingerprint.
                        _verify_loaded_model_source(
                            entry, binding, what="严格 GPU 模型加载",
                        )
                        self._verify_model_placement(model, torch, device)
                    except GpuInferenceError as exc:
                        # load_model has already published the entry globally.
                        if getattr(exc, "rocm_recoverable", False):
                            self._register_runtime_failure(device, exc, exc)
                        self._drop_failed_model()
                        entry = None
                        model = None
                        pending = exc
                        gc.collect()
                    except BaseException:
                        # Unclassified errors retain their original type.
                        self._drop_failed_model()
                        raise
                    else:
                        self._entry = entry
                        self._runtime_evidence["model_device_verified"] = True
                        return entry
        # Re-raise outside the guarded frame after detaching every original
        # traceback that may still hold the GPU model or a poisoned context.
        self._scrub_failed_exception(pending)
        raise pending

    def _recovery_metadata(self, *, allow_download: bool = False) -> dict[str, Any]:
        if self._entry is not None:
            return self._entry
        if self._metadata_entry is not None:
            return self._metadata_entry
        if self._metadata_runtime_failure is not None:
            raise self._metadata_runtime_failure
        try:
            pinned = self._pinned_source or self._pin_model_source(allow_download=allow_download)
        except CpuFallbackError:
            raise
        except Exception as exc:
            if isinstance(exc, (Cancelled, KeyboardInterrupt, SystemExit)):
                raise
            raise CpuFallbackError(
                f"ROCm GPU 故障后的 CPU 回退无法固定本地模型来源：{type(exc).__name__}: {exc}",
                stage="cpu_setup", reason_code="cpu_source_unavailable",
            ) from exc
        snapshot = pinned.snapshot
        if snapshot is None:
            raise CpuFallbackError(
                "ROCm 恢复需要已绑定的本地完整模型快照",
                stage="cpu_setup", reason_code="cpu_source_unavailable",
            )
        device = rocm_selected_device() or "cuda:0"
        if isinstance(self.device, str) and self.device.startswith("cuda"):
            try:
                device = normalize_cuda_device(self.device, allow_bare=True)
            except GpuConfigurationError:
                pass
        try:
            with rocm_execution_guard():
                try:
                    entry = load_metadata(self.model_id, self.revision, source_hint=str(snapshot))
                except (Cancelled, KeyboardInterrupt, SystemExit,
                        WorkerAdmissionBlocked, WorkerSpawnCleanupError, WorkerJobUnavailable):
                    raise
                except Exception as exc:
                    # A metadata-loader error raised while the caller is still
                    # handling the original GPU failure inherits that handled
                    # exception as its implicit ``__context__``.  Keep those
                    # implicit links cleared across BOTH classification and
                    # _product_failure so ambient context cannot leak into the
                    # decision or overwrite the real diagnosis.
                    if (
                        isinstance(exc, GpuInferenceError)
                        and not isinstance(exc, (GpuLaunchFailure, GpuDeviceSelectionFailure))
                        and getattr(exc, "rocm_recoverable", None) is not True
                    ):
                        raise
                    saved_ctx = _clear_implicit_context_chain(exc)
                    try:
                        decision = classify_rocm_boundary_failure(exc)
                        if decision is None or not decision.is_rocm_recoverable:
                            raise
                        product = self._product_failure(device, exc, stage="gpu_load")
                    finally:
                        _restore_implicit_context_chain(saved_ctx)
                    if product is None:
                        raise
                    product.rocm_must_trip_breaker = True
                    if rocm_failure_state() is None:
                        enter_rocm_failure(device, exc)
                    self._remember_gpu_failure(product, "gpu_load")
                    self._metadata_runtime_failure = product
                    self._drop_failed_model()
                    self._scrub_failed_exception(exc)
                    raise product from None
        except CpuFallbackError:
            raise
        except (Cancelled, KeyboardInterrupt, SystemExit,
                WorkerAdmissionBlocked, WorkerSpawnCleanupError, WorkerJobUnavailable,
                GpuDeviceSelectionFailure, GpuLaunchFailure, GpuExecutionFailure):
            raise
        except Exception as exc:
            if getattr(exc, "rocm_recoverable", False):
                raise
            raise CpuFallbackError(
                f"ROCm 恢复所需元数据不可用：{type(exc).__name__}: {exc}",
                stage="cpu_setup", reason_code="cpu_metadata_invalid",
            ) from exc
        if not isinstance(entry, dict):
            raise CpuFallbackError(
                "ROCm 恢复所需元数据不可用：元数据不是字典",
                stage="cpu_setup", reason_code="cpu_metadata_invalid",
            )
        if (
            entry.get("model_source") != pinned
            or entry.get("source_identity") != pinned.identity
            or entry.get("source_fingerprint") != pinned.fingerprint
        ):
            raise CpuFallbackError(
                "固定的模型快照在 GPU 故障期间发生变化；拒绝混用新旧来源",
                stage="cpu_setup", reason_code="cpu_source_mismatch",
            )
        if entry.get("model") is not None:
            raise CpuFallbackError(
                "元数据恢复路径意外加载了模型权重",
                stage="cpu_setup", reason_code="cpu_metadata_invalid",
            )
        self._metadata_entry = entry
        return entry

    def _ordinary_metadata(self) -> dict[str, Any]:
        """Metadata for an ordinary device; never pins or requires a full snapshot."""
        return load_metadata(self.model_id, self.revision, strict=False)

    def _metadata_for_reads(self) -> dict[str, Any]:
        """Metadata-only properties never turn a pending GPU fault into CPU work."""
        if self._entry is not None:
            return self._entry
        if self._pending_gpu_failure is not None and self._cpu_fallback_enabled:
            return self._recovery_metadata(allow_download=False)
        try:
            return self._load()
        except (GpuDeviceSelectionFailure, GpuLaunchFailure, GpuExecutionFailure) as exc:
            if not self._cpu_fallback_enabled:
                raise
            self._remember_gpu_failure(exc, getattr(exc, "rocm_stage", None))
            return self._recovery_metadata(allow_download=True)

    def _pin_model_source(self, *, allow_download: bool) -> ModelSource:
        """Resolve once, then require every fallback to reuse this exact snapshot."""
        binding, _where, snapshot = _model_source_binding(
            self.model_id,
            self.revision,
            allow_download=allow_download,
            source_hint=self._source_hint,
        )
        if snapshot is None:
            raise GpuInferenceError("指定的模型来源没有本地完整快照；无法保证可复现的 CPU 回退")
        self._pinned_source = binding
        return binding

    def _load_non_gpu_weights(self, device: str) -> dict[str, Any]:
        """Load ordinary CPU/MPS/non-ROCm weights with legacy source semantics."""
        if self._cpu_fallback_worker:
            raise GpuInferenceError("隔离 CPU worker 必须走 _load_cpu_for_fallback")
        if self._pending_gpu_failure is not None and self._cpu_fallback_enabled:
            raise self._pending_gpu_failure
        entry = load_model(self.model_id, self.revision, device)
        self.device = device
        self._entry = entry
        return entry

    def _load(self) -> dict[str, Any]:
        if self._entry is not None:
            return self._entry
        if self._pending_gpu_failure is not None:
            if not self._cpu_fallback_enabled:
                raise self._pending_gpu_failure
            # Execution must go through the isolated worker in emissions().
            # This path is reachable only from metadata/token readers, which
            # should have called _metadata_for_reads(); reject rather than
            # silently loading CPU weights into a faulted parent.
            raise GpuInferenceError("ROCm GPU 路径已隔离，禁止在父进程加载 CPU 回退权重")
        requested = _normalize_device_request(self.requested_device)
        if requested in ("cpu", "mps"):
            device = resolve_device(requested)
            return self._load_non_gpu_weights(device)
        if self._request_is_rocm_candidate(requested) and rocm_process_requires_recovery():
            self._ensure_device()  # raises the typed process-breaker failure
        torch, _ = _import_ml()
        if not is_rocm(torch) or not self._request_is_rocm_candidate(requested):
            device = resolve_device(requested)
            return self._load_non_gpu_weights(device)
        device = self._ensure_device()
        if isinstance(device, str) and device.startswith("cuda"):
            return self._load_gpu_strict()
        # Auto is allowed to choose CPU when no ROCm device is available.
        # This is ordinary host execution, not a fallback after a GPU fault.
        return self._load_non_gpu_weights(device)

    @staticmethod
    def _verify_cpu_model_placement(model: Any) -> None:
        params_fn = getattr(model, "parameters", None)
        if not callable(params_fn):
            raise GpuInferenceError("CPU 回退模型缺少 parameters()，不能验证真实权重放置")
        params = list(params_fn())
        if not params:
            raise GpuInferenceError("CPU 回退模型没有参数")
        buffers = list(model.buffers()) if callable(getattr(model, "buffers", None)) else []
        for tensor in [*params, *buffers]:
            actual = getattr(tensor, "device", None)
            if str(actual) != "cpu":
                raise GpuInferenceError(f"CPU 回退模型实际位于 {actual!r}，而非 CPU")

    def _load_cpu_for_fallback(self) -> dict[str, Any]:
        """Strict real-weight CPU load used only inside the disposable child."""
        if not self._cpu_fallback_worker or self.device != "cpu":
            raise GpuInferenceError("CPU 回退权重只能由独立回退进程加载到 CPU")
        pinned = self._pinned_source or self._pin_model_source(allow_download=False)
        if self._entry is not None:
            if not self._entry_matches_pin(self._entry, pinned):
                self._drop_failed_model()
                raise GpuInferenceError("CPU 回退缓存模型来源与固定快照不一致")
            _verify_loaded_model_source(self._entry, pinned, what="CPU 回退模型加载")
            self._verify_cpu_model_placement(self._entry.get("model"))
            return self._entry
        if pinned.snapshot is None:
            raise GpuInferenceError("CPU 回退缺少固定的本地完整模型快照")
        entry = load_model(self.model_id, self.revision, "cpu", source_hint=str(pinned.snapshot))
        _verify_loaded_model_source(entry, pinned, what="CPU 回退模型加载")
        if not self._entry_matches_pin(entry, pinned):
            raise GpuInferenceError("CPU 回退模型来源与固定快照不一致")
        self._verify_cpu_model_placement(entry.get("model"))
        self._entry = entry
        self._runtime_evidence["model_device_verified"] = True
        self._runtime_evidence["placement_checks"] += 1
        return entry

    @staticmethod
    def _entry_matches_pin(entry: Any, pinned: ModelSource) -> bool:
        if not isinstance(entry, dict):
            return False
        # The real loaders always publish all three provenance fields.  Keep
        # accepting historical/test entries that predate provenance metadata,
        # but never accept an entry that *claims* a different snapshot: every
        # declared binding field must agree with the preflight pin.
        provenance_keys = ("model_source", "source_identity", "source_fingerprint")
        if not any(key in entry for key in provenance_keys):
            return True
        return (
            entry.get("source_identity") == pinned.identity
            and entry.get("source_fingerprint") == pinned.fingerprint
            and entry.get("model_source") == pinned
        )

    @property
    def sample_rate(self) -> int:
        return self._metadata_for_reads()["sample_rate"]

    @property
    def hop_samples(self) -> int:
        return int(np.prod(self._metadata_for_reads()["strides"]))

    def info(self) -> BackendInfo:
        """Describe metadata without loading weights or starting a fallback.

        A failed automatic GPU probe may report a planned CPU target here.
        The actual switch, notice and real CPU work happen only at emissions().
        """
        pending_unrecovered = (
            self._pending_gpu_failure is not None
            and self._cpu_fallback_enabled
            and not self._gpu_recovery_resolved
        )
        recovering = pending_unrecovered
        try:
            device = self._ensure_device()
        except (GpuDeviceSelectionFailure, GpuLaunchFailure, GpuExecutionFailure):
            if self._gpu_recovery_resolved and self._last_actual_device is not None:
                device = self._last_actual_device
                recovering = False
                pending_unrecovered = False
            else:
                if not self._cpu_fallback_enabled:
                    raise
                recovering = True
                pending_unrecovered = True
                device = "cpu"
        e = self._entry or self._metadata_entry
        if recovering and e is None:
            # A concrete fallback plan needs pinned metadata.  Failure here is
            # reported as the real metadata error; info() never fabricates a
            # successful CPU start or publishes a fallback-completed notice.
            e = self._recovery_metadata(allow_download=self._pinned_source is None)
        elif e is None:
            # Ordinary CPU/MPS/non-ROCm CUDA keeps legacy metadata loading:
            # no strict snapshot completeness requirement and no pinned source.
            # ROCm targets still use the pinned metadata path.
            try:
                if self._strict_gpu_worker or self._is_rocm_cuda_device(device):
                    e = self._recovery_metadata(allow_download=True)
                else:
                    e = self._ordinary_metadata()
            except (Cancelled, KeyboardInterrupt, SystemExit,
                    GpuDeviceSelectionFailure, GpuLaunchFailure,
                    GpuExecutionFailure, WorkerAdmissionBlocked,
                    WorkerSpawnCleanupError, WorkerJobUnavailable):
                raise
            except Exception:
                e = None
        extra: dict[str, Any] = {"device": device, "delimiter_as_blank": self.delimiter_as_blank,
                                 "chunk_s": self.chunk_s, "context_s": self.context_s,
                                 "normalization": "global zero-mean unit-variance"}
        binding = self._pinned_source or (e or {}).get("model_source")
        if isinstance(binding, ModelSource):
            extra["source_identity"] = binding.identity
            extra["source_fingerprint"] = binding.fingerprint
        elif e:
            for key in ("source_identity", "source_fingerprint"):
                if e.get(key):
                    extra[key] = e[key]
        if pending_unrecovered:
            # Purely observational: info() does not publish a notice or start
            # a worker.  The service uses this to avoid serving a cache hit as
            # if the current GPU probe/load failure had recovered.
            extra["gpu_recovery_pending"] = True
            extra["gpu_recovery_stage"] = self._pending_gpu_stage
        elif self._gpu_recovery_resolved and self._last_actual_device is not None:
            extra["gpu_recovery_pending"] = False
            extra["actual_device"] = self._last_actual_device
            extra["cpu_fallback_active"] = bool(self._cpu_fallback_segments > 0)
            extra["cpu_fallback_attempts"] = int(self._cpu_fallback_attempts)
            extra["cpu_fallback_completed_segments"] = int(self._cpu_fallback_segments)
            extra["cpu_fallback_workers_reaped"] = int(
                self._runtime_evidence.get("cpu_fallback_workers_reaped", 0)
            )
            extra["model_device_verified"] = bool(
                self._runtime_evidence.get("model_device_verified", False)
            )
        if self._failed_device is not None:
            extra["failed_device"] = self._failed_device
        if self._last_actual_device is not None and "actual_device" not in extra:
            extra["actual_device"] = self._last_actual_device
        if self.notes:
            extra["notes"] = list(self.notes)
        license_ = self.default_license if self.model_id == self.default_model_id else None
        return BackendInfo(
            name=self.name, model_id=self.model_id, model_revision=self.revision,
            license=license_ or "unknown (check the model card)", profile=self.profile,
            sample_rate=e["sample_rate"] if e else 16000,
            frame_hop_samples=int(np.prod(e["strides"])) if e else None,
            extra=extra,
        )

    def _is_rocm_cuda_device(self, device: Any) -> bool:
        if not (isinstance(device, str) and device.startswith("cuda")):
            return False
        try:
            torch, _ = _import_ml()
            return is_rocm(torch)
        except Exception:
            return False

    def execution_evidence(self) -> dict[str, Any]:
        """Detached, JSON-safe facts for the service's cache/provenance records."""
        actual = self._last_actual_device
        if actual is None and self._gpu_recovery_resolved and not getattr(self, "_last_call_attempted", False):
            actual = "cpu" if self._cpu_fallback_segments else self.device
        facts = {
            "requested_device": self.requested_device,
            "failed_device": self._failed_device,
            "actual_device": actual,
            "gpu_recovery_pending": bool(
                self._pending_gpu_failure is not None
                and self._cpu_fallback_enabled
                and not self._gpu_recovery_resolved
            ),
            "cpu_fallback_active": bool(self._cpu_fallback_segments > 0),
            "cpu_fallback_attempts": int(self._cpu_fallback_attempts),
            "cpu_fallback_completed_segments": int(self._cpu_fallback_segments),
            "cpu_fallback_workers_reaped": int(
                self._runtime_evidence.get("cpu_fallback_workers_reaped", 0)
            ),
            "last_notice_id": self._cpu_fallback_notice_id,
            "last_notice_state": self._cpu_fallback_notice_state,
            "model_device_verified": bool(
                self._runtime_evidence.get("model_device_verified", False)
            ),
            "execution_devices_verified": bool(self._last_execution_devices_verified),
        }
        if self._last_actual_devices is not None and len(self._last_actual_devices) > 1:
            # ``actual_device='mixed'`` is not a single device; keep the
            # ordered execution facts alongside it for diagnostics/cache.
            facts["actual_devices"] = list(self._last_actual_devices)
        if self._mps_fallback_used and actual is not None:
            facts["mps_fallback_used"] = True
            facts["mps_local_fallback"] = {
                "used": True,
                "partial": bool(self._mps_fallback_partial),
                "kind": "partial_mixed_mps_cpu" if self._mps_fallback_partial else "full_mps_to_cpu",
                "actual_devices": list(self._mps_fallback_devices or self._last_actual_devices or ([actual] if actual else [])),
                "worker_isolated": False,
                "source": "backend.execution_evidence",
            }
        return facts

    def supports_language(self, lang: str) -> bool:
        return lang in self.languages

    # -- tokens ------------------------------------------------------------
    def tokenize(self, unit_ids: Sequence[str], unit_texts: Sequence[str]) -> list[TokenizedUnit]:
        e = self._metadata_for_reads()
        return tokenize_chars(unit_ids, unit_texts, e["vocab"], e["special"])

    # -- acoustics ---------------------------------------------------------
    @staticmethod
    def _rocm_error(device: str, exc: BaseException, *, stage: str = "gpu_forward") -> GpuInferenceError:
        """Compatibility wrapper for the shared ROCm product classifier."""
        product = Wav2Vec2CTCBackend._product_failure(device, exc, stage=stage)
        if product is None:
            raise exc
        return product

    @staticmethod
    def _scrub_failed_exception(exc: BaseException) -> None:
        """Break references from an inference failure to tensors and HIP context."""
        for attr in ("__traceback__", "__context__", "__cause__"):
            try:
                setattr(exc, attr, None)
            except Exception:
                pass

    def _is_rocm_execution_path(self, torch: Any) -> bool:
        requested = _normalize_device_request(self.requested_device)
        if requested in ("cpu", "mps") or not self._request_is_rocm_candidate(requested):
            return False
        if rocm_process_requires_recovery() or self._pending_gpu_failure is not None:
            # Check process-wide breaker before inspecting torch.version so a
            # poisoned PID never slips through on mixed/corrupted metadata.
            self._ensure_device()
            return True
        version = getattr(torch, "version", None)
        if not is_rocm(torch) and bool(getattr(version, "cuda", None)):
            return False
        if not is_rocm(torch):
            return False
        if self.device is not None:
            return isinstance(self.device, str) and self.device.startswith("cuda")
        if requested == "auto":
            return self._ensure_device().startswith("cuda")
        return True

    def _publish_cpu_fallback_notice(
        self, *, state: str, stage: str, reason: str, message: str, extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if self._cpu_fallback_notice_id is None:
            from ...runtime_notices import new_notice_id
            self._cpu_fallback_notice_id = new_notice_id("rocm-cpu-fallback")
        self._cpu_fallback_notice_state = state
        self._runtime_evidence["cpu_fallback_notice_updates"] = (
            int(self._runtime_evidence.get("cpu_fallback_notice_updates", 0)) + 1
        )
        meta: dict[str, Any] = {
            "device": "cpu",
            "attempt": int(self._cpu_fallback_attempts),
            "completed_segments": int(self._cpu_fallback_segments),
        }
        if self._cpu_fallback_probe_meta:
            meta.update(self._cpu_fallback_probe_meta)
        if extra:
            meta.update(extra)
        from ...runtime_notices import publish_runtime_notice
        publish_runtime_notice(
            "rocm_cpu_fallback", notice_id=self._cpu_fallback_notice_id, stage=stage,
            reason=reason, message=message, state=state, meta=meta,
        )

    def publish_cpu_fallback_metadata_failure(
        self, exc: BaseException, *, identity: Optional[str] = None,
    ) -> bool:
        """Publish a confirmed GPU fault whose CPU preparation metadata failed.

        Metadata-only readers stay silent.  A real business entry point calls
        this after catching the typed preparation failure so the pending GPU
        attempt reaches one honest failed terminal state without claiming a
        worker was spawned.
        """
        from .rocm_fallback import CpuFallbackError

        is_cpu_fallback = isinstance(exc, CpuFallbackError)
        is_metadata_runtime = (
            exc is self._metadata_runtime_failure
            and getattr(exc, "rocm_recoverable", False) is True
        )
        if not (is_cpu_fallback or is_metadata_runtime):
            return False
        with self._fallback_lock:
            pending = self._pending_gpu_failure
            if (
                pending is None
                or not (
                    getattr(pending, "rocm_recoverable", False) is True
                    or isinstance(pending, GpuDeviceSelectionFailure)
                )
                or not self._cpu_fallback_enabled
                or self._cpu_fallback_worker
                or self._gpu_recovery_resolved
                or self._cpu_fallback_notice_state not in {"idle", "pending"}
            ):
                return False
            notice_id = self._cpu_fallback_notice_id
            if identity is not None and identity != notice_id:
                return False
            gpu_stage = self._pending_gpu_stage or getattr(pending, "rocm_stage", None)
            if gpu_stage not in {"gpu_device_probe", "gpu_load", "gpu_forward"}:
                gpu_stage = "gpu_load" if int(self._runtime_evidence.get("forward_calls", 0)) == 0 else "gpu_forward"
            if notice_id is None or self._cpu_fallback_notice_state == "idle":
                self._cpu_fallback_attempts += 1
                self._runtime_evidence["cpu_fallback_attempts"] = (
                    int(self._runtime_evidence.get("cpu_fallback_attempts", 0)) + 1
                )
            if isinstance(pending, GpuDeviceSelectionFailure):
                initial_reason = "rocm_device_probe_failed"
                prefix = "ROCm GPU 自动设备探测失败"
            elif isinstance(pending, GpuLaunchFailure):
                initial_reason = "hip_launch_failure"
                prefix = "ROCm GPU 加速失败"
            else:
                initial_reason = "rocm_runtime_failure"
                prefix = "ROCm GPU 加速失败"
            self._publish_cpu_fallback_notice(
                state="pending",
                stage=gpu_stage,
                reason=initial_reason,
                message=f"{prefix}，正在准备独立 CPU 回退进程；任务尚未完成",
            )
            if is_cpu_fallback:
                reason_code = exc.reason_code
                failed_stage = exc.stage
                failure_class = "cpu_fallback_metadata_failed"
                fail_message = f"{prefix}，独立 CPU 回退准备失败（{reason_code}）；任务已失败，未启动 CPU 回退进程"
            else:
                reason_code = str(getattr(exc, "rocm_failure_kind", None) or "rocm_metadata_runtime_failure")
                failed_stage = str(getattr(exc, "stage", None) or gpu_stage)
                failure_class = "rocm_metadata_runtime_failure"
                fail_message = f"{prefix}，元数据阶段触发 ROCm 强运行时故障（{reason_code}）；任务已失败，未启动 CPU 回退进程"
            self._publish_cpu_fallback_notice(
                state="failed",
                stage="cpu_setup",
                reason=reason_code,
                message=fail_message,
                extra={
                    "outcome": "failed",
                    "failed_stage": failed_stage,
                    "reason_code": reason_code,
                    "failure_class": failure_class,
                    "gpu_stage": gpu_stage,
                    "worker_spawned": False,
                    "reaped": False,
                    "cleanup_confirmed": True,
                    "cleanup_unconfirmed": False,
                },
            )
            return True

    def _emissions_with_real_cpu_fallback(
        self, audio: np.ndarray, origin_samples: int, cancel: Any, progress: Any,
        first_error: Optional[BaseException], *, gpu_stage: str,
    ) -> Emission:
        self._last_call_attempted = True
        self._last_actual_device = None
        self._last_actual_devices = None
        self._last_execution_devices_verified = False
        self._runtime_evidence["actual_device"] = None
        self._runtime_evidence["model_device_verified"] = False
        self._mps_fallback_partial = False
        self._mps_fallback_devices = []
        if not self._cpu_fallback_enabled or self._cpu_fallback_worker:
            raise first_error if first_error is not None else GpuInferenceError("ROCm CPU 回退当前被禁用")
        from .rocm_fallback import (
            CpuFallbackError,
            _call_progress,
            run_cpu_fallback_in_fresh_process,
        )
        if cancel is not None:
            cancel.check()
        self._cpu_fallback_probe_meta = None
        selection_error = first_error if isinstance(first_error, GpuDeviceSelectionFailure) else None
        self._gpu_recovery_resolved = False
        self._last_actual_device = None
        self._last_actual_devices = None
        if selection_error is not None:
            self._failed_device = "auto"
            self._note_rocm_selection_failure(selection_error)
            reason = "rocm_device_probe_failed"
            gpu_stage = "gpu_device_probe"
            self._cpu_fallback_probe_meta = {"probe_stage": selection_error.stage}
            pending_message = "ROCm GPU 自动设备探测失败，正在启动独立 CPU 回退进程；任务将自动继续，无需用户操作"
        else:
            reason = "hip_launch_failure" if isinstance(first_error, GpuLaunchFailure) else "rocm_runtime_failure"
            self._enter_rocm_retry(first_error or GpuLaunchFailure("ROCm 进程已进入故障隔离状态"))
            pending_message = "ROCm GPU 加速失败，正在启动独立 CPU 回退进程；任务将自动继续，无需用户操作"
        # One notice tracks one concrete CPU recovery attempt.  A backend may
        # serve several roles/segments, so reusing its first notice id would
        # hide a later failure after the frontend acknowledged the first one.
        self._cpu_fallback_notice_id = None
        self._cpu_fallback_attempts += 1
        self._runtime_evidence["cpu_fallback_attempts"] = int(self._runtime_evidence.get("cpu_fallback_attempts", 0)) + 1
        self._publish_cpu_fallback_notice(
            state="pending",
            stage=gpu_stage if gpu_stage in {"gpu_load", "gpu_forward", "gpu_device_probe"} else "gpu_forward",
            reason=reason,
            message=pending_message,
        )

        # Progress is per attempt and may be invoked by a supervising thread.
        # Keep its bucket transition local and serialized instead of storing
        # mutable state on the callback object.
        progress_lock = threading.RLock()
        last_bucket: Optional[str] = None

        def relay_progress(fraction: float, message: str = "", phase: Optional[str] = None) -> None:
            nonlocal last_bucket
            # The CPU worker's phase is authoritative.  Fall back to fraction
            # thresholds only for callers that do not provide a phase.
            if phase in {"starting", "loading"}:
                bucket = "cpu_loading"
            elif phase == "inferencing":
                bucket = "cpu_inferencing"
            elif phase in {"committing", "done"}:
                bucket = "cpu_committing"
            else:
                bucket = "cpu_loading" if fraction < 0.20 else (
                    "cpu_inferencing" if fraction < 0.94 else "cpu_committing"
                )
            with progress_lock:
                changed = last_bucket != bucket
                if changed:
                    last_bucket = bucket
                    failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
                    self._publish_cpu_fallback_notice(
                        state="active", stage=bucket, reason=reason,
                        message={
                            "cpu_loading": f"{failure_prefix}，独立 CPU 进程正在加载真实模型；任务将自动继续，无需用户操作",
                            "cpu_inferencing": f"{failure_prefix}，正在使用 CPU 继续完整识别；任务将自动继续，无需用户操作",
                            "cpu_committing": f"{failure_prefix}，正在校验 CPU 识别结果；任务将自动继续，无需用户操作",
                        }[bucket],
                    )
            if progress is not None:
                # New-style callbacks can accept the optional phase; legacy
                # one-/two-argument callbacks keep their original protocol.
                _call_progress(progress, fraction, "", phase)

        try:
            result = run_cpu_fallback_in_fresh_process(
                self, audio, origin_samples=origin_samples, cancel=cancel, progress=relay_progress,
            )
            if cancel is not None:
                cancel.check()
        except Cancelled:
            failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
            self._publish_cpu_fallback_notice(
                state="cancelled", stage="cpu_cancelled", reason="user_cancelled",
                message=f"{failure_prefix}，CPU 回退随任务取消；任务未完成",
            )
            raise
        except CpuFallbackError as exc:
            failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
            if exc.cleanup:
                message = f"{failure_prefix}，CPU 回退进程退出未确认；任务已失败，请先检查残留的 CPU 回退进程"
                stage = "cpu_cleanup_failed"
            else:
                message = f"{failure_prefix}，独立 CPU 回退也未完成；任务已失败，GPU 未恢复"
                stage = "cpu_failed"
            self._publish_cpu_fallback_notice(
                state="failed", stage=stage, reason=exc.reason_code, message=message,
                extra={"failed_stage": exc.stage, "cleanup_unconfirmed": bool(exc.cleanup)},
            )
            raise
        except WorkerJobUnavailable as exc:
            failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
            cleanup_fact = (
                "未创建任何受管 CPU 回退进程" if exc.stage == "create"
                else "未启动的受管 CPU 回退进程已确认回收"
            )
            self._publish_cpu_fallback_notice(
                state="failed", stage="cpu_failed", reason="windows_job_unavailable",
                message=(
                    f"{failure_prefix}，Windows 受管进程 Job Object 不可用（{exc.stage}），"
                    f"{cleanup_fact}；任务已失败，CPU 回退未完成"
                ),
                extra={
                    # Keep the existing terminal outcome convention while
                    # making the unsupported managed-worker boundary explicit.
                    "outcome": "failed",
                    "unsupported_managed_worker_failure": True,
                    "failure_class": "unsupported_managed_worker_failure",
                    "managed_worker_failure": True,
                    "managed_worker_failure_type": type(exc).__name__,
                    "failed_stage": exc.stage,
                    "worker_stage": exc.stage,
                    "windows_job_unavailable": True,
                    "reason_code": exc.reason_code,
                    "worker_spawned": exc.stage != "create",
                    # create spawned nothing; assign/resume already proved
                    # cleanup.  This is not an unconfirmed-cleanup failure.
                    "reaped": True,
                    "cleanup_confirmed": True,
                    "cleanup_unconfirmed": False,
                },
            )
            raise
        except (WorkerAdmissionBlocked, WorkerSpawnCleanupError) as exc:
            failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
            self._publish_cpu_fallback_notice(
                state="failed", stage="cpu_cleanup_failed", reason="cleanup_unconfirmed",
                message=f"{failure_prefix}，CPU 回退进程启动/回收未确认；任务已失败，请先检查残留的 CPU 回退进程",
                extra={"cleanup_unconfirmed": True, "reason_code": "cleanup_unconfirmed"},
            )
            raise
        except BaseException as exc:
            interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit)) or type(exc).__name__ == "Cancelled"
            failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
            self._publish_cpu_fallback_notice(
                state="cancelled" if interrupted else "failed",
                stage="cpu_cancelled" if interrupted else "cpu_failed",
                reason="task_interrupted" if interrupted else "cpu_fallback_failed",
                message=(f"{failure_prefix}，任务在 CPU 回退完成前中断；任务未完成" if interrupted
                         else f"{failure_prefix}，独立 CPU 回退未能启动或完成；任务已失败，GPU 未恢复"),
            )
            raise
        self._cpu_fallback_segments += 1
        self._gpu_recovery_resolved = True
        self._last_actual_device = "cpu"
        self._last_actual_devices = ("cpu",)
        self._last_execution_devices_verified = True
        self._runtime_evidence["actual_device"] = "cpu"
        # cpu_fallback_child_forward_calls / cpu_fallback_workers_reaped are
        # owned by the worker-evidence update in rocm_fallback._run_in_workspace.
        # This layer only records completed segments and actual device, so one
        # real worker attempt is counted once rather than once per layer.
        self._runtime_evidence["model_device_verified"] = True
        failure_prefix = "ROCm GPU 自动设备探测失败" if selection_error is not None else "ROCm GPU 加速失败"
        self._publish_cpu_fallback_notice(
            state="resolved", stage="cpu_completed", reason=reason,
            message=f"{failure_prefix}，已切换到 CPU 并完成本段完整识别",
            extra={"outcome": "fallback_succeeded", "cpu_forward_calls": result.forward_calls},
        )
        return Emission(
            logp=result.logp,
            frame_map=FrameMap(result.sample_rate, result.hop_samples, 0, result.origin_samples),
            blank_id=result.blank_id,
        )

    def emissions(self, audio: np.ndarray, origin_samples: int = 0, cancel=None, progress=None) -> Emission:
        """Run one emission call; GPU switch and each real CPU attempt are serialized.

        Concurrent callers on one backend wait for a complete attempt and then
        receive their own notice identity and attempt counter.  They never
        share mutable notice state or run a second worker while the first
        worker's ownership is unresolved.
        """
        with self._fallback_lock:
            if cancel is not None:
                cancel.check()
            return self._emissions_under_lock(
                audio, origin_samples=origin_samples, cancel=cancel, progress=progress,
            )

    def _emissions_under_lock(
        self, audio: np.ndarray, origin_samples: int = 0, cancel=None, progress=None,
    ) -> Emission:
        """Run ROCm on the GPU; on failure continue the task via real isolated CPU fallback.

        No GPU retry is attempted in this or any child process.  A worker that
        cannot complete CPU work fails the task explicitly rather than claiming
        that fallback continued.
        """
        if cancel is not None:
            cancel.check()
        if self._cpu_fallback_worker:
            return self._emissions_local(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
        torch, _ = _import_ml()
        if not self._cpu_fallback_enabled:
            return self._emissions_local(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
        requested = _normalize_device_request(self.requested_device)
        if requested in ("cpu", "mps") or not self._request_is_rocm_candidate(requested) or (
            not is_rocm(torch) and not rocm_process_requires_recovery() and self._pending_gpu_failure is None
        ):
            return self._emissions_local(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
        forward_before = int(self._runtime_evidence.get("forward_calls", 0))
        try:
            if not self._is_rocm_execution_path(torch):
                return self._emissions_local(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
            return self._emissions_local(audio, origin_samples=origin_samples, cancel=cancel, progress=progress)
        except (GpuLaunchFailure, GpuExecutionFailure, GpuDeviceSelectionFailure) as exc:
            if not self._cpu_fallback_enabled:
                raise
            gpu_stage = getattr(exc, "rocm_stage", None)
            if gpu_stage not in ("gpu_load", "gpu_forward", "gpu_device_probe"):
                gpu_stage = "gpu_forward" if int(self._runtime_evidence.get("forward_calls", 0)) > forward_before else "gpu_load"
            return self._emissions_with_real_cpu_fallback(
                np.asarray(audio, dtype=np.float32), int(origin_samples), cancel, progress, exc, gpu_stage=gpu_stage,
            )

    @staticmethod
    def _is_valid_ascii_device_label(value: Any) -> bool:
        if not isinstance(value, str):
            return False
        if value in ("cpu", "mps", "cuda"):
            return True
        return bool(re.fullmatch(r"cuda:[0-9]+", value, re.ASCII)) and int(value[5:]) <= (1 << 63) - 1

    @staticmethod
    def _canonical_tensor_device(raw: Any) -> Optional[str]:
        if raw is None:
            return None
        s = str(raw).strip().lower()
        if s == "cpu":
            return "cpu"
        if s == "mps" or re.fullmatch(r"mps:[0-9]+", s, re.ASCII):
            return "mps"
        if s == "cuda" or (re.fullmatch(r"cuda:[0-9]+", s, re.ASCII) and int(s[5:]) <= (1 << 63) - 1):
            return s
        return s or None

    @classmethod
    def _inspect_nonrocm_placement(cls, model: Any, active_device: str, logits_device: Any = None) -> str:
        """Return 'verified', 'unobservable', or 'mismatch' for non-ROCm execution."""
        expected = cls._canonical_tensor_device(active_device)
        if not cls._is_valid_ascii_device_label(expected):
            return "mismatch"
        tensors: list[Any] = []
        for attr in ("parameters", "buffers"):
            fn = getattr(model, attr, None)
            if callable(fn):
                try:
                    tensors.extend(list(fn()))
                except Exception:
                    return "mismatch"
        if not tensors:
            return "unobservable"
        saw_device = False
        for t in tensors:
            raw_dev = getattr(t, "device", None)
            if raw_dev is None:
                continue
            saw_device = True
            actual_t = cls._canonical_tensor_device(raw_dev)
            if actual_t is None:
                return "mismatch"
            if expected == "cuda" and (actual_t == "cuda" or actual_t.startswith("cuda:")):
                continue
            if actual_t != expected:
                return "mismatch"
        if logits_device is not None:
            actual_l = cls._canonical_tensor_device(logits_device)
            if actual_l is not None and actual_l != expected and not (
                expected == "cuda" and (actual_l == "cuda" or actual_l.startswith("cuda:"))
            ):
                return "mismatch"
        return "verified" if saw_device else "unobservable"

    def _emissions_local(self, audio: np.ndarray, origin_samples: int = 0, cancel=None, progress=None) -> Emission:
        """Forward in this process. ROCm failures are raised, never solved by loading the CPU model."""
        if cancel is not None:
            cancel.check()
        # Reset ALL per-call execution device & verification facts so a prior
        # success or mixed MPS->CPU run never contaminates a later call or failure.
        self._last_call_attempted = True
        self._last_actual_device = None
        self._last_actual_devices = None
        self._last_execution_devices_verified = False
        self._runtime_evidence["actual_device"] = None
        self._runtime_evidence["model_device_verified"] = False
        self._mps_fallback_partial = False
        self._mps_fallback_devices = []
        torch, _ = _import_ml()
        device = self._ensure_device()
        rocm_gpu = is_rocm(torch) and isinstance(device, str) and device.startswith("cuda")
        if self._strict_gpu_worker:
            if not rocm_gpu:
                raise GpuInferenceError("ROCm 恢复子进程必须运行在规范化 cuda:N GPU 上")
            require_canonical_cuda(_normalize_device_request(self.requested_device))
        if rocm_gpu and rocm_process_requires_recovery():
            raise GpuLaunchFailure("ROCm 进程保护已触发；本进程不再执行 GPU 前向")
        e = self._load_gpu_strict() if rocm_gpu else self._load()
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("emissions() 需要单声道音频")
        if e["do_normalize"] and x.size:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        kernels, strides = e["kernels"], e["strides"]
        hop = int(np.prod(strides))
        rf = receptive_field(kernels, strides)
        sr = e["sample_rate"]
        vocab_size = int(e["vocab_size"])

        def validate_segment(raw: Any, seg: np.ndarray) -> np.ndarray:
            """Enforce the emission contract before chunks are stitched or relabelled."""
            return validate_emission_logp(
                raw,
                frames=conv_output_length(int(seg.shape[0]), kernels, strides),
                vocab_size=vocab_size,
            )

        model = [e["model"]]  # the model this run uses (the CPU copy after an MPS failure)
        executed_devices: list[str] = []
        chunk_placements: list[str] = []

        def forward_nonrocm(seg: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                inp = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0)
                if self._cpu_fallback_worker:
                    if self.device != "cpu" or str(inp.device) != "cpu":
                        raise GpuInferenceError("CPU 回退输入没有实际放置在 CPU")
                    self._verify_cpu_model_placement(model[0])
                    self._runtime_evidence["input_transfer_checks"] += 1
                    self._runtime_evidence["placement_checks"] += 1
                    self._runtime_evidence["forward_calls"] += 1
                try:
                    active_device = str(self.device)
                    logits = model[0](inp.to(self.device)).logits
                except Cancelled:
                    raise
                except (RuntimeError, NotImplementedError) as exc:
                    if self.device != "mps":
                        raise
                    if cancel is not None:
                        cancel.check()
                    self.notes.append(f"MPS 运行失败（{type(exc).__name__}），已改用 CPU")
                    self._mps_fallback_used = True
                    if executed_devices and "mps" in executed_devices:
                        self._mps_fallback_partial = True
                    self.device = "cpu"
                    # the CPU model has its own cache entry; the shared MPS entry is left as it was
                    self._entry = load_model(self.model_id, self.revision, "cpu")
                    model[0] = self._entry["model"]
                    active_device = str(self.device)
                    logits = model[0](inp).logits
                placement = self._inspect_nonrocm_placement(
                    model[0], active_device, getattr(logits, "device", None),
                )
                chunk_placements.append(placement)
                # Record only a completed model invocation.  In particular, a
                # failed MPS attempt is not reported as executed on MPS.
                if not executed_devices or executed_devices[-1] != active_device:
                    executed_devices.append(active_device)
                if self._cpu_fallback_worker:
                    if str(logits.device) != "cpu":
                        raise GpuInferenceError("CPU 回退 logits 没有实际位于 CPU")
                    self._runtime_evidence["logits_device_checks"] += 1
                    logp_tensor = torch.log_softmax(logits[0].float(), dim=-1)
                    if str(logp_tensor.device) != "cpu":
                        raise GpuInferenceError("CPU 回退 log-softmax 没有实际位于 CPU")
                    self._runtime_evidence["log_softmax_device_checks"] += 1
                    result = logp_tensor.cpu().numpy()
                    self._runtime_evidence["host_transfers"] += 1
                    return validate_segment(result, seg)
                result = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
                return validate_segment(result, seg)

        def forward_rocm(seg: np.ndarray) -> np.ndarray:
            pending: Optional[BaseException] = None
            result: Optional[np.ndarray] = None
            with rocm_execution_guard():
                ambient = sys.exc_info()[1]
                try:
                    if cancel is not None:
                        cancel.check()
                    if rocm_process_requires_recovery():
                        raise GpuLaunchFailure("ROCm 进程保护已触发；本进程不再执行 GPU 前向")
                    with torch.inference_mode():
                        inp = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0).to(device)
                        self._verify_tensor_device(inp, device, "input")
                        self._runtime_evidence["input_transfer_checks"] += 1
                        self._verify_model_placement(model[0], torch, device)
                        self._runtime_evidence["placement_checks"] += 1
                        self._runtime_evidence["forward_calls"] += 1
                        logits = model[0](inp).logits
                        self._verify_tensor_device(logits, device, "logits")
                        self._runtime_evidence["logits_device_checks"] += 1
                        logp_tensor = torch.log_softmax(logits[0].float(), dim=-1)
                        self._verify_tensor_device(logp_tensor, device, "log_softmax")
                        self._runtime_evidence["log_softmax_device_checks"] += 1
                        result = validate_segment(logp_tensor.cpu().numpy(), seg)
                        self._runtime_evidence["host_transfers"] += 1
                except EmissionLogpError as exc:
                    failure = self._make_contract_failure(
                        f"ROCm GPU 单段原始输出未通过合同校验（{exc.code}）：{exc}",
                        device, stage="gpu_forward",
                    )
                    self._register_runtime_failure(device, failure, exc)
                    pending = failure
                except GpuInferenceError as exc:
                    if getattr(exc, "rocm_recoverable", False):
                        # Register while the process guard still excludes every
                        # concurrent chunk from the poisoned HIP context.
                        self._register_runtime_failure(device, exc, exc)
                    raise
                except (RuntimeError, NotImplementedError) as exc:
                    saved = _gpu_contract._detach_ambient_context(exc, ambient)
                    try:
                        product = self._product_failure(device, exc, stage="gpu_forward")
                    finally:
                        _gpu_contract._restore_detached_context(saved)
                    if product is not None:
                        self._register_runtime_failure(device, product, exc)
                        pending = product
                    else:
                        self._scrub_failed_exception(exc)
                        raise
            if pending is not None:
                self._scrub_failed_exception(pending)
                raise pending
            return result

        forward = forward_rocm if rocm_gpu else forward_nonrocm
        n_frames_count = conv_output_length(int(x.size), kernels, strides)

        logp = chunked_forward(
            x, forward, hop=hop, rf=rf,
            n_frames=lambda n: conv_output_length(n, kernels, strides),
            chunk_samples=int(self.chunk_s * sr), context_samples=int(self.context_s * sr),
            cancel=cancel, progress=progress)
        delim_id = e["vocab"].get(e["word_delimiter"]) if e["word_delimiter"] else None
        if self.delimiter_as_blank and delim_id is not None and delim_id != e["blank_id"]:
            logp[:, e["blank_id"]] = np.logaddexp(logp[:, e["blank_id"]], logp[:, delim_id])
            logp[:, delim_id] = -1e4  # finite: avoids NaN in downstream arithmetic
        result_logp = logp.astype(np.float32)
        if rocm_gpu:
            try:
                result_logp = validate_emission_logp(
                    result_logp, frames=n_frames_count, vocab_size=int(e["vocab_size"]),
                )
            except EmissionLogpError as exc:
                failure = self._make_contract_failure(
                    f"本地 ROCm GPU 输出未通过语义校验（{exc.code}）：{exc}",
                    device, stage="gpu_commit",
                )
                with rocm_execution_guard():
                    self._register_runtime_failure(device, failure, exc)
                raise failure from None
        if cancel is not None:
            cancel.check()
        if rocm_gpu:
            self._last_actual_device = str(device) if device is not None else self.device
            self._last_actual_devices = (self._last_actual_device,) if self._last_actual_device else None
            self._last_execution_devices_verified = True
            self._runtime_evidence["actual_device"] = self._last_actual_device
            self._runtime_evidence["model_device_verified"] = True
        else:
            # The legacy MPS->CPU retry changes ``self.device`` mid-run.  Report
            # the devices that actually completed work, never the originally
            # selected device: one device stays its name; a run spanning MPS
            # and the CPU retry is explicitly mixed.
            devices = tuple(executed_devices)
            valid_ascii = bool(devices) and all(self._is_valid_ascii_device_label(d) for d in devices)
            any_mismatch = any(p == "mismatch" for p in chunk_placements)
            all_verified = bool(chunk_placements) and all(p == "verified" for p in chunk_placements)
            if any_mismatch or not valid_ascii:
                self._last_actual_devices = None
                self._last_actual_device = None
                self._runtime_evidence["actual_device"] = None
                self._runtime_evidence["model_device_verified"] = False
                self._last_execution_devices_verified = False
            else:
                self._last_actual_devices = devices
                if self._mps_fallback_used:
                    self._mps_fallback_devices = list(devices)
                    self._mps_fallback_partial = len(set(devices)) > 1
                self._last_actual_device = "mixed" if len(devices) > 1 else devices[0]
                self._runtime_evidence["actual_device"] = self._last_actual_device
                self._runtime_evidence["model_device_verified"] = bool(
                    len(devices) == 1 and devices[0] in ("cpu", "mps") and all_verified
                )
                self._last_execution_devices_verified = bool(all_verified)
        return Emission(logp=result_logp, frame_map=FrameMap(sr, hop, 0, int(origin_samples)),
                        blank_id=e["blank_id"])


def tokenize_chars(unit_ids: Sequence[str], unit_texts: Sequence[str], vocab: dict[str, int],
                   special: set[str]) -> list[TokenizedUnit]:
    out = []
    for uid, text in zip(unit_ids, unit_texts):
        ids: list[int] = []
        unknown: list[str] = []
        for ch in (text or "").lower():
            if ch.isspace():
                continue
            if ch in vocab and ch not in special:
                ids.append(vocab[ch])
            else:
                unknown.append(ch)
        out.append(TokenizedUnit(unit_id=uid, token_text=text or "", token_ids=ids, unknown=unknown))
    return out


class MMSJapaneseBackend(Wav2Vec2CTCBackend):
    name = "mms-ja"
    default_model_id = DEFAULT_MODEL_ID
    default_revision = DEFAULT_REVISION
    default_license = DEFAULT_LICENSE
    languages = ("ja",)
    profile = "ja-hepburn"
