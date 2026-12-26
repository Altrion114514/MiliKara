"""Audio-grounded reading recognition: Stage 1 ``mms-ja`` dict selection + Stage 2 ASR.

Given a project with audio (preferring separated vocals), this module:
1. Resolves per-line time windows (from current alignment, a fast throwaway
   alignment that warms EmissionCache, or calibrated LRC anchors).
2. **Stage 1 (always runs)**: Evaluates curated ``lyrics_dict`` candidates
   directly on the built-in singing-trained ``mms-ja`` CTC emissions, resolving
   common polyphones/poetic readings cleanly with zero ASR hallucination.
3. **Stage 2 (preset-dependent)**: Runs the configured ASR preset (or ``mms-ja``
   mora-CTC rescue for severe outliers in ``mms-dict`` mode) to catch out-of-dict
   ateji on remaining unlocked segments, then verifies acoustically on ``mms-ja``.
4. Outputs a validated ``kara-align/reading-patch`` preview report.
"""

from __future__ import annotations

import copy
import inspect
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..align.calibration import effective_line_starts
from ..align.decoding import decode_task, prepare
from ..align.emission_cache import EmissionCache, emission_cache_key
from ..align.planning import Task
from ..audio.io import load_audio
from ..align.backends.rocm_recovery import GpuExecutionFailure
from ..gpu import (
    GpuDeviceSelectionFailure,
    GpuInferenceError,
    GpuLaunchFailure,
)
from ..interfaces import CancelToken, Cancelled, Emission
from ..models import FMT_READING_PATCH, AlignmentResult, AudioAsset, Line, LyricsDoc, Segment, new_id
from ..project import store
from . import ai as reading_ai
from . import asr
from .align_kana import LineAlignmentResult, SegmentProposal, extract_segment_readings
from .japanese import is_kana_text, split_morae, to_hiragana, to_katakana
from .lyrics_dict import candidates_for_segment
from .mora_ctc import decode_mora_ctc
from .prepare import _assign_surfaces, prepare_doc, units_from_spec
from .profiles import get_profile, is_hold

ASR_SAMPLE_RATE = 16000
PAD_LEFT_MS = 150
PAD_RIGHT_MS = 200
MAX_WINDOW_MS = 26000


_NON_DEGRADABLE_REASON_CODES = frozenset({
    "cleanup_unconfirmed",
    "cpu_cleanup_unconfirmed",
    "cleanup_failed",
    "cpu_cleanup_failed",
    "windows_job_unavailable",
    "windows_job_creation_failed",
    "worker_job_unavailable",
    "worker_cleanup_unconfirmed",
})
_NON_DEGRADABLE_EXCEPTION_NAMES = frozenset({
    "WorkerAdmissionBlocked",
    "WorkerSpawnCleanupError",
    "WorkerJobUnavailable",
    "WorkerCleanupError",
    "AsrCpuFallbackError",
    "CpuFallbackError",
})
_TYPED_GPU_FAILURES = (
    GpuDeviceSelectionFailure,
    GpuExecutionFailure,
    GpuLaunchFailure,
)


def _must_not_degrade(exc: BaseException) -> bool:
    """Whether an optional listening failure must propagate, never become a warning.

    Ordinary missing/unsupported optional models keep the existing soft
    failure policy.  An unconfirmed worker cleanup or blocked worker admission
    is different: the process may still own a runtime that has not exited.
    Walk only explicit exception links/groups, matching pipeline handling.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if not isinstance(current, BaseException):
            continue
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        if type(current).__name__ in _NON_DEGRADABLE_EXCEPTION_NAMES:
            return True
        if getattr(current, "managed_worker_failure", False) is True:
            return True
        if type(current).__name__.startswith("Worker") and type(current).__name__.endswith(
            ("Unavailable", "Blocked", "CleanupError")
        ):
            return True
        if getattr(current, "cleanup", None) is True:
            return True
        if getattr(current, "reason_code", None) in _NON_DEGRADABLE_REASON_CODES:
            return True
        for link in ("__cause__", "__context__"):
            linked = getattr(current, link, None)
            if isinstance(linked, BaseException):
                stack.append(linked)
        children = getattr(current, "exceptions", ())
        if isinstance(children, tuple):
            stack.extend(child for child in children if isinstance(child, BaseException))
    return False


# Execution receipts describe what this invocation actually did.  They are
# deliberately separate from the acoustic cache key and never turn a reused
# emission into evidence of fresh inference.
_RUNTIME_COUNTERS = (
    "forward_calls", "placement_checks", "input_transfer_checks",
    "logits_device_checks", "log_softmax_device_checks", "host_transfers",
    "cpu_fallback_attempts", "cpu_fallback_segments",
    "cpu_fallback_child_forward_calls", "cpu_fallback_workers_reaped",
    "recovery_used", "recovery_forward_calls",
)
_RUNTIME_FLAGS = (
    "model_device_verified", "cpu_fallback_model_device_verified",
)


def _runtime_snapshot(backend: Any) -> Optional[dict[str, Any]]:
    raw = getattr(backend, "_runtime_evidence", None)
    if not isinstance(raw, dict):
        return None
    counters: dict[str, int] = {}
    for name in _RUNTIME_COUNTERS:
        value = raw.get(name, 0)
        if isinstance(value, (bool, np.bool_)):
            continue
        if isinstance(value, (int, np.integer)):
            counters[name] = max(0, int(value))
    return {
        "counters": counters,
        "flags": {name: raw.get(name) is True for name in _RUNTIME_FLAGS},
    }


def _runtime_delta(before: Optional[dict[str, Any]], after: Optional[dict[str, Any]]) -> dict[str, int]:
    if before is None or after is None:
        return {}
    old = before.get("counters", {})
    return {
        name: max(0, int(after.get("counters", {}).get(name, 0)) - int(old.get(name, 0)))
        for name in _RUNTIME_COUNTERS
    }


def _canonical_device_label(value: Any) -> str:
    """Canonical spelling shared with ASR placement verification.

    Torch exposes a bare MPS request as ``mps`` but placed parameter tensors
    as ``mps:0``.  Only that one ordinal is folded; ``mps:1`` and unknown
    labels must not be promoted to a verified device.
    """
    label = str(value or "").strip().lower()
    if not label:
        return ""
    return asr._normalize_mps_placement_label(label)


def _normalize_device_sequence(value: Any) -> Optional[list[str]]:
    """Return a canonical, order-preserving execution sequence, or None."""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            return None
        label = _canonical_device_label(item)
        if not label or label == "mixed":
            return None
        if not out or out[-1] != label:
            out.append(label)
    return out


def _observed_execution_devices(backend: Any) -> tuple[Optional[list[str]], Optional[str], dict[str, Any]]:
    """Read this run's ordered completed-device facts without trusting labels.

    The built-in CTC backend exposes the sequence through
    ``execution_evidence()['actual_devices']`` (or a single ``actual_device``).
    Some test doubles only expose ``_last_actual_devices``.  The state is
    ``None`` when no execution facts are available (legacy parameter-only
    evidence), ``single``/``mixed`` when consistent, or ``invalid`` /
    ``mixed_unverified`` when the facts cannot support any claim.
    """
    facts: Optional[dict[str, Any]] = None
    getter = getattr(backend, "execution_evidence", None)
    if callable(getter):
        try:
            raw = getter()
        except Exception:
            raw = None
        if isinstance(raw, dict):
            facts = raw

    declared_raw = None
    declared = ""
    ordered: Optional[list[str]] = None
    has_declared = False
    if facts is not None:
        if "actual_device" in facts:
            has_declared = True
            declared_raw = facts.get("actual_device")
            if isinstance(declared_raw, str):
                declared = _canonical_device_label(declared_raw)
            elif declared_raw is not None:
                return None, "invalid", {"actual_device": declared_raw}
        raw_order = facts.get("actual_devices")
        if raw_order is not None:
            ordered = _normalize_device_sequence(raw_order)
            if ordered is None:
                return None, "invalid", {"actual_device": declared or None, "actual_devices": raw_order}
    if ordered is None:
        attr = getattr(backend, "_last_actual_devices", None)
        if attr is not None:
            ordered = _normalize_device_sequence(attr)
            if ordered is None:
                return None, "invalid", {"actual_devices": attr}

    if has_declared:
        if declared == "mixed":
            if ordered is None or len(set(ordered)) < 2:
                return None, "mixed_unverified", {"actual_device": declared, "actual_devices": ordered or []}
            return ordered, "mixed", {"actual_device": declared, "actual_devices": list(ordered)}
        if not declared:
            if declared_raw is None:
                has_declared = False
            else:
                return None, "invalid", {"actual_device": declared_raw}
    if has_declared:
        if ordered is None:
            ordered = [declared]
        elif len(set(ordered)) != 1 or ordered[0] != declared:
            return None, "invalid", {"actual_device": declared, "actual_devices": list(ordered)}
        return ordered, "single", {"actual_device": declared, "actual_devices": list(ordered)}

    if ordered is None:
        return None, None, {}
    if len(set(ordered)) > 1:
        return ordered, "mixed", {"actual_devices": list(ordered)}
    return ordered, "single", {"actual_devices": list(ordered)}


def _model_parameter_devices(backend: Any) -> Optional[list[str]]:
    """Return canonical torch parameter/buffer devices, or None if unobservable."""
    entry = getattr(backend, "_entry", None)
    if not isinstance(entry, dict):
        return None
    model = entry.get("model")
    params_fn = getattr(model, "parameters", None)
    if not callable(params_fn):
        return None
    try:
        params = list(params_fn())
        if not params:
            return None
        buffers_fn = getattr(model, "buffers", None)
        tensors = [*params, *(list(buffers_fn()) if callable(buffers_fn) else [])]
        devices = {
            _canonical_device_label(getattr(tensor, "device", ""))
            for tensor in tensors
        }
    except Exception:
        return None
    if "" in devices:
        return None
    return sorted(devices)


def _cuda_label(value: Any, *, allow_bare: bool = False) -> Optional[str]:
    label = str(value or "").strip().lower()
    if label == "cuda":
        return "cuda" if allow_bare else None
    if not label.startswith("cuda:"):
        return None
    suffix = label[5:]
    return label if (suffix.isascii() and suffix.isdigit() and int(suffix) <= (1 << 63) - 1) else None


def _gpu_recovery_pending(backend: Any, info: Any = None) -> bool:
    """Report the live ROCm recovery state, never a pre-load snapshot.

    ``info()`` captured before a property access can predate the first real GPU
    load attempt.  That attempt may fail, record the fault and switch later
    reads to metadata while the old ``BackendInfo`` still looks healthy.  Cache
    eligibility therefore consults both a freshly read ``info()`` and the
    backend's live execution evidence.
    """
    extra = getattr(info, "extra", None)
    if isinstance(extra, dict) and extra.get("gpu_recovery_pending") is True:
        return True
    evidence_fn = getattr(backend, "execution_evidence", None)
    if callable(evidence_fn):
        try:
            evidence = evidence_fn()
        except Exception:
            evidence = None
        if isinstance(evidence, dict) and evidence.get("gpu_recovery_pending") is True:
            return True
    return False


def _publish_fallback_preparation_failure(backend: Any, exc: BaseException) -> None:
    """Publish a confirmed GPU fault whose CPU preparation failed in metadata setup.

    Pure ``info()`` / property reads stay observational and silent.  Once a
    business execution enters the acoustic stage and catches the typed
    preparation failure, the backend turns the pending recovery into the same
    notice identity as a failed terminal state.  The backend enforces the
    pending-GPU-failure precondition, identity reuse and idempotence; an
    already reported CPU failure is never reported a second time.
    """
    from ..align.backends.rocm_fallback import CpuFallbackError

    if backend is None or not (
        isinstance(exc, CpuFallbackError)
        or getattr(exc, "rocm_recoverable", False) is True
    ):
        return
    publisher = getattr(backend, "publish_cpu_fallback_metadata_failure", None)
    if callable(publisher):
        publisher(exc)


def _ctc_execution_receipt(
    backend: Any,
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    requested_backend_device: str,
    injected: bool,
) -> dict[str, Any]:
    """Build a schema-1 receipt from observed backend evidence.

    The runtime counters protect ROCm's in-process/recovery/isolated-worker
    paths from stale flags.  For ordinary torch CPU/MPS/non-ROCm CUDA work,
    parameter placement plus a completed emissions() call is the actual
    observation.  An opaque/scripted backend is executed but never verified.
    """
    runtime_before = before.get("runtime")
    runtime_after = after.get("runtime")
    delta = _runtime_delta(runtime_before, runtime_after)
    flags = dict(runtime_after.get("flags", {})) if runtime_after is not None else {}
    runtime_present = runtime_before is not None and runtime_after is not None
    claimed_raw = getattr(backend, "device", None)
    claimed = _canonical_device_label(claimed_raw)
    actual = _model_parameter_devices(backend)
    executed, execution_state, execution_facts = _observed_execution_devices(backend)
    old_notes = before.get("notes")
    all_notes = [str(n) for n in (getattr(backend, "notes", None) or [])]
    new_notes = all_notes[len(old_notes):] if isinstance(old_notes, list) else []
    requested_lower = _canonical_device_label(requested_backend_device)

    verified = False
    effective: Optional[str] = None
    fallback = False
    source = "injected_backend_without_verifiable_placement" if injected else "backend_without_verifiable_placement"
    method = "unavailable"

    cpu_fallback_worker = (
        not injected
        and runtime_present
        and delta.get("cpu_fallback_segments", 0) > 0
        and delta.get("cpu_fallback_child_forward_calls", 0) > 0
        and delta.get("cpu_fallback_workers_reaped", 0) > 0
        and flags.get("cpu_fallback_model_device_verified") is True
    )
    recovery_worker = (
        not injected
        and runtime_present
        and delta.get("recovery_used", 0) > 0
        and delta.get("recovery_forward_calls", 0) > 0
        and delta.get("forward_calls", 0) > 0
        and flags.get("model_device_verified") is True
        and _cuda_label(claimed) is not None
    )
    direct_rocm = (
        not injected
        and runtime_present
        and flags.get("model_device_verified") is True
        and _cuda_label(claimed) is not None
        and actual == [_cuda_label(claimed)]
        and all(delta.get(name, 0) > 0 for name in (
            "forward_calls", "placement_checks", "input_transfer_checks",
            "logits_device_checks", "log_softmax_device_checks", "host_transfers",
        ))
    )
    if cpu_fallback_worker:
        verified, effective, fallback = True, "cpu", True
        source, method = "ctc_rocm_cpu_fallback_worker", "runtime_evidence_isolated_cpu_worker"
    elif recovery_worker:
        verified, effective = True, _cuda_label(claimed)
        source, method = "ctc_rocm_recovery_worker", "runtime_evidence_isolated_recovery_worker"
    elif direct_rocm:
        verified, effective = True, _cuda_label(claimed)
        source, method = "ctc_rocm_in_process_gpu", "runtime_counters_and_model_placement"
    elif (
        execution_state in (None, "single")
        and (claimed == "cpu" or claimed == "mps" or _cuda_label(claimed, allow_bare=True) is not None)
        and (
            (
                actual is not None
                and len(actual) == 1
                and (
                    actual[0] == claimed
                    or (claimed == "cuda" and actual[0] == "cuda:0")
                )
            )
            or (
                actual is None
                and executed == [claimed]
            )
        )
        and (executed is None or executed == [claimed])
        # The ordinary torch placement fallback is for CPU/MPS and non-ROCm
        # CUDA. A ROCm GPU backend raises model_device_verified during its
        # strict load; from then on only that run's forward counters (above)
        # may verify current work. Static placement or a stale flag is not
        # evidence that this invocation actually ran on the GPU.
        and not (
            runtime_after is not None
            and flags.get("model_device_verified") is True
            and _cuda_label(claimed) is not None
        )
        and not injected
    ):
        verified, effective = True, claimed
        mps_fallback = claimed == "cpu" and (
            requested_lower == "mps" or any("MPS" in note for note in new_notes)
        )
        if mps_fallback:
            fallback = True
            source, method = "ctc_mps_cpu_fallback", "model_placement_after_mps_fallback"
        elif claimed == "cpu":
            source, method = "ctc_cpu_parent", "torch_model_parameter_placement"
        elif claimed == "mps":
            source, method = "ctc_mps_parent", "torch_model_parameter_placement"
        else:
            source, method = "ctc_torch_cuda_parent", "torch_model_parameter_placement"
    elif (
        not injected
        and runtime_present
        and execution_state == "mixed"
        and executed is not None
        and len(set(executed)) > 1
        and claimed in executed
        and all(label in {"cpu", "mps"} or _cuda_label(label) is not None for label in executed)
        and (actual is None or set(actual).issubset(set(executed)))
        and flags.get("model_device_verified") is not True
        and flags.get("cpu_fallback_model_device_verified") is not True
        and not any(delta.get(name, 0) > 0 for name in (
            "cpu_fallback_segments", "cpu_fallback_child_forward_calls",
            "cpu_fallback_workers_reaped", "cpu_fallback_attempts",
            "recovery_used", "recovery_forward_calls",
        ))
    ):
        # Non-ROCm completed forward invocations may legitimately span devices
        # (the legacy MPS model can fail mid-run after earlier chunks completed
        # and the retry continues on CPU).  Report exactly that ordered fact,
        # never the final parameter placement alone.
        verified, effective = True, "mixed"
        method = "ordered_runtime_execution_facts"
        if set(executed) == {"mps", "cpu"}:
            fallback = True
            source = "ctc_mps_cpu_partial_fallback"
        else:
            source = "ctc_torch_mixed_execution"

    actual_devices = list(executed) if executed is not None else (
        [effective] if verified and effective not in (None, "mixed") else []
    )
    mps_partial = bool(verified and source == "ctc_mps_cpu_partial_fallback")
    mps_fallback_used = bool(verified and fallback and source in {
        "ctc_mps_cpu_fallback", "ctc_mps_cpu_partial_fallback",
    })
    mps_kind = (
        "partial_mixed_mps_cpu" if mps_partial
        else "full_mps_to_cpu" if mps_fallback_used
        else None
    )
    mps_local_fallback = {
        "used": mps_fallback_used,
        "partial": mps_partial,
        "kind": mps_kind,
        "actual_devices": list(actual_devices),
        "worker_isolated": False,
        "source": source if mps_fallback_used else None,
    }

    evidence: dict[str, Any] = {
        "requested_backend_device": str(requested_backend_device),
        "claimed_device": claimed or None,
        "model_param_buffer_devices": actual or [],
        "actual_devices": list(actual_devices),
        "ordered_executed_devices": list(executed) if executed is not None else [],
        "execution_facts": execution_facts,
        "injected_backend": bool(injected),
        "runtime_evidence_present": runtime_present,
        "runtime_counters_delta": delta,
        "runtime_flags": flags,
        "new_backend_notes": new_notes[:8],
    }
    verification: dict[str, Any] = {
        "method": method,
        "actual_model_devices": actual or [],
        "ordered_execution_devices": list(executed) if executed is not None else [],
        "runtime_counters": delta,
    }
    return {
        "schema": 1,
        "requested_device": str(requested_backend_device),
        "effective_device": effective,
        "actual_devices": list(actual_devices),
        "cache_hit": False,
        "executed": True,
        "device_verified": bool(verified),
        "fallback_used": bool(fallback),
        "mps_fallback_used": mps_fallback_used,
        "mps_local_fallback": mps_local_fallback,
        "source": source,
        "evidence": evidence,
        "verification": verification,
    }


def _execution_summary(
    requested_device: str, components: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    executed_components = [c for c in components if c.get("executed") is True]
    has_failure = any(
        c.get("state") in {"failed", "unavailable"} or isinstance(c.get("failure"), dict)
        for c in components
    )
    all_verified = bool(executed_components) and not has_failure and all(
        c.get("device_verified") is True for c in executed_components
    )
    verified_values = {
        str(c.get("effective_device"))
        for c in executed_components
        if c.get("device_verified") is True and c.get("effective_device") is not None
    }
    effective: Optional[str] = None
    if all_verified:
        effective = next(iter(verified_values)) if len(verified_values) == 1 else "mixed"
    actual_devices: list[str] = []
    for component in executed_components:
        component_devices = _normalize_device_sequence(component.get("actual_devices"))
        if component_devices is None:
            component_effective = _canonical_device_label(component.get("effective_device"))
            if component_effective and component_effective != "mixed":
                component_devices = [component_effective]
        for label in component_devices or []:
            if label not in actual_devices:
                actual_devices.append(label)
    mps_fallback_used = any(
        c.get("mps_fallback_used") is True
        or isinstance(c.get("mps_local_fallback"), dict)
        and c["mps_local_fallback"].get("used") is True
        for c in executed_components
    )
    mps_partial = any(
        isinstance(c.get("mps_local_fallback"), dict)
        and c["mps_local_fallback"].get("used") is True
        and c["mps_local_fallback"].get("partial") is True
        for c in executed_components
    )
    mps_local_fallback = {
        "used": bool(mps_fallback_used),
        "partial": bool(mps_partial),
        "kind": (
            "partial_mixed_mps_cpu" if mps_partial
            else "full_mps_to_cpu" if mps_fallback_used
            else None
        ),
        "actual_devices": list(actual_devices),
        "worker_isolated": False,
    }
    ctc_components = [c for c in components if c.get("kind") == "ctc_emission"]
    cache_hit = any(c.get("cache_hit") is True for c in ctc_components)
    return {
        "schema": 1,
        "scope": "analyze_audio_readings",
        "requested_device": str(requested_device),
        "effective_device": effective,
        "actual_devices": actual_devices,
        "device_verified": bool(all_verified),
        "executed": bool(executed_components),
        "cache_hit": bool(cache_hit),
        "model_cache_hit": any(c.get("model_cache_hit") is True for c in executed_components),
        "fallback_used": any(c.get("fallback_used") is True for c in executed_components),
        "mps_fallback_used": bool(mps_fallback_used),
        "mps_local_fallback": mps_local_fallback,
        "components": list(components),
    }


def _attach_execution_failure(exc: BaseException, summary: dict[str, Any]) -> None:
    """Keep evidence on a propagated failure without replacing its traceback."""
    try:
        setattr(exc, "execution_evidence", summary)
    except Exception:
        pass


def _stems_current(project) -> bool:
    orig = project.asset("original")
    voc = project.asset("vocals")
    return bool(orig and voc and voc.path and (not voc.source.parent_sha256 or voc.source.parent_sha256 == orig.sha256))


def _is_locked(seg: Segment) -> bool:
    return seg.confirmed or seg.reading_source == "manual"


def _has_variable_ja_segment(line: Line) -> bool:
    from .japanese import is_kana_text

    return any(
        not seg.hidden
        and seg.lang == "ja"
        and not _is_locked(seg)
        and (not is_kana_text(seg.surface) or not seg.units)
        for seg in line.segments
    )


def _timeline_mono_16k(h, asset: AudioAsset, target_duration_ms: int) -> np.ndarray:
    """Load ``asset`` at 16 kHz mono placed onto the original audio's timeline."""
    from .. import service as S

    path = S.asset_path(h, asset)
    data, sr = load_audio(path, mono=True, target_sr=ASR_SAMPLE_RATE)
    mono = np.asarray(data[0], dtype=np.float32)
    total = max(mono.shape[0], int(round(target_duration_ms * ASR_SAMPLE_RATE / 1000.0)))
    offset = int(round(asset.origin_offset_samples * ASR_SAMPLE_RATE / asset.sample_rate))
    out = np.zeros(total, dtype=np.float32)
    start = max(0, offset)
    end = min(total, offset + mono.shape[0])
    if end > start:
        out[start:end] = mono[start - offset : end - offset]
    return out


def _windows_from_result(result: AlignmentResult, doc: LyricsDoc, duration_ms: int) -> dict[str, tuple[int, int]]:
    windows: dict[str, tuple[int, int]] = {}
    timed = [lt for lt in result.lines if lt.start_ms is not None and lt.end_ms is not None and lt.end_ms > lt.start_ms]
    order_ids = [ln.id for ln in doc.sung_lines()]
    by_id = {lt.line_id: lt for lt in timed}
    ordered = [by_id[lid] for lid in order_ids if lid in by_id]
    flagged_lines = {
        i.line_id
        for i in result.issues
        if i.line_id and i.code in ("low_confidence", "token_gap", "short_unit", "long_unit", "line_incomplete")
    }
    for i, lt in enumerate(ordered):
        is_flagged = lt.line_id in flagged_lines or bool(lt.flags)
        s = lt.start_ms - PAD_LEFT_MS
        e = lt.end_ms + (1000 if is_flagged else 350)
        if i > 0 and ordered[i - 1].end_ms is not None:
            mid_prev = (ordered[i - 1].end_ms + lt.start_ms) // 2
            s = max(s, mid_prev)
        if i + 1 < len(ordered) and ordered[i + 1].start_ms is not None:
            nxt_s = ordered[i + 1].start_ms
            bound = max((lt.end_ms + nxt_s) // 2, nxt_s - 100) if is_flagged else (lt.end_ms + nxt_s) // 2
            e = min(e, max(lt.end_ms + 100, bound))
        s = max(0, s)
        e = min(duration_ms, max(s + 300, e))
        if e - s > MAX_WINDOW_MS:
            e = s + MAX_WINDOW_MS
        windows[lt.line_id] = (int(s), int(e))
    return windows


def _windows_from_lrc(doc: LyricsDoc, calibration, duration_ms: int) -> dict[str, tuple[int, int]]:
    eff = effective_line_starts(doc, calibration)
    sung = doc.sung_lines()
    timed_idx = [(i, ln, eff[ln.id][0]) for i, ln in enumerate(sung) if ln.id in eff]
    windows: dict[str, tuple[int, int]] = {}
    for pos, (i, ln, start) in enumerate(timed_idx):
        s = max(0, int(start) - 300)
        if pos + 1 < len(timed_idx):
            nxt_start = timed_idx[pos + 1][2]
            e = min(duration_ms, max(s + 800, int(nxt_start) + 200))
        else:
            e = min(duration_ms, s + 8000)
        if e - s > MAX_WINDOW_MS:
            e = s + MAX_WINDOW_MS
        windows[ln.id] = (s, e)
    return windows


def _select_target_lines(
    doc: LyricsDoc,
    *,
    line_ids: Optional[Sequence[str]],
    scope: str,
    result: Optional[AlignmentResult],
) -> list[Line]:
    sung = doc.sung_lines()
    if line_ids is not None:
        wanted = set(line_ids)
        return [ln for ln in sung if ln.id in wanted]
    if scope == "uncertain":
        return [
            ln
            for ln in sung
            if any(
                not seg.hidden and not _is_locked(seg) and (seg.uncertain or (not seg.units and any(c.isalnum() for c in seg.surface)))
                for seg in ln.segments
            )
        ]
    if scope == "issues" and result is not None:
        bad_codes = {"low_confidence", "token_gap", "short_unit", "long_unit", "line_incomplete", "segment_no_reading"}
        flagged = {i.line_id for i in result.issues if i.line_id and i.code in bad_codes}
        return [
            ln
            for ln in sung
            if ln.id in flagged
            or any(not seg.hidden and not _is_locked(seg) and seg.uncertain for seg in ln.segments)
        ]
    return sung


def _score_line_details(
    line: Line,
    emission: Emission,
    backend,
    profile,
    start_ms: int,
    end_ms: int,
    override_seg_readings: Optional[dict[int, tuple[str, list[str], Optional[bool]]]] = None,
) -> Optional[tuple[dict[int, float], float]]:
    """Run single-line CTC forced alignment over ``[start_ms, end_ms]``.

    Returns ``(mean_score_per_segment_index, line_mean_score)`` or ``None``.
    """
    fm = emission.frame_map
    f0 = max(0, int(np.floor(fm.ms_to_frame(start_ms))))
    f1 = min(emission.num_frames, int(np.ceil(fm.ms_to_frame(end_ms))))
    if f1 <= f0:
        return None

    test_line = line.model_copy(deep=True)
    if override_seg_readings:
        for idx, (r_h, unit_list, kata) in override_seg_readings.items():
            seg = test_line.segments[idx]
            seg.reading = r_h
            seg.lang = "ja"
            if kata is not None:
                seg.katakana = kata
            seg.units = units_from_spec(r_h, unit_list, "ja")
            _assign_surfaces(seg)

    tmp_doc = LyricsDoc(language="ja", lines=[test_line])
    prep = prepare(tmp_doc, profile, backend.tokenize, getattr(backend, "supports_language", None))
    task = Task(
        id="verify",
        voice="main",
        participating_line_ids=[test_line.id],
        retained_line_ids=[test_line.id],
        start_frame=f0,
        end_frame=f1,
    )
    from ..models import DecodeConfig

    out = decode_task(task, emission, prep, DecodeConfig(), role="verify")
    if not out.feasible:
        return None

    seg_id_to_idx = {seg.id: i for i, seg in enumerate(test_line.segments)}
    scores_by_idx: dict[int, list[float]] = {}
    all_scores: list[float] = []
    for uid in prep.line_units.get(test_line.id, []):
        uinfo = prep.units[uid]
        if is_hold(uinfo.reading):
            continue
        sp = out.units.get(uid)
        if sp is None:
            continue
        sc = float(sp.score)
        all_scores.append(sc)
        sidx = seg_id_to_idx.get(uinfo.segment_id)
        if sidx is not None:
            scores_by_idx.setdefault(sidx, []).append(sc)

    if not all_scores:
        return None
    seg_means = {idx: float(np.mean(vals)) for idx, vals in scores_by_idx.items() if vals}
    return seg_means, float(np.mean(all_scores))


def _classify_confidence(
    match_kind: str,
    old_score: Optional[float],
    new_score: Optional[float],
    *,
    line_delta: Optional[float] = None,
) -> str:
    if old_score is None or new_score is None:
        return "medium"
    delta = new_score - old_score
    if delta < -0.25 and old_score > -1.8:
        return "rejected"
    if line_delta is not None and line_delta < -0.15 and delta < 0.25:
        return "rejected"
    if match_kind == "dict" and delta >= -0.05:
        return "high"
    if delta >= 0.15:
        return "high"
    if old_score < -3.5 and delta >= 0.50:
        return "high"
    return "medium"


def _apply_proposals_to_line_copy(line: Line, accepted: dict[int, tuple[SegmentProposal, str]]) -> Line:
    copy_ln = line.model_copy(deep=True)
    for idx, (prop, _conf) in accepted.items():
        seg = copy_ln.segments[idx]
        units = [m.text for m in split_morae(prop.new_reading)]
        seg.reading = prop.new_reading
        seg.lang = "ja"
        seg.katakana = prop.katakana
        seg.units = units_from_spec(prop.new_reading, units, "ja")
        _assign_surfaces(seg)
    return copy_ln


def _stage1_mms_dict_select(
    line: Line,
    emission: Optional[Emission],
    backend,
    profile,
    start_ms: int,
    end_ms: int,
) -> tuple[dict[int, tuple[SegmentProposal, str, float, float]], dict[int, float], Optional[float]]:
    """Stage 1: directly score ``lyrics_dict`` candidates on ``mms-ja`` emissions."""
    if emission is None or backend is None or profile is None:
        return {}, {}, None
    base = _score_line_details(line, emission, backend, profile, start_ms, end_ms)
    if base is None:
        return {}, {}, None
    base_scores, base_line_mean = base
    winners: dict[int, tuple[SegmentProposal, str, float, float]] = {}

    for idx, seg in enumerate(line.segments):
        if seg.hidden or seg.lang != "ja" or _is_locked(seg):
            continue
        if is_kana_text(seg.surface) and seg.units:
            continue
        old_h = to_hiragana(seg.reading or "")
        old_sc = base_scores.get(idx)
        if old_sc is None:
            continue

        best: Optional[tuple[float, str, bool, float, float, float]] = None
        for cand_h, cand_kata in candidates_for_segment(seg):
            if not cand_h or cand_h == old_h:
                continue
            units = [m.text for m in split_morae(cand_h)]
            if not units:
                continue
            cand_res = _score_line_details(
                line, emission, backend, profile, start_ms, end_ms, {idx: (cand_h, units, cand_kata)}
            )
            if cand_res is None:
                continue
            cand_scores, cand_line_mean = cand_res
            cand_sc = cand_scores.get(idx)
            if cand_sc is None:
                continue
            seg_delta = cand_sc - old_sc
            line_delta = cand_line_mean - base_line_mean
            if not ((seg_delta >= 0.25 and line_delta >= -0.05) or (old_sc < -2.5 and seg_delta >= 0.15 and line_delta >= 0.0)):
                continue
            rank = seg_delta + 0.5 * line_delta
            if best is None or rank > best[0]:
                best = (rank, cand_h, cand_kata, cand_sc, seg_delta, line_delta)

        if best is not None:
            _, cand_h, cand_kata, cand_sc, seg_delta, line_delta = best
            conf = (
                "high"
                if ((seg_delta >= 0.45 and line_delta >= 0.0) or (old_sc < -2.8 and seg_delta >= 0.30 and line_delta >= 0.0))
                else "medium"
            )
            prop = SegmentProposal(
                seg_index=idx,
                surface=seg.surface,
                old_reading=seg.reading,
                new_reading=cand_h,
                heard_reading=cand_h,
                katakana=cand_kata,
                match_kind="mms_dict",
                distance=0.0,
            )
            winners[idx] = (prop, conf, old_sc, cand_sc)

    return winners, base_scores, base_line_mean


def _build_line_patch_segments(
    line: Line,
    proposals: dict[int, tuple[SegmentProposal, str]],
) -> list[dict[str, Any]]:
    """Convert line + accepted proposals into ``kara-align/reading-patch`` segment specs."""
    out: list[dict[str, Any]] = []
    for idx, seg in enumerate(line.segments):
        if seg.hidden:
            out.append({"surface": seg.surface, "hidden": True})
            continue
        prop_pair = proposals.get(idx)
        if prop_pair is not None and not _is_locked(seg):
            prop, _conf = prop_pair
            r = prop.new_reading
            units = [m.text for m in split_morae(r)]
            out_r = to_katakana(r) if prop.katakana else r
            out_units = [to_katakana(u) for u in units] if prop.katakana else units
            out.append({
                "surface": seg.surface,
                "reading": out_r,
                "units": out_units,
                "candidates": list(seg.candidates),
                "uncertain": False,
                "wrap": bool(seg.wrap_before),
            })
            continue
        if seg.reading:
            kata = seg.katakana and seg.lang == "ja"
            out.append({
                "surface": seg.surface,
                "reading": to_katakana(seg.reading) if kata else seg.reading,
                "units": [to_katakana(u.reading) if kata else u.reading for u in seg.units] if seg.units else None,
                "candidates": list(seg.candidates),
                "uncertain": bool(seg.uncertain),
                "wrap": bool(seg.wrap_before),
            })
        else:
            out.append({"surface": seg.surface, "reading": "", "wrap": bool(seg.wrap_before)})
    return out


def analyze_audio_readings(
    h,
    *,
    line_ids: Optional[Sequence[str]] = None,
    scope: str = "all",
    preset: str = asr.DEFAULT_ASR_PRESET,
    device: str = "auto",
    audio_role: Optional[str] = None,
    use_ctc_verify: bool = True,
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    transcribe_fn: Optional[Callable[[np.ndarray], str]] = None,
    backend=None,
) -> dict[str, Any]:
    """Listen to the song's audio and build a validated reading-patch report."""
    from .. import service as S

    t0 = time.monotonic()
    prog = progress or (lambda f, m="": None)
    preset = asr.normalize_preset_name(preset)
    preset_info = asr.get_preset(preset)
    requested_device = str(device if device is not None else "auto").strip().lower() or "auto"
    execution_components: list[dict[str, Any]] = []
    if transcribe_fn is None and preset_info.requires_download and not asr.is_preset_downloaded(preset):
        raise S.ServiceError(str(asr.AsrModelNotDownloadedError(preset_info)))

    def check_cancel() -> None:
        if cancel is not None:
            cancel.check()

    check_cancel()
    prog(0.02, "准备歌词与读音")
    with h.lock:
        if any(not ln.units() for ln in h.project.lyrics.sung_lines()):
            prepare_doc(h.project.lyrics, overwrite_rule=False)
            h.save()
        snap = copy.deepcopy(h.project)

    if not snap.lyrics.sung_lines():
        raise S.ServiceError("没有可识别读音的歌词行")
    original = snap.asset("original")
    if original is None:
        raise S.ServiceError("请先上传原曲音频或视频")

    has_vocals = S.stems_current(snap)
    role = audio_role or ("vocals" if has_vocals else "original")
    if role == "vocals" and not has_vocals:
        raise S.ServiceError("当前没有可用的人声分轨，请先分离人声或改用原曲")
    asset = snap.asset(role)
    if asset is None:
        raise S.ServiceError(f"找不到音轨 {role}")

    warnings: list[str] = []
    if role == "original":
        warnings.append("当前没有人声分轨，正在使用原曲识别读音，伴奏可能会影响准确度；建议先进行人声分离")

    # 1. Resolve per-line time windows + CTC emission
    current_res = snap.result()
    usable_res = (
        current_res
        if current_res is not None and S.staleness(snap, current_res) is None
        else None
    )
    windows: dict[str, tuple[int, int]] = {}
    if usable_res is not None:
        windows = _windows_from_result(usable_res, snap.lyrics, original.duration_ms)

    emission: Optional[Emission] = None
    ctc_backend = backend
    ctc_injected = backend is not None
    ctc_request = "cpu" if requested_device == "cpu" else str(getattr(snap.config, "device", "auto") or "auto")
    ctc_profile = None

    need_coarse = not windows
    need_ctc = True  # Stage 1 (mms-ja dict scoring) + Stage 2 verification always use CTC emissions when available
    if need_ctc:
        ctc_metadata_phase = False
        try:
            from ..align.backends import get_backend

            # An explicit CPU audition constrains both acoustic models.
            ctc_config = snap.config.model_copy(update={"device": "cpu"}) if requested_device == "cpu" else snap.config
            ctc_backend = ctc_backend or get_backend(ctc_config)
            ctc_metadata_phase = True
            ctc_info = ctc_backend.info()
            check_cancel()
            # Reading the sample rate is not guaranteed to be a pure metadata
            # read: an unloaded backend may attempt its first real GPU load in
            # this property.  If that load fails, the backend records the
            # pending recovery and switches the following reads to metadata.
            # The ``info()`` above predates that transition, so refresh the
            # live state before consulting the emission cache.  Otherwise an
            # old GPU cache entry would answer for a backend that must now run
            # the isolated CPU fallback, hiding both the work and its notice.
            sr = ctc_backend.sample_rate
            check_cancel()
            ctc_info = ctc_backend.info()
            ctc_profile = get_profile(ctc_info.profile)
            cache = EmissionCache(store.cache_dir("emissions"))
            key = emission_cache_key(
                asset.sha256,
                role,
                asset.origin_offset_samples,
                ctc_info,
                snap.config.chunk_s,
                snap.config.context_s,
                f"resample_poly->{sr}",
            )
            # A backend with an unresolved ROCm recovery must actually run the
            # isolated fallback.  Serving an older GPU emission here would hide
            # the failure and skip the user-visible recovery attempt.
            recovery_pending = _gpu_recovery_pending(ctc_backend, ctc_info)
            ctc_metadata_phase = False
            cached = None if recovery_pending else cache.get_with_meta(key)
            check_cancel()
            if cached is not None:
                emission, cached_meta = cached
                historical = cached_meta.get("execution")
                execution_components.append({
                    "kind": "ctc_emission",
                    "state": "cache_hit",
                    "schema": 1,
                    "requested_device": ctc_request,
                    "effective_device": None,
                    "cache_hit": True,
                    "executed": False,
                    "device_verified": False,
                    "fallback_used": False,
                    "actual_devices": [],
                    "mps_fallback_used": False,
                    "mps_local_fallback": {
                        "used": False, "partial": False, "kind": None,
                        "actual_devices": [], "worker_isolated": False,
                    },
                    "source": "emission_cache",
                    "stored_receipt_available": isinstance(historical, dict),
                    # Historical provenance only: never current verification.
                    "stored_receipt": historical if isinstance(historical, dict) else None,
                    "evidence": {"cache_key": key, "historical_only": True},
                    "verification": {"method": "not_executed_this_invocation"},
                })
            else:
                prog(0.08, "Computing acoustic emissions")
                check_cancel()
                audio_sig = S._load_for_backend(h, asset, sr)
                check_cancel()
                origin = int(round(asset.origin_offset_samples * sr / asset.sample_rate))
                runtime_before = {
                    "runtime": _runtime_snapshot(ctc_backend),
                    "notes": [str(n) for n in (getattr(ctc_backend, "notes", None) or [])],
                }
                emission = ctc_backend.emissions(
                    audio_sig,
                    origin_samples=origin,
                    cancel=cancel,
                    progress=lambda f, m="": prog(0.08 + 0.22 * f, m or "Computing acoustic emissions"),
                )
                check_cancel()
                runtime_after = {"runtime": _runtime_snapshot(ctc_backend)}
                receipt = _ctc_execution_receipt(
                    ctc_backend,
                    runtime_before,
                    runtime_after,
                    requested_backend_device=ctc_request,
                    injected=ctc_injected,
                )
                final_ctc_info = ctc_backend.info()
                final_pending = _gpu_recovery_pending(ctc_backend, final_ctc_info)
                if not final_pending:
                    final_key = emission_cache_key(
                        asset.sha256,
                        role,
                        asset.origin_offset_samples,
                        final_ctc_info,
                        snap.config.chunk_s,
                        snap.config.context_s,
                        f"resample_poly->{sr}",
                    )
                    cache.put(final_key, emission, final_ctc_info, complete=True, execution=receipt)
                    emission.cache_key = final_key
                else:
                    emission.cache_key = key
                execution_components.append({
                    **receipt,
                    "kind": "ctc_emission",
                    "state": "computed",
                })
        except Cancelled:
            raise
        except Exception as exc:
            if _must_not_degrade(exc) or isinstance(exc, _TYPED_GPU_FAILURES):
                _publish_fallback_preparation_failure(ctc_backend, exc)
                if isinstance(exc, GpuInferenceError):
                    execution_components.append({
                        "kind": "ctc_emission",
                        "state": "failed",
                        "requested_device": ctc_request,
                        "effective_device": None,
                        "cache_hit": False,
                        "executed": False,
                        "device_verified": False,
                        "fallback_used": False,
                        "actual_devices": [],
                        "mps_fallback_used": False,
                        "mps_local_fallback": {
                            "used": False, "partial": False, "kind": None,
                            "actual_devices": [], "worker_isolated": False,
                        },
                        "source": "roc_accelerator_failure",
                        "failure": {
                            "type": type(exc).__name__,
                            "stage": str(getattr(exc, "stage", "") or "ctc_emission"),
                            "reason": str(exc)[:1200],
                        },
                    })
                    _attach_execution_failure(exc, _execution_summary(requested_device, execution_components))
                raise
            execution_components.append({
                "kind": "ctc_emission",
                "state": "unavailable",
                "requested_device": ctc_request,
                "effective_device": None,
                "cache_hit": False,
                "executed": False,
                "device_verified": False,
                "fallback_used": False,
                "actual_devices": [],
                "mps_fallback_used": False,
                "mps_local_fallback": {
                    "used": False, "partial": False, "kind": None,
                    "actual_devices": [], "worker_isolated": False,
                },
                "source": "ctc_setup_error",
                "failure": {"type": type(exc).__name__, "reason": str(exc)[:1200]},
            })
            if preset_info.engine == "mms_dict":
                raise S.ServiceError(f"无法运行内置歌声模型（mms-ja）：{exc}") from exc
            warnings.append(f"未能加载 CTC 声学验证模型（{exc}），将直接显示语音识别结果")
            emission = None

    if need_coarse and emission is not None and ctc_backend is not None and ctc_profile is not None:
        prog(0.30, "定位每句歌词时间")
        try:
            from ..align.runner import AlignInputs, run_alignment

            trial_mode = snap.mode
            if trial_mode == "lrc" and not effective_line_starts(snap.lyrics, snap.calibration):
                trial_mode = "plain"
            try:
                trial_res = run_alignment(
                    AlignInputs(
                        lyrics=snap.lyrics,
                        mode=trial_mode,
                        calibration=snap.calibration,
                        config=snap.config.model_copy(update={"audio_role": role}),
                        backend_info=ctc_backend.info(),
                        tokenize=ctc_backend.tokenize,
                        profile=ctc_profile,
                        emission_for=lambda _r: emission,
                        available_roles=[role],
                        audio_assets={role: asset},
                        audio_duration_ms=original.duration_ms,
                        original_sha256=original.sha256,
                    ),
                    cancel=cancel,
                    progress=lambda f, m="": prog(0.30 + 0.08 * f, "定位每句歌词时间"),
                )
            except Cancelled:
                raise
            except Exception as exc:
                if _must_not_degrade(exc) or isinstance(exc, _TYPED_GPU_FAILURES):
                    _publish_fallback_preparation_failure(ctc_backend, exc)
                    raise
                if trial_mode == "lrc":
                    trial_res = run_alignment(
                        AlignInputs(
                            lyrics=snap.lyrics,
                            mode="plain",
                            calibration=snap.calibration,
                            config=snap.config.model_copy(update={"audio_role": role}),
                            backend_info=ctc_backend.info(),
                            tokenize=ctc_backend.tokenize,
                            profile=ctc_profile,
                            emission_for=lambda _r: emission,
                            available_roles=[role],
                            audio_assets={role: asset},
                            audio_duration_ms=original.duration_ms,
                            original_sha256=original.sha256,
                        ),
                        cancel=cancel,
                    )
                else:
                    raise
            windows = _windows_from_result(trial_res, snap.lyrics, original.duration_ms)
            usable_res = usable_res or trial_res
        except Cancelled:
            raise
        except Exception as exc:
            if _must_not_degrade(exc) or isinstance(exc, _TYPED_GPU_FAILURES):
                _publish_fallback_preparation_failure(ctc_backend, exc)
                raise
            pass

    if not windows and snap.mode == "lrc":
        windows = _windows_from_lrc(snap.lyrics, snap.calibration, original.duration_ms)

    if not windows:
        raise S.ServiceError("无法定位每句歌词的时间区间：请先完成一次对齐或确认 LRC 校准")

    target_lines = _select_target_lines(snap.lyrics, line_ids=line_ids, scope=scope, result=usable_res)
    target_lines = [ln for ln in target_lines if ln.id in windows and _has_variable_ja_segment(ln)]
    if not target_lines:
        raise S.ServiceError("所选范围内没有需要听音识别的日语汉字/数字片段")

    audio_16k: Optional[np.ndarray] = None
    if transcribe_fn is not None or preset_info.engine != "mms_dict":
        prog(0.40, "读取 16 kHz 人声音频")
        check_cancel()
        audio_16k = _timeline_mono_16k(h, asset, original.duration_ms)
        check_cancel()

    ctc_vocab: dict[str, int] = {}
    if preset_info.engine == "mms_dict":
        # Token decoding must never trigger a second weight load (or a GPU
        # fallback) just to read the vocabulary.  info() already supplied the
        # metadata entry; a completed emission also leaves the loaded entry.
        metadata_entry = getattr(ctc_backend, "_metadata_entry", None)
        loaded_entry = getattr(ctc_backend, "_entry", None)
        for entry in (metadata_entry, loaded_entry):
            if isinstance(entry, dict) and isinstance(entry.get("vocab"), dict):
                ctc_vocab = dict(entry["vocab"])
                break
        if not ctc_vocab and hasattr(ctc_backend, "vocab"):
            ctc_vocab = dict(ctc_backend.vocab)
        if not ctc_vocab:
            from ..align.backends.fake import VOCAB

            ctc_vocab = dict(VOCAB)

    # 2. Stage 1 (mms-ja dict selection) + Stage 2 (ASR / outlier rescue)
    patch_lines: list[dict[str, Any]] = []
    meta_lines: dict[str, dict[str, Any]] = {}
    asr_runs: list[dict[str, Any]] = []
    n_lines = len(target_lines)

    fallback_session = None
    if (
        transcribe_fn is None
        and preset_info.engine != "mms_dict"
        and asr._rocm_gpu_candidate(requested_device)
        and not asr._asr_in_cpu_worker()
    ):
        # Constructing the run-scoped scope has no notice, snapshot lookup or
        # worker side effects.  The concrete session is created by
        # transcribe_slice only after ROCm GPU execution is positively
        # confirmed, so non-ROCm ``auto`` keeps its original path.
        from .asr_cpu_worker import LazyAsrCpuFallbackSession
        fallback_session = LazyAsrCpuFallbackSession(preset_name=preset)
    asr_run_error: Optional[BaseException] = None
    try:
        for idx, ln in enumerate(target_lines):
            check_cancel()
            s_ms, e_ms = windows[ln.id]
            prog(0.42 + 0.48 * (idx / max(1, n_lines)), f"听音识别第 {idx + 1}/{n_lines} 句…")

            # --- Stage 1: mandatory mms-ja dictionary candidate scoring ---
            stage1_winners, base_scores, base_line_mean = _stage1_mms_dict_select(
                ln, emission, ctc_backend, ctc_profile, s_ms, e_ms
            )
            check_cancel()
            accepted: dict[int, tuple[SegmentProposal, str]] = {
                sidx: (prop, conf) for sidx, (prop, conf, _, _) in stage1_winners.items()
            }
            stage1_locked = {sidx for sidx, (_, conf, _, _) in stage1_winners.items() if conf == "high"}
            working_line = _apply_proposals_to_line_copy(ln, accepted) if accepted else ln

            # --- Stage 2: ASR / outlier rescue ---
            heard_kana = ""
            anchor_quality = 1.0 if stage1_winners else 0.0
            stage2_proposals: list[SegmentProposal] = []
            is_rescue_ctc = False

            if transcribe_fn is None and preset_info.engine == "mms_dict":
                if stage1_winners:
                    wb = _score_line_details(working_line, emission, ctc_backend, ctc_profile, s_ms, e_ms) if emission is not None else None
                    working_scores = wb[0] if wb is not None else base_scores
                else:
                    working_scores = base_scores
                needs_rescue = any(
                    not seg.hidden
                    and seg.lang == "ja"
                    and not _is_locked(seg)
                    and seg_i not in stage1_locked
                    and (not is_kana_text(seg.surface) or not seg.units)
                    and working_scores.get(seg_i, 0.0) < -3.0
                    for seg_i, seg in enumerate(working_line.segments)
                )
                if needs_rescue and emission is not None:
                    is_rescue_ctc = True
                    fm = emission.frame_map
                    f0 = max(0, int(np.floor(fm.ms_to_frame(s_ms))))
                    f1 = min(emission.num_frames, int(np.ceil(fm.ms_to_frame(e_ms))))
                    heard_kana = decode_mora_ctc(emission.logp[f0:f1], ctc_vocab, emission.blank_id) if f1 > f0 else ""
                    check_cancel()
                    if heard_kana:
                        aligned: LineAlignmentResult = extract_segment_readings(working_line, heard_kana)
                        anchor_quality = aligned.anchor_quality
                        stage2_proposals = aligned.proposals
            else:
                assert audio_16k is not None
                a0 = max(0, int(round(s_ms * ASR_SAMPLE_RATE / 1000.0)))
                a1 = min(audio_16k.shape[0], int(round(e_ms * ASR_SAMPLE_RATE / 1000.0)))
                if transcribe_fn is not None:
                    asr_runs.append({
                        "kind": "asr_injected_transcriber",
                        "schema": 1,
                        "preset": preset,
                        "call_index": len(asr_runs),
                        "requested_device": requested_device,
                        "effective_device": None,
                        "cache_hit": False,
                        "model_cache_hit": False,
                        "executed": True,
                        "device_verified": False,
                        "fallback_used": False,
                        "source": "caller_supplied_transcribe_fn",
                        "attempts": [],
                        "verification": {"method": "unavailable_for_callback"},
                    })
                    heard_kana = asr.normalize_asr_to_hiragana(transcribe_fn(audio_16k[a0:a1]), preset_info.output_script)
                else:
                    asr_evidence: dict[str, Any] = {
                        "kind": "asr",
                        "preset": preset,
                        "call_index": len(asr_runs),
                    }
                    asr_runs.append(asr_evidence)
                    device_arg = "cpu" if requested_device == "cpu" else device
                    try:
                        transcribe_kwargs: dict[str, Any] = {}
                        if fallback_session is not None:
                            # Preserve compatibility with older injected
                            # replacements that only understand the original
                            # transcribe keyword set.  The production ASR entry
                            # (and wrappers explicitly declaring the parameter)
                            # receives the run-scoped CPU session.
                            try:
                                params = inspect.signature(asr.transcribe_slice).parameters.values()
                                accepts_session = any(
                                    p.name == "fallback_session" or p.kind is inspect.Parameter.VAR_KEYWORD
                                    for p in params
                                )
                            except (TypeError, ValueError):
                                accepts_session = False
                            if accepts_session:
                                transcribe_kwargs["fallback_session"] = fallback_session
                        heard_kana = asr.transcribe_slice(
                                audio_16k[a0:a1],
                                preset=preset,
                                device=device_arg,
                                lyric_text=ln.text,
                                cancel=cancel,
                                evidence_out=asr_evidence,
                                **transcribe_kwargs,
                            )
                    except GpuInferenceError as exc:
                        _attach_execution_failure(
                            exc,
                            _execution_summary(requested_device, [*execution_components, *asr_runs]),
                        )
                        raise
                check_cancel()
                aligned = extract_segment_readings(working_line, heard_kana)
                anchor_quality = max(anchor_quality, aligned.anchor_quality)
                stage2_proposals = aligned.proposals

            # Acoustic verification for Stage 2 proposals on working_line
            stage2_base: Optional[tuple[dict[int, float], float]] = None
            if (
                (use_ctc_verify or is_rescue_ctc)
                and emission is not None
                and ctc_backend is not None
                and ctc_profile is not None
            ):
                has_s2_change = any(
                    p.seg_index not in stage1_locked
                    and p.match_kind != "kept"
                    and p.new_reading != to_hiragana(working_line.segments[p.seg_index].reading or "")
                    for p in stage2_proposals
                )
                if has_s2_change:
                    stage2_base = (
                        (base_scores, base_line_mean)
                        if (not stage1_winners and base_line_mean is not None)
                        else _score_line_details(working_line, emission, ctc_backend, ctc_profile, s_ms, e_ms)
                    )

            stage2_metas: dict[int, dict[str, Any]] = {}
            for p in stage2_proposals:
                check_cancel()
                if p.seg_index in stage1_locked or p.match_kind == "kept":
                    continue
                work_seg = working_line.segments[p.seg_index]
                orig_seg = ln.segments[p.seg_index]
                work_h = to_hiragana(work_seg.reading or "")
                changed = p.new_reading != work_h or p.katakana != work_seg.katakana
                if not changed:
                    continue

                old_sc = stage2_base[0].get(p.seg_index) if stage2_base is not None else None
                base_line = stage2_base[1] if stage2_base is not None else None
                new_sc: Optional[float] = None
                new_line: Optional[float] = None
                if (
                    (use_ctc_verify or is_rescue_ctc)
                    and emission is not None
                    and ctc_backend is not None
                    and ctc_profile is not None
                ):
                    units = [m.text for m in split_morae(p.new_reading)]
                    ov = {p.seg_index: (p.new_reading, units, p.katakana)}
                    new_res = _score_line_details(working_line, emission, ctc_backend, ctc_profile, s_ms, e_ms, ov)
                    if new_res is not None:
                        new_sc = new_res[0].get(p.seg_index)
                        new_line = new_res[1]

                line_delta = (new_line - base_line) if (new_line is not None and base_line is not None) else None
                delta = (new_sc - old_sc) if (old_sc is not None and new_sc is not None) else None
                if is_rescue_ctc:
                    if delta is None or line_delta is None or not (delta >= 0.45 and line_delta >= 0.02):
                        conf = "rejected"
                    elif delta >= 0.65 and line_delta >= 0.05:
                        conf = "high"
                    else:
                        conf = "medium"
                else:
                    conf = _classify_confidence(p.match_kind, old_sc, new_sc, line_delta=line_delta)

                # If Stage 1 already proposed a medium change, only replace it when Stage 2 clearly wins acoustically
                if p.seg_index in stage1_winners:
                    if conf == "rejected":
                        continue
                    _s1_prop, _s1_conf, _s1_old, s1_new = stage1_winners[p.seg_index]
                    if new_sc is None or new_sc < s1_new + 0.20:
                        continue

                orig_h = to_hiragana(orig_seg.reading or "")
                if p.new_reading == orig_h and p.katakana == orig_seg.katakana:
                    continue

                seg_metas_entry = {
                    "seg_index": p.seg_index,
                    "surface": p.surface,
                    "old_reading": orig_seg.reading,
                    "new_reading": to_katakana(p.new_reading) if p.katakana else p.new_reading,
                    "heard_reading": p.heard_reading,
                    "match_kind": p.match_kind,
                    "confidence": conf,
                    "old_score": round(old_sc, 3) if old_sc is not None else None,
                    "new_score": round(new_sc, 3) if new_sc is not None else None,
                    "delta_score": round(delta, 3) if delta is not None else None,
                    "katakana": p.katakana,
                }
                stage2_metas[p.seg_index] = seg_metas_entry
                if conf != "rejected":
                    accepted[p.seg_index] = (
                        SegmentProposal(
                            seg_index=p.seg_index,
                            surface=orig_seg.surface,
                            old_reading=orig_seg.reading,
                            new_reading=p.new_reading,
                            heard_reading=p.heard_reading,
                            katakana=p.katakana,
                            match_kind=p.match_kind,
                            distance=p.distance,
                        ),
                        conf,
                    )

            # Merge Stage 1 + Stage 2 metadata sorted by seg_index
            seg_metas: list[dict[str, Any]] = []
            all_meta_indices = sorted(set(stage1_winners.keys()) | set(stage2_metas.keys()))
            for sidx in all_meta_indices:
                if sidx in stage2_metas:
                    seg_metas.append(stage2_metas[sidx])
                    continue
                prop, conf, old_sc, new_sc = stage1_winners[sidx]
                seg_metas.append({
                    "seg_index": prop.seg_index,
                    "surface": prop.surface,
                    "old_reading": prop.old_reading,
                    "new_reading": to_katakana(prop.new_reading) if prop.katakana else prop.new_reading,
                    "heard_reading": prop.heard_reading,
                    "match_kind": prop.match_kind,
                    "confidence": conf,
                    "old_score": round(old_sc, 3),
                    "new_score": round(new_sc, 3),
                    "delta_score": round(new_sc - old_sc, 3),
                    "katakana": prop.katakana,
                })

            if accepted:
                line_conf = "high" if all(c == "high" for _, c in accepted.values()) else "medium"
            else:
                line_conf = "unchanged"

            patch_lines.append({
                "id": ln.id,
                "text": ln.text,
                "segments": _build_line_patch_segments(ln, accepted),
            })
            meta_lines[ln.id] = {
                "start_ms": s_ms,
                "end_ms": e_ms,
                "heard_kana": heard_kana,
                "anchor_quality": anchor_quality,
                "confidence": line_conf,
                "segments": seg_metas,
            }

        prog(0.95, "校验补丁")
        snap_id = reading_ai.snapshot_id_for(h.project.lyrics, [ln["id"] for ln in patch_lines])
        patch_obj = {
            "format": FMT_READING_PATCH,
            "version": reading_ai.PATCH_VERSION,
            "snapshot": snap_id,
            "lines": patch_lines,
        }
        report = reading_ai.validate_patch(h.project.lyrics, patch_obj, ())
        check_cancel()
        report_id = new_id("aud")

        # Nothing is published before the isolated CPU worker is actually
        # reclaimed.  close() may raise on unconfirmed cleanup and it refreshes
        # the worker evidence referenced by ``asr_runs``.  A cancellation that
        # arrives during reclamation is checked while the preview is still
        # private, so neither outcome can leak an orphan preview or a 100%
        # progress report.
        if fallback_session is not None and not fallback_session.closed:
            fallback_session.close(cancel=cancel)
        check_cancel()

        execution_evidence = _execution_summary(requested_device, [*execution_components, *asr_runs])
        result = {
            "report_id": report_id,
            "report": report.to_dict(),
            "audio_meta": {
                "audio_asset_id": asset.id,
                "audio_role": role,
                "preset": preset,
                "device": device,
                "requested_device": execution_evidence["requested_device"],
                "effective_device": execution_evidence["effective_device"],
                "actual_devices": execution_evidence["actual_devices"],
                "device_verified": execution_evidence["device_verified"],
                "cache_hit": execution_evidence["cache_hit"],
                "model_cache_hit": execution_evidence["model_cache_hit"],
                "fallback_used": execution_evidence["fallback_used"],
                "mps_fallback_used": execution_evidence["mps_fallback_used"],
                "mps_local_fallback": execution_evidence["mps_local_fallback"],
                "execution_evidence": execution_evidence,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "warnings": warnings,
                "lines": meta_lines,
            },
        }
        with h.lock:
            h.previews[report_id] = (report, None)
        prog(1.0, "完成")
        return result
    except BaseException as exc:
        asr_run_error = exc
        raise
    finally:
        if fallback_session is not None and not fallback_session.closed:
            try:
                fallback_session.close(error=asr_run_error, cancel=cancel)
            except GpuInferenceError as close_exc:
                # The original failure is already terminal on the session notice.
                # Preserve it when cleanup is confirmed; unconfirmed cleanup still wins.
                if asr_run_error is None or getattr(close_exc, "cleanup", False) is True:
                    raise
