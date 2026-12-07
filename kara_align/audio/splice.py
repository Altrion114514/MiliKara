"""Keep the original sound where nobody sings (前奏 / 间奏 / 尾奏).

Vocal-separation models take erhu, sax and other voice-like instruments out of
the instrumental together with the vocals; where nobody sings that loss is
plainly audible.  For those stretches the spliced instrumental uses the
original audio instead; under the vocals the separated instrumental is kept.
The vocal-free stretches come from the alignment result's line times: a line's
true onset is the earlier of its aligned start and its acoustic anchor (the
aligned start can sit late, e.g. 52.9 s where the anchor hears 50.5 s).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .io import load_audio, write_wav
from .resample import to_stereo

MIN_GAP_S = 8.0   # shorter pauses stay the separated instrumental
HEAD_S = 1.0      # switch back to the instrumental this long before a line starts
TAIL_S = 1.2      # keep the instrumental this long after a line ends (reverb tail)
FADE_S = 0.75     # raised-cosine crossfade at every switch


def vocal_free_gaps(lines: Sequence, total_s: float, *, min_gap: float = MIN_GAP_S,
                    head: float = HEAD_S, tail: float = TAIL_S) -> list[tuple[float, float]]:
    """``[start_s, end_s)`` stretches without singing, from aligned ``lines``
    (objects with ``start_ms`` / ``end_ms`` and an optional ``anchor_ms``)."""
    spans = []
    for ln in lines:
        if ln.start_ms is None or ln.end_ms is None:
            continue
        start = int(ln.start_ms)
        if ln.anchor_ms is not None:
            start = min(start, int(ln.anchor_ms))
        spans.append((start / 1000.0, int(ln.end_ms) / 1000.0))
    spans.sort()
    spans.append((total_s, total_s))  # the outro after the last line
    gaps: list[tuple[float, float]] = []
    prev_end = 0.0
    for s, e in spans:
        if s - prev_end >= min_gap:
            a = prev_end + tail if prev_end > 0 else 0.0
            b = s - head if s < total_s else total_s
            if b > a:
                gaps.append((a, b))
        prev_end = max(prev_end, e)
    return gaps


def parse_timepoint(v) -> float:
    """Seconds from a number or a ``m:ss`` / ``h:mm:ss`` string (``.xx`` allowed)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        parts = v.strip().split(":")
        if 1 <= len(parts) <= 3:
            try:
                nums = [float(p) for p in parts]
            except ValueError:
                pass
            else:
                if all(n >= 0 for n in nums):
                    s = 0.0
                    for n in nums:
                        s = s * 60.0 + n
                    return s
    raise ValueError(f"无法解析时间点：{v!r}（用秒数或 m:ss）")


def normalize_ranges(ranges: Sequence, total_s: float) -> list[tuple[float, float]]:
    """User-given ``[(start, end), ...]`` (seconds or ``m:ss``): clamped to the song,
    sorted, overlapping/touching stretches merged, empty ones dropped."""
    spans = []
    for r in ranges:
        a, b = parse_timepoint(r[0]), parse_timepoint(r[1])
        a, b = max(0.0, min(a, total_s)), max(0.0, min(b, total_s))
        if b > a:
            spans.append((a, b))
    spans.sort()
    out: list[tuple[float, float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def splice_instrumental(original_path: Path | str, instrumental_path: Path | str,
                        out_path: Path | str, gaps: Sequence[tuple[float, float]],
                        *, fade: float = FADE_S, cancel=None) -> dict:
    """Original sound in ``gaps``, the separated instrumental elsewhere → WAV."""
    od, sr = load_audio(original_path, cancel=cancel)
    idata, _ = load_audio(instrumental_path, target_sr=sr, cancel=cancel)
    if od.shape[0] > 2 or idata.shape[0] > 2:
        od, idata = to_stereo(od), to_stereo(idata)
    if od.shape[0] != idata.shape[0]:  # mono ↔ stereo
        if od.shape[0] == 1:
            od = np.repeat(od, idata.shape[0], axis=0)
        elif idata.shape[0] == 1:
            idata = np.repeat(idata, od.shape[0], axis=0)
        else:
            idata = idata[: od.shape[0]]
    n = min(od.shape[1], idata.shape[1])
    od, idata = od[:, :n], idata[:, :n]
    g = np.zeros(n, dtype=np.float32)
    ramp_n = max(1, int(fade * sr))
    ramp = np.sin(np.linspace(0.0, np.pi / 2, ramp_n)).astype(np.float32)  # 0→1, equal-power with the complement
    for a, b in gaps:
        ia, ib = int(a * sr), min(int(b * sr), n)
        if ib <= ia:
            continue
        g[ia:ib] = 1.0
        if ia >= ramp_n:
            g[ia - ramp_n:ia] = ramp          # instrumental → original
        if ib + ramp_n <= n:
            g[ib:ib + ramp_n] = ramp[::-1]    # original → instrumental
    # equal-power crossfade (g² + (1-g²) = 1): no level dip halfway between the two mixes
    out = od * g + idata * np.sqrt(np.clip(1.0 - g * g, 0.0, 1.0))
    write_wav(out_path, out, sr, subtype="PCM_16")
    return {"path": str(out_path), "gaps": [(round(a, 3), round(b, 3)) for a, b in gaps],
            "sample_rate": sr, "num_samples": int(n)}


def fmt_gap(a: float, b: float) -> str:
    """``m:ss–m:ss`` for user-facing messages."""
    def t(s: float) -> str:
        return f"{int(s // 60)}:{int(s % 60):02d}"
    return f"{t(a)}–{t(b)}"
