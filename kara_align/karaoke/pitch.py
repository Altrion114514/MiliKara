"""ASS overlay for the optional pitch curve in burned karaoke videos."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ..models import KaraokePitch

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_PANEL_RGB = "#0B1220"
_LAYER_PANEL = 20
_LAYER_GRID = 20
_LAYER_GLOW = 21
_LAYER_CURVE = 22
_LAYER_PLAYHEAD = 23
_LAYER_NOTE = 24


def note_name(midi: int) -> str:
    return f"{_NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def _ass_time(ms: float) -> str:
    centiseconds = max(0, int(round(ms / 10.0)))
    seconds, cs = divmod(centiseconds, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def _dialogue(start_ms: float, end_ms: float, text: str, layer: int = 20) -> str:
    start = max(0, int(round(start_ms)))
    end = max(start + 10, int(round(end_ms)))
    return f"Dialogue: {layer},{_ass_time(start)},{_ass_time(end)},KMain,,0,0,0,,{text}"


def _bgr(rgb: str) -> str:
    rgb = rgb.lstrip("#")
    if len(rgb) == 3:
        rgb = "".join(c * 2 for c in rgb)
    return f"&H{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}&"


def _alpha(opacity: float) -> str:
    """Opacity % → ASS alpha override value (&HAA&; 00 = opaque, FF = transparent)."""
    value = int(round((100.0 - max(0.0, min(100.0, opacity))) * 255.0 / 100.0))
    return f"&H{value:02X}&"


def _num(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _rounded_rect(x: float, y: float, w: float, h: float, r: float) -> str:
    r = max(0.0, min(float(r), w / 2.0, h / 2.0))
    if r < 0.5:
        return (f"m {_num(x)} {_num(y)} l {_num(x + w)} {_num(y)} "
                f"{_num(x + w)} {_num(y + h)} {_num(x)} {_num(y + h)}")
    x2, y2 = x + w, y + h
    k = r * 0.5523
    return " ".join((
        f"m {_num(x + r)} {_num(y)}",
        f"l {_num(x2 - r)} {_num(y)}",
        f"b {_num(x2 - r + k)} {_num(y)} {_num(x2)} {_num(y + r - k)} {_num(x2)} {_num(y + r)}",
        f"l {_num(x2)} {_num(y2 - r)}",
        f"b {_num(x2)} {_num(y2 - r + k)} {_num(x2 - r + k)} {_num(y2)} {_num(x2 - r)} {_num(y2)}",
        f"l {_num(x + r)} {_num(y2)}",
        f"b {_num(x + r - k)} {_num(y2)} {_num(x)} {_num(y2 - r + k)} {_num(x)} {_num(y2 - r)}",
        f"l {_num(x)} {_num(y + r)}",
        f"b {_num(x)} {_num(y + r - k)} {_num(x + r - k)} {_num(y)} {_num(x + r)} {_num(y)}",
    ))


def _box_geometry(style: KaraokePitch, width: int, height: int) -> tuple[int, int, int, int]:
    w_pct = style.box_w_pct if style.box_w_pct is not None else 92.0
    box_w = max(60.0, min(float(width), width * float(w_pct) / 100.0))
    if style.box_h_pct is not None:
        box_h = height * float(style.box_h_pct) / 100.0
    else:
        box_h = height * 0.20 * float(style.height_pct) / 100.0
    box_h = max(44.0, min(height * 0.65, box_h))
    margin_x = max(12.0, width * 0.04)
    if style.box_x_pct is not None:
        x = width * float(style.box_x_pct) / 100.0
    elif style.position_x == "center":
        x = (width - box_w) / 2.0
    elif style.position_x == "right":
        x = width - margin_x - box_w
    else:
        x = margin_x
    x = max(0.0, min(width - box_w, x))
    if style.box_y_pct is not None:
        y = height * float(style.box_y_pct) / 100.0
    else:
        margin = max(12.0, height * 0.035)
        if style.position == "center":
            y = (height - box_h) / 2.0
        elif style.position == "top":
            y = margin
        else:
            y = height - margin - box_h
    y = max(0.0, min(height - box_h, y))
    iw, ih = max(40, int(round(box_w))), max(32, int(round(box_h)))
    ix = max(0, min(width - iw, int(round(x))))
    iy = max(0, min(height - ih, int(round(y))))
    return ix, iy, iw, ih


def _clean_segments(times: np.ndarray, frequencies: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Voiced runs as smoothed MIDI contours: a 3-frame median drops one-frame octave spikes,
    and detector dropouts shorter than ~3 frames are bridged so the curve stays continuous."""
    midi = 69.0 + 12.0 * np.log2(np.maximum(frequencies, 1e-9) / 440.0)
    voiced = frequencies > 0
    raw: list[tuple[np.ndarray, np.ndarray]] = []
    i, n = 0, len(frequencies)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        end = i + 1
        while end < n and voiced[end]:
            end += 1
        t = np.asarray(times[i:end], dtype=np.float64)
        m = np.asarray(midi[i:end], dtype=np.float64)
        if len(m) >= 3:
            padded = np.pad(m, 1, mode="edge")
            m = np.median(np.lib.stride_tricks.sliding_window_view(padded, 3), axis=1)
            smoothed = m.copy()
            smoothed[1:-1] = 0.2 * m[:-2] + 0.6 * m[1:-1] + 0.2 * m[2:]
            m = smoothed
        raw.append((t, m))
        i = end
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 20.0
    max_gap = max(80.0, hop * 8.0)  # short detector dropouts inside sung syllables
    merged: list[tuple[np.ndarray, np.ndarray]] = []
    for t, m in raw:
        if merged and float(t[0] - merged[-1][0][-1]) <= max_gap:
            prev_t, prev_m = merged[-1]
            mid_t = times[(times > prev_t[-1]) & (times < t[0])]
            if len(mid_t):
                mid_m = np.interp(mid_t, [prev_t[-1], t[0]], [prev_m[-1], m[0]])
                prev_t = np.concatenate([prev_t, np.asarray(mid_t, dtype=np.float64), t])
                prev_m = np.concatenate([prev_m, np.asarray(mid_m, dtype=np.float64), m])
            else:
                prev_t = np.concatenate([prev_t, t])
                prev_m = np.concatenate([prev_m, m])
            merged[-1] = (prev_t, prev_m)
        else:
            merged.append((t, m))
    return [(t, m) for t, m in merged if len(t) >= 2]


def _range_bounds(midi_values: np.ndarray) -> tuple[int, int]:
    low = max(24, int(math.floor((float(np.percentile(midi_values, 2)) - 3) / 12) * 12))
    high = min(108, int(math.ceil((float(np.percentile(midi_values, 98)) + 3) / 12) * 12))
    if high - low < 24:
        middle = (low + high) / 2
        low = max(24, int(math.floor((middle - 12) / 12) * 12))
        high = min(108, low + 24)
    if high <= low:
        low, high = 48, 72
    return low, high


def _line_windows(lines: Optional[Sequence[tuple[float, float]]], duration: float) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for item in lines or ():
        try:
            start, end = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue
        start = max(0.0, min(duration, start))
        end = max(start, min(duration, end))
        if end > start:
            points.append((start, end))
    points.sort()
    windows: list[tuple[float, float]] = []
    for i, (start, end) in enumerate(points):
        prev_end = points[i - 1][1] if i > 0 else 0.0
        next_start = points[i + 1][0] if i + 1 < len(points) else duration
        pad = min(450.0, max(160.0, (end - start) * 0.15))
        before = min(pad, max(0.0, (start - prev_end) * 0.45))
        after = min(pad, max(0.0, (next_start - end) * 0.45))
        window_start = max(0.0, start - before)
        window_end = min(duration, end + after)
        if windows and window_start < windows[-1][1]:
            window_start = windows[-1][1]
        if window_end - window_start >= 40.0:
            windows.append((window_start, window_end))
    return windows


def append_pitch_overlay(ass_text: str, times_ms: np.ndarray, frequencies_hz: np.ndarray, *,
                         size: tuple[int, int], duration_ms: int, offset_ms: float = 0.0,
                         source_label: str = "",
                         style: Optional[KaraokePitch] = None,
                         lines: Optional[Sequence[tuple[float, float]]] = None) -> str:
    """Add a translucent rounded pitch panel with a curve, moving playhead, and live note name.

    ``mode`` picks what the curve shows: the current lyric line (``lines`` gives their audio
    times), a window flowing past a fixed playhead, or the whole song.  ``source_label`` is
    accepted for older callers and is no longer drawn.
    """
    events_marker = "\n[Events]\n"
    if events_marker not in ass_text:
        raise ValueError("ASS 字幕缺少 [Events] 区域")

    style = style or KaraokePitch()
    width, height = size
    duration = max(1, int(duration_ms))
    times = np.asarray(times_ms, dtype=np.float64)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if times.shape != frequencies.shape:
        raise ValueError("音高时间和频率数组长度不一致")
    if not len(times):
        return ass_text

    segments = _clean_segments(times, frequencies)
    if not segments:
        return ass_text
    hop_ms = float(np.median(np.diff(times))) if len(times) > 1 else 20.0
    hop_ms = max(1.0, hop_ms)

    low, high = _range_bounds(np.concatenate([m for _, m in segments]))

    # note labels for the stable (>=100 ms) rounded notes in the smoothed contour
    notes: list[tuple[float, float, int]] = []
    for seg_t, seg_m in segments:
        rounded = np.rint(seg_m).astype(int)
        i = 0
        while i < len(rounded):
            end = i + 1
            while end < len(rounded) and rounded[end] == rounded[i]:
                end += 1
            note_start = float(seg_t[i])
            note_end = float(seg_t[end - 1]) + hop_ms
            if note_end - note_start >= 100.0:
                notes.append((note_start, note_end, int(rounded[i])))
            i = end

    x, y, w, h = _box_geometry(style, width, height)
    scale = max(0.5, style.note_size_pct / 100.0)
    pad_x = max(3.0, w * 0.014)
    pad_y = max(3.0, h * 0.07)
    note_fs = max(8, int(round(h * 0.23 * scale)))
    note_fs = min(note_fs, max(8, int((h - 2.0 * pad_y) * 0.45)))
    header_h = min(int(round(note_fs * 1.25)), max(0, int(h - 2.0 * pad_y - 12.0)))
    graph_left = x + pad_x
    graph_right = x + w - pad_x
    graph_top = y + pad_y + header_h
    graph_bottom = y + h - pad_y
    if graph_bottom - graph_top < 8.0:
        graph_bottom = graph_top + 8.0
    graph_w = max(1.0, graph_right - graph_left)
    graph_h = max(1.0, graph_bottom - graph_top)
    grid_fs = max(7, int(round(h * 0.085)))
    radius = max(3.0, min(h * 0.18, 28.0))

    def y_for(midi: float | np.ndarray) -> float | np.ndarray:
        ratio = np.clip((np.asarray(midi, dtype=np.float64) - low) / max(1, high - low), 0.0, 1.0)
        return graph_bottom - ratio * graph_h

    clip_start = max(0.0, float(offset_ms))
    clip_end = max(clip_start + 10.0, float(offset_ms) + duration)
    graph_clip = (f"\\clip({int(round(graph_left))},{int(round(graph_top))},"
                  f"{int(round(graph_right))},{int(round(graph_bottom))})")
    box_clip = f"\\clip({x},{y},{x + w},{y + h})"
    curve_rgb = _bgr(style.curve_color)
    curve_w = max(1.0, float(style.curve_width) * width / 1920.0)
    glow_w = curve_w * 2.6 + max(1.0, height / 1080.0 * 2.0)
    grid_w = max(1, int(round(height / 1080.0)))
    play_w = max(2.0, height / 1080.0 * 3.0)

    dialogs: list[str] = []

    def add_box_chrome(start_tl: float, end_tl: float) -> None:
        if end_tl <= start_tl:
            return
        if style.opacity > 0:
            shadow_y = y + max(2.0, h * 0.018)
            dialogs.append(_dialogue(
                start_tl, end_tl,
                f"{{\\an7\\pos(0,0)\\p1\\bord0\\shad0\\1c&H000000&\\1a{_alpha(58)}}}"
                f"{_rounded_rect(x, shadow_y, w, h, radius)}{{\\p0}}", _LAYER_PANEL))
        border_px = max(1, int(round(height / 1080.0 * 1.5)))
        border_opacity = min(32.0, max(0.0, style.opacity * 0.35))
        dialogs.append(_dialogue(
            start_tl, end_tl,
            f"{{\\an7\\pos(0,0)\\p1\\bord{border_px}\\shad0"
            f"\\1c{_bgr(_PANEL_RGB)}\\1a{_alpha(style.opacity)}"
            f"\\3c&HFFFFFF&\\3a{_alpha(border_opacity)}}}"
            f"{_rounded_rect(x, y, w, h, radius)}{{\\p0}}", _LAYER_PANEL))

        grid_alpha = _alpha(18)
        grid_lines = []
        separator_y = int(round(graph_top - max(2.0, pad_y * 0.25)))
        grid_lines.append(f"m {int(round(graph_left))} {separator_y} "
                          f"l {int(round(graph_right))} {separator_y}")
        if style.show_grid:
            for midi in range(((low + 11) // 12) * 12, high + 1, 12):
                if midi < low or midi > high:
                    continue
                yy = int(round(float(y_for(midi))))
                grid_lines.append(f"m {int(round(graph_left))} {yy} "
                                  f"l {int(round(graph_right))} {yy}")
                label_y = min(int(round(graph_bottom - grid_fs)),
                              max(int(round(graph_top)), yy + 2))
                dialogs.append(_dialogue(
                    start_tl, end_tl,
                    f"{{\\an7\\pos({int(round(graph_left)) + 4},{label_y})\\fnArial\\fs{grid_fs}"
                    f"\\bord0\\shad0\\1c&HFFFFFF&\\1a{_alpha(55)}\\3c&HFFFFFF&\\3a{_alpha(55)}}}"
                    f"C{midi // 12 - 1}", _LAYER_GRID))
        if grid_lines:
            dialogs.append(_dialogue(
                start_tl, end_tl,
                f"{{\\an7\\pos(0,0)\\p1\\bord{grid_w}\\shad0"
                f"\\1c&HFFFFFF&\\1a{grid_alpha}\\3c&HFFFFFF&\\3a{grid_alpha}}}"
                + " ".join(grid_lines) + "{\\p0}", _LAYER_GRID))

    def curve_drawing(t0: float, t1: float, x_fn, sample_ms: float) -> str:
        parts: list[str] = []
        step = max(1, int(round(sample_ms / hop_ms)))
        for seg_t, seg_m in segments:
            if seg_t[-1] < t0 or seg_t[0] > t1:
                continue
            lo = int(np.searchsorted(seg_t, t0, side="left"))
            hi = int(np.searchsorted(seg_t, t1, side="right"))
            if hi - lo < 1:
                continue
            lo = max(0, lo - 1)
            hi = min(len(seg_t), hi + 1)
            if hi - lo < 2:
                continue
            indices = list(range(lo, hi, step))
            if indices[-1] != hi - 1:
                indices.append(hi - 1)
            if len(indices) < 2:
                continue
            tt = seg_t[indices]
            ys = y_for(seg_m[indices])
            xs = x_fn(tt)
            points = [f"{int(round(float(xx)))} {int(round(float(yy)))}" for xx, yy in zip(xs, ys)]
            parts.append("m " + points[0] + " l " + " ".join(points[1:]))
        return " ".join(parts)

    def add_curve(start_tl: float, end_tl: float, drawing: str, *,
                  move: Optional[tuple[float, float, float, float]] = None) -> None:
        if not drawing or end_tl <= start_tl:
            return
        if move is not None:
            position = f"\\move({_num(move[0])},{_num(move[1])},{_num(move[2])},{_num(move[3])})"
        else:
            position = "\\pos(0,0)"
        blur = max(1, int(round(height / 1080.0 * 3.0)))
        dialogs.append(_dialogue(
            start_tl, end_tl,
            f"{{\\an7{position}{graph_clip}\\p1\\bord{_num(glow_w)}\\shad0\\be{blur}"
            f"\\1c{curve_rgb}\\1a{_alpha(32)}\\3c{curve_rgb}\\3a{_alpha(32)}}}"
            + drawing + "{\\p0}", _LAYER_GLOW))
        dialogs.append(_dialogue(
            start_tl, end_tl,
            f"{{\\an7{position}{graph_clip}\\p1\\bord{_num(curve_w)}\\shad0"
            f"\\1c{curve_rgb}\\1a&H00&\\3c{curve_rgb}\\3a&H00&}}"
            + drawing + "{\\p0}", _LAYER_CURVE))

    def add_playhead(start_tl: float, end_tl: float, x_from: float, x_to: float) -> None:
        if end_tl <= start_tl:
            return
        half = play_w / 2.0
        shape = (f"m {_num(-half)} 0 l {_num(half)} 0 "
                 f"{_num(half)} {_num(graph_h)} {_num(-half)} {_num(graph_h)}")
        if abs(x_to - x_from) > 0.01:
            duration_cs = max(1, int(round(end_tl - start_tl)))
            position = (f"\\move({_num(x_from)},{_num(graph_top)},"
                        f"{_num(x_to)},{_num(graph_top)},0,{duration_cs})")
        else:
            position = f"\\pos({_num(x_from)},{_num(graph_top)})"
        dialogs.append(_dialogue(
            start_tl, end_tl,
            f"{{\\an7{position}{graph_clip}\\p1\\bord0\\shad0\\be4"
            f"\\1c&HFFFFFF&\\1a{_alpha(76)}}}"
            f"m {_num(-play_w * 2)} 0 l {_num(play_w * 2)} 0 "
            f"{_num(play_w * 2)} {_num(graph_h)} {_num(-play_w * 2)} {_num(graph_h)}{{\\p0}}",
            _LAYER_PLAYHEAD))
        dialogs.append(_dialogue(
            start_tl, end_tl,
            f"{{\\an7{position}{graph_clip}\\p1\\bord0\\shad0"
            f"\\1c&HFFFFFF&\\1a{_alpha(88)}}}" + shape + "{\\p0}", _LAYER_PLAYHEAD))

    def add_note_events(range_start: float, range_end: float) -> None:
        if range_end <= range_start:
            return
        note_bord = max(1, int(round(height / 1080.0 * 2.0)))
        nx = int(round(x + pad_x + max(1.0, note_fs * 0.08)))
        ny = int(round(y + pad_y + max(0.0, (header_h - note_fs * 1.12) / 2.0)))
        for note_start, note_end, midi in notes:
            start_tl = max(range_start, note_start + offset_ms)
            end_tl = min(range_end, note_end + offset_ms)
            if end_tl - start_tl < 20.0:
                continue
            frequency = 440.0 * 2.0 ** ((midi - 69) / 12.0)
            label = note_name(midi) + (f" · ~{int(round(frequency))} Hz" if style.show_hz else "")
            dialogs.append(_dialogue(
                start_tl, end_tl,
                f"{{\\an7\\pos({nx},{ny}){box_clip}\\fnArial\\fs{note_fs}\\b1"
                f"\\bord{note_bord}\\shad0\\1c{_bgr(style.note_color)}\\1a&H00&"
                f"\\3c&H000000&\\3a{_alpha(50)}}}{label}", _LAYER_NOTE))

    mode = style.mode if style.mode in ("line", "scroll", "full") else "line"
    line_windows = _line_windows(lines, float(duration))
    if mode == "line" and not line_windows:
        mode = "full"

    if mode == "scroll":
        window = max(2000.0, float(style.window_ms))
        lead = 0.30
        scale_x = graph_w / window
        play_x = graph_left + lead * graph_w
        refresh = max(500.0, min(2000.0, window / 2.0))
        add_box_chrome(clip_start, clip_end)
        audio_clip_start = clip_start - offset_ms
        audio_clip_end = clip_end - offset_ms
        k = math.floor(audio_clip_start / refresh)
        while k * refresh < audio_clip_end:
            chunk_start = k * refresh
            chunk_end = (k + 1) * refresh
            start_tl = max(clip_start, chunk_start + offset_ms)
            end_tl = min(clip_end, chunk_end + offset_ms)
            if end_tl > start_tl:
                audio_at_start = start_tl - offset_ms
                tau0 = audio_at_start - lead * window
                tau1 = audio_at_start + (1.0 - lead) * window + (end_tl - start_tl)
                drawing = curve_drawing(
                    tau0, tau1, lambda tt, base=tau0: graph_left + (tt - base) * scale_x, 20.0)
                dx = -(end_tl - start_tl) * scale_x
                add_curve(start_tl, end_tl, drawing, move=(0.0, 0.0, dx, 0.0))
            k += 1
        add_playhead(clip_start, clip_end, play_x, play_x)
        add_note_events(clip_start, clip_end)
    elif mode == "full":
        add_box_chrome(clip_start, clip_end)
        x_full = lambda tt: graph_left + np.clip(tt / float(duration), 0.0, 1.0) * graph_w
        full_sample = max(40.0, float(duration) / graph_w * 0.75)
        drawing = curve_drawing(0.0, float(duration), x_full, full_sample)
        add_curve(clip_start, clip_end, drawing)
        t_from = max(0.0, min(float(duration), clip_start - offset_ms))
        t_to = max(0.0, min(float(duration), clip_end - offset_ms))
        add_playhead(clip_start, clip_end,
                     float(x_full(np.asarray([t_from]))[0]),
                     float(x_full(np.asarray([t_to]))[0]))
        add_note_events(clip_start, clip_end)
    else:
        for window_start, window_end in line_windows:
            event_start = max(clip_start, window_start + offset_ms)
            event_end = min(clip_end, window_end + offset_ms)
            if event_end - event_start <= 5.0:
                continue
            add_box_chrome(event_start, event_end)
            span = max(1e-6, window_end - window_start)
            x_window = lambda tt, ws=window_start, sp=span: graph_left + (tt - ws) / sp * graph_w
            drawing = curve_drawing(window_start, window_end, x_window, 20.0)
            add_curve(event_start, event_end, drawing)
            t_from = max(window_start, min(window_end, event_start - offset_ms))
            t_to = max(window_start, min(window_end, event_end - offset_ms))
            add_playhead(event_start, event_end,
                         graph_left + (t_from - window_start) / span * graph_w,
                         graph_left + (t_to - window_start) / span * graph_w)
            add_note_events(event_start, event_end)

    if not dialogs:
        return ass_text
    header, events = ass_text.rsplit(events_marker, 1)
    return header + events_marker + events.rstrip("\n") + "\n" + "\n".join(dialogs) + "\n"
