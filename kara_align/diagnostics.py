"""Diagnostics: a log file, a run log, and a report a user can copy into a bug report.

The log (``<home>/logs/milikara.log``, rotated: a few MB at most) gets failed tasks and jobs with
their traceback and the server's own errors.  ``report()`` says what the program runs on (version,
system, Python, torch / CUDA / MPS, ffmpeg and libass, the relevant settings — never an API key), a
failure's details when asked for one, and the end of the log.

``install_console_capture()`` mirrors stdout / stderr into :data:`console` while ``milikara serve``
runs: the web UI's “Log → 终端日志” panel shows the same text the terminal shows (warnings,
tracebacks, and one line per job start / stage / end).
"""

import logging
import logging.handlers
import os
import platform
import re
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Optional, Tuple

from . import __version__

log = logging.getLogger("kara_align")
LOG_NAME = "milikara.log"
_configured: Optional[Path] = None


def log_path() -> Path:
    from .project import store

    p = store.home_dir() / "logs" / LOG_NAME
    bundled_root = store._bundled_models_root_raw()
    if bundled_root is not None and (store.is_bundled_models_path(p) or store._paths_overlap(p, bundled_root)):
        p = store._safe_fallback_home(bundled_root) / "logs" / LOG_NAME
    return p


def setup_logging() -> Optional[Path]:
    """Log to the file (once per process); the console keeps showing only warnings."""
    global _configured
    if _configured is not None:
        return _configured
    from .project import store

    path = log_path()
    try:
        store.assert_not_bundled_write_target(path, what="日志文件")
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except (OSError, RuntimeError):
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in ("kara_align", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.addHandler(handler)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)
    log.propagate = False
    log.info("MiliKara %s started (Python %s, %s)", __version__, platform.python_version(), platform.platform())
    _configured = path
    return path


def failure(what: str, error: str, detail: Optional[str]) -> None:
    """A failed task / job, with its traceback, into the log."""
    log.error("%s failed: %s\n%s", what, error, (detail or "").rstrip())


# ---------------------------------------------------------------------------
# Console log: what the terminal running ``milikara serve`` shows
# ---------------------------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_BREAK = re.compile(r"\r\n|\r|\n")

LOG_LINES = 4000  # the ring keeps the last lines; a browser reads them in pages
MAX_LINE_CHARS = 4000


class ConsoleLog:
    """The last lines the process wrote to stdout / stderr, numbered so a reader can poll.

    ``tail`` returns only lines after ``since``; ``missed`` says some lines between the
    reader's position and the oldest kept line are gone (ring overflow or a server
    restart), so the panel can mark the gap instead of pretending to be complete.
    """

    def __init__(self, limit: int = LOG_LINES) -> None:
        self._lines: Deque[Tuple[int, str]] = deque(maxlen=limit)
        self._partial = {"out": "", "err": ""}
        self._seq = 0
        self._lock = threading.Lock()

    def write(self, stream: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            parts = _BREAK.split(self._partial[stream] + text)
            self._partial[stream] = parts.pop()  # no line break yet
            for part in parts:
                self._seq += 1
                # a runaway one-line dump must not fill the browser's panel (or the ring)
                self._lines.append((self._seq, _ANSI.sub("", part).rstrip()[:MAX_LINE_CHARS]))

    def tail(self, since: Optional[int] = None, limit: int = 400) -> dict:
        """Lines after ``since``; without ``since`` the newest ``limit`` lines.

        A ``since`` beyond the newest number means the server restarted and numbering
        started over: the caller gets the newest lines and ``missed`` set.
        """
        with self._lock:
            restarted = since is not None and since > self._seq
            if restarted:
                since = None
            if since is None:
                lines = list(self._lines)[-limit:]
                missed = restarted or len(self._lines) > limit
            else:
                lines = [(n, t) for n, t in self._lines if n > since][:limit]
                missed = bool(lines) and lines[0][0] > since + 1
            return {
                "lines": [{"n": n, "text": t} for n, t in lines],
                "next": lines[-1][0] if lines else (self._seq if since is None else since),
                "earliest": self._lines[0][0] if self._lines else 0,
                "missed": missed,
            }


console = ConsoleLog()
_captured = False


class _Tee:
    """A stdout / stderr stand-in that copies text into :data:`console`, then writes it on."""

    def __init__(self, stream, which: str) -> None:
        self._stream = stream
        self._which = which

    def write(self, text):
        try:
            console.write(self._which, text)
        except Exception:  # the capture must never break the program
            pass
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return False  # no ANSI colours: the same text is shown in a web panel

    def fileno(self):
        return self._stream.fileno()

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8") or "utf-8"

    @property
    def errors(self):
        return getattr(self._stream, "errors", "replace")

    @property
    def buffer(self):
        return getattr(self._stream, "buffer", None)

    @property
    def closed(self) -> bool:
        return getattr(self._stream, "closed", False)


def install_console_capture() -> None:
    """Mirror stdout / stderr into :data:`console` (once); the terminal output stays unchanged.

    Called by ``milikara serve`` before uvicorn's config is built, so its stream handlers
    point at the mirror too: warnings and the tracebacks of failed requests get captured.
    """
    global _captured
    if _captured:
        return
    sys.stdout = _Tee(sys.stdout, "out")
    sys.stderr = _Tee(sys.stderr, "err")
    _captured = True


def console_line(text: str) -> None:
    """One timestamped line (a job's start / progress / end) for the run log and the terminal.

    Written to the ring and the real terminal directly: no duplicate line comes from the
    mirror when it is installed.
    """
    line = f"{datetime.now():%H:%M:%S} {text}"
    console.write("err", line + "\n")
    print(line, file=_unwrap(sys.stderr), flush=True)


def _unwrap(stream):
    """The stream behind our own mirrors (never unwraps anything else)."""
    while isinstance(stream, _Tee):
        stream = stream._stream
    return stream


def _tail(path: Path, lines: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64_000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _torch() -> str:
    # A HIP launch failure can poison the current process even when Python
    # caught the first exception.  Diagnostics must not probe the driver again
    # in that process: some HIP queries themselves execute runtime work or can
    # turn a report request into a second native fault.  The recovery state is
    # process-local, so reading it is both sufficient and safe.
    try:
        from .align.backends.rocm_recovery import (
            rocm_failure_state,
            rocm_process_requires_recovery,
        )

        if rocm_process_requires_recovery():
            state = rocm_failure_state()
            device = getattr(state, "device", None) or "未知设备"
            return f"ROCm（本进程已隔离；{device} 故障后跳过显卡查询）"
    except Exception as exc:
        try:
            from . import gpu as gpu_runtime
        except Exception:
            gpu_runtime = None
        if gpu_runtime is not None and gpu_runtime._is_managed_worker_failure(exc):
            raise
        # Diagnostics must remain best-effort even when the recovery helper is
        # unavailable (for example in an isolated installation).
    try:
        from . import gpu
    except Exception:
        return "未安装"

    # The initial breaker read above is a cheap fast path.  The actual import
    # and all queries run under the same parent-ROCm execution lock as gpu.py,
    # with a second breaker check inside that lock.  A first strong HIP fault
    # is registered here and raised as the typed selection failure; it must
    # never become the generic "检测显卡出错" text while the PID stays usable.
    try:
        ambient = sys.exc_info()[1]
        with gpu._rocm_parent_query_guard():
            try:
                import torch
            except Exception as exc:
                if gpu._is_managed_worker_failure(exc):
                    raise
                if gpu._has_rocm_diagnostic_identity(exc):
                    gpu._stop_for_parent_rocm_failure(
                        exc, stage="torch_import", device="", ambient_exc=ambient,
                    )
                if isinstance(exc, ImportError):
                    return "未安装"
                return f"导入失败（{type(exc).__name__}: {exc}）"
        rocm = gpu.is_rocm(torch)
        parts = [torch.__version__]
        available = False
        try:
            if rocm:
                with gpu._rocm_parent_query_guard():
                    ambient = sys.exc_info()[1]
                    try:
                        available = bool(torch.cuda.is_available())
                    except Exception as exc:
                        if gpu._is_managed_worker_failure(exc):
                            raise
                        gpu._stop_for_parent_rocm_failure(
                            exc, stage="availability", device="", ambient_exc=ambient,
                        )
                        raise
            else:
                available = bool(torch.cuda.is_available())
            if available:
                # describe() acquires _rocm_parent_query_guard() internally for
                # candidate collection/device naming while releasing it across
                # child _card_runs() probes.
                parts.append(gpu.describe(torch))
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                parts.append("MPS")
            else:
                parts.append("CPU")
        except gpu.GpuDeviceSelectionFailure:
            raise
        except Exception as exc:
            if gpu._is_managed_worker_failure(exc):
                raise
            if rocm:
                gpu._stop_for_parent_rocm_failure(
                    exc, stage="availability", device="", ambient_exc=ambient,
                )
            parts.append(f"（检测显卡出错：{exc}）")
        return " · ".join(parts)
    except gpu.GpuDeviceSelectionFailure as exc:
        if getattr(exc, "stage", None) == "process_breaker":
            device = "未知设备"
            try:
                from .align.backends.rocm_recovery import rocm_failure_state

                state = rocm_failure_state()
                device = getattr(state, "device", None) or "未知设备"
            except Exception:
                pass
            return f"ROCm（本进程已隔离；{device} 故障后跳过显卡查询）"
        raise


def _ffmpeg() -> str:
    try:
        from .audio.io import ffmpeg_path

        exe = ffmpeg_path()
        out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, timeout=20,
                             encoding="utf-8", errors="replace").stdout
        first = out.splitlines()[0] if out else "?"
        filters = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20,
                                 encoding="utf-8", errors="replace").stdout
        libass = "有 libass" if " subtitles " in filters else "没有 libass（不能生成字幕视频）"
        return f"{first} · {libass} · {exe}"
    except Exception as e:
        return f"找不到或无法运行（{e}）"


def _encoder() -> str:
    try:
        from .karaoke.render import prefer_hardware, video_encoder

        return f"{video_encoder('standard', hardware=prefer_hardware(True))[1]}（烧录进视频时）"
    except Exception as e:
        return f"?（{e}）"


def _safe_torch_summary() -> str:
    try:
        return _torch()
    except Exception as exc:
        try:
            from . import gpu

            if isinstance(exc, gpu.GpuDeviceSelectionFailure):
                return f"ROCm（本进程已隔离；首次诊断探测遇到强 GPU 故障：{exc}）"
            if gpu._is_managed_worker_failure(exc):
                return f"GPU 诊断受阻（受管子进程异常：{exc}）"
        except Exception:
            pass
        return f"检测失败（{type(exc).__name__}: {exc}）"


def report(task: Optional[dict] = None, job: Optional[dict] = None) -> str:
    from . import settings as app_settings
    from . import updates

    lines = [
        "MiliKara 诊断信息",
        f"版本：{__version__}（{'离线版' if updates.portable_root() else '源码安装'}）",
        f"系统：{platform.platform()} · {platform.machine()}",
        f"Python：{platform.python_version()} · {sys.executable}",
        f"torch：{_safe_torch_summary()}",
        *([f"当前环境：{os.environ['MILIKARA_PACKAGE']}（任务设备以推理回执为准）"] if os.getenv("MILIKARA_PACKAGE") else []),
        f"ffmpeg：{_ffmpeg()}",
        f"视频编码：{_encoder()}",
        "详细作业：仅运行期内存保留（完成后约 1 小时内可查，服务重启不恢复历史）",
    ]
    try:
        s = app_settings.load()
        ai = f"开 · {s.ai.provider}" if s.ai.enabled else "关"
        lines.append(f"设置：AI 注音 {ai} · 人声分离 {'开' if s.simple.separate else '关'}（{s.simple.separation_preset}，"
                     f"{s.simple.separation_device}）· 校准 {s.simple.calibration}")
    except Exception as e:
        lines.append(f"设置：读取失败（{e}）")
    for name, item in (("任务", task), ("操作", job)):
        if item:
            lines += ["", f"失败的{name}：{item.get('kind') or item.get('name') or ''} {item.get('id', '')}".rstrip(),
                      f"错误：{item.get('error') or ''}"]
            if item.get("stages"):
                lines.append("步骤：" + " · ".join(f"{st.get('label') or st.get('key')} {st.get('status')}"
                                                 for st in item["stages"]))
            if item.get("detail"):
                lines += ["详细：", item["detail"].rstrip()]
    tail = _tail(log_path(), 60)
    if tail:
        lines += ["", f"日志（{log_path()} 的最后部分）：", tail]
    text = "\n".join(lines) + "\n"
    home = str(Path.home())
    return text.replace(home, "~") if len(home) > 3 else text  # (the user name stays private when shared)
