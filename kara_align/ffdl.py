"""Automatic download of a static ffmpeg for fresh local installs.

The binaries land in ``<KARA_ALIGN_HOME>/bin`` (ffmpeg + ffprobe only) and are
reused from then on; ``KARA_ALIGN_FFMPEG`` and PATH always win
(:func:`kara_align.audio.io.ffmpeg_path`).

Sources (all linked from https://ffmpeg.org/download.html):
Windows  BtbN's builds  https://github.com/BtbN/FFmpeg-Builds (GPL build with libass)
macOS    evermeet.cx    https://evermeet.cx/ffmpeg/ (built with libass)
Linux    johnvansickle  https://johnvansickle.com/ffmpeg/ (static, with libass)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

_UA = {"User-Agent": "milikara-ffmpeg-downloader"}
_TIMEOUT_S = 60

_lock = threading.Lock()


class FFmpegDownloadError(Exception):
    """The automatic ffmpeg download failed; the message is meant for the user."""


def bin_dir() -> Path:
    home = Path(os.environ.get("KARA_ALIGN_HOME") or Path.home() / ".kara_align")
    return home / "bin"


def _exe_name(tool: str) -> str:
    return tool + ".exe" if sys.platform.startswith("win") else tool


def cached_ffmpeg() -> Optional[str]:
    """The previously auto-downloaded ffmpeg, when both binaries are in place."""
    ff = bin_dir() / _exe_name("ffmpeg")
    probe = bin_dir() / _exe_name("ffprobe")
    return str(ff) if ff.is_file() and probe.is_file() else None


def ensure_ffmpeg(progress: Optional[Callable[[str], None]] = None) -> str:
    """A usable ffmpeg path: the system's when present, otherwise downloaded once.

    ``progress`` (optional) gets short Chinese status lines.  Raises
    :class:`FFmpegDownloadError` when no ffmpeg is available and the download fails.
    """
    exe = os.environ.get("KARA_ALIGN_FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    cached = cached_ffmpeg()
    if cached:
        return cached
    with _lock:
        cached = cached_ffmpeg()  # another thread may have finished while we waited
        if cached:
            return cached
        say = progress or (lambda _msg: None)
        say("正在自动下载 ffmpeg（仅第一次需要）…")
        try:
            _download(bin_dir(), say)
        except FFmpegDownloadError:
            raise
        except Exception as e:
            raise FFmpegDownloadError(f"自动下载 ffmpeg 失败：{e}；请手动安装 ffmpeg 或设置 KARA_ALIGN_FFMPEG") from None
        ff = bin_dir() / _exe_name("ffmpeg")
        try:
            r = subprocess.run([str(ff), "-hide_banner", "-version"], capture_output=True, timeout=_TIMEOUT_S)
        except OSError as e:
            raise FFmpegDownloadError(f"下载的 ffmpeg 无法运行：{e}；请手动安装 ffmpeg") from None
        if r.returncode != 0:
            raise FFmpegDownloadError("下载的 ffmpeg 无法运行；请手动安装 ffmpeg")
        say("ffmpeg 下载完成")
        return str(ff)


def _download(dest: Path, say: Callable[[str], None]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ffmpeg-dl-", dir=dest.parent) as tmp:
        tmp_path = Path(tmp)
        if sys.platform.startswith("win"):
            _download_windows(tmp_path, say)
        elif sys.platform == "darwin":
            _download_macos(tmp_path, say)
        elif sys.platform.startswith("linux"):
            _download_linux(tmp_path, say)
        else:
            raise FFmpegDownloadError(f"不支持在 {sys.platform} 上自动下载 ffmpeg；请手动安装")
        for tool in ("ffmpeg", "ffprobe"):
            name = _exe_name(tool)
            src = tmp_path / name
            if not src.is_file():
                raise FFmpegDownloadError(f"下载的包里没有 {name}")
            target = dest / name
            shutil.move(str(src), str(target))
            if not sys.platform.startswith("win"):
                target.chmod(0o755)


def _fetch_json(url: str, say: Callable[[str], None]):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r:
        return json.loads(r.read())


def _fetch_file(url: str, dest: Path, say: Callable[[str], None]) -> None:
    say(f"下载 {url}")
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def _extract_zip_member(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    with z.open(member) as fsrc, open(dest, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)


def _download_windows(tmp: Path, say: Callable[[str], None]) -> None:
    url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
    archive = tmp / "ffmpeg.zip"
    _fetch_file(url, archive, say)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            base = member.rsplit("/", 1)[-1]
            if base in ("ffmpeg.exe", "ffprobe.exe") and "/bin/" in member:
                _extract_zip_member(z, member, tmp / base)
    archive.unlink()


def _download_macos(tmp: Path, say: Callable[[str], None]) -> None:
    for tool in ("ffmpeg", "ffprobe"):
        info = _fetch_json(f"https://evermeet.cx/ffmpeg/info/{tool}/release", say)
        archive = tmp / f"{tool}.zip"
        _fetch_file(info["download"]["zip"]["url"], archive, say)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.rsplit("/", 1)[-1] == tool:
                    _extract_zip_member(z, member, tmp / tool)
                    break
        archive.unlink()


def _download_linux(tmp: Path, say: Callable[[str], None]) -> None:
    url = "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
    archive = tmp / "ffmpeg.tar.xz"
    _fetch_file(url, archive, say)
    with tarfile.open(archive, mode="r:xz") as t:
        for member in t.getmembers():
            base = member.name.rsplit("/", 1)[-1]
            if base in ("ffmpeg", "ffprobe") and member.isfile():
                fsrc = t.extractfile(member)
                if fsrc is None:
                    continue
                with fsrc, open(tmp / base, "wb") as fdst:
                    shutil.copyfileobj(fsrc, fdst)
    archive.unlink()
