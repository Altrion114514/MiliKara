"""Cross-platform native OS file/folder dialogs and Finder / Explorer helpers.

Arguments are passed through ``argv`` (macOS ``osascript``) or child environment variables
(Windows PowerShell ``-STA``), never interpolated into script text.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


class DialogUnavailableError(RuntimeError):
    """No GUI dialog backend succeeded on this system."""


def pick_directory(prompt: str = "选择文件夹", *, strict: bool = False) -> Optional[str]:
    """Open the OS native folder picker.

    Returns the chosen directory path, or ``None`` if the user cancelled (or when no dialog is
    available and ``strict=False``).  When ``strict=True``, raises :class:`DialogUnavailableError`
    if the dialog backend itself failed to launch.
    """
    if sys.platform == "darwin":
        script = (
            "on run argv\n"
            "  set promptText to item 1 of argv\n"
            '  tell application "System Events" to activate\n'
            "  return POSIX path of (choose folder with prompt promptText)\n"
            "end run"
        )
        res = subprocess.run(
            ["osascript", "-e", script, "--", prompt],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode == 0:
            picked = res.stdout.lstrip("\ufeff").strip()
            return picked.rstrip("/") or "/" if picked else None
        err = res.stderr or ""
        if "-128" in err or "User canceled" in err:
            return None
        if strict:
            raise DialogUnavailableError("无法打开系统文件夹选择窗口，请直接粘贴目录路径")
        return None

    if os.name == "nt":
        ps_exe = _powershell_exe()
        ps_script = (
            "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "Add-Type -AssemblyName System.Windows.Forms\n"
            "$owner = New-Object System.Windows.Forms.Form\n"
            "$owner.TopMost = $true\n"
            "$owner.ShowInTaskbar = $false\n"
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog\n"
            "$dlg.Description = $env:_MK_DLG_PROMPT\n"
            "$dlg.ShowNewFolderButton = $true\n"
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {\n"
            "  Write-Output $dlg.SelectedPath\n"
            "}\n"
            "$owner.Dispose()\n"
        )
        env = {**os.environ, "_MK_DLG_PROMPT": prompt}
        res = subprocess.run(
            [ps_exe, "-NoProfile", "-STA", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0:
            return res.stdout.lstrip("\ufeff").strip() or None
        if strict:
            raise DialogUnavailableError("无法打开系统文件夹选择窗口，请直接粘贴目录路径")
        return None

    for cmd in (
        ["zenity", "--file-selection", "--directory", f"--title={prompt}"],
        ["kdialog", "--getexistingdirectory", str(Path.home())],
    ):
        if shutil.which(cmd[0]):
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if res.returncode == 0:
                return res.stdout.lstrip("\ufeff").strip() or None
            if res.returncode == 1:
                return None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            return filedialog.askdirectory(parent=root, title=prompt) or None
        finally:
            root.destroy()
    except Exception:
        if strict:
            raise DialogUnavailableError("当前环境不支持系统弹窗选文件夹，请直接粘贴本地目录路径") from None
        return None


def pick_save_file(
    default_name: str,
    prompt: str = "保存导出文件",
    default_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Open the OS native Save-As file dialog.  Returns ``None`` if the user cancelled."""
    safe_name = Path(default_name).name or "export"
    initial_dir = default_dir if (default_dir and default_dir.is_dir()) else _default_downloads_dir()

    if sys.platform == "darwin":
        script = (
            "on run argv\n"
            "  set promptText to item 1 of argv\n"
            "  set defName to item 2 of argv\n"
            "  set defDir to POSIX file (item 3 of argv)\n"
            '  tell application "System Events" to activate\n'
            "  return POSIX path of (choose file name with prompt promptText default name defName default location defDir)\n"
            "end run"
        )
        res = subprocess.run(
            ["osascript", "-e", script, "--", prompt, safe_name, str(initial_dir)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode == 0:
            picked = res.stdout.lstrip("\ufeff").strip()
            return Path(picked) if picked else None
        err = res.stderr or ""
        if "-128" in err or "User canceled" in err:
            return None
        raise DialogUnavailableError("无法打开系统保存文件窗口")

    if os.name == "nt":
        ext = Path(safe_name).suffix.lower()
        filt = _windows_file_filter(ext)
        ps_exe = _powershell_exe()
        ps_script = (
            "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "Add-Type -AssemblyName System.Windows.Forms\n"
            "$owner = New-Object System.Windows.Forms.Form\n"
            "$owner.TopMost = $true\n"
            "$owner.ShowInTaskbar = $false\n"
            "$dlg = New-Object System.Windows.Forms.SaveFileDialog\n"
            "$dlg.Title = $env:_MK_DLG_PROMPT\n"
            "$dlg.FileName = $env:_MK_DLG_NAME\n"
            "$dlg.InitialDirectory = $env:_MK_DLG_DIR\n"
            "$dlg.Filter = $env:_MK_DLG_FILTER\n"
            "$dlg.OverwritePrompt = $true\n"
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {\n"
            "  Write-Output $dlg.FileName\n"
            "}\n"
            "$owner.Dispose()\n"
        )
        env = {
            **os.environ,
            "_MK_DLG_PROMPT": prompt,
            "_MK_DLG_NAME": safe_name,
            "_MK_DLG_DIR": str(initial_dir),
            "_MK_DLG_FILTER": filt,
        }
        res = subprocess.run(
            [ps_exe, "-NoProfile", "-STA", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0:
            picked = res.stdout.lstrip("\ufeff").strip()
            return Path(picked) if picked else None
        raise DialogUnavailableError("无法打开系统保存文件窗口")

    start = str(initial_dir / safe_name)
    for cmd in (
        ["zenity", "--file-selection", "--save", "--confirm-overwrite", f"--title={prompt}", f"--filename={start}"],
        ["kdialog", "--getsavefilename", start],
    ):
        if shutil.which(cmd[0]):
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if res.returncode == 0:
                picked = res.stdout.lstrip("\ufeff").strip()
                return Path(picked) if picked else None
            if res.returncode == 1:
                return None

    raise DialogUnavailableError("当前环境不支持系统保存文件窗口")


def open_directory(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    elif os.name == "nt":
        sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
        explorer_exe = str(Path(sys_root) / "explorer.exe")
        subprocess.Popen([explorer_exe, str(target)])
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(target)])
    else:
        raise DialogUnavailableError(f"无法自动打开文件夹，请手动前往：{target}")


def reveal_file(target: Path) -> None:
    """Highlight ``target`` in macOS Finder or Windows Explorer (falls back to its parent folder)."""
    target = Path(target).resolve()
    if not target.exists():
        if target.parent.is_dir():
            open_directory(target.parent)
            return
        raise DialogUnavailableError(f"文件不存在：{target}")
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    elif os.name == "nt":
        sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
        explorer_exe = str(Path(sys_root) / "explorer.exe")
        subprocess.Popen([explorer_exe, f"/select,{target}"])
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(target.parent)])
    else:
        raise DialogUnavailableError(f"无法自动打开所在文件夹：{target.parent}")


def _powershell_exe() -> str:
    sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
    cand = Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(cand) if cand.exists() else "powershell"


def _default_downloads_dir() -> Path:
    dl = Path.home() / "Downloads"
    return dl if dl.is_dir() else Path.home()


def _windows_file_filter(ext: str) -> str:
    labels = {
        ".mp4": "MP4 视频 (*.mp4)|*.mp4",
        ".wav": "WAV 音频 (*.wav)|*.wav",
        ".mp3": "MP3 音频 (*.mp3)|*.mp3",
        ".flac": "FLAC 音频 (*.flac)|*.flac",
        ".ass": "ASS 字幕 (*.ass)|*.ass",
        ".lrc": "LRC 歌词 (*.lrc)|*.lrc",
        ".json": "JSON 文件 (*.json)|*.json",
        ".csv": "CSV 表格 (*.csv)|*.csv",
        ".zip": "ZIP 压缩包 (*.zip)|*.zip",
    }
    head = labels.get(ext)
    return f"{head}|所有文件 (*.*)|*.*" if head else "所有文件 (*.*)|*.*"
