"""In-app ~1 MB incremental overlay update for installed desktop builds (.dmg / Setup.exe).

Installed desktop bundles keep their base Python runtime and default models read-only inside
``MiliKara.app`` (macOS) or the installation folder (Windows), so code signatures stay valid and
dragging a newer ``.app`` over ``/Applications/MiliKara.app`` never deletes user data.

When a new release changes only MiliKara's own program (the ``kara_align`` wheel + built WebUI
static assets, ~1 MB), this module downloads and verifies ``MiliKara-<version>-app.zip`` from the
release's ``manifest.json``, checks that all ``Requires-Dist`` dependencies are already present in
the bundled Python, smoke-checks ``import kara_align.web.server`` in a subprocess, and activates
the extracted package under ``<KARA_ALIGN_HOME>/app-overlay/current/site-packages``.

On the next restart (exit code 42 triggers an instant hot-restart by the native desktop host),
the desktop launcher prepends that overlay to ``PYTHONPATH`` whenever ``overlay.version >
bundled.version``.  Installing a newer ``.dmg`` or ``Setup.exe`` whose bundled version is ``>=``
the overlay version automatically supersedes the overlay.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Literal, Optional

from . import __version__
from .project import store

REPO = "BilyHurington/MiliKara"
DEFAULT_RELEASES = f"https://github.com/{REPO}/releases"
RESTART_EXIT_CODE = 42
InstallMode = Literal["installed", "portable", "source"]


class DesktopUpdateError(RuntimeError):
    """Readable failure during an in-app update."""

    def __init__(self, message: str, *, requires_full_installer: bool = False, url: Optional[str] = None):
        super().__init__(message)
        self.requires_full_installer = requires_full_installer
        self.url = url or f"{base_url()}/latest"


def vkey(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", (v or "").split("+")[0])[:4]) or (0,)


def base_url() -> str:
    return os.environ.get("MILIKARA_UPDATE_BASE", "").rstrip("/") or DEFAULT_RELEASES


def bundled_root(executable: Optional[str] = None) -> Optional[Path]:
    """Runtime root containing ``python/`` and ``version.json`` (both installed and portable builds)."""
    env_root = os.environ.get("MILIKARA_RUNTIME_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser()
        if p.is_dir():
            return p
    exe = Path(executable or sys.executable)
    for root in (exe.parent.parent, exe.parent.parent.parent):
        if exe.parent.name in ("python", "bin") and (root / "python").is_dir() and any(
            (root / n).exists()
            for n in ("version.json", "install-mode.json", "MiliKara.bat", "MiliKara.command", "MiliKara.exe")
        ):
            return root
    return None


def detect_install_mode(executable: Optional[str] = None) -> InstallMode:
    """Return ``'installed'`` (.dmg / Setup.exe), ``'portable'`` (.zip / .7z), or ``'source'``."""
    env_mode = os.environ.get("MILIKARA_INSTALL_MODE", "").strip().lower()
    if env_mode in ("installed", "portable", "source"):
        return env_mode  # type: ignore[return-value]
    if os.environ.get("KARA_ALIGN_BUNDLED_MODELS", "").strip():
        return "installed"
    root = bundled_root(executable)
    if root is None:
        return "source"
    marker = root / "install-mode.json"
    if marker.is_file():
        try:
            mode = str(json.loads(marker.read_text(encoding="utf-8")).get("install_mode", "")).lower()
            if mode in ("installed", "portable"):
                return mode  # type: ignore[return-value]
        except Exception:
            pass
    # Inside MiliKara.app/Contents/Resources/runtime
    parts = [p.lower() for p in root.parts]
    if any(p.endswith(".app") for p in parts):
        return "installed"
    return "portable"


def bundled_version(executable: Optional[str] = None) -> str:
    """Version recorded in the immutable runtime bundle's ``version.json`` (falls back to running ``__version__``)."""
    root = bundled_root(executable)
    if root is not None:
        vj = root / "version.json"
        if vj.is_file():
            try:
                v = str(json.loads(vj.read_text(encoding="utf-8")).get("version") or "").strip()
                if v:
                    return v
            except Exception:
                pass
    return __version__


def overlay_info() -> dict:
    """Current state of ``<KARA_ALIGN_HOME>/app-overlay``."""
    odir = store.app_overlay_dir()
    vj = odir / "version.json"
    bver = bundled_version()
    overlay_ver: Optional[str] = None
    if vj.is_file() and (odir / "current" / "site-packages" / "kara_align").is_dir():
        try:
            overlay_ver = str(json.loads(vj.read_text(encoding="utf-8")).get("version") or "").strip() or None
        except Exception:
            overlay_ver = None
    if os.environ.get("MILIKARA_PACKAGE", "").strip():
        return {
            "bundled_version": bver,
            "overlay_version": overlay_ver,
            "overlay_active": False,
            "overlay_skipped": bool(overlay_ver or (odir / "current").exists() or odir.exists()),
            "can_rollback": False,
        }
    active = bool(overlay_ver and vkey(overlay_ver) > vkey(bver))
    has_prev = (odir / "previous" / "site-packages" / "kara_align").is_dir()
    return {
        "bundled_version": bver,
        "overlay_version": overlay_ver,
        "overlay_active": active,
        "can_rollback": active or has_prev,
    }


def active_overlay_site_packages(bver: Optional[str] = None) -> Optional[Path]:
    """Path to prepend to ``PYTHONPATH`` when a newer valid overlay is installed, else ``None``."""
    odir = store.app_overlay_dir()
    vj = odir / "version.json"
    site = odir / "current" / "site-packages"
    if not (vj.is_file() and (site / "kara_align").is_dir()):
        return None
    try:
        over = str(json.loads(vj.read_text(encoding="utf-8")).get("version") or "").strip()
    except Exception:
        return None
    base = bver or bundled_version()
    return site if (over and vkey(over) > vkey(base)) else None


def unmet_requirements(wheel: Path) -> list[str]:
    """Check ``Requires-Dist`` of ``wheel`` against the currently running Python environment."""
    try:
        from importlib import metadata
        from packaging.requirements import Requirement
    except Exception:
        return []
    with zipfile.ZipFile(wheel) as z:
        meta_name = next((n for n in z.namelist() if n.endswith(".dist-info/METADATA")), None)
        if not meta_name:
            return []
        lines = z.read(meta_name).decode("utf-8").splitlines()
    missing: list[str] = []
    for ln in lines:
        if not ln.startswith("Requires-Dist:"):
            continue
        try:
            req = Requirement(ln.split(":", 1)[1].strip())
        except Exception:
            continue
        if req.marker is not None and not any(req.marker.evaluate({"extra": e}) for e in ("", "ml", "separation")):
            continue
        try:
            have = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            missing.append(f"{req.name}（未安装）")
            continue
        if req.specifier and not req.specifier.contains(have, prereleases=True):
            missing.append(f"{req.name} {req.specifier}（当前为 {have}）")
    return missing


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_json(url: str) -> dict:
    import httpx

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            r = httpx.get(
                url,
                timeout=15.0,
                follow_redirects=True,
                headers={"User-Agent": f"MiliKara-desktop-updater/{__version__}"},
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(1 + attempt)
    raise DesktopUpdateError(f"无法连接更新服务器（{last_err}）。请检查网络或开启代理后重试。")


def _download_verified(
    url: str,
    dest: Path,
    expected_size: int,
    expected_sha256: str,
    progress: Optional[Callable[[float, str], None]] = None,
) -> Path:
    import httpx

    if dest.is_file() and dest.stat().st_size == expected_size and _sha256(dest) == expected_sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        try:
            with httpx.stream(
                "GET",
                url,
                timeout=60.0,
                follow_redirects=True,
                headers={"User-Agent": f"MiliKara-desktop-updater/{__version__}"},
            ) as r:
                r.raise_for_status()
                got = 0
                with open(part, "wb") as f:
                    for chunk in r.iter_bytes(65536):
                        f.write(chunk)
                        got += len(chunk)
                        if progress and expected_size > 0:
                            frac = 0.1 + 0.55 * min(1.0, got / expected_size)
                            progress(frac, f"正在下载更新包（{got / 1e6:.2f} / {expected_size / 1e6:.2f} MB）…")
            if part.stat().st_size != expected_size or _sha256(part) != expected_sha256:
                part.unlink(missing_ok=True)
                raise DesktopUpdateError("更新包下载后 SHA-256 校验不一致，请重试")
            part.replace(dest)
            return dest
        except DesktopUpdateError:
            raise
        except Exception as e:
            if attempt == 2:
                raise DesktopUpdateError(f"下载更新包失败：{e}") from e
            time.sleep(2 + attempt * 2)
    raise DesktopUpdateError("下载更新包失败")


def _verify_overlay_imports(site_dir: Path, expected_version: str) -> None:
    # Run from a neutral temp cwd (outside any source repo) and drop editable sys.meta_path finders
    # so sys.path[0] ('') cannot shadow the newly extracted overlay package in `site_dir`.
    code = (
        "import sys; "
        "sys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in type(f).__module__.lower() and 'editable' not in type(f).__name__.lower()]; "
        "import kara_align, kara_align.cli, kara_align.web.server; "
        "print(kara_align.__version__)"
    )
    existing_pp = os.environ.get("PYTHONPATH", "").strip()
    pp = f"{site_dir}{os.pathsep}{existing_pp}" if existing_pp else str(site_dir)
    env = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": pp,
    }
    for k in ("PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(site_dir.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as e:
        raise DesktopUpdateError("新版本启动自检超时，已保留当前版本") from e
    if r.returncode != 0:
        detail = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "导入失败"
        raise DesktopUpdateError(f"新版本启动自检未通过：{detail}")
    got = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if vkey(got) != vkey(expected_version):
        raise DesktopUpdateError(f"自检加载到的版本为 {got}，与预期版本 {expected_version} 不一致")


def apply_overlay_update(
    progress: Optional[Callable[[float, str], None]] = None,
    *,
    force: bool = False,
) -> dict:
    """Download and stage the latest ~1 MB program update into ``<KARA_ALIGN_HOME>/app-overlay``."""
    prog = progress or (lambda _f, _m="": None)
    prog(0.05, "正在获取最新版本清单…")
    manifest = _fetch_json(f"{base_url()}/latest/download/manifest.json")
    target_version = str(manifest.get("version") or "").strip()
    tag = str(manifest.get("tag") or f"v{target_version}").strip()
    full_url = str(manifest.get("full") or f"{base_url()}/tag/{tag}")
    if not target_version:
        raise DesktopUpdateError("更新清单格式无效（缺少版本号）")

    if not force and vkey(target_version) <= vkey(__version__):
        prog(1.0, f"当前已是最新版本（{__version__}）")
        return {"updated": False, "version": __version__, "message": f"当前已是最新版本（{__version__}）"}

    app_comp = (manifest.get("components") or {}).get("app")
    if not isinstance(app_comp, dict) or not app_comp.get("file"):
        raise DesktopUpdateError("该版本未提供增量程序更新包，请前往发布页下载完整安装包", requires_full_installer=True, url=full_url)

    odir = store.app_overlay_dir()
    odir.mkdir(parents=True, exist_ok=True)
    dl_url = f"{base_url()}/download/{tag}/{app_comp['file']}"
    app_zip = _download_verified(
        dl_url,
        odir / "downloads" / str(app_comp["file"]),
        int(app_comp["size"]),
        str(app_comp["sha256"]),
        prog,
    )

    prog(0.70, "正在校验依赖兼容性…")
    staging = odir / f"staging-{os.getpid()}-{int(time.monotonic() * 1000)}"
    site_dir = staging / "site-packages"
    try:
        with tempfile.TemporaryDirectory(dir=odir) as tmp:
            tmp_dir = Path(tmp)
            with zipfile.ZipFile(app_zip) as z:
                wheel_names = [n for n in z.namelist() if n.endswith(".whl")]
                if not wheel_names:
                    raise DesktopUpdateError("更新包内未找到程序 wheel 文件")
                z.extract(wheel_names[0], tmp_dir)
            wheel_path = tmp_dir / wheel_names[0]
            missing = unmet_requirements(wheel_path)
            if missing:
                joined = "、".join(missing[:6])
                raise DesktopUpdateError(
                    f"新版本 {target_version} 新增了底层依赖（{joined}），需下载最新完整安装包覆盖安装（你的项目和已下载模型不会丢失）。",
                    requires_full_installer=True,
                    url=full_url,
                )
            site_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(wheel_path) as wz:
                wz.extractall(site_dir)

        prog(0.82, "正在预编译与自检新版本…")
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", str(site_dir / "kara_align")],
            capture_output=True,
            timeout=120,
        )
        _verify_overlay_imports(site_dir, target_version)

        prog(0.95, "正在激活更新层…")
        cur = odir / "current"
        prev = odir / "previous"
        if prev.exists():
            shutil.rmtree(prev, ignore_errors=True)
        if cur.exists():
            os.replace(cur, prev)
        os.replace(staging, cur)
        meta = {
            "version": target_version,
            "tag": tag,
            "bundled_base": bundled_version(),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        store.atomic_write_text(odir / "version.json", json.dumps(meta, ensure_ascii=False, indent=2))
        shutil.rmtree(odir / "downloads", ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    prog(1.0, f"已更新至 {target_version}，重启应用后生效")
    return {
        "updated": True,
        "version": target_version,
        "tag": tag,
        "message": f"已下载并验证 MiliKara {target_version}，重启应用即生效。",
    }


def rollback_overlay() -> dict:
    """Revert the active overlay update back to the previous overlay or the bundled version."""
    odir = store.app_overlay_dir()
    cur = odir / "current"
    prev = odir / "previous"
    vj = odir / "version.json"
    bver = bundled_version()

    if not cur.exists() and not vj.exists():
        raise DesktopUpdateError("当前没有已应用的热更新，无需退回")

    shutil.rmtree(cur, ignore_errors=True)
    restored_ver = bver
    if (prev / "site-packages" / "kara_align").is_dir():
        # Check what version previous had
        prev_ver = _read_dist_version(prev / "site-packages")
        if prev_ver and vkey(prev_ver) > vkey(bver):
            os.replace(prev, cur)
            restored_ver = prev_ver
            store.atomic_write_text(
                vj,
                json.dumps({"version": prev_ver, "bundled_base": bver}, ensure_ascii=False, indent=2),
            )
        else:
            shutil.rmtree(prev, ignore_errors=True)
            vj.unlink(missing_ok=True)
    else:
        vj.unlink(missing_ok=True)

    return {"rolled_back": True, "target_version": restored_ver}


def _read_dist_version(site_dir: Path) -> Optional[str]:
    for dist in site_dir.glob("*.dist-info"):
        m = re.match(r"(?:milikara|kirakara|kara_align)-(.+)\.dist-info$", dist.name, re.I)
        if m:
            return m.group(1)
    return None
