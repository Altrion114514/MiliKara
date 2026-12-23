#!/usr/bin/env python3
"""Assemble ``MiliKara.app`` and pack a high-compression ``.dmg`` disk image on macOS.

    python3 packaging/macos/build_dmg.py <portable_runtime_dir> <out.dmg> [options]

Reuses the already-built & smoke-tested portable MiliKara folder (``python/``, ``ffmpeg/``,
``fonts/``, ``models/``, ``version.json``) via APFS copy-on-write cloning (``cp -cR``, taking zero
extra disk blocks when on the same volume), embeds the native desktop host executable (either a
pre-compiled Tauri binary via ``--launcher-bin`` or ``MiliKaraHost.swift`` compiled with ``swiftc``),
checks ``min_macos``, performs ad-hoc code signing, and builds an LZMA-compressed (``ULMO``) DMG.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

RUNTIME_ITEMS = ("python", "ffmpeg", "fonts", "models", "LICENSE-MiliKara.txt", "version.json")

CLI_WRAPPER = """#!/bin/bash
# MiliKara 命令行入口（macOS .app 安装版）
CONTENTS="$(cd "$(dirname "$0")/.." && pwd)"
RUNTIME="$CONTENTS/Resources/runtime"
PY="$RUNTIME/python/bin/python3"
HOME_DIR="${KARA_ALIGN_HOME:-$HOME/.kara_align}"

unset PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MILIKARA_RUNTIME_ROOT="$RUNTIME"
export MILIKARA_INSTALL_MODE="installed"
export KARA_ALIGN_BUNDLED_MODELS="$RUNTIME/models"
export KARA_ALIGN_MODELS="${KARA_ALIGN_MODELS:-$HOME_DIR/models}"
export KARA_ALIGN_FONTS="$RUNTIME/fonts"
export KARA_ALIGN_FFMPEG="$RUNTIME/ffmpeg/bin/ffmpeg"
export FONTCONFIG_FILE="$RUNTIME/ffmpeg/etc/fonts/fonts.conf"
export PATH="$RUNTIME/ffmpeg/bin:$PATH"

OVERLAY_SITE="$HOME_DIR/app-overlay/current/site-packages"
if [ -d "$OVERLAY_SITE/kara_align" ] && [ -f "$HOME_DIR/app-overlay/version.json" ]; then
  USE_OVERLAY="$("$PY" -c '
import json, re, sys
from pathlib import Path
def vk(s): return tuple(int(x) for x in re.findall(r"\\d+", s.split("+")[0])[:4]) or (0,)
ov = json.loads(Path(sys.argv[1]).read_text()).get("version", "0")
bv = json.loads(Path(sys.argv[2]).read_text()).get("version", "0") if Path(sys.argv[2]).is_file() else "0"
print("1" if vk(ov) > vk(bv) else "0")
' "$HOME_DIR/app-overlay/version.json" "$RUNTIME/version.json" 2>/dev/null)"
  if [ "$USE_OVERLAY" = "1" ]; then
    export PYTHONPATH="$OVERLAY_SITE"
  else
    unset PYTHONPATH
  fi
else
  unset PYTHONPATH
fi

exec "$PY" -m kara_align.cli "$@"
"""

UNQUARANTINE_SCRIPT = """#!/bin/bash
# 一键解除 macOS 对未付费公证开源应用的隔离拦截（com.apple.quarantine）
clear
echo "=================================================="
echo "  MiliKara 首次打开修复工具（解除 macOS 安全拦截）"
echo "=================================================="
echo

FIXED=0
for TARGET in "/Applications/MiliKara.app" "$HOME/Applications/MiliKara.app"; do
  if [ -d "$TARGET" ]; then
    echo "正在处理：$TARGET"
    if xattr -dr com.apple.quarantine "$TARGET" 2>/dev/null; then
      echo "✓ 已成功解除拦截：$TARGET"
      FIXED=1
    else
      echo "需要输入当前 Mac 登录密码以解除系统隔离属性："
      if sudo xattr -dr com.apple.quarantine "$TARGET"; then
        echo "✓ 已成功解除拦截：$TARGET"
        FIXED=1
      fi
    fi
  fi
done

if [ "$FIXED" = "0" ]; then
  echo "未在“应用程序 (/Applications)”中找到 MiliKara.app。"
  echo "请先将窗口中的 MiliKara 图标拖入 Applications 文件夹，再双击运行本脚本。"
else
  echo
  echo "全部完成！现在可以在“启动台”或“应用程序”中直接打开 MiliKara 了。"
fi
echo
read -r -p "按回车键关闭此窗口…" _
"""


def _project_version() -> str:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else "1.3.0"


def _plist_version(raw: str) -> str:
    nums = re.findall(r"\d+", raw.split("+")[0])[:3]
    while len(nums) < 3:
        nums.append("0")
    return ".".join(nums)


def _ensure_icns() -> Path:
    icns = REPO_ROOT / "desktop" / "src-tauri" / "icons" / "icon.icns"
    if icns.is_file():
        return icns
    subprocess.run([sys.executable, str(REPO_ROOT / "packaging" / "icons" / "build_icons.py")], check=True)
    if not icns.is_file():
        raise SystemExit(f"missing generated icon: {icns}")
    return icns


def _compile_swift_host(dest_bin: Path, min_macos: str, version: str) -> None:
    swift_src = HERE / "MiliKaraHost.swift"
    if not swift_src.is_file():
        raise SystemExit(f"missing Swift host source: {swift_src}")
    # Target major.minor for swiftc (e.g. 14.0) so LC_BUILD_VERSION minos <= min_macos
    parts = min_macos.split(".")
    target_ver = f"{parts[0]}.0" if parts else "14.0"
    cache_dir = Path(tempfile.gettempdir()) / f"milikara-swift-cache-{os.getuid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Stamp APP_VERSION in a temp copy so --version matches release version
    with tempfile.TemporaryDirectory() as td:
        stamped = Path(td) / "MiliKaraHost.swift"
        src_text = swift_src.read_text(encoding="utf-8")
        src_text = re.sub(
            r'private let APP_VERSION = "[^"]+"',
            f'private let APP_VERSION = "{version.lstrip("v")}"',
            src_text,
            count=1,
        )
        stamped.write_text(src_text, encoding="utf-8")
        cmd = [
            "swiftc",
            "-O",
            "-module-cache-path",
            str(cache_dir),
            "-target",
            f"arm64-apple-macos{target_ver}",
            str(stamped),
            "-o",
            str(dest_bin),
        ]
        print("==> Compiling native macOS host:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    dest_bin.chmod(0o755)


def _clone_tree(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` using APFS copy-on-write (``cp -cR``) when supported."""
    if src.is_dir():
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True)
        if res.returncode == 0:
            return
        shutil.rmtree(dst, ignore_errors=True)
        subprocess.run(["cp", "-R", str(src), str(dst)], check=True)
    else:
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if res.returncode != 0:
            shutil.copy2(src, dst)


def _adhoc_sign_app(app_bundle: Path) -> None:
    """Ad-hoc sign Mach-O files, helper executables in Contents/MacOS, and the outer .app bundle."""
    print(f"==> Ad-hoc signing {app_bundle.name}", flush=True)
    magics = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
    inner_targets: list[Path] = []
    macos_dir = (app_bundle / "Contents" / "MacOS").resolve()
    main_bin = (macos_dir / "MiliKara").resolve()
    for p in app_bundle.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        rp = p.resolve()
        if rp == main_bin:
            continue
        # Every sibling inside Contents/MacOS (including shell wrappers) is a bundle subcomponent
        if rp.parent == macos_dir:
            inner_targets.append(p)
            continue
        try:
            with open(p, "rb") as f:
                head = f.read(4)
        except OSError:
            continue
        if head in magics:
            inner_targets.append(p)

    # Sign inner shared libraries and Contents/MacOS helper scripts/binaries first, then the outer .app bundle
    for p in inner_targets:
        subprocess.run(["codesign", "--force", "--sign", "-", str(p)], capture_output=True, check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(app_bundle)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app_bundle)], check=True)


def assemble_app(
    runtime_dir: Path,
    app_bundle: Path,
    *,
    version: str,
    min_macos: str = "14.8.5",
    launcher_bin: Optional[Path] = None,
    kara_align_src: Optional[Path] = None,
) -> Path:
    runtime_dir = runtime_dir.resolve()
    if not (runtime_dir / "python" / "bin" / "python3").is_file():
        raise SystemExit(f"runtime_dir has no python/bin/python3: {runtime_dir}")

    if app_bundle.exists():
        shutil.rmtree(app_bundle)

    contents = app_bundle / "Contents"
    macos_dir = contents / "MacOS"
    resources = contents / "Resources"
    rt_dst = resources / "runtime"
    splash_dst = resources / "splash"
    for d in (macos_dir, rt_dst, splash_dst):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Info.plist
    short_ver = _plist_version(version)
    plist_data = {
        "CFBundleName": "MiliKara",
        "CFBundleDisplayName": "MiliKara",
        "CFBundleIdentifier": "com.milikara.desktop",
        "CFBundleVersion": short_ver,
        "CFBundleShortVersionString": short_ver,
        "CFBundleExecutable": "MiliKara",
        "CFBundleIconFile": "MiliKara",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "LSMinimumSystemVersion": min_macos,
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
        "NSAppTransportSecurity": {
            "NSAllowsLocalNetworking": True,
        },
    }
    with open(contents / "Info.plist", "wb") as f:
        plistlib.dump(plist_data, f)

    # 2. Icon & Splash
    icns = _ensure_icns()
    shutil.copy2(icns, resources / "MiliKara.icns")
    splash_src = REPO_ROOT / "desktop" / "splash"
    for item in splash_src.iterdir():
        if item.is_file():
            shutil.copy2(item, splash_dst / item.name)

    # 3. Native Launcher + CLI wrapper
    dest_bin = macos_dir / "MiliKara"
    if launcher_bin is not None:
        shutil.copy2(launcher_bin, dest_bin)
        dest_bin.chmod(0o755)
    else:
        _compile_swift_host(dest_bin, min_macos, version)

    cli_path = macos_dir / "milikara-cli"
    cli_path.write_text(CLI_WRAPPER, encoding="utf-8")
    cli_path.chmod(0o755)

    # 4. Clone portable runtime components
    print(f"==> Cloning runtime from {runtime_dir} into {rt_dst}", flush=True)
    for name in RUNTIME_ITEMS:
        src = runtime_dir / name
        if src.exists():
            _clone_tree(src, rt_dst / name)

    if kara_align_src is not None:
        kara_align_src = kara_align_src.resolve()
        if not (kara_align_src / "__init__.py").is_file():
            raise SystemExit(f"--kara-align-src is not a kara_align package directory: {kara_align_src}")
        sites = sorted((rt_dst / "python" / "lib").glob("python3.*/site-packages"))
        if not sites:
            raise SystemExit(f"no site-packages found under {rt_dst / 'python' / 'lib'}")
        target_pkg = sites[-1] / "kara_align"
        print(f"==> Overlaying latest kara_align from {kara_align_src} into {target_pkg}", flush=True)
        shutil.rmtree(target_pkg, ignore_errors=True)
        _clone_tree(kara_align_src, target_pkg)
        for pycache in target_pkg.rglob("__pycache__"):
            shutil.rmtree(pycache, ignore_errors=True)
        bundled_py = rt_dst / "python" / "bin" / "python3"
        subprocess.run([str(bundled_py), "-m", "compileall", "-q", str(target_pkg)], capture_output=True)

    (rt_dst / "install-mode.json").write_text(
        json.dumps({"install_mode": "installed", "version": version.lstrip("v")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not (rt_dst / "version.json").exists():
        (rt_dst / "version.json").write_text(
            json.dumps({"version": version.lstrip("v"), "platform": "macos"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Strip quarantine xattrs if building locally from a downloaded bundle
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(app_bundle)], capture_output=True)

    # 5. Check minimum macOS deployment target across every Mach-O in MiliKara.app
    subprocess.run([sys.executable, str(HERE / "check_minos.py"), str(app_bundle), min_macos], check=True)

    # 6. Ad-hoc sign
    _adhoc_sign_app(app_bundle)
    return app_bundle


def stage_dmg_folder(app_bundle: Path, stage: Path, *, version: str) -> Path:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))
    import notes  # type: ignore

    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    print("==> Staging DMG directory…", flush=True)
    _clone_tree(app_bundle, stage / "MiliKara.app")
    os.symlink("/Applications", stage / "Applications")

    fix_cmd = stage / "首次打开修复（解除系统拦截）.command"
    fix_cmd.write_text(UNQUARANTINE_SCRIPT, encoding="utf-8")
    fix_cmd.chmod(0o755)

    readme = stage / "安装与使用说明.txt"
    readme.write_text(notes.render_macos_dmg(version), encoding="utf-8")
    return stage


def create_dmg(app_bundle: Path, dmg_out: Path, *, version: str) -> Path:
    dmg_out = dmg_out.resolve()
    dmg_out.parent.mkdir(parents=True, exist_ok=True)
    if dmg_out.exists():
        dmg_out.unlink()

    with tempfile.TemporaryDirectory(dir=dmg_out.parent) as td:
        stage = stage_dmg_folder(app_bundle, Path(td) / "dmg_root", version=version)

        # ULMO = LZMA compression (supported on macOS 11+; shrinks ~3.4 GB down to ~1.55-1.65 GB)
        for fmt in ("ULMO", "ULFO", "UDZO"):
            print(f"==> Packing {dmg_out.name} (hdiutil -format {fmt})…", flush=True)
            res = subprocess.run(
                [
                    "hdiutil",
                    "create",
                    "-volname",
                    "MiliKara",
                    "-srcfolder",
                    str(stage),
                    "-ov",
                    "-format",
                    fmt,
                    str(dmg_out),
                ]
            )
            if res.returncode == 0 and dmg_out.is_file():
                break
        else:
            raise SystemExit("hdiutil failed to create DMG")

    size = dmg_out.stat().st_size
    print(f"==> Created {dmg_out} ({size:,} bytes / {size / (1024**3):.2f} GiB)", flush=True)
    return dmg_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runtime_dir", help="Built portable MiliKara folder containing python/, ffmpeg/, fonts/, models/")
    ap.add_argument("dmg_out", nargs="?", help="Output .dmg path (optional when --skip-dmg and --app-out are used)")
    ap.add_argument("--version", default=None, help="Version tag/string (defaults to pyproject.toml version)")
    ap.add_argument("--min-macos", default="14.8.5", help="Minimum macOS version verified by check_minos.py")
    ap.add_argument("--launcher-bin", default=None, help="Pre-built native host binary (e.g. Tauri release binary)")
    ap.add_argument("--kara-align-src", default=None, help="Optional local kara_align package directory to overlay into site-packages before signing")
    ap.add_argument("--app-out", default=None, help="Directory or path to keep the assembled MiliKara.app")
    ap.add_argument("--skip-dmg", action="store_true", help="Assemble and sign MiliKara.app without creating a .dmg")
    args = ap.parse_args()

    version = args.version or _project_version()
    launcher = Path(args.launcher_bin).resolve() if args.launcher_bin else None
    ka_src = Path(args.kara_align_src).resolve() if args.kara_align_src else None

    if args.app_out:
        out_p = Path(args.app_out).resolve()
        app_path = out_p if out_p.name.endswith(".app") else out_p / "MiliKara.app"
        app_path.parent.mkdir(parents=True, exist_ok=True)
        assemble_app(
            Path(args.runtime_dir),
            app_path,
            version=version,
            min_macos=args.min_macos,
            launcher_bin=launcher,
            kara_align_src=ka_src,
        )
        if not args.skip_dmg:
            if not args.dmg_out:
                raise SystemExit("dmg_out is required unless --skip-dmg is set")
            create_dmg(app_path, Path(args.dmg_out), version=version)
    else:
        if not args.dmg_out:
            raise SystemExit("dmg_out is required when --app-out is not set")
        dmg_target = Path(args.dmg_out).resolve()
        dmg_target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dmg_target.parent) as td:
            app_path = Path(td) / "MiliKara.app"
            assemble_app(
                Path(args.runtime_dir),
                app_path,
                version=version,
                min_macos=args.min_macos,
                launcher_bin=launcher,
                kara_align_src=ka_src,
            )
            if not args.skip_dmg:
                create_dmg(app_path, dmg_target, version=version)


if __name__ == "__main__":
    main()
