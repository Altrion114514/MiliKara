#!/usr/bin/env python3
"""Generate desktop application icons (.ico, .icns and Tauri PNG set) from frontend/public/apple-touch-icon.png.

    python packaging/icons/build_icons.py [out_dir]

Defaults to ``desktop/src-tauri/icons``.  Uses Pillow (already a project dependency) and macOS
``iconutil`` when available (falling back to Pillow's native ICNS writer on Windows/Linux).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "desktop" / "src-tauri" / "icons"


def _load_master() -> Image.Image:
    src = REPO_ROOT / "frontend" / "public" / "apple-touch-icon.png"
    if not src.is_file():
        src = REPO_ROOT / "frontend" / "public" / "logo.png"
    img = Image.open(src).convert("RGBA")
    master = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    # Apply subtle macOS-style squircle mask only if the source has opaque square corners
    if master.getpixel((0, 0))[3] > 200:
        mask = Image.new("L", (1024, 1024), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((0, 0, 1023, 1023), radius=224, fill=255)
        rounded = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        rounded.paste(master, (0, 0), mask)
        return rounded
    return master


def build_icons(out_dir: Path = DEFAULT_OUT) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    master = _load_master()

    # Standard PNG sizes required by Tauri v2 bundler & Linux desktops
    png_targets = {
        "32x32.png": 32,
        "128x128.png": 128,
        "128x128@2x.png": 256,
        "icon.png": 512,
    }
    for name, px in png_targets.items():
        master.resize((px, px), Image.Resampling.LANCZOS).save(out_dir / name, format="PNG")

    # Windows multi-resolution .ico (16..256)
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.save(out_dir / "icon.ico", format="ICO", sizes=ico_sizes)

    # macOS Retina .icns (try iconutil first; fall back to Pillow's built-in ICNS encoder)
    icns_path = out_dir / "icon.icns"
    wrote_icns = False
    if sys.platform == "darwin" and shutil.which("iconutil"):
        with tempfile.TemporaryDirectory() as td:
            iconset = Path(td) / "MiliKara.iconset"
            iconset.mkdir()
            for base in (16, 32, 128, 256, 512):
                master.resize((base, base), Image.Resampling.LANCZOS).save(
                    iconset / f"icon_{base}x{base}.png", format="PNG"
                )
                master.resize((base * 2, base * 2), Image.Resampling.LANCZOS).save(
                    iconset / f"icon_{base}x{base}@2x.png", format="PNG"
                )
            res = subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], capture_output=True)
            wrote_icns = res.returncode == 0 and icns_path.is_file()
    if not wrote_icns:
        master.save(icns_path, format="ICNS")

    # Also copy logo.png into desktop/splash for the native bootloader screen
    splash_dir = REPO_ROOT / "desktop" / "splash"
    splash_dir.mkdir(parents=True, exist_ok=True)
    master.resize((192, 192), Image.Resampling.LANCZOS).save(splash_dir / "logo.png", format="PNG")

    return out_dir


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out = build_icons(target)
    for p in sorted(out.iterdir()):
        if p.is_file():
            print(f"{p.stat().st_size:>10,}  {p.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else p}")


if __name__ == "__main__":
    main()
