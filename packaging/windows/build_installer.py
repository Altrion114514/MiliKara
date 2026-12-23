#!/usr/bin/env python3
"""Build the Windows Setup.exe installer with Inno Setup 6 (ISCC.exe).

    python packaging/windows/build_installer.py <app_dir> <out_dir> --version <ver> --variant <cpu|cuda|rocm>

Produces ``MiliKara-<version>-windows-x64-<variant>-setup.exe`` (single file for ``cpu`` when under
2 GiB; spanned ``-setup.exe`` + ``-setup-1.bin`` slices < 2 GiB each for ``cuda`` / ``rocm`` so
every file fits within GitHub Releases' 2 GiB per-asset limit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
GITHUB_ASSET_LIMIT = 2 * 1024**3  # 2 GiB


def find_iscc() -> Path:
    if hit := shutil.which("ISCC.exe") or shutil.which("iscc"):
        return Path(hit)
    for env_key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_key)
        if not base:
            continue
        for rel in ("Inno Setup 6/ISCC.exe", "Programs/Inno Setup 6/ISCC.exe"):
            cand = Path(base) / rel
            if cand.is_file():
                return cand
    raise SystemExit("ISCC.exe (Inno Setup 6) not found on this machine")


def numeric_version(raw: str) -> str:
    nums = re.findall(r"\d+", raw.split("+")[0])[:4]
    while len(nums) < 4:
        nums.append("0")
    return ".".join(nums)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_icon() -> Path:
    ico = REPO_ROOT / "desktop" / "src-tauri" / "icons" / "icon.ico"
    if ico.is_file():
        return ico
    raise SystemExit(f"missing icon.ico (run packaging/icons/build_icons.py first): {ico}")


def build_installer(app_dir: Path, out_dir: Path, *, version: str, variant: str) -> list[Path]:
    app_dir = app_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (app_dir / "MiliKara.exe").is_file():
        raise SystemExit(f"missing MiliKara.exe inside {app_dir}")

    iscc = find_iscc()
    iss = HERE / "milikara.iss"
    ico = ensure_icon()
    base_name = f"MiliKara-{version}-windows-x64-{variant}-setup"

    def _run_iscc(force_spanning: bool) -> list[Path]:
        for old in out_dir.glob(f"{base_name}*"):
            old.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory() as td:
            marker_dir = Path(td)
            (marker_dir / "install-mode.json").write_text(
                json.dumps(
                    {"install_mode": "installed", "version": version.lstrip("v"), "variant": variant},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            cmd = [
                str(iscc),
                "/Q",
                f"/DMyAppVersion={version}",
                f"/DMyAppVersionNumeric={numeric_version(version)}",
                f"/DMyVariant={variant}",
                f"/DMySourceDir={app_dir}",
                f"/DMyMarkerDir={marker_dir}",
                f"/DMyOutputDir={out_dir}",
                f"/DMyOutputBaseName={base_name}",
                f"/DMyIconFile={ico}",
                f"/DForceSpanning={'1' if force_spanning else '0'}",
                str(iss),
            ]
            print("==> Running Inno Setup:", " ".join(cmd), flush=True)
            res = subprocess.run(cmd)
            if res.returncode != 0:
                return []
        return sorted(p for p in out_dir.glob(f"{base_name}*") if p.suffix.lower() in (".exe", ".bin"))

    force_span = variant != "cpu"
    built = _run_iscc(force_span)
    if not force_span and (not built or any(p.stat().st_size >= GITHUB_ASSET_LIMIT for p in built)):
        print("==> Single-file installer exceeded 2 GiB limit; retrying with DiskSpanning=yes…", flush=True)
        built = _run_iscc(True)

    if not built:
        raise SystemExit("Inno Setup failed to produce installer files")
    for p in built:
        if p.stat().st_size >= GITHUB_ASSET_LIMIT:
            raise SystemExit(f"installer file {p.name} ({p.stat().st_size} bytes) exceeds 2 GiB GitHub limit")

    sha_lines = [f"{sha256_file(p)}  {p.name}" for p in built]
    sha_txt = out_dir / f"{base_name}.sha256.txt"
    sha_txt.write_text("\n".join(sha_lines) + "\n", encoding="ascii")
    for p in [*built, sha_txt]:
        print(f"{p.stat().st_size:>14,}  {p.name}", flush=True)
    return built


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("app_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--version", required=True)
    ap.add_argument("--variant", choices=["cpu", "cuda", "rocm"], required=True)
    args = ap.parse_args()
    build_installer(Path(args.app_dir), Path(args.out_dir), version=args.version, variant=args.variant)


if __name__ == "__main__":
    main()
