"""Build on the target machine, using a clean standalone CPython tree (never a venv)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent))
from kara_align import __version__
from kara_align.runtime_a import preflight
from kara_align.runtime_pack import ENTRY, ID, SCHEMA, digest, encode, inventory, require, sha, validate
from notes import installed_notes, encode as notes_bytes

ARCH = ["gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
        "gfx1152", "gfx1153", "gfx1200", "gfx1201"]
ROCM_FAMILIES = ["gfx110x", "gfx115x", "gfx12-0"]
ROCM_CORE_PACKAGES = ["torch", "torchvision", "rocm", "rocm-bootstrap", "rocm-sdk-core", "rocm-sdk-libraries"]
ROCM_REQUIRED_PACKAGES = frozenset(
    ROCM_CORE_PACKAGES
    + [f"amd-torch-device-{arch}" for arch in ARCH]
    + [f"rocm-sdk-device-{arch}" for arch in ARCH]
    + [f"amd-torch-device-{fam}" for fam in ROCM_FAMILIES]
)
PYPI = "https://pypi.org/simple/"
TORCH = {"rocm": "https://stable.repo.amd.com/rocm/whl-next/",
         "cuda": "https://download.pytorch.org/whl/cu128", "cpu": "https://download.pytorch.org/whl/cpu"}


def verify_rocm_packages(packages: dict[str, str]) -> None:
    """Require exact PEP-503 normalized package set for core, per-arch torch/SDK, and families."""
    norm = {re.sub(r"[-_.]+", "-", name.lower()) for name in packages}
    missing = sorted(ROCM_REQUIRED_PACKAGES - norm)
    require(not missing, "缺少 AMD 架构、SDK 或家族包：" + ", ".join(missing))


def install_wheel(root, wheel):
    site = root / "python/Lib/site-packages"
    require(site.is_dir() and not (root / "python/pyvenv.cfg").exists(), "需要独立 Python")
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            target = site / name
            require(target.resolve().is_relative_to(site.resolve()) and
                    (name.startswith("kara_align/") or name.startswith("milikara-")), "应用 wheel 文件异常")
        require(not (site / "kara_align").exists(), "请使用未安装应用的干净依赖树")
        z.extractall(site)


def split(archive, out, rid, limit):
    require(0 < limit < 2**31, "invalid volume size")
    parts = []
    with archive.open("rb") as f:
        while f.tell() < archive.stat().st_size:
            index = len(parts)+1
            p = out / f"{rid}.zip.{index:03d}"
            with p.open("xb") as w:
                while w.tell() < limit and (b := f.read(min(limit-w.tell(), 4 << 20))):
                    w.write(b)
            parts.append(dict(index=index, name=p.name, bytes=p.stat().st_size, sha256=digest(p)))
    return parts


def package(a):
    root = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(ID.fullmatch(a.build) and not out.is_relative_to(root), "invalid build or output")
    vendor = a.vendor
    rid = vendor + "-" + a.build
    wheel = digest(a.wheel)
    py = root / ENTRY
    if not a.prepared:
        install_wheel(root, a.wheel)
    with zipfile.ZipFile(a.wheel) as z:
        for name in z.namelist():
            require(digest(root / "python/Lib/site-packages" / name) == sha(z.read(name)), "应用与 wheel 不一致")
    check = preflight(py, vendor, a.card, lambda: None)
    print(json.dumps(check), flush=True)
    code = ("import importlib.metadata as d,json;print(json.dumps({i.name:i.version for i in d.distributions()}))")
    packages = json.loads(subprocess.check_output([py, "-I", "-B", "-c", code]))
    versions = {k: check[k] for k in ("app", "python", "torch", "torchvision", "transformers", "separator")}
    if vendor == "rocm":
        verify_rocm_packages(packages)
    files = inventory(root / "python")
    require(all(name in files for name in ("python.exe", "vcruntime140.dll", "msvcp140.dll")), "缺少 VC 运行库")
    if vendor == "cpu":
        require(not any(Path(name).suffix.lower() == ".dll" and Path(name).name.lower().startswith(
            ("cud", "c10_cuda", "torch_cuda", "cublas", "nvrtc", "amdhip", "hipblas")) for name in files),
            "CPU 基座残留 GPU DLL")
    files = {"python/" + k: v for k,v in files.items()}
    total = sum(v[0] for v in files.values())
    print("python", len(files), total, flush=True)
    lock = dict(vendor=vendor, build_id=a.build, wheel_sha256=wheel, distributions=packages,
                sources=[PYPI, TORCH[vendor], "https://github.com/astral-sh/python-build-standalone"],
                files_sha256=sha(encode(files)), bytes=total, **versions)
    lockfile = out / (rid + ".lock.json")
    lockfile.write_bytes(encode(lock))
    (out / (rid + ".files.json")).write_bytes(encode(files))
    if vendor == "cpu":
        pins = {}
        vendors = set()
        for path in a.manifest:
            m = json.loads(path.read_bytes())
            validate(m, a.build, wheel, __version__)
            key = m["runtime_id"]
            require(key not in pins and path.name == key+".json", "重复清单或名称错误")
            for part in m["parts"]:
                src = path.parent / part["name"]
                require(src.stat().st_size == part["bytes"] and digest(src) == part["sha256"], "加速包分卷损坏")
            require(digest(path.with_name(key+".lock.json")) == m["lock_sha256"], "依赖锁不匹配")
            pin = digest(path)
            pins[key] = pin
            vendors.add(m["vendor"])
            shutil.copyfile(path, root / path.name)
            require(digest(root / path.name) == pin, "写入基础包清单摘要不一致")
        require(pins, "至少提供一个已验证的加速包清单")
        if not a.preflight:
            require(vendors == {"cuda", "rocm"}, "正式封装 CPU 基座必须同时固定 cuda 与 rocm 双清单（单端预检请显式传 --preflight）")
        (root / "runtimes.json").write_bytes(encode(dict(build_id=a.build, wheel_sha256=wheel, pins=pins)))
        (root / "version.json").write_bytes(encode(dict(version=__version__, platform="windows", variant="cpu",
                                                        runtime_mode="managed")))
        (root / "使用说明.txt").write_bytes(notes_bytes("windows", installed_notes(a.build)))
        shutil.copyfile(HERE / "MiliKara.bat", root / "MiliKara.bat")
        shutil.copyfile(REPO / "LICENSE", root / "LICENSE-MiliKara.txt")
        shutil.copyfile(a.host, root / "MiliKara.exe")
        for name in ("ffmpeg/bin/ffmpeg.exe", "ffmpeg/bin/ffprobe.exe", "fonts/NotoSansCJK-Regular.ttc"):
            require((root / name).is_file(), "缺少 " + name)
        for pattern, h in [("mel_band_roformer_karaoke_*.ckpt","1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813"),
                           ("model.safetensors","4d1d6fbb543534ab32bcceac5f5a42052c7fde3d16a83cbbce858473d5735042")]:
            require(any(digest(p) == h for p in (root / "models").rglob(pattern)), "缺少默认模型")
        return
    with tempfile.TemporaryDirectory(dir=out) as td:
        archive = Path(td) / "package.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name in sorted(files):
                z.write(root / name, name)
        m = dict(schema=SCHEMA, build_id=a.build, runtime_id=rid, vendor=vendor, platform="win-amd64",
                 abi="cp312", entry=ENTRY, wheel_sha256=wheel, lock_sha256=digest(lockfile), **versions,
                 driver="NVIDIA 570 或更新驱动，需通过 CUDA 运算检测" if vendor=="cuda" else "AMD 最新兼容驱动，需通过 HIP 运算检测",
                 architectures=ARCH if vendor == "rocm" else ["CUDA 12.8 / torch.cuda 可用且实际同步通过"],
                 files=files, files_sha256=lock["files_sha256"], unpacked=total, sources=a.source,
                 parts=split(archive, out, rid, a.volume), bytes=archive.stat().st_size, sha256=digest(archive))
        validate(m, a.build, wheel, __version__)
        (out / (rid + ".json")).write_bytes(encode(m))
        print(m["parts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("vendor", choices=TORCH)
    p.add_argument("root", type=Path)
    p.add_argument("wheel", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--build", required=True)
    p.add_argument("--manifest", action="append", type=Path, default=[])
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--volume", type=int, default=1_900_000_000)
    p.add_argument("--host", type=Path)
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--prepared", action="store_true", help="verify an already installed wheel")
    p.add_argument("--preflight", action="store_true", help="allow single-vendor manifest for preflight builds")
    package(p.parse_args())
