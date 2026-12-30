"""Copy dependencies from a trusted standalone build cache into an empty A2 staging area.

The cache is an input to the builder only. Never point it at an end user's live installation.
"""
import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("vendor", choices=["cpu", "cuda", "rocm"])
parser.add_argument("source", type=Path, help="standalone cache containing python/python.exe")
parser.add_argument("dest", type=Path)
parser.add_argument("--cpu-torch", type=Path, help="uv --target output, for rebuilding a CUDA cache as CPU")
args = parser.parse_args()
src, dst = args.source.resolve(), args.dest.resolve()
if dst.exists() or dst.is_relative_to(src) or (src/"python/pyvenv.cfg").exists():
    raise SystemExit("use an absent staging directory outside the standalone source")
if not (src/"python/python.exe").is_file():
    raise SystemExit("missing standalone Python")
if args.cpu_torch and (args.vendor != "cpu" or not (args.cpu_torch/"torch/lib/torch_cpu.dll").is_file()):
    raise SystemExit("--cpu-torch requires a CPU target and matching standalone packages")
site = src / "python/Lib/site-packages"


def ignore(folder, names):
    pats = ["__pycache__", "*.pyc"]
    if Path(folder) == site:
        pats += ["kara_align", "milikara-*.dist-info"]
        if args.cpu_torch:
            pats += ["torch", "torchgen", "functorch", "torch-*.dist-info"]
    return shutil.ignore_patterns(*pats)(folder, names)


shutil.copytree(src/"python", dst/"python", ignore=ignore)
if args.cpu_torch:
    shutil.copytree(args.cpu_torch, dst/"python/Lib/site-packages", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("bin","include","*.lib",".lock","__pycache__","*.pyc"))
if args.vendor == "cpu":
    for name in ("ffmpeg", "models", "fonts"):
        shutil.copytree(src/name, dst/name)
