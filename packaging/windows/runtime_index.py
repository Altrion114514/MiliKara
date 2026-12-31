"""Index immutable build outputs only after both the wheel and the installer exist."""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from kara_align import __version__
from kara_align.runtime_pack import digest, require, sha, validate


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def _verify_pack_artifacts(deliv: Path, rid: str, m: dict, build_id: str, wheel_sha: str) -> set[str]:
    """Verify lock, files manifest, and all volume parts for one runtime_id and return allowed filenames."""
    validate(m, build_id, wheel_sha, __version__)
    require(m["runtime_id"] == rid, f"manifest runtime_id mismatch for {rid}")
    allowed = {f"{rid}.json", f"{rid}.lock.json", f"{rid}.files.json"}

    lock_path = deliv / f"{rid}.lock.json"
    files_path = deliv / f"{rid}.files.json"
    require(lock_path.is_file(), f"missing lock file for {rid}")
    require(files_path.is_file(), f"missing files manifest for {rid}")
    require(digest(lock_path) == m["lock_sha256"], f"lock_sha256 mismatch for {rid}")
    require(digest(files_path) == m["files_sha256"], f"files_sha256 mismatch for {rid}")

    lock_obj = json.loads(lock_path.read_bytes().decode("utf-8-sig"))
    require(
        isinstance(lock_obj, dict)
        and lock_obj.get("build_id") == build_id
        and lock_obj.get("wheel_sha256") == wheel_sha
        and lock_obj.get("files_sha256") == m["files_sha256"],
        f"lock metadata mismatch for {rid}",
    )

    for part in m["parts"]:
        part_name = part["name"]
        part_path = deliv / part_name
        require(part_path.is_file(), f"missing volume {part_name} for {rid}")
        require(part_path.stat().st_size == part["bytes"], f"volume size mismatch for {part_name}")
        require(digest(part_path) == part["sha256"], f"volume sha256 mismatch for {part_name}")
        allowed.add(part_name)
    return allowed


def verify_installed_base(installed_dir: Path, delivery_dir: Path, *, preflight: bool) -> dict:
    """Verify an installed CPU base matches the delivery wheel, pinned GPU manifest(s), locks, and all volumes."""
    inst = installed_dir.resolve()
    deliv = delivery_dir.resolve()
    marker = json.loads((inst / "install-mode.json").read_bytes().decode("utf-8-sig"))
    require(
        isinstance(marker, dict)
        and marker.get("install_mode") == "installed"
        and marker.get("variant") == "cpu"
        and str(marker.get("runtime_mode", "")).strip().lower() == "managed",
        "installed install-mode.json mismatch",
    )
    version_meta = json.loads((inst / "version.json").read_bytes().decode("utf-8-sig"))
    require(
        isinstance(version_meta, dict)
        and version_meta.get("version") == __version__
        and str(version_meta.get("runtime_mode", "")).strip().lower() == "managed",
        "installed version.json mismatch",
    )
    rt_cfg = json.loads((inst / "runtimes.json").read_bytes().decode("utf-8-sig"))
    require(isinstance(rt_cfg, dict) and isinstance(rt_cfg.get("pins"), dict) and rt_cfg["pins"],
            "installed runtimes.json invalid")
    build_id = rt_cfg["build_id"]
    wheel_sha = rt_cfg["wheel_sha256"]

    wheels = sorted(deliv.glob("*.whl"))
    require(len(wheels) == 1, f"expected exactly 1 wheel in delivery, found {len(wheels)}")
    wheel_path = wheels[0]
    require(digest(wheel_path) == wheel_sha, "installed runtimes.json wheel_sha256 mismatch")

    cpu_lock = deliv / f"cpu-{build_id}.lock.json"
    cpu_files = deliv / f"cpu-{build_id}.files.json"
    require(cpu_lock.is_file() and cpu_files.is_file(), f"missing cpu lock/files for build {build_id}")
    cpu_lock_obj = json.loads(cpu_lock.read_bytes().decode("utf-8-sig"))
    require(
        isinstance(cpu_lock_obj, dict)
        and cpu_lock_obj.get("build_id") == build_id
        and cpu_lock_obj.get("wheel_sha256") == wheel_sha,
        f"cpu lock metadata mismatch for build {build_id}",
    )

    site = inst / "python/Lib/site-packages"
    require(site.is_dir(), "installed site-packages missing")
    with zipfile.ZipFile(wheel_path) as z:
        for name in z.namelist():
            target = site / name
            require(target.is_file(), f"installed wheel file missing: {name}")
            require(digest(target) == sha(z.read(name)), f"installed wheel file mismatch: {name}")

    vendors = set()
    verified_pins = {}
    allowed_pack_files: set[str] = set()
    for rid, pin in rt_cfg["pins"].items():
        inst_manifest = inst / f"{rid}.json"
        deliv_manifest = deliv / f"{rid}.json"
        require(inst_manifest.is_file() and deliv_manifest.is_file(), f"missing manifest for {rid}")
        inst_sha = digest(inst_manifest)
        deliv_sha = digest(deliv_manifest)
        require(inst_sha == pin and deliv_sha == pin, f"manifest pin mismatch for {rid}")
        m = json.loads(inst_manifest.read_bytes().decode("utf-8-sig"))
        allowed_pack_files.update(_verify_pack_artifacts(deliv, rid, m, build_id, wheel_sha))
        vendors.add(m["vendor"])
        verified_pins[rid] = pin

    # Reject stray/mixed runtime pack files in delivery_dir
    for f in sorted(deliv.iterdir()):
        if f.is_file() and (f.name.startswith("cuda-") or f.name.startswith("rocm-")):
            require(f.name in allowed_pack_files, f"交付目录包含未绑定或混杂的加速包文件：{f.name}")

    if not preflight:
        require(vendors == {"cuda", "rocm"},
                f"formal index requires both cuda and rocm pins in installed base, got {sorted(vendors)}")
    return dict(
        build_id=build_id,
        wheel_sha256=wheel_sha,
        pins=verified_pins,
        vendors=sorted(vendors),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("candidate_id")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--verify-installed", type=Path, default=None,
                   help="installed CPU base folder to cross-check wheel and pinned manifests")
    a = p.parse_args()
    if git("status","--porcelain"):
        raise SystemExit("commit source and static assets first")
    git("merge-base","--is-ancestor","fa875ec24efcbfff5b82174fa73cb75f1564c454","HEAD")
    files = sorted(f for f in a.folder.iterdir() if f.is_file() and not f.name.startswith("."))
    patterns = ["*setup.exe","*.whl","*.bundle","cpu-*.lock.json","cuda-*.zip.001"]
    if not a.preflight:
        patterns.append("rocm-*.zip.001")
    for pat in patterns:
        if not any(f.match(pat) for f in files):
            raise SystemExit(f"missing {pat}")
    if not a.preflight and a.verify_installed is None:
        raise SystemExit("formal index requires --verify-installed <installed_cpu_base_dir>")
    verified_installed = None
    if a.verify_installed is not None:
        verified_installed = verify_installed_base(a.verify_installed, a.folder, preflight=a.preflight)
    else:
        wheels = sorted(a.folder.glob("*.whl"))
        require(len(wheels) == 1, f"expected exactly 1 wheel in delivery, found {len(wheels)}")
        wheel_sha = digest(wheels[0])
        allowed: set[str] = set()
        for mf in sorted(a.folder.glob("*.json")):
            if (mf.name.startswith("cuda-") or mf.name.startswith("rocm-")) and not mf.name.endswith((".lock.json", ".files.json")):
                m = json.loads(mf.read_bytes().decode("utf-8-sig"))
                allowed.update(_verify_pack_artifacts(a.folder, mf.stem, m, m["build_id"], wheel_sha))
        for f in files:
            if f.name.startswith("cuda-") or f.name.startswith("rocm-"):
                require(f.name in allowed, f"交付目录包含未绑定或混杂的加速包文件：{f.name}")
    rows = []
    for f in files:
        with f.open("rb") as stream:
            file_sha = hashlib.file_digest(stream,"sha256").hexdigest()
        rows.append(dict(name=f.name,bytes=f.stat().st_size,sha256=file_sha))
    lookup = {row["name"]: row for row in rows}
    for f in files:
        if f.name.endswith(".zip.001"):
            manifest = json.loads(f.with_name(f.name[:-8]+".json").read_bytes())
            for part in manifest["parts"]:
                if any(lookup[part["name"]][k] != part[k] for k in ("bytes","sha256")):
                    raise SystemExit("volume mismatch")
    index = dict(candidate_id=a.candidate_id,commit=git("rev-parse","HEAD"),tree=git("rev-parse","HEAD^{tree}"),
                 preflight=a.preflight,artifacts=rows)
    if verified_installed is not None:
        index["verified_installed"] = verified_installed
    with (a.folder/"candidate.json").open("x",encoding="utf8",newline="\n") as dst:
        json.dump(index,dst,indent=2)
        dst.write("\n")


if __name__ == "__main__":
    main()
