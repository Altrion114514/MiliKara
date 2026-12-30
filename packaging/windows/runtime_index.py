"""Index immutable build outputs only after both the wheel and the installer exist."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("candidate_id")
    p.add_argument("--preflight", action="store_true")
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
    rows = []
    for f in files:
        with f.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        rows.append(dict(name=f.name,bytes=f.stat().st_size,sha256=digest))
    lookup = {row["name"]: row for row in rows}
    for f in files:
        if f.name.endswith(".zip.001"):
            manifest = json.loads(f.with_name(f.name[:-8]+".json").read_bytes())
            for part in manifest["parts"]:
                if any(lookup[part["name"]][k] != part[k] for k in ("bytes","sha256")):
                    raise SystemExit("volume mismatch")
    index = dict(candidate_id=a.candidate_id,commit=git("rev-parse","HEAD"),tree=git("rev-parse","HEAD^{tree}"),
                 preflight=a.preflight,artifacts=rows)
    with (a.folder/"candidate.json").open("x",encoding="utf8",newline="\n") as dst:
        json.dump(index,dst,indent=2)
        dst.write("\n")


if __name__ == "__main__":
    main()
