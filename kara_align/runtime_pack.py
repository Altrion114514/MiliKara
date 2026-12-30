"""Windows acceleration archives. The installation, never the download, supplies trust."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import zipfile
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

import httpx

MIB = 1 << 20
ENTRY = "python/python.exe"
SCHEMA = "milikara.runtime/1"
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
HASH = re.compile(r"[a-f0-9]{64}")


class Rejected(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Rejected(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _strip_extended(raw: str) -> str:
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def win_io(path: Path) -> Path:
    """Apply Windows extended-length prefix for deep paths without altering logical callers."""
    if os.name != "nt":
        return path
    raw = str(path)
    if raw.startswith("\\\\?\\"):
        return path
    abs_raw = os.path.abspath(raw)
    if len(abs_raw) < 240:
        return path
    if abs_raw.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + abs_raw[2:])
    return Path("\\\\?\\" + abs_raw)


def _norm_path_for_rel(path: Path) -> Path:
    try:
        resolved = _strip_extended(str(path.resolve()))
    except OSError:
        resolved = _strip_extended(os.path.abspath(str(path)))
    return Path(os.path.normcase(resolved))


def digest(path, check=lambda: None):
    h = hashlib.sha256()
    with win_io(path).open("rb") as f:
        while block := f.read(MIB):
            check()
            h.update(block)
    return h.hexdigest()


def plain(path, *, directory=False):
    io_path = win_io(path)
    s = io_path.lstat()
    require(not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and not stat.S_ISLNK(s.st_mode)
            and (stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1),
            "文件被替换或包含链接，请检查运行环境目录")
    return s


def mkdir(path):
    io_path = win_io(path)
    io_path.mkdir(exist_ok=True)
    plain(path, directory=True)
    return path


def safe_rmtree(path: Path, *, expected_owner: list[int] | None = None) -> None:
    """Remove a directory tree without ever following symlinks or Windows junctions."""
    st = plain(path, directory=True)
    if expected_owner is not None:
        require([st.st_dev, st.st_ino] == expected_owner, "目录已替换，拒绝清理")
    io_root = win_io(path)

    def _walk_remove(cur: Path) -> None:
        plain(cur, directory=True)
        for entry in list(cur.iterdir()):
            entry_st = entry.lstat()
            if (getattr(entry_st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or stat.S_ISLNK(entry_st.st_mode)):
                raise Rejected("文件被替换或包含链接，请检查运行环境目录")
            if stat.S_ISDIR(entry_st.st_mode):
                _walk_remove(entry)
            else:
                plain(entry, directory=False)
                try:
                    entry.unlink()
                except PermissionError:
                    os.chmod(entry, stat.S_IWRITE)
                    entry.unlink()
        cur.rmdir()

    _walk_remove(io_root)


def safe_name(name):
    parts = name.split("/")
    require(parts[0] == "python" and len(parts) > 1 and len(name) < 1024, "文件不在 python 目录")
    for part in parts:
        require(part and part == part.rstrip(" .") and not PureWindowsPath(part).is_reserved()
                and not re.search(r'[\\:*?"<>|\x00-\x1f]', part), "不安全的包内路径")
    return name.casefold()


def validate(m, build, wheel, app):
    rid = m["runtime_id"]
    require(m["schema"] == SCHEMA and m["build_id"] == build and m["wheel_sha256"] == wheel
            and m["app"] == app and m["platform"] == "win-amd64" and m["abi"] == "cp312"
            and m["entry"] == ENTRY and m["vendor"] in ("cuda", "rocm")
            and ID.fullmatch(rid) and rid.startswith(m["vendor"] + "-")
            and m["driver"] and m["architectures"] and m["python"].startswith("3.12.")
            and HASH.fullmatch(wheel) and HASH.fullmatch(m["lock_sha256"])
            and HASH.fullmatch(m["sha256"]), "加速包与当前基础版本或平台不匹配")
    require(m["parts"] and len(m["parts"]) < 100, "分卷数量不正确")
    for i, p in enumerate(m["parts"], 1):
        require(p["index"] == i and p["name"] == f"{rid}.zip.{i:03d}" and 0 < p["bytes"] < 2**31
                and HASH.fullmatch(p["sha256"]), "分卷名、顺序或摘要不正确")
    require(sum(p["bytes"] for p in m["parts"]) == m["bytes"], "分卷总大小错误")
    require(ENTRY in m["files"] and sha(encode(m["files"])) == m["files_sha256"], "文件清单错误")
    names = set()
    size = 0
    for name, (n, h) in m["files"].items():
        key = safe_name(name)
        require(key not in names and n >= 0 and HASH.fullmatch(h), "重名或异常文件")
        names.add(key)
        size += n
    require(size == m["unpacked"] and 0 < size <= 64 * 1024**3, "解压大小超限")
    for url in m["sources"]:
        u = urlsplit(url)
        require(u.scheme == "https" and u.hostname and not u.username and not u.password
                and not u.query and not u.fragment and url.endswith("/"), "下载源必须是受信 HTTPS 目录")


def inventory(root, check=lambda: None):
    result = {}
    io_root = win_io(root)

    def visit(folder: Path, prefix: str = ""):
        plain(folder, directory=True)
        for p in folder.iterdir():
            check()
            rel = f"{prefix}/{p.name}" if prefix else p.name
            st = p.lstat()
            if getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or stat.S_ISLNK(st.st_mode):
                raise Rejected("文件被替换或包含链接，请检查运行环境目录")
            if stat.S_ISDIR(st.st_mode):
                visit(p, rel)
            else:
                size = plain(p).st_size
                result[rel] = [size, digest(p, check)]

    visit(io_root)
    return result


def copy_checked(stream, out, size, check, update=lambda n: None):
    h = hashlib.sha256()
    count = 0
    for chunk in stream:
        check()
        count += len(chunk)
        require(count <= size, "文件大小超限")
        out.write(chunk)
        h.update(chunk)
        update(len(chunk))
    require(count == size, "文件不完整，请续传或补齐分卷")
    return h.hexdigest()


def blocks(f):
    return iter(lambda: f.read(MIB), b"")


def extract(archive, stage, m, check, update):
    seen = set()
    stage_norm = _norm_path_for_rel(stage)
    with zipfile.ZipFile(win_io(archive)) as z:
        for info in z.infolist():
            check()
            name = info.orig_filename
            key = safe_name(name)
            require(name == info.filename and key not in seen and name in m["files"]
                    and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                    and not info.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT, "包内含链接、重名或未知文件")
            seen.add(key)
            size, want = m["files"][name]
            require(size == info.file_size, "解压量与清单不符")
            path = stage / name
            require(_norm_path_for_rel(path).is_relative_to(stage_norm), "拒绝越界")
            io_path = win_io(path)
            io_path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as source, io_path.open("xb") as dest:
                require(copy_checked(blocks(source), dest, size, check, update) == want, "解压校验失败")
    require(len(seen) == len(m["files"]), "压缩包缺少文件")


def fetch(client, sources, part, path, check, update):
    """Only append after a strong ETag and the exact remaining range are confirmed."""
    etag_path = path.with_suffix(".etag")
    io_path = win_io(path)
    io_etag = win_io(etag_path)
    size = part["bytes"]
    source_idx = 0
    max_attempts = max(3, len(sources) * 2 + 1)
    for _ in range(max_attempts):
        check()
        base = sources[source_idx % len(sources)]
        tag = ""
        if io_etag.exists():
            plain(etag_path)
            tag = io_etag.read_text("ascii")
        n = plain(path).st_size if io_path.exists() else 0
        if n == size and digest(path, check) == part["sha256"]:
            update(n)
            return
        if not (0 < n < size and re.fullmatch(r'"[!#-~]+"', tag)):
            n = 0
        headers = {"Accept-Encoding": "identity"}
        if n:
            headers.update({"Range": f"bytes={n}-", "If-Range": tag})
        try:
            with client.stream("GET", base + part["name"], headers=headers, follow_redirects=False) as r:
                r.raise_for_status()
                etag = r.headers.get("etag", "")
                if r.status_code == 206:
                    if not n or etag != tag or r.headers.get("content-range") != f"bytes {n}-{size-1}/{size}":
                        io_etag.unlink(missing_ok=True)
                        continue
                else:
                    require(r.status_code == 200, "无效的下载响应")
                    n = 0
                require(r.headers.get("content-encoding", "identity") == "identity", "不支持压缩传输")
                if not n:
                    io_path.unlink(missing_ok=True)
                    io_etag.unlink(missing_ok=True)
                    with io_etag.open("x", encoding="ascii") as e:
                        e.write(etag if re.fullmatch(r'"[!#-~]+"', etag) else "")
                update(n)
                with io_path.open("ab" if n else "xb") as out:
                    for data in r.iter_raw(256 * 1024):
                        check()
                        n += len(data)
                        require(n <= size, "下载超过清单大小")
                        out.write(data)
                        update(n)
            if n == size and digest(path, check) == part["sha256"]:
                return
            if n == size:
                io_path.unlink(missing_ok=True)
                io_etag.unlink(missing_ok=True)
        except InterruptedError:
            raise
        except httpx.HTTPError:
            source_idx += 1
            continue
    raise Rejected("下载未完成或摘要不匹配，请检查网络、换源或清除片段后重试")


def required(m, online, cached=0):
    # All writes (including the joined ZIP) are on the profile volume.
    return m["bytes"] + (m["bytes"] - cached if online else 0) + m["unpacked"] + 256*MIB + len(m["files"])*4096


def assemble(folder, archive, m, check, update):
    with win_io(archive).open("xb") as out:
        for part in m["parts"]:
            src = folder / part["name"]
            require(plain(src).st_size == part["bytes"], "分卷大小错误")
            with win_io(src).open("rb") as f:
                require(copy_checked(blocks(f), out, part["bytes"], check, update) == part["sha256"],
                        "分卷摘要不匹配，请重新获取")
    require(digest(archive, check) == m["sha256"], "整包摘要不匹配")
