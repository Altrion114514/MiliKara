"""Resumable downloads for separation model weights.

``python-audio-separator`` writes downloads straight to the final path, without retries or
resume, so a dropped connection (``ChunkedEncodingError`` / ``IncompleteRead``) leaves a
truncated file that later runs treat as "already downloaded".  The separator child process
replaces ``Separator.download_file_if_not_exists`` with :func:`download_file_resumable`.

Large files are fetched over several parallel ranged connections (GitHub's release CDN is
very slow per connection here), and each range's progress is kept in a manifest beside the
``.part`` file so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import errno
import http.client
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Optional

import httpx

_CHUNK_SIZE = 256 * 1024
_PARALLEL_CHUNK_SIZE = 128 * 1024
_TIMEOUT = httpx.Timeout(60.0, connect=15.0)
_HEAD_TIMEOUT = httpx.Timeout(20.0, connect=15.0)
_MAX_STALLED_ATTEMPTS = 6
_HEADERS = {"User-Agent": "MiliKara", "Accept-Encoding": "identity"}
_PARALLEL_CONNECTIONS = 24
_PARALLEL_MIN_REMAINING = 8 * 1024 * 1024
_PARALLEL_MIN_SEGMENT = 2 * 1024 * 1024
_WEIGHT_SUFFIXES = (".ckpt", ".onnx", ".th", ".pth", ".pt", ".bin", ".safetensors")


class _RetryDownload(Exception):
    """A transient problem with the response itself (short read, bad status) worth another try."""


class _RangeUnsupported(Exception):
    """The server ignored the Range header: fall back to one plain download."""


class _SwitchToParallel(Exception):
    """The single-stream request learned the file size: hand the rest to parallel ranges."""

    def __init__(self, total: int) -> None:
        super().__init__(total)
        self.total = total


def _log(message: str) -> None:
    # stderr is watched by the parent: its stall watchdog sees progress while weights download
    print(message, file=sys.stderr, flush=True)


def _int_or_none(value: object) -> Optional[int]:
    try:
        n = int(str(value))
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def _content_range(value: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """``bytes 100-199/1000`` or ``bytes */1000`` → ``(start, total)``."""
    if not value or not value.startswith("bytes "):
        return None, None
    spec = value[6:].strip()
    rng, _, total_s = spec.partition("/")
    total = _int_or_none(total_s)
    if rng == "*":
        return None, total
    a, sep, _ = rng.partition("-")
    return (_int_or_none(a) if sep else None), total


def _open_stream(url: str, headers: dict[str, str], timeout: httpx.Timeout):
    return httpx.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=True)


def _remote_size(url: str) -> Optional[int]:
    # HEAD is cheapest, but some networks time out on it while GET works: fall back to a 1-byte GET
    try:
        r = httpx.head(url, headers=_HEADERS, follow_redirects=True, timeout=_HEAD_TIMEOUT)
        if r.status_code == 200:
            size = _int_or_none(r.headers.get("content-length"))
            if size is not None:
                return size
        if r.status_code in (401, 403, 404, 410):
            return None
    except httpx.HTTPError:
        pass
    try:
        headers = {**_HEADERS, "Range": "bytes=0-0"}
        with _open_stream(url, headers, _HEAD_TIMEOUT) as r:
            if r.status_code == 206:
                return _content_range(r.headers.get("content-range"))[1]
            if r.status_code == 200:
                return _int_or_none(r.headers.get("content-length"))
    except httpx.HTTPError:
        pass
    return None


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant: {token}")


_REQUIRED_DOWNLOAD_CHECKS_SECTIONS = (
    "demucs_download_list",
    "vr_download_list",
    "mdx_download_list",
    "mdx_download_vip_list",
    "mdx23c_download_list",
    "mdx23c_download_vip_list",
    "roformer_download_list",
)


def _json_index_looks_valid(path: Path, *, expected_name: Optional[str] = None) -> bool:
    name = (expected_name or path.name).lower()
    if not name.endswith(".json"):
        return True
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return False
        data = json.loads(raw, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return False
    if not isinstance(data, dict):
        return False
    if name == "download_checks.json":
        return all(isinstance(data.get(sec), dict) for sec in _REQUIRED_DOWNLOAD_CHECKS_SECTIONS)
    if name in ("vr_model_data.json", "mdx_model_data.json"):
        return all(isinstance(k, str) and bool(k) and isinstance(v, dict) for k, v in data.items())
    return True


def _local_looks_complete(path: Path) -> bool:
    """Cheap offline sanity check: validate truncated zip checkpoints and JSON index files."""
    if path.suffix.lower() == ".json":
        return _json_index_looks_valid(path)
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError:
        return True
    if magic != b"PK\x03\x04":
        return True
    try:
        with zipfile.ZipFile(path) as z:
            z.infolist()
    except (zipfile.BadZipFile, OSError):
        return False
    return True


def _cached_size(sidecar: Path) -> Optional[int]:
    try:
        return _int_or_none(sidecar.read_text(encoding="utf-8").strip())
    except OSError:
        return None


def _store_size(sidecar: Path, size: int) -> None:
    try:
        sidecar.write_text(str(int(size)), encoding="utf-8")
    except OSError:
        pass


def write_size_sidecars(directory: Path) -> None:
    # Mark fetched models complete so downloads skip them.
    for p in directory.iterdir():
        if p.is_symlink() or not p.is_file():
            continue
        if p.name.startswith(".") or p.name.endswith(".part.json"):
            continue
        if p.suffix not in (".ckpt", ".yaml", ".json"):
            continue
        p.with_name(p.name + ".size").write_text(str(p.stat().st_size), encoding="ascii")


def _fmt(n: int) -> str:
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / (1024 * 1024):.0f} MB"


def _emit_progress(name: str, have: int, total: Optional[int]) -> None:
    if total:
        _log(f"下载 {name}: {min(100, int(have * 100 / total))}% ({_fmt(have)}/{_fmt(total)})")
    else:
        _log(f"下载 {name}: {_fmt(have)}")


def _is_weight_name(name: str) -> bool:
    return name.lower().endswith(_WEIGHT_SUFFIXES)


# ------------------------------------------------------------------ parallel ranges


def _load_manifest(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    total = data.get("total") if isinstance(data, dict) else None
    prefix = data.get("prefix", 0) if isinstance(data, dict) else None
    raw = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(total, int) or total <= 0 or not isinstance(prefix, int) or not 0 <= prefix <= total:
        return None
    if not isinstance(raw, list) or not raw:
        return None
    segments = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 3 or not all(isinstance(x, int) for x in item):
            return None
        start, end, done = item
        if not (0 <= start < end <= total and 0 <= done <= end - start):
            return None
        segments.append({"start": start, "end": end, "done": done})
    if not _segments_cover(segments, prefix, total):
        return None
    return {"total": total, "prefix": prefix, "segments": segments}


def _segments_cover(segments: list[dict], prefix: int, total: int) -> bool:
    pos = prefix
    for s in segments:
        if s["start"] != pos:
            return False
        pos = s["end"]
    return pos == total


def _save_manifest(path: Path, total: int, prefix: int, segments: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        payload = {"total": total, "prefix": prefix,
                   "segments": [[s["start"], s["end"], s["done"]] for s in segments]}
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _fetch_segment(url: str, part: Path, seg: dict, stop: threading.Event, errors: list[BaseException], *,
                   chunk_size: int, timeout: httpx.Timeout, max_stalled: int, label: str) -> None:
    start, end = seg["start"], seg["end"]
    length = end - start
    done = max(0, min(int(seg.get("done", 0)), length))
    stalled = 0
    try:
        with open(part, "r+b", buffering=0) as f:
            while done < length:
                if stop.is_set():
                    return
                before = done
                offset = start + done
                headers = {**_HEADERS, "Range": f"bytes={offset}-{end - 1}"}
                try:
                    with _open_stream(url, headers, timeout) as resp:
                        code = resp.status_code
                        if code == 200:
                            raise _RangeUnsupported()
                        if code == 416:
                            raise _RetryDownload("HTTP 416")
                        if code != 206:
                            if code in (408, 425, 429) or 500 <= code < 600:
                                raise _RetryDownload(f"HTTP {code}")
                            raise RuntimeError(f"下载失败（HTTP {code}）：{url}")
                        rstart, _ = _content_range(resp.headers.get("content-range"))
                        if rstart is not None and rstart != offset:
                            raise _RetryDownload("服务器返回的下载范围不匹配")
                        for chunk in resp.iter_bytes(chunk_size=chunk_size):
                            if stop.is_set():
                                return
                            if not chunk:
                                continue
                            f.seek(start + done)
                            f.write(chunk)
                            done += len(chunk)
                            if done >= length:
                                done = length
                                seg["done"] = done
                                break
                            seg["done"] = done
                    if done < length:
                        raise _RetryDownload(f"连接提前结束（已下载 {_fmt(done)} / {_fmt(length)}）")
                except _RangeUnsupported:
                    raise
                except (httpx.HTTPError, http.client.HTTPException, OSError, _RetryDownload) as e:
                    if isinstance(e, OSError) and not isinstance(e, httpx.HTTPError):
                        if e.errno == errno.ENOSPC:
                            raise RuntimeError(f"磁盘空间不足，无法下载分离模型：{label}") from e
                        raise RuntimeError(f"无法写入分离模型文件 {label}：{e}") from e
                    seg["done"] = done
                    if done >= length:
                        return
                    if done > before:
                        stalled = 0
                        time.sleep(0.5)
                    else:
                        stalled += 1
                        if stalled >= max_stalled:
                            raise RuntimeError(
                                f"下载分离模型 {label} 失败（多次重试仍无法连接）：{e}。"
                                "请检查网络或代理后重试。") from e
                        time.sleep(min(30, 2 ** stalled))
    except _RangeUnsupported:
        raise
    except RuntimeError:
        raise
    except BaseException as e:
        raise RuntimeError(f"下载分离模型 {label} 失败：{e}") from e


def _download_parallel(url: str, out: Path, part: Path, manifest: Path, sidecar: Path, total: int, *,
                       prefix_hint: int, chunk_size: int, timeout: httpx.Timeout, max_stalled: int,
                       connections: int) -> Path:
    state = _load_manifest(manifest)
    if state and state["total"] == total and part.exists() and part.stat().st_size == total:
        prefix = state["prefix"]
        segments = state["segments"]
    else:
        manifest.unlink(missing_ok=True)
        prefix = prefix_hint if 0 <= prefix_hint < total else 0
        if prefix == 0:
            part.unlink(missing_ok=True)
            try:
                with open(part, "wb"):
                    pass
            except OSError as e:
                raise RuntimeError(f"无法创建分离模型文件 {out.name}：{e}") from e
        try:
            with open(part, "r+b") as f:
                f.truncate(total)
        except OSError as e:
            if e.errno == errno.ENOSPC:
                raise RuntimeError(f"磁盘空间不足，无法下载分离模型：{out.name}") from e
            raise RuntimeError(f"无法准备分离模型文件 {out.name}：{e}") from e
        remaining = total - prefix
        try:
            free = shutil.disk_usage(part.parent).free
            if free < remaining + 16 * 1024 * 1024:
                raise RuntimeError(f"磁盘空间不足：下载还需要 {_fmt(remaining)}，磁盘剩余 {_fmt(free)}")
        except OSError:
            pass
        if remaining >= _PARALLEL_MIN_REMAINING:
            n = max(1, min(connections, remaining // _PARALLEL_MIN_SEGMENT))
        else:
            n = 1
        base, extra = divmod(remaining, n)
        segments = []
        pos = prefix
        for i in range(n):
            size = base + (1 if i < extra else 0)
            if size <= 0:
                continue
            segments.append({"start": pos, "end": pos + size, "done": 0})
            pos += size
        _save_manifest(manifest, total, prefix, segments)

    stop = threading.Event()
    errors: list[BaseException] = []

    def worker(seg: dict) -> None:
        try:
            _fetch_segment(url, part, seg, stop, errors, chunk_size=chunk_size, timeout=timeout,
                           max_stalled=max_stalled, label=out.name)
        except BaseException as e:  # noqa: BLE001 - reported on the main thread
            errors.append(e)
            stop.set()

    threads = [threading.Thread(target=worker, args=(seg,), name="model-download", daemon=True)
               for seg in segments if seg["done"] < seg["end"] - seg["start"]]
    for t in threads:
        t.start()
    last_log = 0.0
    last_save = 0.0
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
            now = time.monotonic()
            if now - last_log >= 5:
                last_log = now
                _emit_progress(out.name, prefix + sum(s["done"] for s in segments), total)
            if now - last_save >= 2:
                last_save = now
                _save_manifest(manifest, total, prefix, segments)
            if errors:
                for t in threads:
                    t.join(timeout=1.0)
                if all(not t.is_alive() for t in threads):
                    break
    finally:
        _save_manifest(manifest, total, prefix, segments)

    if errors:
        err = errors[0]
        if isinstance(err, _RangeUnsupported):
            raise err
        if isinstance(err, RuntimeError):
            raise err
        raise RuntimeError(f"下载分离模型 {out.name} 失败：{err}") from err
    if any(s["done"] < s["end"] - s["start"] for s in segments):
        raise RuntimeError(f"下载分离模型 {out.name} 未完成，已保留进度，下次会继续续传")
    if not part.exists() or part.stat().st_size != total:
        raise RuntimeError(f"下载分离模型 {out.name} 文件大小异常，请重试")
    _commit_downloaded_part(part, out, manifest, sidecar, total)
    _emit_progress(out.name, total, total)
    return out


def _commit_downloaded_part(
    part: Path, out: Path, manifest: Path, sidecar: Path, total: Optional[int],
) -> Path:
    if out.suffix.lower() == ".json" and not _json_index_looks_valid(part, expected_name=out.name):
        part.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        raise RuntimeError(f"下载的 JSON 索引文件已损坏或结构无效：{out.name}")
    os.replace(part, out)
    manifest.unlink(missing_ok=True)
    if total is not None:
        _store_size(sidecar, total)
    return out


# ------------------------------------------------------------------ main entry


def download_file_resumable(url: str, output_path: str | os.PathLike[str], *,
                            chunk_size: int = _CHUNK_SIZE, timeout=_TIMEOUT,
                            max_stalled_attempts: int = _MAX_STALLED_ATTEMPTS) -> Path:
    """Download ``url`` to ``output_path``, resuming and retrying on broken connections.

    An existing file is kept when it already has the remote size (cached next to it as
    ``<name>.size`` so offline runs skip the check); a truncated one is resumed from where it
    stopped.  Partial bytes live in ``<name>.part`` (large downloads as parallel ranges tracked
    in ``<name>.part.json``) and only move into place once complete.
    """
    out = Path(output_path)
    from ..project import store

    store.assert_not_bundled_write_target(out.parent, what="分离模型下载目录")
    store.assert_not_bundled_write_target(out, what="分离模型文件")
    part = out.with_name(out.name + ".part")
    manifest = out.with_name(out.name + ".part.json")
    sidecar = out.with_name(out.name + ".size")
    store.assert_not_bundled_write_target(part, what="分离模型临时文件")
    store.assert_not_bundled_write_target(manifest, what="分离模型下载清单")
    store.assert_not_bundled_write_target(sidecar, what="分离模型大小标记")
    out.parent.mkdir(parents=True, exist_ok=True)
    cached = _cached_size(sidecar)
    total: Optional[int] = None

    if out.exists():
        local = out.stat().st_size
        local_valid = _local_looks_complete(out)
        if local_valid and cached is not None and local == cached:
            return out
        remote = _remote_size(url)
        total = remote
        if remote is None:
            if local_valid:
                # offline: a usable cached file works without network
                return out
            if out.suffix.lower() == ".json":
                raise RuntimeError(f"离线且本地索引文件已损坏或结构无效：{out.name}")
            # truncated local file and the size could not be checked: resume from its bytes
            if not part.exists() or part.stat().st_size < local:
                os.replace(out, part)
            else:
                out.unlink()
        elif local_valid and local == remote:
            _store_size(sidecar, remote)
            return out
        elif not local_valid and out.suffix.lower() == ".json":
            out.unlink()
            sidecar.unlink(missing_ok=True)
        elif local < remote:
            if _is_weight_name(out.name):
                # truncated weight file left by an earlier download: keep its bytes and resume from there
                if not part.exists() or part.stat().st_size < local:
                    manifest.unlink(missing_ok=True)
                    os.replace(out, part)
                else:
                    out.unlink()
            else:
                # a config / index file without a .size record is an older version, not a
                # truncated download: appending the new remote tail would corrupt it
                out.unlink()
        else:
            out.unlink()
    elif _is_weight_name(out.name):
        total = _remote_size(url)

    parallel_disabled = False

    def try_parallel(total_val: int, prefix_hint: int) -> Optional[Path]:
        try:
            return _download_parallel(
                url, out, part, manifest, sidecar, total_val, prefix_hint=prefix_hint,
                chunk_size=_PARALLEL_CHUNK_SIZE, timeout=timeout, max_stalled=max_stalled_attempts,
                connections=_PARALLEL_CONNECTIONS)
        except _RangeUnsupported:
            part.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)
            return None

    if total is not None:
        part_size = part.stat().st_size if part.exists() else 0
        resumable_parallel = (manifest.exists() and part.exists() and part_size == total)
        prefix = part_size if part.exists() and part_size < total else 0
        if resumable_parallel or (total - prefix) >= _PARALLEL_MIN_REMAINING:
            got = try_parallel(total, prefix)
            if got is not None:
                return got
            parallel_disabled = True
            total = None

    # single connection (small files, servers without Range, or unknown size)
    stalled = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have > total:
            part.unlink(missing_ok=True)
            have = 0
        if total is not None and have == total and have > 0:
            if out.suffix.lower() == ".json" and not _json_index_looks_valid(part, expected_name=out.name):
                part.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                have = 0
            else:
                return _commit_downloaded_part(part, out, manifest, sidecar, total)
        if not parallel_disabled and total is not None and total - have >= _PARALLEL_MIN_REMAINING:
            # the size became known after the first response (or the earlier probe timed out)
            got = try_parallel(total, have)
            if got is not None:
                return got
            parallel_disabled = True
            total = None
            have = part.stat().st_size if part.exists() else 0
            if have == 0 and part.exists():
                part.unlink(missing_ok=True)

        headers = dict(_HEADERS)
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        started = have
        last_log = 0.0
        try:
            with _open_stream(url, headers, timeout) as response:
                code = response.status_code
                if code == 416 and have > 0:
                    # the server thinks we are already at the end: ask for the real total next time
                    total = _content_range(response.headers.get("content-range"))[1]
                    if total is not None and have == total:
                        return _commit_downloaded_part(part, out, manifest, sidecar, total)
                    part.unlink(missing_ok=True)
                    total = None
                    raise _RetryDownload("range not satisfiable; restarting download")
                if code not in (200, 206):
                    if code in (408, 425, 429) or 500 <= code < 600:
                        raise _RetryDownload(f"HTTP {code}")
                    raise RuntimeError(f"下载失败（HTTP {code}）：{url}")
                if code == 206:
                    total = _content_range(response.headers.get("content-range"))[1] or total
                    mode = "ab"
                else:
                    # server sent the whole file (Range ignored or fresh download)
                    total = _int_or_none(response.headers.get("content-length"))
                    mode = "wb"
                    have = 0
                    started = 0
                if not parallel_disabled and total is not None and total - have >= _PARALLEL_MIN_REMAINING:
                    raise _SwitchToParallel(total)
                size_now = have
                with open(part, mode) as f:
                    for chunk in response.iter_bytes(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        size_now += len(chunk)
                        now = time.monotonic()
                        if now - last_log >= 5:
                            last_log = now
                            _emit_progress(out.name, size_now, total)
            have = part.stat().st_size if part.exists() else 0
            if total is not None and have < total:
                raise _RetryDownload(f"连接提前结束（已下载 {_fmt(have)} / {_fmt(total)}）")
            if total is not None and have > total:
                part.unlink(missing_ok=True)
                total = None
                raise _RetryDownload("下载内容大小异常，重新下载")
            return _commit_downloaded_part(part, out, manifest, sidecar, total)
        except _SwitchToParallel as sw:
            total = sw.total
            continue
        except (httpx.HTTPError, http.client.HTTPException, OSError, _RetryDownload) as e:
            if isinstance(e, OSError) and not isinstance(e, httpx.HTTPError):
                if e.errno == errno.ENOSPC:
                    raise RuntimeError(f"磁盘空间不足，无法下载分离模型：{out.name}") from e
                raise RuntimeError(f"无法写入分离模型文件 {out.name}：{e}") from e
            now_have = part.stat().st_size if part.exists() else 0
            made_progress = now_have > started
            if total is not None and now_have == total and now_have > 0:
                return _commit_downloaded_part(part, out, manifest, sidecar, total)
            if made_progress:
                stalled = 0
                _log(f"下载中断（已保留 {_fmt(now_have)}），继续续传 {out.name}")
                time.sleep(1)
            else:
                stalled += 1
                if stalled >= max_stalled_attempts:
                    kept = f"，已保留 {_fmt(now_have)}，下次会继续续传" if now_have else ""
                    raise RuntimeError(
                        f"下载分离模型 {out.name} 失败（多次重试仍无法连接）：{e}{kept}。"
                        "请检查网络或代理后重试。") from e
                wait = min(30, 2 ** stalled)
                _log(f"下载 {out.name} 中断，{wait} 秒后重试（{stalled}/{max_stalled_attempts}）：{e}")
                time.sleep(wait)
