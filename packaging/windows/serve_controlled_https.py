"""Controlled loopback-only HTTPS server for D01/D02 runtime pack transfer verification.

Never imported by the product. Binds exclusively to 127.0.0.1 and supports strong ETag,
Range/If-Range 206 resume, optional one-shot mid-stream drop, and authenticated shutdown.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def run_server(args: argparse.Namespace) -> None:
    root = args.dir.resolve()
    prefix = "/" + args.prefix.strip("/") + "/" if args.prefix.strip("/") else "/"
    control_token = args.shutdown_token or secrets.token_hex(24)

    etags: dict[str, tuple[Path, int, str]] = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and ".zip." in p.name:
            etags[p.name] = (p, p.stat().st_size, f'"{sha256_file(p)}"')
    if not etags:
        raise SystemExit(f"no runtime volume files (*.zip.*) found in {root}")

    lock = threading.Lock()
    stats = {
        "prefix": prefix,
        "port": args.port,
        "files": {k: {"bytes": v[1], "etag": v[2]} for k, v in etags.items()},
        "sent_bytes": 0,
        "range_206_count": 0,
        "full_200_count": 0,
        "dropped_once": False,
        "requests": [],
    }

    def save_stats() -> None:
        if args.stats_out:
            args.stats_out.parent.mkdir(parents=True, exist_ok=True)
            args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    server_ref: list[ThreadingHTTPServer] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *msg_args) -> None:
            pass

        def do_POST(self) -> None:
            if urlsplit(self.path).path != "/__shutdown":
                self.send_error(404)
                return
            supplied = self.headers.get("X-Control-Token", "")
            if not hmac.compare_digest(supplied.encode(), control_token.encode()):
                self.send_error(403)
                return
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if server_ref:
                threading.Thread(target=server_ref[0].shutdown, daemon=True).start()

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if not path.startswith(prefix):
                self.send_error(404)
                return
            name = path[len(prefix):]
            if name not in etags:
                self.send_error(404)
                return
            file_path, size, etag = etags[name]
            rng = self.headers.get("Range")
            if_range = self.headers.get("If-Range")
            start = 0
            status = 200
            if rng and rng.startswith("bytes=") and rng.endswith("-"):
                if not if_range or if_range == etag:
                    try:
                        parsed = int(rng[6:-1])
                    except ValueError:
                        self.send_error(416)
                        return
                    if not 0 <= parsed < size:
                        self.send_error(416)
                        return
                    start = parsed
                    status = 206

            with lock:
                if status == 206:
                    stats["range_206_count"] += 1
                else:
                    stats["full_200_count"] += 1
                should_drop = (
                    args.drop_once_at > 0
                    and not stats["dropped_once"]
                    and status == 200
                    and name.endswith(".zip.001")
                )
                if should_drop:
                    stats["dropped_once"] = True
                stats["requests"].append({"name": name, "status": status, "start": start, "drop": should_drop})

            self.send_response(status)
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.send_header("ETag", etag)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size - start))
            self.send_header("Connection", "close")
            self.end_headers()

            sent_this_req = 0
            with file_path.open("rb") as f:
                f.seek(start)
                try:
                    while True:
                        to_read = CHUNK
                        if should_drop:
                            left = args.drop_once_at - sent_this_req
                            if left <= 0:
                                self.wfile.flush()
                                try:
                                    self.connection.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                                break
                            to_read = min(to_read, left)
                        data = f.read(to_read)
                        if not data:
                            break
                        self.wfile.write(data)
                        sent_this_req += len(data)
                        with lock:
                            stats["sent_bytes"] += len(data)
                except OSError:
                    pass
            save_stats()

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(args.cert), str(args.key))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as srv:
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        server_ref.append(srv)
        stats["port"] = srv.server_address[1]
        save_stats()
        print(
            json.dumps(
                {
                    "ready": True,
                    "url": f"https://127.0.0.1:{srv.server_address[1]}{prefix}",
                    "shutdown_token": control_token,
                    "files": sorted(etags),
                }
            ),
            flush=True,
        )
        try:
            srv.serve_forever()
        finally:
            save_stats()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True, help="folder containing *.zip.* volumes")
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--port", type=int, default=18443)
    p.add_argument("--prefix", default="a2-p3")
    p.add_argument("--drop-once-at", type=int, default=0, help="drop first 200 GET on .zip.001 after N bytes")
    p.add_argument("--stats-out", type=Path, default=None)
    p.add_argument("--shutdown-token", default="")
    run_server(p.parse_args())


if __name__ == "__main__":
    main()
