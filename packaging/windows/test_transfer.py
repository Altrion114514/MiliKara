"""Standalone loopback-only HTTPS transfer exercise. Never imported by the product."""
import argparse
import json
import ssl
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kara_align.runtime_pack import MIB, fetch, digest, validate, require
from kara_align import __version__


def run(a):
    m = json.loads(a.manifest.read_bytes())
    validate(m, m["build_id"], m["wheel_sha256"], __version__)
    parts = {"/" + p["name"]:p for p in m["parts"]}
    count = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in parts:
                return self.send_error(404)
            p = parts[self.path]
            n = p["bytes"]
            start = int(self.headers.get("Range","bytes=0-")[6:-1])
            if not 0 <= start < n:
                return self.send_error(416)
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range",f"bytes {start}-{n-1}/{n}")
            self.send_header("ETag",'"'+p["sha256"]+'"')
            self.send_header("Content-Length",str(n-start))
            self.end_headers()
            with (a.manifest.parent/p["name"]).open("rb") as f:
                f.seek(start)
                try:
                    while b := f.read(MIB):
                        self.wfile.write(b)
                        count.append(len(b))
                except OSError:
                    pass

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(a.cert,a.key)
    a.cache.mkdir(parents=True,exist_ok=False)
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        server.socket = ctx.wrap_socket(server.socket,server_side=True)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        urls = [f"https://127.0.0.1:{server.server_port}/"]
        def stop(n):
            if n >= 4*MIB:
                raise InterruptedError()
        try:
            for i, p in enumerate(m["parts"]):
                path = a.cache/p["name"]
                def client():
                    return httpx.Client(verify=ssl.create_default_context(cafile=str(a.cert)),trust_env=False)
                if not i:
                    try:
                        with client() as c:
                            fetch(c,urls,p,path,lambda:None,stop)
                    except InterruptedError:
                        print("cancelled",path.stat().st_size,flush=True)
                with client() as c:
                    fetch(c,urls,p,path,lambda:None,lambda n:None)
                require(digest(path)==p["sha256"],"transfer mismatch")
                print(p,flush=True)
        finally:
            server.shutdown()
    print("HTTPS OK",dict(server_bytes=sum(count),verified_bytes=m["bytes"]))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for name in ("manifest","cache","cert","key"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
