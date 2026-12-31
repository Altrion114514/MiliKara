"""No test signatures or alternate sources are compiled into the desktop."""
import json
import shutil
import stat
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

from kara_align import __version__, ffdl
from kara_align.runtime_pack import (ENTRY, SCHEMA, Rejected, assemble, digest, encode, extract, fetch,
                                     safe_name, sha, validate)
from kara_align.runtime_a import Manager, lease, save


def nothing(*args):
    pass


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root, medium = tmp_path / "中文 基座", tmp_path / "media"
    monkeypatch.delenv("KARA_ALIGN_MODELS", raising=False)
    root.mkdir()
    medium.mkdir()
    rid = "cuda-demo"
    archive = tmp_path/"a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(ENTRY, b"fake")
    data = archive.read_bytes()
    parts = []
    for i, raw in enumerate((data[:5], data[5:]), 1):
        p = medium / f"{rid}.zip.{i:03d}"
        p.write_bytes(raw)
        parts.append(dict(name=p.name, bytes=len(raw), index=i, sha256=sha(raw)))
    files = {ENTRY:[4,sha(b"fake")]}
    m = dict(schema=SCHEMA, build_id="demo", runtime_id=rid, vendor="cuda", platform="win-amd64",
             abi="cp312", app=__version__, python="3.12.9", torch="demo", driver="570", architectures=["sm89"],
             wheel_sha256="a"*64, lock_sha256="b"*64, parts=parts, files=files, entry=ENTRY, sources=[],
             files_sha256=sha(encode(files)), bytes=len(data), sha256=sha(data), unpacked=4)
    manifest = medium/(rid+".json")
    save(manifest, m)
    shutil.copy(manifest, root)
    save(root/"runtimes.json", dict(build_id="demo", wheel_sha256="a"*64, pins={rid:digest(manifest)}))
    (root / ENTRY).parent.mkdir(parents=True, exist_ok=True)
    (root / ENTRY).write_bytes(b"stub")
    return Manager(root, tmp_path/"中文 用户"), manifest, m


@pytest.mark.parametrize("path", ["python/../bad", "python/./bad", "C:/bad", "python/con.txt",
                                  "python/a:b", "python/x ", "python/a\\..\\b", "/root", "python//f"])
def test_bad_path(path):
    with pytest.raises(Rejected):
        safe_name(path)


@pytest.mark.parametrize("key,value", [("app","0"),("platform","mac"),("abi","cp311"),("build_id","older"),
                                        ("unpacked",3),("sources",["http://foreign/"]),("entry","other")])
def test_mismatch(sample,key,value):
    _,_,m = sample
    with pytest.raises(Rejected):
        validate(dict(m, **{key:value}), "demo", "a"*64, __version__)


@pytest.mark.parametrize("what", ["missing","byte","short","manifest","duplicate","space","hash"])
def test_corruption_never_probes(sample, what, monkeypatch):
    manager, manifest, m = sample
    part = manifest.parent / m["parts"][0]["name"]
    if what=="missing":
        part.unlink()
    elif what=="byte":
        part.write_bytes(b"Z"+part.read_bytes()[1:])
    elif what=="short":
        part.write_bytes(b"")
    elif what=="manifest":
        manifest.write_bytes(b"{}")
    elif what=="space":
        monkeypatch.setattr(shutil, "disk_usage", lambda _: type("S",(),{"free":0}))
    elif what=="hash":
        (manager.root / manifest.name).write_bytes(b"{}")
        with pytest.raises(Rejected):
            Manager(manager.root, manager.folder.parent.parent)
        return
    else:
        m["parts"][1]=m["parts"][0]
        with pytest.raises(Rejected):
            validate(m,"demo","a"*64,__version__)
        return
    monkeypatch.setattr(manager, "test", lambda *a:pytest.fail("executed unverified code"))
    with pytest.raises((Rejected, FileNotFoundError)):
        manager.install("cuda-demo",0,manifest,0,nothing,nothing)
    assert manager.state()["current"]=="cpu" and not manager.folder_for("cuda-demo").exists()


def test_archive_link_and_case_collision(sample,tmp_path):
    _,_,m=sample
    stage=tmp_path/"stage"
    stage.mkdir()
    info=zipfile.ZipInfo(ENTRY)
    info.external_attr=stat.S_IFLNK << 16
    with zipfile.ZipFile(tmp_path/"bad","w") as z:
        z.writestr(info,"fake")
    with pytest.raises(Rejected):
        extract(tmp_path/"bad",stage,m,nothing,nothing)
    m["files"]["python/PYTHON.exe"] = [4,sha(b"fake")]
    m["files_sha256"]=sha(encode(m["files"]))
    m["unpacked"]=8
    with pytest.raises(Rejected):
        validate(m,"demo","a"*64,__version__)


def installed(sample,monkeypatch):
    manager, manifest, m = sample
    rid=m["runtime_id"]
    monkeypatch.setattr(manager, "test", nothing)
    manager.install(rid,0,manifest,0,nothing,nothing)
    save(manager.folder/(rid+".probe"),dict(
        sha256=m["sha256"],card=0,status="ok",
        probe={"device":"Fake GPU","vendor":m["vendor"],"matrix":3680,"nms":True},
    ))
    return manager,rid


def test_select_two_phase_and_rescue(sample,monkeypatch):
    mgr,rid=installed(sample,monkeypatch)
    assert mgr.start()["runtime_id"]=="cpu"
    mgr.activate(rid,0,"session")
    assert mgr.start(readonly=True)["runtime_id"]=="cpu"
    s=mgr.start("session")
    assert s["runtime_id"]==rid and mgr.state()["current"]=="cpu"
    with pytest.raises(Rejected):
        mgr.commit(s,"other")
    mgr.commit(s,"session")
    assert mgr.start()["runtime_id"]==rid
    with pytest.raises(Rejected):
        mgr.remove(rid)
    assert mgr.start(force=True)["runtime_id"]=="cpu"
    mgr.activate(rid,0,"session")
    assert mgr.start("interrupted")["runtime_id"]=="cpu"
    assert mgr.state()["failed"]==rid and mgr.state()["pending"] is None
    mgr.remove(rid)
    assert not mgr.folder_for(rid).exists()


def test_tamper_after_commit(sample,monkeypatch):
    mgr,rid=installed(sample,monkeypatch)
    mgr.activate(rid,0,"ok")
    mgr.commit(mgr.start("ok"),"ok")
    (mgr.folder_for(rid)/ENTRY).write_bytes(b"evil")
    assert mgr.start()["runtime_id"]=="cpu"
    assert mgr.state()["failed"]==rid
    mgr.file.write_text("{")
    assert mgr.start()["runtime_id"]=="cpu"


def test_replace_directory(sample,monkeypatch,tmp_path):
    mgr,rid=installed(sample,monkeypatch)
    path=mgr.folder_for(rid)
    path.rename(tmp_path/"original")
    path.mkdir()
    (path/"keep").touch()
    with pytest.raises(Rejected):
        mgr.remove(rid)
    assert (path/"keep").exists()


@pytest.mark.skipif(sys.platform!="win32",reason="Windows lock")
def test_instance_busy(sample):
    mgr,_,_=sample
    with lease(mgr.folder),pytest.raises(Rejected),lease(mgr.folder):
        pass


@pytest.mark.parametrize("mode", ["partial","ignore","changed","wrongrange","mirror","corrupt","redirect"])
def test_http_ranges(tmp_path,mode):
    path=tmp_path/"part.001"
    path.write_bytes(b"abc")
    path.with_suffix(".etag").write_text('"x"')
    calls=[]
    def transport(req):
        calls.append(req)
        if len(calls)==1:
            assert req.headers["range"]=="bytes=3-" and req.headers["if-range"]=='"x"'
            if mode=="mirror":
                raise httpx.ConnectError("offline")
            if mode in ("partial","changed","wrongrange"):
                return httpx.Response(206,headers={"etag":'"z"' if mode=="changed" else '"x"',
                    "Content-Range":"bytes 1-3/6" if mode=="wrongrange" else "bytes 3-5/6"},
                    stream=httpx.ByteStream(b"def"))
            if mode=="corrupt":
                return httpx.Response(200,stream=httpx.ByteStream(b"badbad"))
            if mode=="redirect":
                return httpx.Response(302,headers={"location":"https://other/"})
        if mode in ("changed","wrongrange","corrupt"):
            assert "range" not in req.headers
        return httpx.Response(200,stream=httpx.ByteStream(b"abcdef"))
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        fetch(client, ["https://a/","https://b/"], dict(bytes=6,sha256=sha(b"abcdef"),name=path.name),path,nothing,nothing)
    assert path.read_bytes()==b"abcdef"
    assert all(req.url.host in ("a","b") for req in calls)
    if mode=="mirror":
        assert calls[-1].url.host=="b"


@pytest.mark.parametrize("partial", ["none","ffmpeg","ffprobe"])
def test_ffmpeg_retry_cache(monkeypatch,tmp_path,partial):
    from kara_align.audio import io
    monkeypatch.setenv("KARA_ALIGN_HOME",str(tmp_path))
    monkeypatch.setenv("KARA_ALIGN_FFMPEG","configured")
    assert io.ffmpeg_path()==ffdl.ensure_ffmpeg()=="configured"
    monkeypatch.delenv("KARA_ALIGN_FFMPEG")
    monkeypatch.setattr(shutil,"which",lambda name:"from-path")
    assert io.ffmpeg_path()==ffdl.ensure_ffmpeg()=="from-path"
    monkeypatch.setattr(shutil,"which",lambda name:None)
    folder=ffdl.bin_dir()
    folder.mkdir()
    if partial!="none":
        (folder/ffdl._exe_name(partial)).touch()
    calls=[]
    def deliver(dest,say):
        calls.append(True)
        if len(calls)==1:
            raise OSError("offline")
        for name in ("ffmpeg","ffprobe"):
            (dest/ffdl._exe_name(name)).touch()
    monkeypatch.setattr(ffdl,"_download",deliver)
    monkeypatch.setattr(ffdl.subprocess,"run",lambda *a,**kw:type("R",(),{"returncode":0}))
    with pytest.raises(ffdl.FFmpegDownloadError):
        ffdl.ensure_ffmpeg()
    assert ffdl.ensure_ffmpeg()==ffdl.ensure_ffmpeg()==ffdl.cached_ffmpeg()
    assert len(calls)==2


@pytest.mark.skipif(sys.platform!="win32",reason="installed desktop")
def test_desktop_capability_and_busy(sample,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from kara_align.web import runtime_api
    mgr,_,_=sample
    app=FastAPI()
    app.state.desktop=False
    assert not runtime_api.register(app,None)
    app.state.desktop=True
    app.state.request_exit=lambda code:None
    monkeypatch.setattr(runtime_api,"Manager",lambda root,**kw:mgr)
    monkeypatch.setattr(sys,"executable",str(mgr.root/ENTRY))
    for key,value in dict(RUNTIME_ROOT=str(mgr.root),BOOT="boot",SESSION="session",DESKTOP_TOKEN="desktop",
                          PACKAGE="cpu",CAPABILITY="test",INSTALL_MODE="installed").items():
        monkeypatch.setenv("MILIKARA_"+key,value)
    busy=["queued"]
    assert runtime_api.register(app,lambda req:{"tasks":busy})
    url="/api/desktop/runtime"
    body={"op":"activate","runtime":"cpu"}
    headers={"origin":"http://127.0.0.1:8765","x-runtime-key":"test"}
    def client(host="127.0.0.1"):
        return TestClient(app,base_url=headers["origin"],client=(host,3000))
    with client() as c:
        assert c.post(url,json=body,headers={"x-milikara-desktop":"1"}).status_code==403
        assert c.post(url,json=body,headers={**headers,"origin":"http://evil"}).status_code==403
        assert c.post(url,json=body,headers={**headers,"x-runtime-key":"other"}).status_code==403
        assert c.post(url,json={**body,"path":"c:/foo"},headers=headers).status_code==422
        assert c.post(url,json=body,headers=headers).status_code==409
        assert c.post(url,json=None,headers=headers).json()["current"]=="cpu"
        assert c.post("/api/desktop/update",headers=headers).status_code==409
        busy.clear()
        with client("192.0.2.1") as remote:
            assert remote.post(url,json=body,headers=headers).status_code==403
        assert c.post(url,json=body,headers=headers).status_code==200
        assert c.post(url,json=body,headers=headers).status_code==409
        assert c.post("/api/jobs").status_code==409


def test_cache_env_redirects_away_from_readonly_and_runtime(tmp_path, monkeypatch):
    from kara_align.audio import separation as sep
    from kara_align.align.backends import rocm_fallback
    from kara_align.reading import asr_cpu_worker
    from kara_align.runtime_a import environment

    root = tmp_path / "app"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("MILIKARA_INSTALL_MODE", "installed")
    monkeypatch.setenv("MILIKARA_RUNTIME_ROOT", str(root))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(root / "bad-numba"))
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(home / "gpu-runtime" / "bad-pyc"))

    for env in (
        environment("", home=home, root=root),
        sep._child_env(cpu_only=True),
        rocm_fallback._worker_environment(),
        asr_cpu_worker._worker_environment(),
    ):
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert Path(env["NUMBA_CACHE_DIR"]).resolve().is_relative_to((home / "cache" / "numba").resolve())
        assert Path(env["PYTHONPYCACHEPREFIX"]).resolve().is_relative_to((home / "cache" / "pycache").resolve())


def test_safe_rmtree_and_reclaim_stale_reject_junction(sample, tmp_path):
    from kara_align.runtime_pack import safe_rmtree
    import _winapi

    mgr, _, _ = sample
    # Valid owned stale dir is reclaimed
    stale = mgr.folder / "install-0123456789abcdef"
    stale.mkdir()
    (stale / "part.bin").write_bytes(b"123")
    st = stale.stat()
    save(mgr.folder / (stale.name + ".owner"), [st.st_dev, st.st_ino])
    # Unowned stale dir must never be touched
    unowned = mgr.folder / "remove-fedcba9876543210"
    unowned.mkdir()
    (unowned / "keep.txt").write_text("keep")

    reclaimed = mgr.reclaim_stale()
    assert stale.name in reclaimed and not stale.exists()
    assert (unowned / "keep.txt").exists()

    if sys.platform == "win32":
        target = tmp_path / "outside-target"
        target.mkdir()
        (target / "precious.txt").write_text("do not delete")
        evil_dir = tmp_path / "evil-parent"
        evil_dir.mkdir()
        junc = evil_dir / "link"
        _winapi.CreateJunction(str(target), str(junc))
        with pytest.raises(Rejected):
            safe_rmtree(evil_dir)
        assert (target / "precious.txt").exists()


def test_verify_rejects_replaced_dir_and_remove_handles_lock(sample, monkeypatch, tmp_path):
    mgr, rid = installed(sample, monkeypatch)
    path = mgr.folder_for(rid)
    # Lock file prevents rename on Windows -> readable Rejected, directory intact
    if sys.platform == "win32":
        with (path / ENTRY).open("rb"):
            with pytest.raises(Rejected, match="占用"):
                mgr.remove(rid)
        assert path.exists()
    # Replace directory with foreign dir -> verify rejects
    path.rename(tmp_path / "orig")
    path.mkdir()
    (path / ENTRY).parent.mkdir(parents=True, exist_ok=True)
    (path / ENTRY).write_bytes(b"fake")
    with pytest.raises(Rejected, match="替换"):
        mgr.verify(rid)


def test_cancel_during_install_cleans_temp_and_keeps_cpu(sample, monkeypatch):
    mgr, manifest, m = sample
    calls = 0

    def cancel_after_one():
        nonlocal calls
        calls += 1
        if calls > 2:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        mgr.install(m["runtime_id"], 0, manifest, 0, cancel_after_one, nothing)
    assert mgr.state()["current"] == "cpu"
    assert not mgr.folder_for(m["runtime_id"]).exists()
    assert not [p for p in mgr.folder.iterdir() if p.name.startswith("install-")]


def test_fetch_recovers_after_mid_stream_drop_and_mirror_etag_change(tmp_path):
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    payload = b"0123456789ABCDEF" * 4096  # 64 KiB
    expected_sha = sha(payload)
    first_drop = [True]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng:
                start = int(rng.split("=")[1].rstrip("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
            else:
                start = 0
                self.send_response(200)
            self.send_header("ETag", '"v1"')
            self.send_header("Content-Length", str(len(payload) - start))
            self.end_headers()
            if start == 0 and first_drop[0]:
                first_drop[0] = False
                self.wfile.write(payload[:16384])
                self.wfile.flush()
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return
            self.wfile.write(payload[start:])

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        out = tmp_path / "drop.001"
        with httpx.Client(timeout=5, trust_env=False) as c:
            fetch(c, [f"http://127.0.0.1:{srv.server_port}/"],
                  {"name": "drop.001", "bytes": len(payload), "sha256": expected_sha},
                  out, nothing, nothing)
        assert out.read_bytes() == payload
    finally:
        srv.shutdown()
        srv.server_close()


def test_long_path_install_verify_remove(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows long paths")
    from kara_align.runtime_pack import win_io

    deep_home = tmp_path / ("d" * 60) / ("e" * 60) / ("f" * 60) / ("g" * 60)
    win_io(deep_home).mkdir(parents=True, exist_ok=True)
    assert len(str(deep_home)) > 240
    root = tmp_path / "app"
    medium = tmp_path / "med"
    root.mkdir()
    medium.mkdir()
    rid = "cuda-long"
    archive = tmp_path / "long.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(ENTRY, b"long-payload")
    data = archive.read_bytes()
    p = medium / f"{rid}.zip.001"
    p.write_bytes(data)
    files = {ENTRY: [len(b"long-payload"), sha(b"long-payload")]}
    m = dict(schema=SCHEMA, build_id="demo", runtime_id=rid, vendor="cuda", platform="win-amd64",
             abi="cp312", app=__version__, python="3.12.9", torch="demo", driver="570", architectures=["sm89"],
             wheel_sha256="a"*64, lock_sha256="b"*64,
             parts=[dict(name=p.name, bytes=len(data), index=1, sha256=sha(data))],
             files=files, entry=ENTRY, sources=[], files_sha256=sha(encode(files)),
             bytes=len(data), sha256=sha(data), unpacked=len(b"long-payload"))
    manifest = medium / (rid + ".json")
    save(manifest, m)
    shutil.copy(manifest, root)
    save(root / "runtimes.json", dict(build_id="demo", wheel_sha256="a"*64, pins={rid: digest(manifest)}))

    mgr = Manager(root, deep_home)
    monkeypatch.setattr(mgr, "test", nothing)
    mgr.install(rid, 0, manifest, 0, nothing, nothing)
    assert mgr.verify(rid) == mgr.folder / rid / ENTRY
    mgr.remove(rid)
    assert not win_io(mgr.folder / rid).exists()


def test_build_change_overlay_skip_and_obsolete_cleanup(sample, monkeypatch, tmp_path):
    from kara_align import desktop_update

    mgr, rid = installed(sample, monkeypatch)
    mgr.activate(rid, 0, "ok")
    mgr.commit(mgr.start("ok"), "ok")

    # Poisoned higher-version overlay is completely skipped in managed mode
    odir = mgr.home / "app-overlay"
    (odir / "current" / "site-packages" / "kara_align").mkdir(parents=True)
    (odir / "version.json").write_text(json.dumps({"version": "9.9.9"}), "utf-8")
    monkeypatch.setenv("KARA_ALIGN_HOME", str(mgr.home))
    monkeypatch.setenv("MILIKARA_PACKAGE", rid)
    info = desktop_update.overlay_info()
    assert info["overlay_active"] is False and info["overlay_skipped"] is True and info["can_rollback"] is False
    monkeypatch.delenv("MILIKARA_PACKAGE")

    # Simulate base upgrade to build_id=demo2
    root2 = mgr.root
    save(root2 / "runtimes.json", dict(build_id="demo2", wheel_sha256="a"*64, pins={}))
    mgr2 = Manager(root2, mgr.home)
    st = mgr2.state()
    assert st["current"] == "cpu" and "demo2" in st["error"]
    assert rid in mgr2.obsolete_packs()
    mgr2.remove(rid)
    assert not mgr2.obsolete_packs()


def test_identity_requires_host_token_and_two_homes_isolated(sample, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from kara_align.web import runtime_api

    mgr, _, _ = sample
    app = FastAPI()
    app.state.desktop = True
    app.state.request_exit = lambda code: None
    monkeypatch.setattr(runtime_api, "Manager", lambda root, **kw: mgr)
    monkeypatch.setattr(sys, "executable", str(mgr.root / ENTRY))
    for key, value in dict(RUNTIME_ROOT=str(mgr.root), BOOT="boot", SESSION="session", DESKTOP_TOKEN="secret-tok",
                           PACKAGE="cpu", CAPABILITY="cap-tok", INSTALL_MODE="installed").items():
        monkeypatch.setenv("MILIKARA_" + key, value)
    assert runtime_api.register(app, lambda req: {"tasks": []})
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234)) as c:
        assert c.get("/api/desktop/identity").status_code == 403
        assert c.get("/api/desktop/identity", headers={"x-milikara-desktop-token": "wrong"}).status_code == 403
        r = c.get("/api/desktop/identity", headers={"x-milikara-desktop-token": "secret-tok"})
        assert r.status_code == 200 and r.json()["boot"] == "boot"

    # Two isolated user homes do not share selection state
    other_home = tmp_path / "other-user"
    mgr_b = Manager(mgr.root, other_home)
    assert mgr_b.file != mgr.file
    assert mgr_b.state()["current"] == "cpu"


def test_rocm_package_validator_requires_per_arch_and_family():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "windows"))
    from runtime_build import ARCH, ROCM_CORE_PACKAGES, ROCM_FAMILIES, verify_rocm_packages

    good = {name: "2.15.0+rocm10.2.0" for name in ROCM_CORE_PACKAGES}
    for arch in ARCH:
        good[f"amd-torch-device-{arch}"] = "2.15.0+rocm10.2.0"
        good[f"rocm-sdk-device-{arch}"] = "10.2.0"
    for fam in ROCM_FAMILIES:
        good[f"amd_torch_device_{fam.replace('-', '_')}"] = "2.15.0+rocm10.2.0"
    verify_rocm_packages(good)

    missing_sdk = dict(good)
    del missing_sdk["rocm-sdk-device-gfx1151"]
    with pytest.raises(Rejected, match="rocm-sdk-device-gfx1151"):
        verify_rocm_packages(missing_sdk)

    # Substring spoof must not satisfy exact package check
    spoof_sdk = dict(missing_sdk)
    spoof_sdk["fake-rocm-sdk-device-gfx1151-wrapper"] = "1.0"
    with pytest.raises(Rejected, match="rocm-sdk-device-gfx1151"):
        verify_rocm_packages(spoof_sdk)

    missing_family = dict(good)
    del missing_family["amd_torch_device_gfx115x"]
    with pytest.raises(Rejected, match="amd-torch-device-gfx115x"):
        verify_rocm_packages(missing_family)

    missing_core = dict(good)
    del missing_core["rocm-sdk-core"]
    with pytest.raises(Rejected, match="rocm-sdk-core"):
        verify_rocm_packages(missing_core)


@pytest.mark.parametrize("bad_json", ["null", "[]", '"broken"', "123", "true"])
def test_corrupt_selection_non_dict_rescues_cpu_and_force_cpu_independent(sample, bad_json):
    mgr, _, _ = sample
    mgr.file.write_text(bad_json, encoding="utf-8")
    st = mgr.state()
    assert st["current"] == "cpu" and "损坏" in st["error"]
    res_force = mgr.start(force=True)
    assert res_force["runtime_id"] == "cpu" and res_force["vendor"] == "cpu"
    mgr.file.write_text(bad_json, encoding="utf-8")
    res_start = mgr.start()
    assert res_start["runtime_id"] == "cpu"
    assert json.loads(mgr.file.read_text(encoding="utf-8"))["current"] == "cpu"


def test_corrupt_manifest_and_index_disable_gpu_without_blocking_cpu_rescue(sample):
    mgr, manifest, _ = sample
    # Corrupt single GPU manifest
    (mgr.root / manifest.name).write_bytes(b"{corrupt")
    degraded = Manager(mgr.root, mgr.home, strict_manifests=False)
    assert "cuda-demo" in degraded.manifest_errors
    assert "cuda-demo" not in degraded.packs
    assert degraded.start(force=True)["runtime_id"] == "cpu"
    with pytest.raises(Rejected):
        degraded.activate("cuda-demo", 0, "sess")
    # Corrupt runtimes.json itself
    (mgr.root / "runtimes.json").write_bytes(b"null")
    degraded2 = Manager(mgr.root, mgr.home, strict_manifests=False)
    assert degraded2.build == "degraded"
    assert "runtimes.json" in degraded2.manifest_errors
    assert degraded2.start()["runtime_id"] == "cpu"
    assert degraded2.start(force=True)["runtime_id"] == "cpu"


def test_failed_cancelled_and_quarantined_reprobe_invalidates_old_probe(sample, monkeypatch):
    import kara_align.runtime_a as ra

    real_test = ra.Manager.test
    mgr, rid = installed(sample, monkeypatch)
    monkeypatch.setattr(mgr, "test", real_test.__get__(mgr, ra.Manager))
    # Initial valid probe allows activate
    assert mgr.checked(rid, 0) is not None

    # Failed re-probe persistently deletes .probe and blocks activate
    def fail_preflight(*args, **kwargs):
        raise Rejected("mock probe failure")

    monkeypatch.setattr(ra, "preflight", fail_preflight)
    with pytest.raises(Rejected, match="mock probe failure"):
        mgr.test(rid, 0, nothing)
    assert not (mgr.folder / (rid + ".probe")).exists()
    assert mgr.checked(rid, 0) is None
    with pytest.raises(Rejected, match="预检"):
        mgr.activate(rid, 0, "sess")

    # Restore valid probe, then cancel during re-probe
    m = mgr.packs[rid]
    valid_probe = dict(card=0, sha256=m["sha256"], status="ok",
                       probe={"device": "Fake GPU", "vendor": m["vendor"], "matrix": 3680, "nms": True})
    save(mgr.folder / (rid + ".probe"), valid_probe)
    def cancel_preflight(*args, **kwargs):
        raise InterruptedError()

    monkeypatch.setattr(ra, "preflight", cancel_preflight)
    with pytest.raises(InterruptedError):
        mgr.test(rid, 0, nothing)
    assert not (mgr.folder / (rid + ".probe")).exists()
    with pytest.raises(Rejected, match="预检"):
        mgr.activate(rid, 0, "sess")

    # Quarantine via fail(): even if a stale pre-quarantine .probe is restored, it is rejected
    mgr.fail(rid, "simulated startup crash")
    save(mgr.folder / (rid + ".probe"), valid_probe)
    assert mgr.checked(rid, 0) is None
    assert mgr.last_probe(rid) == (None, None)
    with pytest.raises(Rejected, match="预检"):
        mgr.activate(rid, 0, "sess")

    # A fresh passing re-probe after quarantine clears the epoch and allows activate
    def ok_preflight(*args, **kwargs):
        return dict(
            python=m["python"], torch=m["torch"], torchvision=m.get("torchvision", "demo"),
            transformers=m.get("transformers", "demo"), separator=m.get("separator", "demo"),
            device="Fake GPU", vendor=m["vendor"], matrix=3680, nms=True,
        )

    m.setdefault("torchvision", "demo")
    m.setdefault("transformers", "demo")
    m.setdefault("separator", "demo")
    monkeypatch.setattr(ra, "preflight", ok_preflight)
    mgr.test(rid, 0, nothing)
    assert mgr.checked(rid, 0) is not None
    mgr.activate(rid, 0, "sess-ok")
    assert mgr.state()["pending"] == rid


def test_runtime_index_verify_installed_base_checks_dual_pins_and_wheel(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "windows"))
    from runtime_index import verify_installed_base

    deliv = tmp_path / "deliv"
    inst = tmp_path / "inst"
    deliv.mkdir()
    (inst / "python/Lib/site-packages").mkdir(parents=True)

    wheel = deliv / "milikara-1.3.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("kara_align/__init__.py", b"__version__ = '1.3.0'\n")
    wheel_sha = digest(wheel)
    target = inst / "python/Lib/site-packages/kara_align/__init__.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"__version__ = '1.3.0'\n")

    archive = tmp_path / "pkg.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(ENTRY, b"stub")
    data = archive.read_bytes()
    files = {ENTRY: [4, sha(b"stub")]}
    files_sha = sha(encode(files))
    save(deliv / "cuda-p3.files.json", files)
    lock_obj = dict(build_id="p3", wheel_sha256=wheel_sha, files_sha256=files_sha)
    save(deliv / "cuda-p3.lock.json", lock_obj)
    save(deliv / "cpu-p3.files.json", files)
    save(deliv / "cpu-p3.lock.json", lock_obj)
    (deliv / "cuda-p3.zip.001").write_bytes(data)

    m_cuda = dict(
        schema=SCHEMA, build_id="p3", runtime_id="cuda-p3", vendor="cuda", platform="win-amd64",
        abi="cp312", app=__version__, python="3.12.9", torch="demo", driver="570", architectures=["sm89"],
        wheel_sha256=wheel_sha, lock_sha256=digest(deliv / "cuda-p3.lock.json"),
        parts=[dict(name="cuda-p3.zip.001", bytes=len(data), index=1, sha256=sha(data))],
        files=files, entry=ENTRY, sources=[], files_sha256=files_sha,
        bytes=len(data), sha256=sha(data), unpacked=4,
    )
    save(deliv / "cuda-p3.json", m_cuda)
    shutil.copy(deliv / "cuda-p3.json", inst / "cuda-p3.json")
    save(inst / "install-mode.json", {"install_mode": "installed", "variant": "cpu", "runtime_mode": "managed"})
    save(inst / "version.json", {"version": __version__, "platform": "windows", "variant": "cpu", "runtime_mode": "managed"})
    save(inst / "runtimes.json", {"build_id": "p3", "wheel_sha256": wheel_sha,
                                  "pins": {"cuda-p3": digest(deliv / "cuda-p3.json")}})

    # Preflight accepts single cuda pin
    info = verify_installed_base(inst, deliv, preflight=True)
    assert info["vendors"] == ["cuda"]
    # Stray pack file in delivery directory is rejected
    stray = deliv / "cuda-old.zip.001"
    stray.write_bytes(b"stray")
    with pytest.raises(Rejected, match="混杂"):
        verify_installed_base(inst, deliv, preflight=True)
    stray.unlink()
    # Formal rejects single pin
    with pytest.raises(Rejected, match="both cuda and rocm"):
        verify_installed_base(inst, deliv, preflight=False)
    # Tampered wheel file is rejected
    target.write_bytes(b"__version__ = '0.0.0'\n")
    with pytest.raises(Rejected, match="wheel file mismatch"):
        verify_installed_base(inst, deliv, preflight=True)


def test_corrupt_owner_and_unwritable_selection_never_block_force_cpu(sample, monkeypatch):
    import kara_align.runtime_a as ra

    mgr, rid = installed(sample, monkeypatch)
    # 1. Corrupt/truncated install-*.owner JSON must not crash reclaim_stale() or broker(force=True)
    bad_dir = mgr.folder / "install-0123456789abcdef"
    bad_dir.mkdir()
    (bad_dir / "keep.txt").write_text("preserve", encoding="utf-8")
    (mgr.folder / "install-0123456789abcdef.owner").write_text("{truncated", encoding="utf-8")
    reclaimed = mgr.reclaim_stale()
    assert bad_dir.name not in reclaimed and (bad_dir / "keep.txt").exists()
    assert any(bad_dir.name in w for w in mgr.reclaim_warnings)

    # 2. Activate a pending GPU transaction, then make selection.json save fail with PermissionError
    mgr.activate(rid, 0, "old-sess")
    pending_before = mgr.file.read_text(encoding="utf-8")

    orig_save = ra.save
    def denied_save(path, data):
        if Path(path) == mgr.file:
            raise PermissionError("locked selection.json")
        return orig_save(path, data)

    monkeypatch.setattr(ra, "save", denied_save)
    sel = mgr.start(session="force-sess", force=True)
    assert sel["runtime_id"] == "cpu" and sel["forced"] is True and sel["ephemeral_cpu"] is True
    assert sel["persisted"] is False and "写入失败" in sel["reason"]
    # commit() on forced/ephemeral CPU must never commit the stale pending transaction
    mgr.commit(sel, "force-sess")
    assert mgr.file.read_text(encoding="utf-8") == pending_before


def test_probe_invalidation_persists_revocation_and_rejects_missing_device(sample, monkeypatch):
    import kara_align.runtime_a as ra

    real_test = ra.Manager.test
    mgr, rid = installed(sample, monkeypatch)
    monkeypatch.setattr(mgr, "test", real_test.__get__(mgr, ra.Manager))
    m = mgr.packs[rid]
    probe_file = mgr.folder / (rid + ".probe")

    # Missing device field in .probe is rejected cleanly without KeyError
    save(probe_file, dict(card=0, sha256=m["sha256"], status="ok",
                          probe={"vendor": m["vendor"], "matrix": 3680, "nms": True}))
    assert mgr.checked(rid, 0) is None
    assert mgr.last_probe(rid) == (None, None)

    # Restore valid probe, then block both unlink and overwrite
    save(probe_file, dict(card=0, sha256=m["sha256"], status="ok",
                          probe={"device": "Fake GPU", "vendor": m["vendor"], "matrix": 3680, "nms": True}))
    orig_unlink = Path.unlink
    orig_save = ra.save
    def block_unlink(self, *a, **kw):
        if self.name == probe_file.name:
            raise PermissionError("locked probe")
        return orig_unlink(self, *a, **kw)
    def block_probe_save(path, data):
        if Path(path).name == probe_file.name:
            raise PermissionError("locked probe")
        return orig_save(path, data)
    monkeypatch.setattr(Path, "unlink", block_unlink)
    monkeypatch.setattr(ra, "save", block_probe_save)
    with pytest.raises(Rejected, match="无法清除旧预检记录"):
        mgr.test(rid, 0, nothing)

    # Fresh Manager instance still rejects the stale unreadable/undeletable .probe via selection.json revocation
    mgr2 = Manager(mgr.root, mgr.home)
    assert mgr2.checked(rid, 0) is None
    assert mgr2.last_probe(rid) == (None, None)
    with pytest.raises(Rejected, match="预检"):
        mgr2.activate(rid, 0, "after-revoke")


def test_preflight_timeout_terminates_child(tmp_path):
    from kara_align.runtime_a import preflight

    stub = tmp_path / "hang.py"
    stub.write_text("import time; time.sleep(30)")
    with pytest.raises(Rejected, match="超时"):
        preflight(Path(sys.executable), "cpu", 0, nothing, timeout=0.6) if False else _call_hanging_preflight(tmp_path)


def _call_hanging_preflight(tmp_path):
    from kara_align.runtime_a import preflight
    import subprocess as sp

    orig = sp.Popen

    def slow_popen(cmd, **kw):
        return orig([sys.executable, "-c", "import time; time.sleep(30)"], **kw)

    sp.Popen = slow_popen
    try:
        preflight(Path(sys.executable), "cpu", 0, nothing, timeout=0.6)
    finally:
        sp.Popen = orig
