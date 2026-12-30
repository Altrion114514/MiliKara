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
    save(manager.folder/(rid+".probe"),dict(sha256=m["sha256"],card=0,probe={"matrix":3680}))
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
    monkeypatch.setattr(runtime_api,"Manager",lambda root:mgr)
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
