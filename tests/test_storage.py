"""Disk space: sizes per project and part, cleaning exports / stems / cache / leftovers, and replaced
files no longer left behind."""

import os
import time

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from kara_align import service as S
from kara_align import storage
from kara_align.web.server import create_app


def _wav(path, seconds=3.0, seed=0):
    x = (np.random.default_rng(seed).standard_normal(int(22050 * seconds)) * 0.05).astype(np.float32)
    sf.write(path, x, 22050)
    return path


def _age(path, seconds=3600):
    t = time.time() - seconds
    os.utime(path, (t, t))


def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    root = tmp_path / "projects"
    c = TestClient(create_app(root))
    ws = c.app.state.workspace
    h = ws.create("song", "plain")
    S.add_audio(h, _wav(tmp_path / "a.wav"), "original")
    S.add_audio(h, _wav(tmp_path / "v.wav", seed=1), "vocals")
    S.add_audio(h, _wav(tmp_path / "i.wav", seed=2), "instrumental")
    from kara_align import settings as AS

    AS.update({"export_dir": str(h.dir / "exports")})  # a custom folder inside the project
    (h.dir / "exports").mkdir(exist_ok=True)
    (h.dir / "exports" / "song-karaoke.mp4").write_bytes(b"v" * 5000)
    (h.dir / "exports" / "song-mix.flac").write_bytes(b"m" * 3000)
    return c, ws, h


def test_sizes_and_cleaning_a_project(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    listed = c.get("/api/projects").json()
    assert listed[0]["size"] == storage.size_of(h.dir)
    st = c.get("/api/storage").json()
    p = st["projects"][0]
    assert p["name"] == "song" and p["stems"] and not p["busy"]
    assert p["parts"]["exports"] == 8000 and p["parts"]["media"] > 0 and p["parts"]["stems"] > 0
    assert sum(p["parts"].values()) == p["size"]
    assert {e["filename"]: e["size"] for e in p["exports"]} == {"song-karaoke.mp4": 5000, "song-mix.flac": 3000}
    assert st["disk"]["free"] > 0 and st["projects_size"] == p["size"]
    # one exported file, then the stems (the original stays)
    r = c.post(f"/api/projects/{h.project.id}/storage/clean", json={"exports": ["song-mix.flac"]}).json()
    assert r["freed"] == 3000 and [e["filename"] for e in r["projects"][0]["exports"]] == ["song-karaoke.mp4"]
    stems = r["projects"][0]["parts"]["stems"]
    r = c.post(f"/api/projects/{h.project.id}/storage/clean", json={"stems": True, "exports": True}).json()
    assert r["freed"] == stems + 5000
    assert [a.role for a in ws.get(h.project.id).project.audio] == ["original"]
    assert len(list((h.dir / "assets").iterdir())) == 1  # the stems' files went with them
    assert r["projects"][0]["parts"]["stems"] == 0 and not r["projects"][0]["stems"]


def test_stem_sets_are_listed_and_deleted_individually(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    S.add_audio(h, _wav(tmp_path / "v2.wav", seed=3), "vocals")
    S.add_audio(h, _wav(tmp_path / "i2.wav", seed=4), "instrumental")
    p = c.get("/api/storage").json()["projects"][0]
    sets = p["stem_sets"]
    assert len(sets) == 2
    assert sets[0]["active"] and not sets[1]["active"]  # the newer pair is in use
    assert sets[0]["roles"] == ["vocals", "instrumental"]
    assert all(s["size"] > 0 and s["kind"] in ("upload", "import", "separation") for s in sets)
    assert sum(s["size"] for s in sets) == p["parts"]["stems"]

    older = sets[1]
    r = c.post(f"/api/projects/{h.project.id}/storage/clean", json={"stems": older["asset_ids"]}).json()
    assert r["freed"] == older["size"]
    left = r["projects"][0]["stem_sets"]
    assert len(left) == 1 and left[0]["active"] and left[0]["asset_ids"] == sets[0]["asset_ids"]
    assert sorted(a.role for a in ws.get(h.project.id).project.audio) == ["instrumental", "original", "vocals"]
    assert r["projects"][0]["parts"]["stems"] == sets[0]["size"]


def test_a_busy_project_is_left_alone(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    jm = c.app.state.jobs
    import threading

    go = threading.Event()
    jm.submit("burn", lambda job: go.wait(5), project_id=h.project.id, heavy=False)
    try:
        assert c.get("/api/storage").json()["projects"][0]["busy"]
        r = c.post(f"/api/projects/{h.project.id}/storage/clean", json={"exports": True})
        assert r.status_code == 409 and (h.dir / "exports" / "song-karaoke.mp4").exists()
        assert c.post("/api/storage/clean", json={"cache": True}).status_code == 409
    finally:
        go.set()


def test_leftovers_and_cache(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    root = ws.root
    # an audio file nothing points to, a folder without a project file, a finished task's upload
    stray = h.dir / "assets" / ("0" * 64 + ".flac")
    stray.write_bytes(b"x" * 700)
    _age(stray)
    fresh = h.dir / "assets" / ("1" * 64 + ".flac")
    fresh.write_bytes(b"y" * 10)  # just written (an upload in progress): left alone
    orphan = root / "pdeadbeef01"
    (orphan / "exports").mkdir(parents=True)
    (orphan / "exports" / "a.mp4").write_bytes(b"z" * 300)
    _age(orphan)
    upload = root / ".tasks" / "tgone123456"
    upload.mkdir(parents=True)
    (upload / "a.mp4").write_bytes(b"u" * 200)
    _age(upload)
    (root / ".deleted-pold-x").mkdir()
    (root / ".deleted-pold-x" / "f").write_bytes(b"d" * 100)
    cache = tmp_path / "home" / "cache" / "playback"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / ("2" * 64 + ".wav")).write_bytes(b"c" * 400)

    st = c.get("/api/storage").json()
    assert st["leftovers"]["size"] == 700 + 300 + 200 + 100
    assert st["leftovers"]["parts"] == {"asset": 700, "folder": 300, "upload": 200, "deleted": 100}
    assert st["projects"][0]["parts"]["unused"] == 700
    assert st["cache"]["size"] >= 400 and st["cache"]["parts"]["playback"] >= 400
    r = c.post("/api/storage/clean", json={"leftovers": True, "cache": True}).json()
    assert r["freed"] >= 1300 + 400 and r["leftovers"]["size"] == 0 and r["cache"]["size"] == 0
    assert not stray.exists() and fresh.exists() and not orphan.exists() and not upload.exists()
    assert (h.dir / "project.json").exists() and len(ws.get(h.project.id).project.audio) == 3


def test_models_are_listed_separately_and_can_be_deleted(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    root = tmp_path / "models"
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(root))
    sep = root / "separation"
    sep.mkdir(parents=True)
    duality = sep / "melband_roformer_instvox_duality_v2.ckpt"
    duality.write_bytes(b"d" * 500)
    (sep / "config_melbandroformer_instvoc_duality.yaml").write_bytes(b"c" * 20)
    (sep / "download_checks.json").write_bytes(b"{}")
    (sep / "partial-model.ckpt.part").write_bytes(b"p" * 100)
    (sep / "partial-model.ckpt.part.json").write_text("{}")
    karaoke = sep / "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    karaoke.write_bytes(b"k" * 300)
    (sep / "htdemucs_ft.yaml").write_text("models: ['aaaaaaaa', 'bbbbbbbb']")
    (sep / "aaaaaaaa-bbbbbbbb.th").write_bytes(b"t" * 50)
    (sep / "bbbbbbbb-cccccccc.th").write_bytes(b"t" * 60)
    asr = root / "asr" / "models--sbintuitions--kana-whisper" / "snapshots" / "x"
    asr.mkdir(parents=True)
    (asr / "model.bin").write_bytes(b"a" * 400)
    align = root / "alignment" / "models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn"
    align.mkdir(parents=True)
    (align / "weights.bin").write_bytes(b"m" * 200)

    st = c.get("/api/storage").json()["models"]
    items = st["items"]
    ids = {i["id"]: i for i in items}
    assert st["path"] == str(root)
    dual = ids["separation/melband_roformer_instvox_duality_v2.ckpt"]
    assert dual["category"] == "separation" and dual["path"].endswith(duality.name) and dual["size"] == 520
    assert ids["separation/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"]["size"] == 300
    assert ids["separation/demucs-htdemucs"]["size"] >= 110
    partial_id = next(k for k in ids if k.startswith("separation/partial/"))
    assert "未完成的下载" in ids[partial_id]["label"] and ids[partial_id]["size"] == 102
    kana = ids["asr/models--sbintuitions--kana-whisper"]
    assert kana["category"] == "asr" and "Kana Whisper" in kana["label"] and kana["size"] == 400
    mms = ids["alignment/models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn"]
    assert mms["category"] == "alignment" and mms["size"] == 200

    r = c.post("/api/storage/models/delete", json={"models": [
        "separation/melband_roformer_instvox_duality_v2.ckpt",
        "asr/models--sbintuitions--kana-whisper",
    ]}).json()
    assert r["freed"] == 520 + 400
    assert not duality.exists() and not (sep / "config_melbandroformer_instvoc_duality.yaml").exists()
    assert not (root / "asr" / "models--sbintuitions--kana-whisper").exists()
    assert karaoke.exists() and align.exists()
    remaining = {i["id"] for i in r["models"]["items"]}
    assert "separation/melband_roformer_instvox_duality_v2.ckpt" not in remaining
    r2 = c.post("/api/storage/models/delete", json={"models": [partial_id, "no/such/model"]}).json()
    assert r2["freed"] == 102
    assert not (sep / "partial-model.ckpt.part").exists()
    assert c.post("/api/storage/models/delete", json={"models": []}).status_code == 422


def test_unrecognized_separation_weights_are_not_grouped_with_index(tmp_path, monkeypatch):
    root = tmp_path / "models"
    sep = root / "separation"
    sep.mkdir(parents=True)
    (sep / "download_checks.json").write_text("{}", encoding="utf-8")
    custom = sep / "custom-voice.ckpt"
    custom.write_bytes(b"w" * 42)
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(root))
    entries = {e["id"]: e for e in storage.model_entries()}
    assert entries["separation/index"]["size"] == 2
    custom_entry = entries["separation/custom/custom-voice.ckpt"]
    assert custom_entry["size"] == 42
    assert "不会自动重新下载" in custom_entry["label"]
    assert "custom-voice.ckpt" not in entries["separation/index"]["path"]


def test_index_size_sidecars_belong_to_the_index_model_entry(tmp_path, monkeypatch):
    root = tmp_path / "models"
    sep = root / "separation"
    sep.mkdir(parents=True)
    (sep / "download_checks.json").write_bytes(b"{}")
    (sep / "download_checks.json.size").write_text("2", encoding="utf-8")
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(root))
    entries = {e["id"]: e for e in storage.model_entries()}
    index = entries["separation/index"]
    assert index["size"] == 3
    assert sorted(p.name for p in index["paths"]) == ["download_checks.json", "download_checks.json.size"]
    assert "separation/custom/download_checks.json.size" not in entries
    assert storage.delete_models(["separation/index"]) == 3
    assert not (sep / "download_checks.json").exists()
    assert not (sep / "download_checks.json.size").exists()


def test_deleting_models_is_refused_while_busy(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    root = tmp_path / "models"
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(root))
    f = root / "asr" / "models--x--y" / "m.bin"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    import threading
    go = threading.Event()
    c.app.state.jobs.submit("burn", lambda job: go.wait(5), project_id=h.project.id, heavy=False)
    try:
        r = c.post("/api/storage/models/delete", json={"models": ["asr/models--x--y"]})
        assert r.status_code == 409 and f.exists()
    finally:
        go.set()


def test_deleting_a_project_drops_its_cache(tmp_path, monkeypatch):
    c, ws, h = _setup(tmp_path, monkeypatch)
    other = ws.create("other", "plain")
    S.add_audio(other, _wav(tmp_path / "a.wav"), "original")  # the same song in another project
    mine = h.project.asset("vocals")
    shared = h.project.asset("original")
    for a in (mine, shared):
        c.get(f"/api/projects/{h.project.id}/audio/{a.id}/playback.wav")
    playback = tmp_path / "home" / "cache" / "playback"
    assert (playback / f"{mine.sha256}.wav").exists()
    assert c.delete(f"/api/projects/{h.project.id}").json() == {"ok": True}
    assert not (playback / f"{mine.sha256}.wav").exists()
    assert (playback / f"{shared.sha256}.wav").exists()  # still used by the other project


def test_replaced_files_are_not_left_behind(tmp_path, monkeypatch):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = S.create_dir(tmp_path / "proj", "k", "plain")
    first = S.add_audio(h, _wav(tmp_path / "a.wav"), "original")
    S.add_audio(h, _wav(tmp_path / "v.wav", seed=1), "vocals")
    S.add_audio(h, _wav(tmp_path / "b.wav", seed=3), "original")  # another song: the old file goes
    assert not (h.dir / first.path).exists()
    assert len(list((h.dir / "assets").iterdir())) == 2  # the new original + the vocals (kept, marked as old)
    again = S.add_audio(h, _wav(tmp_path / "b.wav", seed=3), "original")  # the same file again: kept
    assert (h.dir / again.path).exists()
