"""Tests for desktop packaging support: dual-layer models, native desktop APIs, and ~1 MB app-overlay updates."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kara_align import desktop_update, storage
from kara_align.align.backends import wav2vec2_ctc
from kara_align.audio import separation
from kara_align.project import store
from kara_align.reading import asr
from kara_align.web.server import create_app


def _make_fake_wheel(dest_dir: Path, version: str, extra_req: str | None = None) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl = dest_dir / f"milikara-{version}-py3-none-any.whl"
    dist_info = f"milikara-{version}.dist-info"
    meta_lines = [
        "Metadata-Version: 2.1",
        "Name: milikara",
        f"Version: {version}",
        "Requires-Dist: pydantic>=2.6,<3",
    ]
    if extra_req:
        meta_lines.append(f"Requires-Dist: {extra_req}")

    # Copy real kara_align sources into the test wheel, bumping __version__ to `version`
    pkg_root = Path(__file__).resolve().parents[1] / "kara_align"
    with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pkg_root.rglob("*.py"):
            rel = p.relative_to(pkg_root.parent).as_posix()
            text = p.read_text(encoding="utf-8")
            if rel == "kara_align/__init__.py":
                lines = [
                    f'__version__ = "{version}"' if ln.startswith("__version__") else ln
                    for ln in text.splitlines()
                ]
                text = "\n".join(lines) + "\n"
            z.writestr(rel, text)
        z.writestr(f"{dist_info}/METADATA", "\n".join(meta_lines) + "\n")
        z.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        z.writestr(f"{dist_info}/RECORD", "")
    return whl


def test_dual_layer_models_readonly_bundled_and_writable_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    bundled = tmp_path / "bundled_models"
    user_models = home / "models"

    # Populate fake bundled default models
    b_align = bundled / "alignment" / "models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn"
    b_align_snap = b_align / "snapshots" / "rev1"
    b_align_snap.mkdir(parents=True)
    (b_align_snap / "config.json").write_text("{}", encoding="utf-8")
    (b_align_snap / "vocab.json").write_text("{}", encoding="utf-8")
    (b_align_snap / "model.safetensors").write_bytes(b"a" * 100)

    b_sep = bundled / "separation"
    b_sep.mkdir(parents=True)
    (b_sep / "download_checks.json").write_text(
        '{"demucs_download_list":{},"vr_download_list":{},"mdx_download_list":{},'
        '"mdx_download_vip_list":{},"mdx23c_download_list":{},"mdx23c_download_vip_list":{},'
        '"roformer_download_list":{"MelBand":{"model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt":"x"}}}',
        encoding="utf-8",
    )
    (b_sep / "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt").write_bytes(b"m" * 256)
    (b_sep / "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml").write_text("cfg: 1\n", encoding="utf-8")

    import struct
    b_asr = bundled / "asr" / "kana-whisper"
    b_asr.mkdir(parents=True)
    (b_asr / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (b_asr / "tokenizer.json").write_text("{}", encoding="utf-8")
    (b_asr / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    st_hdr = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    (b_asr / "model.safetensors").write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + b"\x00\x00\x00\x00")

    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(bundled))
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(user_models))

    # Lock bundled tree read-only on POSIX to prove nothing attempts to write inside .app
    if os.name == "posix":
        for d in [b_align, b_sep, b_asr, bundled / "alignment", bundled / "asr", bundled]:
            d.chmod(0o555)

    try:
        assert store.bundled_models_dir() == bundled
        # 1. Alignment model resolves to read-only bundled cache when present, user dir when absent
        assert wav2vec2_ctc.model_cache_dir("NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn") == str(bundled / "alignment")
        assert wav2vec2_ctc.model_cache_dir("some-org/new-aligner") == str(user_models / "alignment")

        # 2. Separation model resolves bundled weight without copying 1 GB; unbundled preset uses writable dir & seeds index
        assert separation.model_dir_for("model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt") == b_sep
        mel_preset = next(p for p in separation.PRESETS if p.name == "melband-roformer")
        assert separation.is_preset_downloaded(mel_preset) is True

        kara_dir = separation.model_dir_for("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")
        assert kara_dir == user_models / "separation"
        assert (kara_dir / "download_checks.json").is_file()

        # 3. ASR bundled model detected
        kw_id = asr.get_preset("kana-whisper").model_id
        snap, src_kind = asr.find_local_snapshot_with_source(kw_id)
        assert snap is not None and snap.resolve() == b_asr.resolve()
        assert src_kind == "bundled"

        # 4. Storage lists bundled models as non-deletable and user models as deletable
        u_sep = user_models / "separation"
        u_sep.mkdir(parents=True, exist_ok=True)
        (u_sep / "Kim_Vocal_2.onnx").write_bytes(b"k" * 512)

        entries = {e["id"]: e for e in storage.model_entries()}
        bundled_mel = entries["bundled/separation/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"]
        assert bundled_mel["deletable"] is False
        assert "应用内置基础模型" in bundled_mel["label"]

        user_kim = entries["separation/Kim_Vocal_2.onnx"]
        assert user_kim["deletable"] is True

        # Attempting to delete both only deletes the user model; bundled model stays untouched
        freed = storage.delete_models([bundled_mel["id"], user_kim["id"]])
        assert freed == 512
        assert not (u_sep / "Kim_Vocal_2.onnx").exists()
        assert (b_sep / "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt").is_file()
    finally:
        if os.name == "posix":
            for d in [bundled, bundled / "alignment", bundled / "asr", b_align, b_sep, b_asr]:
                if d.exists():
                    d.chmod(0o755)


def test_desktop_server_endpoints_and_native_save(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws_root = home / "projects"
    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("MILIKARA_INSTALL_MODE", "installed")
    monkeypatch.setenv("MILIKARA_DESKTOP_TOKEN", "secret-tok-123")

    app = create_app(ws_root, desktop=True)
    exits: list[int] = []
    app.state.request_exit = lambda code=0: exits.append(code)

    with TestClient(app) as c:
        info = c.get("/api/info").json()
        assert info["desktop"] is True
        assert info["install_mode"] == "installed"

        busy = c.get("/api/desktop/busy").json()
        assert busy == {"busy": False, "count": 0, "tasks": []}

        assert c.get("/api/default-dirs").json() == {
            "source": str(home / "Source"),
            "video": str(home / "Video"),
        }

        # Shutdown requires the host token
        assert c.post("/api/desktop/shutdown", headers={"Origin": "http://testserver"}).status_code == 403
        assert c.post("/api/desktop/shutdown", headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"}).status_code == 403
        r_shut = c.post(
            "/api/desktop/shutdown",
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop-Token": "secret-tok-123"},
        )
        assert r_shut.status_code == 200
        assert exits == [0]

        # Restart works with X-MiliKara-Desktop: 1 from the WebUI
        r_rest = c.post(
            "/api/desktop/restart",
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_rest.status_code == 200
        assert exits[-1] == desktop_update.RESTART_EXIT_CODE

        # Create a project and test native Save-As streaming via POST /api/desktop/save
        proj = c.post(
            "/api/projects",
            json={"name": "DesktopSong", "mode": "plain"},
            headers={"Origin": "http://testserver"},
        ).json()["project"]
        pid = proj["id"]

        saved_dest = tmp_path / "exports_out" / "my_package.kara.zip"
        from kara_align.web import dialogs

        custom = tmp_path / "导出 目录"
        custom.mkdir()
        settings = c.put("/api/settings", json={"export_dir": str(custom)}, headers={"Origin": "http://testserver"})
        assert settings.status_code == 200

        def pick(name, prompt, default_dir=None):
            assert default_dir == custom
            return saved_dest

        monkeypatch.setattr(dialogs, "pick_save_file", pick)
        r_save = c.post(
            "/api/desktop/save",
            json={"url": f"/api/projects/{pid}/package", "filename": "my_package.kara.zip"},
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_save.status_code == 200, r_save.text
        data = r_save.json()
        assert data["saved"] is True
        assert saved_dest.is_file()
        with zipfile.ZipFile(saved_dest) as zf:
            assert "project.json" in zf.namelist()

        # User cancellation returns saved=False cleanly
        monkeypatch.setattr(dialogs, "pick_save_file", lambda *a, **k: None)
        r_cancel = c.post(
            "/api/desktop/save",
            json={"url": f"/api/projects/{pid}/package"},
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_cancel.status_code == 200
        assert r_cancel.json() == {"saved": False, "cancelled": True}

        # Reject external SSRF or invalid paths
        r_bad = c.post(
            "/api/desktop/save",
            json={"url": "https://example.com/evil.zip"},
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_bad.status_code == 400

        # Reveal permits saved_dest, blocks arbitrary unrelated system files
        revealed: list[Path] = []
        monkeypatch.setattr(dialogs, "reveal_file", lambda p: revealed.append(p))
        r_rev = c.post(
            "/api/desktop/reveal",
            json={"path": str(saved_dest)},
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_rev.status_code == 200
        assert revealed == [saved_dest.resolve()]

        outside = tmp_path / "unrelated_secret.txt"
        outside.write_text("nope", encoding="utf-8")
        r_forbid = c.post(
            "/api/desktop/reveal",
            json={"path": str(outside)},
            headers={"Origin": "http://testserver", "X-MiliKara-Desktop": "1"},
        )
        assert r_forbid.status_code == 403


def test_in_app_overlay_update_and_rollback(tmp_path, monkeypatch):
    home = tmp_path / "home"
    runtime = tmp_path / "runtime"
    (runtime / "python").mkdir(parents=True)
    (runtime / "version.json").write_text(json.dumps({"version": "1.3.0"}), encoding="utf-8")
    (runtime / "install-mode.json").write_text(json.dumps({"install_mode": "installed"}), encoding="utf-8")

    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("MILIKARA_RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv("MILIKARA_INSTALL_MODE", "installed")

    # Build a synthetic v9.9.1 app.zip package
    rel_dir = tmp_path / "release"
    whl = _make_fake_wheel(rel_dir, "9.9.1")
    app_zip = rel_dir / "MiliKara-9.9.1-app.zip"
    with zipfile.ZipFile(app_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(whl, whl.name)
    digest = hashlib.sha256(app_zip.read_bytes()).hexdigest()
    manifest = {
        "version": "9.9.1",
        "tag": "v9.9.1",
        "full": "https://example.invalid/releases/v9.9.1",
        "components": {
            "app": {
                "file": app_zip.name,
                "size": app_zip.stat().st_size,
                "sha256": digest,
            }
        },
    }

    monkeypatch.setattr(desktop_update, "_fetch_json", lambda _url: manifest)

    def _fake_dl(_url, dest: Path, expected_size: int, expected_sha: str, _prog=None) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(app_zip.read_bytes())
        assert dest.stat().st_size == expected_size
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha
        return dest

    monkeypatch.setattr(desktop_update, "_download_verified", _fake_dl)

    out = desktop_update.apply_overlay_update()
    assert out["updated"] is True
    assert out["version"] == "9.9.1"

    # Active when bundled base < overlay, superseded when a newer .dmg/Setup.exe (>= 9.9.1) is installed
    overlay_site = desktop_update.active_overlay_site_packages("1.3.0")
    assert overlay_site is not None and (overlay_site / "kara_align").is_dir()
    assert desktop_update.active_overlay_site_packages("9.9.1") is None
    assert desktop_update.active_overlay_site_packages("10.0.0") is None

    # Rollback removes overlay and reverts to bundled version
    rb = desktop_update.rollback_overlay()
    assert rb == {"rolled_back": True, "target_version": "1.3.0"}
    assert desktop_update.active_overlay_site_packages("1.3.0") is None


def test_in_app_overlay_rejects_unmet_dependencies(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("MILIKARA_INSTALL_MODE", "installed")

    rel_dir = tmp_path / "release_bad"
    whl = _make_fake_wheel(rel_dir, "9.9.2", extra_req="nonexistent-milikara-dep>=99.0")
    app_zip = rel_dir / "MiliKara-9.9.2-app.zip"
    with zipfile.ZipFile(app_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(whl, whl.name)
    digest = hashlib.sha256(app_zip.read_bytes()).hexdigest()
    manifest = {
        "version": "9.9.2",
        "tag": "v9.9.2",
        "full": "https://example.invalid/releases/v9.9.2",
        "components": {"app": {"file": app_zip.name, "size": app_zip.stat().st_size, "sha256": digest}},
    }
    monkeypatch.setattr(desktop_update, "_fetch_json", lambda _url: manifest)
    monkeypatch.setattr(
        desktop_update,
        "_download_verified",
        lambda _u, dest, _sz, _sha, _p=None: (dest.parent.mkdir(parents=True, exist_ok=True), dest.write_bytes(app_zip.read_bytes()), dest)[2],
    )

    with pytest.raises(desktop_update.DesktopUpdateError) as exc_info:
        desktop_update.apply_overlay_update()
    assert exc_info.value.requires_full_installer is True
    assert "nonexistent-milikara-dep" in str(exc_info.value)
