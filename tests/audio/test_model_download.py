"""Resumable separation model downloads: broken connections resume from the bytes already read."""

import json
import zipfile

import httpx

from kara_align.audio import model_download as md


class FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=(), error=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = list(chunks)
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_bytes(self, chunk_size=1):
        for c in self._chunks:
            yield c
        if self._error is not None:
            raise self._error


def _no_sleep(monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda s: None)


def test_broken_download_resumes_from_received_bytes(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    monkeypatch.setattr(md, "_remote_size", lambda url: None)
    data = b"a" * 400 + b"b" * 600
    calls = []

    def stream(url, headers, timeout):
        calls.append(dict(headers))
        if len(calls) == 1:
            # drops mid-stream, like the IncompleteRead seen from the separator's downloader
            return FakeResponse(200, {"content-length": str(len(data))}, [data[:400]],
                                httpx.RemoteProtocolError("peer closed connection"))
        assert headers.get("Range") == "bytes=400-"
        return FakeResponse(206, {"content-range": f"bytes 400-{len(data) - 1}/{len(data)}"},
                            [data[400:700], data[700:]])

    monkeypatch.setattr(md, "_open_stream", stream)
    out = tmp_path / "model.ckpt"
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data
    assert not out.with_name(out.name + ".part").exists()
    assert (tmp_path / "model.ckpt.size").read_text() == str(len(data))
    assert "Range" not in calls[0]


def test_truncated_file_left_by_the_separator_is_resumed(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    data = b"0123456789" * 100
    out = tmp_path / "model.ckpt"
    out.write_bytes(data[:300])  # partial file at the final path from an earlier failed run
    monkeypatch.setattr(md, "_remote_size", lambda url: len(data))

    def stream(url, headers, timeout):
        assert headers.get("Range") == "bytes=300-"
        return FakeResponse(206, {"content-range": f"bytes 300-{len(data) - 1}/{len(data)}"}, [data[300:]])

    monkeypatch.setattr(md, "_open_stream", stream)
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data


def test_older_index_file_is_replaced_not_resumed(tmp_path, monkeypatch):
    base = {sec: {} for sec in md._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    old = json.dumps({**base, "roformer_download_list": {"a": "1"}}).encode("utf-8")
    data = json.dumps({**base, "roformer_download_list": {"a": "1", "b": "2", "c": "3"}}).encode("utf-8")
    out = tmp_path / "download_checks.json"
    out.write_bytes(old)
    monkeypatch.setattr(md, "_remote_size", lambda url: len(data))
    seen = []

    def stream(url, headers, timeout):
        seen.append(headers.get("Range"))
        rng = headers.get("Range")
        if rng:
            start = int(rng[6:].split("-")[0])
            return FakeResponse(206, {"content-range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
                                [data[start:]])
        return FakeResponse(200, {"content-length": str(len(data))}, [data])

    monkeypatch.setattr(md, "_open_stream", stream)
    assert md.download_file_resumable("https://example.test/download_checks.json", out) == out
    assert out.read_bytes() == data
    assert seen == [None]
    assert (tmp_path / "download_checks.json.size").read_text() == str(len(data))


def test_complete_file_skips_network_when_size_is_known(tmp_path, monkeypatch):
    data = b"complete"
    out = tmp_path / "model.ckpt"
    out.write_bytes(data)
    (tmp_path / "model.ckpt.size").write_text(str(len(data)))

    monkeypatch.setattr(md, "_remote_size", lambda *a: (_ for _ in ()).throw(AssertionError("no HEAD")))
    monkeypatch.setattr(md, "_open_stream", lambda *a: (_ for _ in ()).throw(AssertionError("no GET")))
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data


def test_existing_file_is_verified_once_then_cached(tmp_path, monkeypatch):
    data = b"verified"
    out = tmp_path / "model.ckpt"
    out.write_bytes(data)
    heads = []
    monkeypatch.setattr(md, "_remote_size", lambda url: heads.append(url) or len(data))
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert len(heads) == 1
    assert (tmp_path / "model.ckpt.size").read_text() == str(len(data))


def test_offline_existing_file_is_kept_when_size_cannot_be_checked(tmp_path, monkeypatch):
    data = b"cached model"
    out = tmp_path / "model.ckpt"
    out.write_bytes(data)
    monkeypatch.setattr(md, "_remote_size", lambda url: None)
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data


def test_repeated_failures_give_a_clear_error_and_keep_partial(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    monkeypatch.setattr(md, "_remote_size", lambda url: None)

    def stream(url, headers, timeout):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(md, "_open_stream", stream)
    out = tmp_path / "model.ckpt"
    try:
        md.download_file_resumable("https://example.test/model.ckpt", out, max_stalled_attempts=2)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "model.ckpt" in str(e) and "重试" in str(e)


def test_child_progress_reports_model_download_percentage(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    from kara_align.audio import separation as S
    from tests.audio.test_audio import _install_fake_separator

    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((8820, 2), dtype=np.float32), 44100)
    _install_fake_separator(tmp_path, monkeypatch, presets=("mdx-fast",), body="""
print("下载 model.ckpt: 42% (400 MB/1.72 GB)", file=sys.stderr, flush=True)
time.sleep(0.7)
audio, sr = sf.read(input_path, always_2d=True)
v, i = output_dir / "input_(Vocals).wav", output_dir / "input_(Instrumental).wav"
sf.write(v, audio * 0.75, sr)
sf.write(i, audio * 0.25, sr)
return [str(v), str(i)]
""")
    messages = []
    result = S.separate(
        src, tmp_path / "out", "mdx-fast",
        progress=lambda f, m: messages.append(m), stall_s=5,
    )
    assert result.vocals_path.exists() and result.instrumental_path.exists()
    assert any("下载分离模型 42%（400 MB/1.72 GB）" in m for m in messages)


def test_is_preset_downloaded_checks_the_model_files(tmp_path):
    from kara_align.audio import separation as S

    checks = {sec: {} for sec in S._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["roformer_download_list"]["instvoc"] = {"melband_roformer_instvox_duality_v2.ckpt": "x"}
    checks["roformer_download_list"]["melband"] = {"model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": "x"}
    checks["mdx23c_download_list"]["mdx23c"] = {"MDX23C-8KFFT-InstVoc_HQ.ckpt": "x"}
    checks["demucs_download_list"]["htdemucs"] = "htdemucs_ft.yaml"
    (tmp_path / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    p = S.get_preset("instvoc-duality-v2")
    assert not S.is_preset_downloaded(p, tmp_path)
    (tmp_path / p.model_filename).write_bytes(b"weights")
    assert not S.is_preset_downloaded(p, tmp_path)  # companion YAML still missing
    (tmp_path / "config_melbandroformer_instvoc_duality.yaml").write_text("fake: true\n", encoding="utf-8")
    assert S.is_preset_downloaded(p, tmp_path)

    d = S.get_preset("demucs-htdemucs")
    (tmp_path / "htdemucs_ft.yaml").write_text("models: ['aaaaaaaa', 'bbbbbbbb']", encoding="utf-8")
    assert not S.is_preset_downloaded(d, tmp_path)
    (tmp_path / "aaaaaaaa.th").write_bytes(b"w")
    assert not S.is_preset_downloaded(d, tmp_path)
    (tmp_path / "bbbbbbbb.th").write_bytes(b"w")
    assert S.is_preset_downloaded(d, tmp_path)

    hi = S.get_preset("melband-roformer-hi")
    (tmp_path / hi.model_filename).write_bytes(b"w")
    (tmp_path / "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml").write_text("fake: true\n", encoding="utf-8")
    assert not S.is_preset_downloaded(hi, tmp_path)  # cleanup model still missing
    (tmp_path / hi.cleanup_model_filename).write_bytes(b"w")
    (tmp_path / "model_2_stem_full_band_8k.yaml").write_text("fake: true\n", encoding="utf-8")
    assert S.is_preset_downloaded(hi, tmp_path)


def test_not_found_raises_runtime_error_for_the_separators_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "_open_stream", lambda *a: FakeResponse(404))
    out = tmp_path / "model.yaml"
    try:
        md.download_file_resumable("https://example.test/model.yaml", out)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "HTTP 404" in str(e)


def test_remote_size_falls_back_to_a_range_get_when_head_fails(monkeypatch):
    def head(*a, **k):
        raise httpx.ConnectTimeout("slow connection")

    monkeypatch.setattr(md.httpx, "head", head)
    seen = {}

    def stream(url, headers, timeout):
        seen.update(headers)
        return FakeResponse(206, {"content-range": "bytes 0-0/1234"})

    monkeypatch.setattr(md, "_open_stream", stream)
    assert md._remote_size("https://example.test/model.ckpt") == 1234
    assert seen.get("Range") == "bytes=0-0"


def test_local_zip_check_rejects_truncated_checkpoint(tmp_path):
    bad = tmp_path / "partial.ckpt"
    bad.write_bytes(b"PK\x03\x04" + b"\x00" * 100)  # zip header, no central directory
    assert not md._local_looks_complete(bad)
    good = tmp_path / "good.ckpt"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("data", "hello")
    assert md._local_looks_complete(good)
    other = tmp_path / "model.onnx"
    other.write_bytes(b"protobuf")
    assert md._local_looks_complete(other)


def test_large_download_uses_parallel_ranges(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    data = bytes(range(256)) * 4
    monkeypatch.setattr(md, "_PARALLEL_MIN_REMAINING", 100)
    monkeypatch.setattr(md, "_PARALLEL_MIN_SEGMENT", 50)
    monkeypatch.setattr(md, "_PARALLEL_CONNECTIONS", 4)
    monkeypatch.setattr(md, "_remote_size", lambda url: len(data))
    calls = []

    def stream(url, headers, timeout):
        a, b = map(int, headers["Range"][6:].split("-"))
        calls.append((a, b))
        return FakeResponse(206, {"content-range": f"bytes {a}-{b}/{len(data)}"}, [data[a:b + 1]])

    monkeypatch.setattr(md, "_open_stream", stream)
    out = tmp_path / "model.ckpt"
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data
    assert len(calls) > 1
    assert not out.with_name(out.name + ".part").exists()
    assert not out.with_name(out.name + ".part.json").exists()


def test_parallel_ranges_resume_from_an_existing_prefix(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    data = b"0123456789" * 100
    out = tmp_path / "model.ckpt"
    part = out.with_name(out.name + ".part")
    part.write_bytes(data[:300])
    monkeypatch.setattr(md, "_PARALLEL_MIN_REMAINING", 100)
    monkeypatch.setattr(md, "_PARALLEL_MIN_SEGMENT", 50)
    monkeypatch.setattr(md, "_PARALLEL_CONNECTIONS", 4)
    monkeypatch.setattr(md, "_remote_size", lambda url: len(data))
    calls = []

    def stream(url, headers, timeout):
        a, b = map(int, headers["Range"][6:].split("-"))
        calls.append((a, b))
        return FakeResponse(206, {"content-range": f"bytes {a}-{b}/{len(data)}"}, [data[a:b + 1]])

    monkeypatch.setattr(md, "_open_stream", stream)
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data
    assert calls and all(a >= 300 for a, _ in calls)


def test_download_switches_to_parallel_after_learning_the_size(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    data = bytes(range(256)) * 4
    monkeypatch.setattr(md, "_PARALLEL_MIN_REMAINING", 100)
    monkeypatch.setattr(md, "_PARALLEL_MIN_SEGMENT", 50)
    monkeypatch.setattr(md, "_PARALLEL_CONNECTIONS", 4)
    monkeypatch.setattr(md, "_remote_size", lambda url: None)  # the initial probe timed out
    calls = []

    def stream(url, headers, timeout):
        calls.append(dict(headers))
        if "Range" in headers:
            a, b = map(int, headers["Range"][6:].split("-"))
            return FakeResponse(206, {"content-range": f"bytes {a}-{b}/{len(data)}"}, [data[a:b + 1]])
        return FakeResponse(200, {"content-length": str(len(data))}, [])

    monkeypatch.setattr(md, "_open_stream", stream)
    out = tmp_path / "model.ckpt"
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data
    assert any("Range" in c for c in calls)


def test_parallel_download_falls_back_when_range_is_ignored(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    data = b"fallback" * 100
    monkeypatch.setattr(md, "_PARALLEL_MIN_REMAINING", 100)
    monkeypatch.setattr(md, "_PARALLEL_MIN_SEGMENT", 50)
    monkeypatch.setattr(md, "_PARALLEL_CONNECTIONS", 4)
    monkeypatch.setattr(md, "_remote_size", lambda url: len(data))
    ranged = []

    def stream(url, headers, timeout):
        if "Range" in headers:
            ranged.append(headers["Range"])
            return FakeResponse(200, {"content-length": str(len(data))}, [data])
        return FakeResponse(200, {"content-length": str(len(data))}, [data])

    monkeypatch.setattr(md, "_open_stream", stream)
    out = tmp_path / "model.ckpt"
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == data
    assert ranged


def test_parallel_download_against_a_real_range_server(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    payload = bytes(range(256)) * 20  # 5120 bytes

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng:
                a, b = map(int, rng[6:].split("-"))
                chunk = payload[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(md, "_PARALLEL_MIN_REMAINING", 100)
    monkeypatch.setattr(md, "_PARALLEL_MIN_SEGMENT", 50)
    monkeypatch.setattr(md, "_PARALLEL_CONNECTIONS", 4)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/model.ckpt"
        out = tmp_path / "model.ckpt"
        out.write_bytes(payload[:1200])  # resume through parallel ranges from a prefix
        assert md.download_file_resumable(url, out) == out
        assert out.read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()


def test_truncated_zip_is_resumed_even_without_remote_size(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    head = b"PK\x03\x04" + b"x" * 296
    rest = b"z" * 700
    out = tmp_path / "model.ckpt"
    out.write_bytes(head)
    monkeypatch.setattr(md, "_remote_size", lambda url: None)

    def stream(url, headers, timeout):
        assert headers.get("Range") == "bytes=300-"
        return FakeResponse(206, {"content-range": "bytes 300-999/1000"}, [rest])

    monkeypatch.setattr(md, "_open_stream", stream)
    assert md.download_file_resumable("https://example.test/model.ckpt", out) == out
    assert out.read_bytes() == head + rest


def test_write_size_sidecars_marks_fetched_models_complete(tmp_path, monkeypatch):
    names = ("model.ckpt", "model.yaml", "download_checks.json")
    for name in names:
        if name == "download_checks.json":
            valid_checks = {sec: {} for sec in md._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
            (tmp_path / name).write_text(json.dumps(valid_checks), encoding="utf-8")
        else:
            (tmp_path / name).write_text(f"content:{name}", encoding="utf-8")
    md.write_size_sidecars(tmp_path)

    def snapshot():
        return {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    before = snapshot()
    assert {n for n in before if n.endswith(".size")} == {f"{n}.size" for n in names}
    monkeypatch.setattr(md, "_remote_size", lambda *a: (_ for _ in ()).throw(AssertionError("no HEAD")))
    monkeypatch.setattr(md, "_open_stream", lambda *a: (_ for _ in ()).throw(AssertionError("no GET")))
    for name in names:
        p = tmp_path / name
        assert md.download_file_resumable(f"https://example.test/{name}", p) == p
    assert snapshot() == before
