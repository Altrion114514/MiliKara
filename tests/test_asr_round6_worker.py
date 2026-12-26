"""Round-6 worker regressions: late cancellation, bounded full hashing, source causality."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align.interfaces import Cancelled, CancelToken
from kara_align.reading import asr
from kara_align.reading import asr_cpu_worker as ACW
from kara_align.runtime_notices import notice_scope

PRESET = "kana-whisper"
TEXT = "あいう"


def _legacy_helpers():
    path = Path(__file__).with_name("test_asr_cpu_fallback.py")
    spec = importlib.util.spec_from_file_location("_round6_legacy_fallback", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_LEGACY = _legacy_helpers()


def _audio(seconds: float = 0.4) -> np.ndarray:
    x = np.arange(int(16000 * seconds), dtype=np.float32)
    return (0.1 * np.sin(2 * np.pi * 440.0 * x / 16000.0)).astype(np.float32)


def _budgets(**overrides):
    values = dict(
        startup_s=8.0, load_s=8.0, inference_s=10.0, commit_s=5.0,
        cleanup_s=2.0, total_s=40.0, poll_s=0.01, snapshot_verify_s=8.0,
    )
    values.update(overrides)
    return ACW.AsrCpuFallbackBudgets(**values)


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    asr._reset_asr_snapshot_pins_for_tests()
    site = tmp_path / "round6_site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_LEGACY._FAKE_SITE, encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"whisper"}\n', encoding="utf-8")
    (snapshot / "weights.txt").write_text("round6 local fixture\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("MILIKARA_TEST_ASR_LOG", str(log))
    monkeypatch.setenv("MILIKARA_TEST_ASR_TEXT", TEXT)
    monkeypatch.setenv("MILIKARA_TEST_ASR_MODE", "ok")
    monkeypatch.delenv("MILIKARA_TEST_ASR_DELAY", raising=False)
    monkeypatch.setattr(asr, "find_local_snapshot", lambda model_id: snapshot)
    original_env = ACW._worker_environment

    def child_env():
        env = original_env()
        env["PYTHONPATH"] = str(site) + os.pathsep + env["PYTHONPATH"]
        return env

    monkeypatch.setattr(ACW, "_worker_environment", child_env)

    def events():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        yield SimpleNamespace(snapshot=snapshot, site=site, log=log, events=events)
    finally:
        asr._reset_asr_snapshot_pins_for_tests()


def _run_single(notices, *, token=None, evidence=None, budgets=None):
    with notice_scope(notices.append):
        return ACW.run_asr_cpu_fallback(
            preset_name=PRESET, audio_16k=_audio(), lyric_text=TEXT,
            failure_stage="gpu_forward", failure_type="AsrGpuError",
            evidence=evidence, cancel=token, budgets=budgets or _budgets(),
        )


class _CancelOnUpdate(dict):
    """Inject a real CancelToken firing after a successful evidence mutation."""

    def __init__(self, original, token):
        super().__init__(original)
        self._token = token
        self._fired = False

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        if not self._fired and "executed" in self:
            self._fired = True
            self._token.cancel()


def test_single_cancel_during_result_read_is_terminal_cancelled(worker_env, monkeypatch):
    token = CancelToken()
    notices = []
    original_read = ACW._read_bounded
    observed = []

    def read_with_cancel(path, limit):
        observed.append(Path(path).name)
        if Path(path).name == "result.json":
            token.cancel()
        return original_read(path, limit)

    monkeypatch.setattr(ACW, "_read_bounded", read_with_cancel)
    with pytest.raises(Cancelled):
        _run_single(notices, token=token)

    assert "result.json" in observed
    assert any(event["op"] == "model_forward" for event in worker_env.events())
    terminal = notices[-1]
    assert terminal["state"] == "cancelled"
    assert terminal["id"] == notices[0]["id"]
    assert terminal["meta"]["outcome"] == "cancelled"
    assert terminal["meta"]["reaped"] is True
    assert not any(event["state"] == "resolved" for event in notices)


def test_single_cancel_after_payload_validation_never_resolves(worker_env, monkeypatch):
    token = CancelToken()
    notices = []
    original_validate = ACW._validate_result_payload
    validated = []

    def validate_then_cancel(*args, **kwargs):
        value = original_validate(*args, **kwargs)
        validated.append(value)
        token.cancel()
        return value

    monkeypatch.setattr(ACW, "_validate_result_payload", validate_then_cancel)
    with pytest.raises(Cancelled):
        _run_single(notices, token=token)

    assert validated and validated[0]["actual_device"] == "cpu"
    terminal = notices[-1]
    assert terminal["state"] == "cancelled"
    assert terminal["meta"]["reaped"] is True
    assert not any(event["state"] == "resolved" for event in notices)


def test_single_cancel_during_evidence_update_rolls_back_and_never_resolves(worker_env):
    token = CancelToken()
    notices = []
    original = {"schema": 1, "executed": False, "attempts": [], "failure": {"old": True}}
    evidence = _CancelOnUpdate(original, token)

    with pytest.raises(Cancelled):
        _run_single(notices, token=token, evidence=evidence)

    assert dict(evidence) == original
    assert evidence["executed"] is False
    terminal = notices[-1]
    assert terminal["state"] == "cancelled"
    assert terminal["meta"]["outcome"] == "cancelled"
    assert terminal["meta"]["reaped"] is True
    assert not any(event["state"] == "resolved" for event in notices)


def test_session_cancel_during_evidence_update_rolls_back_and_reaps(worker_env):
    token = CancelToken()
    notices = []
    original = {"schema": 1, "executed": False, "attempts": []}
    evidence = _CancelOnUpdate(original, token)
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        with pytest.raises(Cancelled):
            session.transcribe(_audio(), lyric_text=TEXT, evidence=evidence, cancel=token)

    assert dict(evidence) == original
    assert evidence["executed"] is False
    assert session.closed is True and session.cleanup_confirmed is True
    assert session.slices_completed == 0
    assert len([event for event in notices if event.get("state")]) >= 1
    assert notices[-1]["state"] == "cancelled"
    assert len({event["id"] for event in notices}) == 1
    assert notices[-1]["meta"]["reaped"] is True
    assert not any(event["state"] == "resolved" for event in notices)


def test_snapshot_verify_budget_is_independent_and_default_preserves_legacy_constructor():
    default = ACW.AsrCpuFallbackBudgets()
    assert default.validated() is default
    assert default.startup_s == 30.0
    assert default.snapshot_verify_s >= 300.0
    assert default.snapshot_verify_s != default.startup_s
    legacy = ACW.AsrCpuFallbackBudgets(
        10.0, 20.0, 30.0, 4.0, 5.0, 60.0, 0.02,
    )
    assert legacy.startup_s == 10.0 and legacy.snapshot_verify_s == default.snapshot_verify_s
    for invalid in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            dataclasses.replace(default, snapshot_verify_s=invalid).validated()


class _VirtualHandle:
    def __init__(self, data, clock, *, token=None, cancel_after=None):
        self._data = data
        self._clock = clock
        self._token = token
        self._cancel_after = cancel_after
        self.offset = 0
        self.reads = 0
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size):
        self.reads += 1
        self.read_sizes.append(size)
        chunk = self._data[self.offset:self.offset + size]
        self.offset += len(chunk)
        self._clock[0] += 1.0
        if self._token is not None and self.reads == self._cancel_after:
            self._token.cancel()
        return chunk


class _VirtualPath:
    def __init__(self, data, clock, *, token=None, cancel_after=None):
        self.data = data
        self.clock = clock
        self.token = token
        self.cancel_after = cancel_after
        self.handle = None

    def __str__(self):
        return "<virtual-disk-round6>"

    def open(self, mode):
        assert mode == "rb"
        self.handle = _VirtualHandle(
            self.data, self.clock, token=self.token, cancel_after=self.cancel_after,
        )
        return self.handle


def test_virtual_disk_deadline_stops_between_chunks(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(
        ACW, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _seconds: None),
    )
    monkeypatch.setattr(ACW, "_SNAPSHOT_HASH_CHUNK_BYTES", 4)
    path = _VirtualPath(b"0123456789abcdefghij" * 2, clock)
    memo = {}
    with pytest.raises(ACW._SnapshotHashDeadlineExceeded):
        ACW._file_sha256(path, memo, deadline=2.5)
    handle = path.handle
    assert handle.reads == 3 and handle.offset == 12
    assert handle.read_sizes == [4, 4, 4]
    assert memo == {}


def test_virtual_disk_real_cancel_token_stops_between_chunks(monkeypatch):
    clock = [0.0]
    token = CancelToken()
    monkeypatch.setattr(
        ACW, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _seconds: None),
    )
    monkeypatch.setattr(ACW, "_SNAPSHOT_HASH_CHUNK_BYTES", 4)
    path = _VirtualPath(b"0123456789abcdefghij" * 2, clock, token=token, cancel_after=2)
    memo = {}
    with pytest.raises(Cancelled):
        ACW._file_sha256(path, memo, cancel=token)
    handle = path.handle
    assert handle.reads == 2 and handle.offset == 8
    assert handle.read_sizes == [4, 4]
    assert memo == {}
    assert token.cancelled is True


def test_full_content_fingerprint_includes_last_chunk_and_catches_same_metadata_mutation(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(ACW, "_SNAPSHOT_HASH_CHUNK_BYTES", 4)
    root = tmp_path / "model"
    root.mkdir()
    weights = root / "weights.bin"
    original = bytearray(b"0123456789abcdef!")  # 17 bytes: final partial chunk matters
    weights.write_bytes(original)
    pin = ACW.build_snapshot_pin(root)
    entry = next(item for item in pin.manifest if item["path"] == "weights.bin")
    assert entry["size"] == 17
    assert entry["sha256"] == hashlib.sha256(original).hexdigest()
    assert pin.fingerprint == ACW._digest_json(pin.manifest)
    stat = weights.stat()
    modified = bytearray(original)
    modified[-1] ^= 0x01
    weights.write_bytes(modified)
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert weights.stat().st_size == stat.st_size
    assert weights.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(ValueError, match="changed after it was pinned"):
        ACW.verify_snapshot_pin(pin)


def test_pre_gpu_source_permission_error_is_typed_not_rocm_notice_or_poison(worker_env, monkeypatch):
    notices = []
    real_find = asr.find_local_snapshot
    monkeypatch.setattr(asr, "find_local_snapshot", lambda model_id: (_ for _ in ()).throw(
        PermissionError("model scan denied"),
    ))
    session = ACW.AsrCpuFallbackSession(preset_name=PRESET, budgets=_budgets())
    with notice_scope(notices.append):
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.prepare_before_gpu()
    failure = caught.value
    assert failure.stage == "cpu_setup" and failure.reason_code == "cpu_source_unavailable"
    assert isinstance(failure.__cause__, PermissionError)
    assert failure.source_failure is True and failure.gpu_failure_confirmed is False
    assert session.gpu_failure_confirmed is False
    assert session.closed is False and session.worker_pid is None
    assert notices == []
    # The failed pre-GPU probe did not poison the job-scoped session.
    monkeypatch.setattr(asr, "find_local_snapshot", real_find)
    pin = session.prepare_before_gpu()
    assert pin is not None and pin.path == str(worker_env.snapshot.resolve())
    assert session.closed is False and notices == []
    session.close()
    assert session.closed is True and session.cleanup_confirmed is True


def test_snapshot_drift_pre_gpu_is_unconfirmed_until_real_gpu_failure(worker_env):
    notices = []
    session = ACW.AsrCpuFallbackSession(
        preset_name=PRESET, snapshot_path=str(worker_env.snapshot), budgets=_budgets(),
    )
    with notice_scope(notices.append):
        assert session.prepare_before_gpu() is not None
        (worker_env.snapshot / "weights.txt").write_text("changed before gpu\n", encoding="utf-8")
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session.prepare_before_gpu()
        failure = caught.value
        assert failure.reason_code == "cpu_prepare_failed"
        assert failure.source_failure is True and failure.gpu_failure_confirmed is False
        assert notices == [] and session.closed is False
        # An explicit "not a GPU failure" preparation report must stay silent.
        session.fail_preparation(failure, gpu_failure_confirmed=False)
        assert notices == [] and session.closed is False
        # Only a caller-confirmed GPU failure may publish the sole terminal fallback failure.
        session.fail_preparation(
            failure, failure_stage="gpu_forward", failure_type="AsrGpuError",
        )
    assert session.closed is True and session.cleanup_confirmed is True
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["meta"]["worker_spawned"] is False
    assert notices[-1]["meta"]["reaped"] is False
    assert notices[-1]["meta"]["cleanup_confirmed"] is True
    assert notices[-1]["meta"]["reason_code"] == failure.reason_code
    assert notices[-1]["meta"]["failed_stage"] == "cpu_prepare"
    assert not any(event["state"] == "resolved" for event in notices)


class _FakeProc:
    def poll(self):
        return None


def _install_fake_session_peer(monkeypatch, *, digest_provider, behavior, after_hello=None):
    pid = 424242
    stop = threading.Event()

    def spawn_worker(argv, *, env, **kwargs):
        endpoint = env[ACW.ASR_CPU_SESSION_ENDPOINT]
        token = env[ACW.ASR_CPU_SESSION_TOKEN]
        host, raw_port = endpoint.rsplit(":", 1)

        def client():
            conn = None
            try:
                conn = socket.create_connection((host, int(raw_port)), timeout=2.0)
                conn.settimeout(0.1)
                if behavior == "silent":
                    stop.wait(5.0)
                    return
                ACW._send_frame(conn, {
                    "type": "hello", "protocol": ACW.ASR_CPU_SESSION_PROTOCOL,
                    "token": token, "worker_pid": pid,
                })
                if callable(after_hello):
                    after_hello()
                if behavior == "ready":
                    ACW._send_frame(conn, {
                        "type": "ready", "protocol": ACW.ASR_CPU_SESSION_PROTOCOL,
                        "worker_pid": pid, "manifest_digest": digest_provider(),
                    })
                elif behavior == "ready_error":
                    ACW._send_frame(conn, {
                        "type": "error", "protocol": ACW.ASR_CPU_SESSION_PROTOCOL,
                        "session_id": "ignored-until-error", "request_id": "",
                        "worker_pid": pid, "stage": "cpu_snapshot_verify",
                        "reason_code": "cpu_source_mismatch", "cause_type": "ValueError",
                    })
                stop.wait(5.0)
            except OSError:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

        threading.Thread(target=client, daemon=True).start()
        return SimpleNamespace(pid=pid, proc=_FakeProc())

    def fake_reap(worker, *, timeout_s):
        stop.set()
        return SimpleNamespace(complete=True, pid=pid)

    monkeypatch.setattr(ACW, "spawn_worker", spawn_worker)
    monkeypatch.setattr(ACW, "terminate_and_reap", fake_reap)
    return pid, stop


def test_session_ready_hash_gets_separate_budget_not_startup(tmp_path):
    pin = ACW.build_snapshot_pin(tmp_path)
    monkeypatch = pytest.MonkeyPatch()
    try:
        _install_fake_session_peer(
            monkeypatch, digest_provider=lambda: pin.fingerprint, behavior="wait",
        )
        notices = []
        session = ACW.AsrCpuFallbackSession(
            preset_name=PRESET,
            budgets=_budgets(startup_s=1.0, snapshot_verify_s=0.14, total_s=5.0),
        )
        started = time.monotonic()
        with notice_scope(notices.append):
            with pytest.raises(ACW.AsrCpuFallbackError) as caught:
                session._ensure_worker(pin, cancel=None)
            elapsed = time.monotonic() - started
            assert caught.value.stage == "cpu_snapshot_verify"
            assert caught.value.reason_code == "cpu_timeout"
            assert elapsed < 0.80, f"ready hash consumed startup budget: {elapsed:.3f}s"
            session._fail_terminal(caught.value)
    finally:
        monkeypatch.undo()


def test_session_startup_handshake_still_has_own_budget(tmp_path):
    pin = ACW.build_snapshot_pin(tmp_path)
    monkeypatch = pytest.MonkeyPatch()
    try:
        _install_fake_session_peer(
            monkeypatch, digest_provider=lambda: pin.fingerprint, behavior="silent",
        )
        session = ACW.AsrCpuFallbackSession(
            preset_name=PRESET,
            budgets=_budgets(startup_s=0.14, snapshot_verify_s=2.0, total_s=5.0),
        )
        started = time.monotonic()
        with pytest.raises(ACW.AsrCpuFallbackError) as caught:
            session._ensure_worker(pin, cancel=None)
        elapsed = time.monotonic() - started
        assert caught.value.stage == "cpu_startup" and caught.value.reason_code == "cpu_timeout"
        assert elapsed < 0.75
        session._fail_terminal(caught.value)
    finally:
        monkeypatch.undo()


def test_session_real_cancel_during_ready_hash_is_cancelled_and_reaps(tmp_path):
    pin = ACW.build_snapshot_pin(tmp_path)
    token = CancelToken()
    notices = []
    monkeypatch = pytest.MonkeyPatch()
    try:
        _install_fake_session_peer(
            monkeypatch, digest_provider=lambda: pin.fingerprint, behavior="wait",
            after_hello=lambda: threading.Timer(0.05, token.cancel).start(),
        )
        session = ACW.AsrCpuFallbackSession(
            preset_name=PRESET, budgets=_budgets(startup_s=2.0, snapshot_verify_s=3.0),
        )
        started = time.monotonic()
        with notice_scope(notices.append):
            with pytest.raises(Cancelled):
                session._ensure_worker(pin, cancel=token)
            assert time.monotonic() - started < 1.5
            session._fail_terminal(Cancelled("cancelled during ready hash"))
    finally:
        monkeypatch.undo()
    assert session.closed is True and session.cleanup_confirmed is True
    assert notices[-1]["state"] == "cancelled"
    assert notices[-1]["meta"]["reaped"] is True
    assert not any(event["state"] == "resolved" for event in notices)


def test_worker_host_notimplemented_is_not_reported_as_strong_hip(worker_env, monkeypatch):
    site = worker_env.site / "sitecustomize.py"
    site.write_text(
        site.read_text(encoding="utf-8") + """
_round6_original_generate = Model.generate
def _round6_host_generate(self, input_features, **kwargs):
    if os.environ.get("MILIKARA_TEST_ASR_HOST_NOTIMPLEMENTED") == "1":
        _log("model_forward", device=self._device, shape=list(input_features.data.shape))
        raise NotImplementedError("host tokenizer backend does not implement this optional method")
    return _round6_original_generate(self, input_features, **kwargs)
Model.generate = _round6_host_generate
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("MILIKARA_TEST_ASR_HOST_NOTIMPLEMENTED", "1")
    notices = []
    evidence = {"schema": 1, "executed": False, "attempts": []}
    with pytest.raises(ACW.AsrCpuFallbackError) as caught:
        _run_single(notices, evidence=evidence)
    failure = caught.value
    assert failure.stage == "inferencing"
    assert failure.reason_code == "cpu_forward_failed"
    assert "HIP" not in str(failure) and "ROCm" not in str(failure)
    assert failure.source_failure is False if hasattr(failure, "source_failure") else True
    assert evidence["executed"] is False
    assert notices[-1]["state"] == "failed"
    assert notices[-1]["meta"]["outcome"] == "failed"
    assert not any(event["state"] == "resolved" for event in notices)
