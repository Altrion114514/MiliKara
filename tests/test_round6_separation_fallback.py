"""Round 6: a failed ROCm auto separation is never silently continued in its own process.

The end-to-end cases run the real child script against tiny temporary fake
``torch`` / Demucs modules.  The process-control cases use either a real child
or an in-memory Popen so failure, cancellation, stalling and unconfirmed reap
can be observed deterministically without a GPU.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kara_align import service
from kara_align.audio import separation as S
from kara_align.audio.io import write_wav
from kara_align.interfaces import Cancelled
from kara_align.project.jobs import JobManager, progress_setter
from kara_align.runtime_notices import merge_notice, notice_scope


_FAKE_GPU = """\
def is_rocm(torch):
    hip = getattr(getattr(torch, "version", None), "hip", None)
    return isinstance(hip, str) and bool(hip.strip())


def cuda_device(torch):
    if is_rocm(torch):
        return None  # the failing automatic ROCm device probe
    return "cuda" if torch.cuda.is_available() else None


def classify_gpu_failure(exc):
    raise AssertionError("this fixture does not need exception classification")
"""

_FAKE_TORCH = """\
from types import SimpleNamespace

version = SimpleNamespace(hip={hip!r})


class _Cuda:
    @staticmethod
    def is_available():
        return {cuda!r}

    @staticmethod
    def set_device(device):
        raise AssertionError("unexpected GPU device selection")


class _Mps:
    @staticmethod
    def is_available():
        return {mps!r}


cuda = _Cuda()
backends = SimpleNamespace(mps=_Mps())
"""

_FAKE_DEMUCS = r"""
import array
import json
import math
import os
from pathlib import Path
import sys
import wave

import torch

_cli_args = (json.load(open(sys.argv[1][1:], encoding="utf-8"))
             if sys.argv[1].startswith("@") else json.loads(sys.argv[1]))


def _tone(path, freq, amp, sr, count):
    frames = array.array("h")
    factor = 2.0 * math.pi * freq / sr
    for i in range(count):
        value = int(32767 * amp * math.sin(factor * i))
        frames.append(value)
        frames.append(value)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(frames.tobytes())


class Separator:
    def __init__(self, **kwargs):
        self.output_dir = Path(kwargs.get("output_dir") or ".")
        self.sample_rate = int(kwargs.get("sample_rate") or 44100)
        self.model_dir = Path(kwargs.get("model_file_dir") or self.output_dir)
        self.model_file_dir = str(self.model_dir)

    def download_model_files(self, model_filename=None):
        # Tiny local materialisations of the real downloader's config + shard
        # (or checkpoint + companion YAML + index) layout.
        import hashlib as _hashlib
        self.model_dir.mkdir(parents=True, exist_ok=True)
        checks_path = self.model_dir / "download_checks.json"
        if checks_path.exists():
            try:
                checks = json.loads(checks_path.read_text(encoding="utf-8"))
            except Exception:
                checks = {}
        else:
            checks = {}
        if not isinstance(checks, dict):
            checks = {}
        for sec in (
            "demucs_download_list", "vr_download_list", "mdx_download_list",
            "mdx_download_vip_list", "mdx23c_download_list", "mdx23c_download_vip_list",
            "roformer_download_list",
        ):
            if not isinstance(checks.get(sec), dict):
                checks[sec] = {}
        companions = {
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
            "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "model_bs_roformer_ep_317_sdr_12.9755.yaml",
            "melband_roformer_instvox_duality_v2.ckpt": "config_melbandroformer_instvoc_duality.yaml",
            "MDX23C-8KFFT-InstVoc_HQ.ckpt": "model_2_stem_full_band_8k.yaml",
        }
        target = self.model_dir / model_filename
        if target.suffix.lower() in (".yaml", ".yml"):
            checks["demucs_download_list"][model_filename] = model_filename
            target.write_text("model: deadbeef\n", encoding="utf-8")
            (self.model_dir / "deadbeef-001.th").write_bytes(b"fake-demucs-shard-" + model_filename.encode())
        else:
            payload = b"fake-separator-weights-" + model_filename.encode()
            target.write_bytes(payload)
            if model_filename in companions:
                sec = "mdx23c_download_list" if "MDX23C" in model_filename else "roformer_download_list"
                checks[sec][model_filename] = {model_filename: "x", companions[model_filename]: "y"}
                (self.model_dir / companions[model_filename]).write_text("fake: true\n", encoding="utf-8")
            elif model_filename.lower().endswith((".onnx", ".pth")):
                checks["mdx_download_list"][model_filename] = model_filename
                (self.model_dir / "vr_model_data.json").write_text("{}", encoding="utf-8")
                (self.model_dir / "mdx_model_data.json").write_text(json.dumps({
                    _hashlib.md5(payload).hexdigest(): {
                        "compensate": 1.035, "mdx_dim_f_set": 3072,
                        "mdx_dim_t_set": 8, "mdx_n_fft_scale_set": 6144,
                    }
                }), encoding="utf-8")
        checks_path.write_text(json.dumps(checks), encoding="utf-8")

    def load_model(self, model_filename):
        self.model_filename = model_filename

    def separate(self, input_path):
        # All access to accelerator state happens inside this fresh child.  The
        # real script's CPU branch must have hidden both CUDA and MPS.
        evidence = {
            "pid": os.getpid(),
            "device": _cli_args.get("device"),
            "cuda_available_in_separator": bool(torch.cuda.is_available()),
            "mps_available_in_separator": bool(torch.backends.mps.is_available()),
            "hip": getattr(torch.version, "hip", None),
            "model": self.model_filename,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "child_evidence.json").write_text(
            json.dumps(evidence), encoding="utf-8")
        # A 0.5 s four-stem Demucs-like result: the parent merges Drums+Bass+Other.
        count = self.sample_rate // 2
        name = Path(input_path).stem
        specs = [
            ("Vocals", 440.0, 0.18),
            ("Drums", 220.0, 0.09),
            ("Bass", 110.0, 0.09),
            ("Other", 330.0, 0.05),
        ]
        files = []
        for stem, freq, amp in specs:
            path = self.output_dir / f"{name}_({stem})_htdemucs_ft.wav"
            _tone(path, freq, amp, self.sample_rate, count)
            files.append(str(path))
        return files
"""

_FAKE_MODEL_DOWNLOAD = """\
def download_file_resumable(*args, **kwargs):
    raise AssertionError("fixture separator must not download")
"""


def _install_fake_child_modules(tmp_path, *, hip, cuda=True, mps=False):
    """Write the smallest fake torch/Demucs packages visible from the child cwd."""
    torch_dir = tmp_path / "torch"
    torch_dir.mkdir()
    (torch_dir / "__init__.py").write_text(
        _FAKE_TORCH.format(hip=hip, cuda=cuda, mps=mps), encoding="utf-8")

    separator_dir = tmp_path / "audio_separator"
    separator_dir.mkdir()
    (separator_dir / "__init__.py").write_text("", encoding="utf-8")
    (separator_dir / "separator.py").write_text(_FAKE_DEMUCS, encoding="utf-8")

    kara_dir = tmp_path / "kara_align"
    (kara_dir / "audio").mkdir(parents=True)
    (kara_dir / "__init__.py").write_text("", encoding="utf-8")
    (kara_dir / "gpu.py").write_text(_FAKE_GPU, encoding="utf-8")
    (kara_dir / "audio" / "__init__.py").write_text("", encoding="utf-8")
    (kara_dir / "audio" / "model_download.py").write_text(
        _FAKE_MODEL_DOWNLOAD, encoding="utf-8")


def _source_wav(path):
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    signal = 0.08 * np.sin(2 * np.pi * 440 * t) + 0.04 * np.sin(2 * np.pi * 220 * t)
    write_wav(path, np.vstack([signal, signal]).astype(np.float32), sr, subtype="FLOAT")
    return sr


def _child_evidence(out, device=None):
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(out) / ".separation-attempts").glob("*/output/child_evidence.json"),
                           key=lambda item: item.stat().st_mtime_ns)
    ]
    if device is not None:
        records = [record for record in records if record.get("device") == device]
    assert records
    return records[-1]


def _prepare_fake_separation(monkeypatch, tmp_path, **torch_flags):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    _install_fake_child_modules(tmp_path, **torch_flags)
    # The parent already imported its real modules.  The separator child uses
    # its cwd (tmp_path) ahead of PYTHONPATH and therefore sees only the fakes.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(S, "ensure_available", lambda: "fake-audio-separator")
    monkeypatch.setattr(S, "model_dir_for", lambda _name: tmp_path / "models")
    src = tmp_path / "song.wav"
    sr = _source_wav(src)
    return src, tmp_path / "out", sr


def test_legacy_silent_rocm_fallback_is_zero_exit_and_publishes_no_notice(monkeypatch, tmp_path):
    """Negative control for the reviewed bug, not an accepted protocol record.

    A pre-fix child silently turns its own accelerator probe into CPU work and
    exits successfully.  Its parent sees only exit 0 and a valid-looking result:
    there is no typed failure and therefore no notice.  The new real child must
    never take this route (covered by the end-to-end tests below).
    """
    legacy_script = r"""
import json, sys
args = json.loads(sys.argv[1])
assert args["device"] == "auto"
# The reviewed old child: GPU probe failed, so it hid CUDA and carried on in
# this same process.  Result looks ordinary and exit status is 0.
print("@@RESULT@@" + json.dumps({"files": []}), flush=True)
"""
    monkeypatch.setattr(S, "_CHILD_SCRIPT", legacy_script)
    legacy_file = tmp_path / "legacy.ckpt"
    legacy_file.write_bytes(b"x")
    legacy_sha = S._path_sha256(legacy_file)
    dummy = S.ModelSnapshot(
        digest="0" * 64, model_filename="legacy.ckpt", model_dir=str(tmp_path),
        manifest={"schema": S._SNAPSHOT_SCHEMA, "model_filename": "legacy.ckpt",
                  "files": [{"path": "legacy.ckpt", "size": 1, "sha256": legacy_sha}]},
    )
    monkeypatch.setattr(S, "snapshot_model_files", lambda *_a, **_k: dummy)
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(S.SeparationProvenanceError, match="结果回执"):
            S._run_child(
                {"device": "auto", "model_filename": "legacy.ckpt",
                 "input": str(_simple_source(tmp_path)), "out_dir": str(tmp_path / "out")},
                None, None, None, None, "auto",
                "旧路径人声分离", 0.05, 0.5,
            )
    assert notices == []


def test_rocm_probe_failure_runs_demucs_in_new_cpu_worker_and_resolves_one_notice(
        monkeypatch, tmp_path):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=False)
    progress = []
    notices = []
    with notice_scope(notices.append):
        result = S.separate(
            src, out, "demucs-htdemucs", device="auto",
            progress=lambda fraction, message: progress.append((fraction, message)),
        )

    assert result.vocals_path.is_file() and result.instrumental_path.is_file()
    assert result.report["instrumental_merged_from"] == [
        "input_(Drums)_htdemucs_ft.wav",
        "input_(Bass)_htdemucs_ft.wav",
        "input_(Other)_htdemucs_ft.wav",
    ]
    assert [n["state"] for n in notices] == ["pending", "active", "resolved"]
    assert {n["kind"] for n in notices} == {"rocm_cpu_fallback"}
    assert len({n["id"] for n in notices}) == 1
    pending, active, resolved = notices
    assert pending["reason"] == active["reason"] == resolved["reason"] == "rocm_gpu_device_probe_failed"
    assert pending["stage"] == "gpu_device_probe"
    assert active["stage"] == resolved["stage"] == "cpu_worker"

    failed_pid = pending["meta"]["failed_worker_pid"]
    failed_reported_pid = pending["meta"]["failed_worker_reported_pid"]
    cpu_pid = active["meta"]["cpu_worker_pid"]
    assert isinstance(failed_pid, int) and isinstance(failed_reported_pid, int)
    assert isinstance(cpu_pid, int)
    assert failed_pid != cpu_pid
    assert active["meta"]["failed_worker_reported_pid"] == failed_reported_pid
    assert resolved["meta"]["failed_worker_reported_pid"] == failed_reported_pid
    assert pending["meta"]["cleanup_confirmed"] is True  # failed GPU worker already reaped
    assert pending["meta"]["cpu_worker_started"] is False
    assert active["meta"]["isolated_cpu_process"] is True
    assert active["meta"]["result_validated"] is False
    assert resolved["meta"]["result_validated"] is True
    assert resolved["meta"]["cleanup_confirmed"] is True
    assert resolved["meta"]["reused_failed_process"] is False
    assert resolved["meta"]["cpu_worker_pids"] == [cpu_pid]
    assert all(record["confirmed"] for record in resolved["meta"]["worker_cleanups"])
    assert [record["role"] for record in resolved["meta"]["worker_cleanups"]] == [
        "rocm_auto", "cpu_fallback"]

    child = _child_evidence(out, "cpu")
    # On Windows a venv python.exe is a launcher: Popen's root PID and the
    # interpreter's reported PID are distinct.  The new CPU interpreter is
    # nevertheless distinct from the failed GPU interpreter, not a reuse.
    assert isinstance(child["pid"], int)
    assert child["pid"] != failed_reported_pid
    assert child["device"] == "cpu"
    assert child["cuda_available_in_separator"] is False
    assert child["mps_available_in_separator"] is False
    assert child["model"] == "htdemucs_ft.yaml"

    evidence = result.report["runtime_fallback"]
    assert evidence["notice_id"] == pending["id"]
    assert evidence["isolated_cpu_process"] is True
    assert evidence["cleanup_confirmed"] is True
    assert evidence["reused_failed_process"] is False
    assert evidence["cpu_worker_pids"] == [cpu_pid]
    merged = []
    for event in notices:
        merged = merge_notice(merged, event)
    assert len(merged) == 1
    assert merged[0]["id"] == pending["id"]
    assert merged[0]["state"] == "resolved"
    assert merged[0]["revision"] == 3


def test_job_manager_run_separation_persists_resolved_notice_on_real_job(
        monkeypatch, tmp_path):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "kara-home"))
    src, _out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=False)
    project = service.create_dir(tmp_path / "project", "round6-job-notice", "plain")
    service.add_audio(project, src, "original")
    manager = JobManager(heavy_workers=1, light_workers=1)
    try:
        def run(job):
            return service.run_separation(
                project, "demucs-htdemucs", cancel=job.cancel_token,
                progress=progress_setter(job), device="auto",
            )

        # Match the real /separate endpoint: default heavy=True, with the
        # job's cancel token and progress setter passed to run_separation.
        job = manager.submit("separate", run, project_id=project.project.id)
        deadline = time.monotonic() + 30
        while job.status in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert job.status == "succeeded", (job.status, job.error)
        assert job.id.startswith("job") and len(job.id) == 13
        assert manager.get(job.id) is job
        assert job.kind == "separate" and job.project_id == project.project.id
        assert job.progress == 1.0 and job.message == "完成" and job.finished
        assert job.error is None and isinstance(job.output, dict)
        evidence = job.output["report"]["runtime_fallback"]
        assert len(job.output["assets"]) == 2
        assert project.project.asset("vocals").id == job.output["assets"][0]
        assert project.project.asset("instrumental").id == job.output["assets"][1]

        persisted = manager.get(job.id).to_dict()
        assert persisted["id"] == job.id and persisted["status"] == "succeeded"
        notices = persisted["notices"]
        assert len(notices) == 1
        notice = notices[0]
        assert notice["id"] == evidence["notice_id"]
        assert notice["kind"] == "rocm_cpu_fallback"
        assert notice["state"] == "resolved"
        assert notice["owner_kind"] == "job" and notice["owner_id"] == job.id
        assert notice["stage"] == "cpu_worker"
        assert (notice["revision"], notice["sequence"]) == (3, 3)
        assert persisted["notices_revision"] == 3
        meta = notice["meta"]
        assert meta["result_validated"] is True
        assert meta["isolated_cpu_process"] is True
        assert meta["cleanup_confirmed"] is True
        assert meta["reused_failed_process"] is False
        assert meta["trigger_kind"] == "rocm_device_probe_failed"
        assert [r["role"] for r in meta["worker_cleanups"]] == ["rocm_auto", "cpu_fallback"]
    finally:
        manager.shutdown()


def test_non_rocm_cuda_auto_stays_in_initial_worker_without_fallback_notice(
        monkeypatch, tmp_path):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip=None, cuda=True, mps=False)
    notices = []
    with notice_scope(notices.append):
        result = S.separate(src, out, "demucs-htdemucs", device="auto")
    assert notices == []
    assert "runtime_fallback" not in result.report
    assert result.report["instrumental_merged_from"]
    evidence = _child_evidence(out)
    assert evidence["device"] == "auto"
    assert evidence["cuda_available_in_separator"] is True
    assert evidence["mps_available_in_separator"] is False


def test_classified_strong_hip_failure_uses_typed_protocol_and_fresh_cpu_worker(
        monkeypatch, tmp_path):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=False)
    (tmp_path / "kara_align" / "gpu.py").write_text(
        _FAKE_GPU
        + """
def cuda_device(torch):
    raise RuntimeError("HIP runtime error: invalid device function")


def classify_gpu_failure(exc):
    from types import SimpleNamespace
    assert "HIP runtime error" in str(exc)
    return SimpleNamespace(value="gpu_execution_failure")
""",
        encoding="utf-8",
    )
    notices = []
    with notice_scope(notices.append):
        result = S.separate(src, out, "demucs-htdemucs", device="auto")

    assert result.vocals_path.is_file() and result.instrumental_path.is_file()
    assert [n["state"] for n in notices] == ["pending", "active", "resolved"]
    assert len({n["id"] for n in notices}) == 1
    assert notices[0]["reason"] == "rocm_hip_runtime_failure"
    assert notices[0]["stage"] == "gpu_device_probe"
    evidence = result.report["runtime_fallback"]
    assert evidence["trigger_kind"] == "rocm_hip_runtime_failure"
    assert evidence["trigger_stage"] == "gpu_device_probe"
    assert evidence["cause_kind"] == "gpu_execution_failure"
    assert evidence["isolated_cpu_process"] is True
    assert evidence["cleanup_confirmed"] is True
    child = _child_evidence(out, "cpu")
    assert child["device"] == "cpu"
    assert child["cuda_available_in_separator"] is False


def test_explicit_cpu_on_rocm_hides_accelerators_without_a_fallback_notice(
        monkeypatch, tmp_path):
    src, out, _sr = _prepare_fake_separation(
        monkeypatch, tmp_path, hip="6.2.0-fake-rocm", cuda=True, mps=True)
    notices = []
    with notice_scope(notices.append):
        result = S.separate(src, out, "demucs-htdemucs", device="cpu")
    assert notices == []
    assert "runtime_fallback" not in result.report
    evidence = _child_evidence(out)
    assert evidence["device"] == "cpu"
    assert evidence["cuda_available_in_separator"] is False
    assert evidence["mps_available_in_separator"] is False


_SCRIPT_TYPED_HEADER = r"""
import json, os, sys
args = json.loads(sys.argv[1])
wire = args["_milikara_separation_protocol"]


def typed(stage="gpu_forward", cause="out_of_memory", kind="rocm_hip_runtime_failure"):
    record = {"protocol": "milikara.separation.rocm-failure/1",
              "request_id": wire["request_id"], "kind": kind, "stage": stage,
              "cause_kind": cause, "pid": os.getpid()}
    print("@@SEPARATION_STATUS@@" + json.dumps(record), flush=True)
    raise SystemExit(86)
"""


def _simple_source(tmp_path):
    src = tmp_path / "source.wav"
    write_wav(src, np.zeros((2, 4410), dtype=np.float32), 44100, subtype="FLOAT")
    return src


def _prepare_script_models(monkeypatch, tmp_path):
    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    preset = S.get_preset("melband-roformer")
    checks = {sec: {} for sec in S._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["roformer_download_list"]["melband"] = {
        preset.model_filename: "x",
        "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml": "y",
    }
    (models / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (models / preset.model_filename).write_bytes(b"fake-melband-checkpoint")
    (models / "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml").write_text("fake: true\n", encoding="utf-8")
    monkeypatch.setattr(S, "ensure_available", lambda: "fake")
    monkeypatch.setattr(S, "model_dir_for", lambda _name: models)


def test_cpu_fallback_failure_is_reported_as_failed_not_resolved(monkeypatch, tmp_path):
    child = _SCRIPT_TYPED_HEADER + r"""
if args["device"] == "auto":
    typed()
sys.stderr.write("CPU replacement failed deliberately\n")
sys.stderr.flush()
raise SystemExit(7)
"""
    monkeypatch.setattr(S, "_CHILD_SCRIPT", child)
    _prepare_script_models(monkeypatch, tmp_path)
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(S.SeparationError, match="退出码 7"):
            S.separate(_simple_source(tmp_path), tmp_path / "out", "melband-roformer")
    assert [n["state"] for n in notices] == ["pending", "active", "failed"]
    assert len({n["id"] for n in notices}) == 1
    terminal = notices[-1]
    assert terminal["reason"] == "rocm_cpu_fallback_failed"
    assert terminal["meta"]["terminal_reason"] == "cpu_worker_failed"
    assert terminal["meta"]["result_validated"] is False
    assert terminal["meta"]["cleanup_confirmed"] is True


def test_cancel_during_cpu_fallback_is_terminal_cancelled(monkeypatch, tmp_path):
    child = _SCRIPT_TYPED_HEADER + r"""
if args["device"] == "auto":
    typed(cause="transient_launch")
import time
time.sleep(30)
"""
    monkeypatch.setattr(S, "_CHILD_SCRIPT", child)
    _prepare_script_models(monkeypatch, tmp_path)
    cancel = SimpleNamespace(cancelled=False)
    notices = []

    def observe(notice):
        notices.append(notice)
        if notice["state"] == "active":
            cancel.cancelled = True

    with notice_scope(observe):
        with pytest.raises(Cancelled):
            S.separate(_simple_source(tmp_path), tmp_path / "out", "melband-roformer",
                       cancel=cancel)
    assert [n["state"] for n in notices] == ["pending", "active", "cancelled"]
    assert notices[-1]["meta"]["cleanup_confirmed"] is True
    assert notices[-1]["meta"]["result_validated"] is False
    assert notices[-1]["meta"]["terminal_reason"] == "cancelled"


def test_stalled_cpu_fallback_is_failed_after_reap(monkeypatch, tmp_path):
    child = _SCRIPT_TYPED_HEADER + r"""
if args["device"] == "auto":
    typed(cause="transient_launch")
import time
time.sleep(30)
"""
    monkeypatch.setattr(S, "_CHILD_SCRIPT", child)
    _prepare_script_models(monkeypatch, tmp_path)
    notices = []
    with notice_scope(notices.append):
        with pytest.raises(S.SeparationError, match="没有任何进展"):
            S.separate(_simple_source(tmp_path), tmp_path / "out", "melband-roformer",
                       stall_s=0.4)
    assert [n["state"] for n in notices] == ["pending", "active", "failed"]
    assert notices[-1]["meta"]["terminal_reason"] == "cpu_worker_stalled"
    assert notices[-1]["meta"]["result_validated"] is False
    assert notices[-1]["meta"]["cleanup_confirmed"] is True


def test_unconfirmed_cpu_worker_reap_never_publishes_resolved(monkeypatch, tmp_path):
    """A callback failure cannot hide an unconfirmed replacement cleanup."""
    child = _SCRIPT_TYPED_HEADER + r"""
if args["device"] == "auto":
    typed(cause="transient_launch")
sys.stderr.write("10%|\n")
sys.stderr.flush()
import time
time.sleep(30)
"""
    monkeypatch.setattr(S, "_CHILD_SCRIPT", child)
    _prepare_script_models(monkeypatch, tmp_path)
    real_reap = S.terminate_and_reap
    reaps = []

    def sometimes_unconfirmed(worker, timeout_s=5.0):
        actual = real_reap(worker, timeout_s=timeout_s)
        reaps.append(actual)
        if len(reaps) == 2:
            # The real tree is cleaned up so the test leaks nothing; the
            # supervisor is nevertheless told that cleanup was not confirmed.
            return S.ProcessReapResult(
                pid=actual.pid, complete=False, returncode=None,
                error="simulated unconfirmed replacement cleanup",
            )
        return actual

    monkeypatch.setattr(S, "terminate_and_reap", sometimes_unconfirmed)
    notices = []
    fired = {"value": False}

    def progress(_fraction, message):
        if "人声分离中 10%" in message and not fired["value"]:
            fired["value"] = True
            raise RuntimeError("callback interrupted after the replacement started")

    with notice_scope(notices.append):
        with pytest.raises(S.SeparationCleanupError, match="未确认回收"):
            S.separate(_simple_source(tmp_path), tmp_path / "out", "melband-roformer",
                       progress=progress)
    assert len(reaps) == 2
    assert fired["value"] is True
    assert reaps[0].execution_pid != reaps[1].execution_pid
    assert [n["state"] for n in notices] == ["pending", "active", "failed"]
    terminal = notices[-1]
    assert terminal["reason"] == "rocm_cpu_fallback_cleanup_unconfirmed"
    assert terminal["meta"]["terminal_reason"] == "worker_cleanup_unconfirmed"
    assert terminal["meta"]["cleanup_confirmed"] is False
    assert terminal["meta"]["result_validated"] is False
    assert terminal["meta"]["failed_worker_pid"] == reaps[0].execution_pid
    assert terminal["meta"]["cpu_worker_pid"] == reaps[1].execution_pid
    assert [r["confirmed"] for r in terminal["meta"]["worker_cleanups"]] == [True, False]


def _typed_line(pid, token, **overrides):
    record = {
        "protocol": S._ROCM_FAILURE_PROTOCOL, "request_id": token,
        "kind": "rocm_hip_runtime_failure", "stage": "gpu_forward",
        "cause_kind": "out_of_memory", "pid": pid,
    }
    record.update(overrides)
    return S._ROCM_FAILURE_MARKER + json.dumps(record, sort_keys=True, separators=(",", ":"))


def test_typed_rocm_status_parser_rejects_forgeries_and_ambiguous_records():
    token, pid = "a" * 32, 51234
    good = _typed_line(pid, token)
    assert S._parse_rocm_failure(good + "\n", 86, token, pid) == {
        "kind": "rocm_hip_runtime_failure", "stage": "gpu_forward",
        "cause_kind": "out_of_memory", "reported_pid": pid,
        "parent_worker_pid": pid,
    }
    # With the shared identity handshake, the parent verifies the real child
    # execution PID itself; a mismatched PID claim is now rejected.
    assert S._parse_rocm_failure(good + "\n", 86, token, pid + 1) is None
    assert S._parse_rocm_failure(good + "\n", 0, token, pid) is None
    assert S._parse_rocm_failure(good + "\n", 1, token, pid) is None
    assert S._parse_rocm_failure(good + "\n", 86, "b" * 32, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(pid, "é" * 32) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(pid, "A" * 32) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(good + "\n" + good + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(pid, token, stage="not-a-stage") + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(pid, token, cause_kind="free text") + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(pid, token, kind="rocm_device_probe_failed") + "\n", 86, token, pid) is None
    duplicate = _typed_line(pid, token)[:-1] + ',"pid":' + str(pid) + "}"
    assert S._parse_rocm_failure(duplicate + "\n", 86, token, pid) is None
    extra = _typed_line(pid, token)[:-1] + ',"extra":1}'
    assert S._parse_rocm_failure(extra + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(_typed_line(0, token) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(_typed_line(-4, token) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(
        _typed_line(2 ** 63, token) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(_typed_line("51234", token) + "\n", 86, token, pid) is None
    assert S._parse_rocm_failure(_typed_line(51234.0, token) + "\n", 86, token, pid) is None
