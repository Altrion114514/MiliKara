"""Round 11 regression tests: third-party SystemExit(1) wrapping strong HIP load failures."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import secrets
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from kara_align.align.backends.rocm_process import unreaped_workers
from kara_align.audio import separation as sep
from kara_align.audio.io import load_audio, write_wav
from kara_align.interfaces import Cancelled
from kara_align.runtime_notices import notice_scope
from tests.test_gpu_round6_hip_diagnostics import CountingRocmTorch

_CHILD_PATH = Path(sep.__file__).with_name("separation_child.py")
_UNSET = object()


def _load_child_harness():
    src = _CHILD_PATH.read_text(encoding="utf-8")
    helpers = src.split("_raw_arg = sys.argv[1]")[0] + src[
        src.index("_ROCM_FAILURE_PROTOCOL =") : src.index("def _verify_binding")
    ]
    block = textwrap.dedent(src[src.index("    _ambient_load =") : src.index("    _ambient_sep =")])
    return helpers, block


def _exec_load_block(
    *,
    loader,
    rocm_auto: bool = True,
    actual_device: str = "cuda",
    request_id: str | None = None,
    requested_device: str | None = None,
    torch_cuda: object = _UNSET,
    torch_hip: object = _UNSET,
    torch_override: object = _UNSET,
    binding_override: object = _UNSET,
    with_ambient: BaseException | None = None,
    verify_binding_override=None,
    managed_error_types: set[str] | None = None,
    use_child_provenance_cls: bool = False,
    provenance_message: str = "",
):
    helpers, block = _load_child_harness()
    ns: dict = {}
    exec(helpers, ns)
    token = request_id or secrets.token_hex(16)
    args = {
        "device": requested_device if requested_device is not None else ("cpu" if actual_device == "cpu" else "auto"),
        "model_filename": "dummy.ckpt",
        "_milikara_separation_protocol": {
            "request_id": token,
            "protocol": ns["_ROCM_FAILURE_PROTOCOL"],
        },
    }
    if use_child_provenance_cls:
        prov_cls = ns["_SeparationProvenanceAbort"]

        def _loader(**_kw):
            try:
                raise prov_cls(provenance_message)
            except RuntimeError:
                sys.exit(1)

        loader = _loader

    resolved_cuda = (None if rocm_auto else "12.8") if torch_cuda is _UNSET else torch_cuda
    resolved_hip = ("7" if rocm_auto else None) if torch_hip is _UNSET else torch_hip
    resolved_torch = (
        SimpleNamespace(version=SimpleNamespace(cuda=resolved_cuda, hip=resolved_hip))
        if torch_override is _UNSET else torch_override
    )
    resolved_binding = {"request_id": token} if binding_override is _UNSET else binding_override

    ns.update(
        _rocm_auto=rocm_auto,
        _actual_device=actual_device,
        torch=resolved_torch,
        args=args,
        sep=types.SimpleNamespace(load_model=loader),
        _verify_separator_dirs=lambda _s: None,
        _resolve_bound_snapshot_file=lambda p, **_kw: p,
        _verify_binding=verify_binding_override or (lambda *_a, **_kw: None),
        _BINDING=resolved_binding,
    )
    if managed_error_types is not None:
        ns["_is_managed_error"] = lambda exc: type(exc).__name__ in managed_error_types

    output = io.StringIO()
    raised: BaseException | None = None
    rc = 0
    try:
        with contextlib.redirect_stdout(output):
            if with_ambient is not None:
                try:
                    raise with_ambient
                except BaseException:
                    exec(block, ns)
            else:
                exec(block, ns)
    except BaseException as exc:
        raised = exc
        rc = exc.code if isinstance(exc, SystemExit) else 1
    out = output.getvalue()
    fact = sep._parse_rocm_failure(out, rc, token, os.getpid())
    managed = sep._parse_managed_error(out, rc)
    return raised, rc, out, fact, managed


def _make_wrapped_loader(exc_factory, *, exit_code=1, from_none: bool = False):
    def _loader(**_kw):
        try:
            raise exc_factory()
        except BaseException:
            if from_none:
                raise SystemExit(exit_code) from None
            sys.exit(exit_code)

    return _loader


# ---------------------------------------------------------------------------
# Positive controls: strong HIP/ROCm RuntimeError turned into SystemExit(1)
# ---------------------------------------------------------------------------

class _FakeOutOfMemoryError(RuntimeError):
    pass


_FakeOutOfMemoryError.__name__ = "OutOfMemoryError"


@pytest.mark.parametrize(
    ("exc_factory", "expected_cause"),
    [
        (
            lambda: RuntimeError(
                "CUDA error: unspecified launch failure\nSearch for hipErrorLaunchFailure"
            ),
            "transient_launch",
        ),
        (
            lambda: RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB"),
            "out_of_memory",
        ),
        (
            lambda: _FakeOutOfMemoryError("allocation failed"),
            "out_of_memory",
        ),
        (
            lambda: RuntimeError("HIP error: context is destroyed"),
            "context_corruption",
        ),
        (
            lambda: RuntimeError("HIP error: an illegal memory access was encountered"),
            "context_corruption",
        ),
        (
            lambda: RuntimeError("HIP error: invalid device function"),
            "gpu_incompatible",
        ),
        (
            lambda: RuntimeError("MIOpen Error: miopenStatusNotImplemented"),
            "gpu_incompatible",
        ),
        (
            lambda: RuntimeError("MIOpen Error: miopenStatusInternalError"),
            "gpu_execution_failure",
        ),
        (
            lambda: RuntimeError(
                "HIP error: hipErrorNotReady\nHIP error: an illegal memory access was encountered"
            ),
            "context_corruption",
        ),
    ],
)
def test_r11_strong_hip_sysexit_reports_gpu_model_load_86(exc_factory, expected_cause):
    raised, rc, _out, fact, managed = _exec_load_block(
        loader=_make_wrapped_loader(exc_factory)
    )
    assert isinstance(raised, SystemExit)
    assert rc == sep._ROCM_FAILURE_EXIT == 86
    assert managed is None
    assert fact is not None
    assert fact["kind"] == "rocm_hip_runtime_failure"
    assert fact["stage"] == "gpu_model_load"
    assert fact["cause_kind"] == expected_cause


def test_r11_explicit_cause_chain_inside_sysexit_reports_86():
    def _loader(**_kw):
        try:
            try:
                raise RuntimeError("HIP error: context is destroyed")
            except RuntimeError as cause:
                raise RuntimeError("transfer failed") from cause
        except RuntimeError:
            sys.exit(1)

    _raised, rc, _out, fact, _managed = _exec_load_block(loader=_loader)
    assert rc == 86
    assert fact is not None
    assert fact["stage"] == "gpu_model_load"
    assert fact["cause_kind"] == "context_corruption"


# ---------------------------------------------------------------------------
# Negative controls: all 10 required non-ROCm / non-fallback categories
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "exc_factory",
    [
        # 1. Ordinary weights / state_dict errors
        lambda: RuntimeError("invalid state_dict: missing model weights"),
        lambda: RuntimeError("Error(s) in loading state_dict for MelBandRoformer: size mismatch"),
        lambda: RuntimeError("size mismatch for layers.0.weight"),
        # 2. Missing / corrupt / read errors
        lambda: FileNotFoundError("missing checkpoint"),
        lambda: OSError("disk read failed"),
        lambda: EOFError("unexpected end of checkpoint"),
        lambda: RuntimeError(
            "PytorchStreamReader failed reading zip archive: failed finding central directory"
        ),
        lambda: RuntimeError("Invalid magic number; corrupt file?"),
        # 4. Host OOM
        lambda: MemoryError("host memory exhausted"),
        lambda: RuntimeError("host out of memory"),
        lambda: RuntimeError("GPU-backed normalizer: out of memory while allocating host buffer"),
        # 5. All 6 weak HIP enums + generic host GPU wording
        lambda: RuntimeError("HIP error: hipErrorNoDevice"),
        lambda: RuntimeError("HIP error: hipErrorNotReady"),
        lambda: RuntimeError("HIP error: hipErrorInitializationError"),
        lambda: RuntimeError("HIP error: hipErrorUnknown"),
        lambda: RuntimeError("HIP error: hipErrorInsufficientDriver"),
        lambda: RuntimeError("HIP error: hipErrorNotInitialized"),
        lambda: RuntimeError("GPU model load failed"),
    ],
)
def test_r11_negative_controls_never_emit_86(exc_factory):
    raised, rc, out, fact, managed = _exec_load_block(
        loader=_make_wrapped_loader(exc_factory)
    )
    assert isinstance(raised, SystemExit)
    assert rc == 1
    assert sep._ROCM_FAILURE_MARKER not in out
    assert fact is None
    assert managed is None


@pytest.mark.parametrize("exit_code", [0, 1, 2, "error", True])
def test_r11_plain_sysexit_variants_never_emit_86(exit_code):
    raised, rc, out, fact, _managed = _exec_load_block(
        loader=lambda **_kw: sys.exit(exit_code)
    )
    assert isinstance(raised, SystemExit)
    assert rc == exit_code
    assert sep._ROCM_FAILURE_MARKER not in out
    assert fact is None


def test_r11_sysexit_from_none_rejected():
    _raised, rc, out, fact, _managed = _exec_load_block(
        loader=_make_wrapped_loader(
            lambda: RuntimeError("HIP error: context is destroyed"),
            from_none=True,
        )
    )
    assert rc == 1
    assert sep._ROCM_FAILURE_MARKER not in out
    assert fact is None


def test_r11_ambient_and_historical_hip_exceptions_rejected():
    # Outer active HIP exception + inner plain sys.exit(1)
    _r1, rc1, out1, fact1, _ = _exec_load_block(
        loader=lambda **_kw: sys.exit(1),
        with_ambient=RuntimeError("HIP error: context is destroyed"),
    )
    assert rc1 == 1 and fact1 is None and sep._ROCM_FAILURE_MARKER not in out1

    # Outer active HIP exception + inner ordinary weights error -> sys.exit(1)
    _r2, rc2, out2, fact2, _ = _exec_load_block(
        loader=_make_wrapped_loader(
            lambda: RuntimeError("invalid state_dict: missing model weights")
        ),
        with_ambient=RuntimeError("HIP error: context is destroyed"),
    )
    assert rc2 == 1 and fact2 is None and sep._ROCM_FAILURE_MARKER not in out2

    # Manually attached unraised historical HIP exception
    def _unraised_ctx(**_kw):
        se = SystemExit(1)
        se.__context__ = RuntimeError("HIP error: context is destroyed")
        raise se

    _r3, rc3, out3, fact3, _ = _exec_load_block(loader=_unraised_ctx)
    assert rc3 == 1 and fact3 is None and sep._ROCM_FAILURE_MARKER not in out3

    # Previously caught (sibling frame) HIP exception manually attached
    def _raised_earlier_outside_callee(**_kw):
        stale = None
        try:
            raise RuntimeError("HIP error: context is destroyed")
        except RuntimeError as e:
            stale = e
        se = SystemExit(1)
        se.__context__ = stale
        raise se

    # Note: _raised_earlier_outside_callee IS a callee frame, so test a true
    # sibling/outside-callee traceback created before calling load_model.
    stale_holder: list[BaseException] = []
    try:
        raise RuntimeError("HIP error: context is destroyed")
    except RuntimeError as old_exc:
        stale_holder.append(old_exc)

    def _attach_outer_stale(**_kw):
        se = SystemExit(1)
        se.__context__ = stale_holder[0]
        raise se

    _r4, rc4, out4, fact4, _ = _exec_load_block(loader=_attach_outer_stale)
    assert rc4 == 1 and fact4 is None and sep._ROCM_FAILURE_MARKER not in out4

    # Implicit __context__ chain where inner ordinary weights error hides earlier HIP
    def _implicit_override(**_kw):
        try:
            try:
                raise RuntimeError("HIP error: context is destroyed")
            except RuntimeError:
                raise RuntimeError("invalid state_dict: missing model weights")
        except RuntimeError:
            sys.exit(1)

    _r5, rc5, out5, fact5, _ = _exec_load_block(loader=_implicit_override)
    assert rc5 == 1 and fact5 is None and sep._ROCM_FAILURE_MARKER not in out5


def test_r11_post_load_sysexit_not_treated_as_load_failure():
    def _post_load_exit(*_a, **_kw):
        try:
            raise RuntimeError("CUDA error: unspecified launch failure")
        except RuntimeError:
            sys.exit(1)

    _raised, rc, out, fact, _managed = _exec_load_block(
        loader=lambda **_kw: None,
        verify_binding_override=_post_load_exit,
    )
    assert rc == 1
    assert sep._ROCM_FAILURE_MARKER not in out
    assert fact is None


@pytest.mark.parametrize("cancel_exc", [Cancelled("user cancelled"), KeyboardInterrupt()])
def test_r11_user_cancellation_preserved(cancel_exc):
    raised, rc, out, fact, _managed = _exec_load_block(
        loader=lambda **_kw: (_ for _ in ()).throw(cancel_exc)
    )
    assert type(raised) is type(cancel_exc)
    assert rc != 86
    assert sep._ROCM_FAILURE_MARKER not in out
    assert fact is None


@pytest.mark.parametrize(
    "err_name",
    ["WorkerAdmissionBlocked", "WorkerSpawnCleanupError", "WorkerJobUnavailable"],
)
def test_r11_managed_worker_error_in_sysexit_emits_87_not_86(err_name):
    cls = type(err_name, (RuntimeError,), {"reason_code": "windows_job_unavailable", "stage": "assign"})
    _raised, rc, out, fact, managed = _exec_load_block(
        loader=_make_wrapped_loader(lambda: cls("HIP error: context is destroyed")),
        managed_error_types={err_name},
    )
    assert rc == 87
    assert fact is None
    assert sep._ROCM_FAILURE_MARKER not in out
    assert managed is not None


def test_r11_provenance_abort_with_hip_text_never_emits_86():
    _raised, rc, out, fact, _managed = _exec_load_block(
        loader=lambda **_kw: None,
        use_child_provenance_cls=True,
        provenance_message="HIP error: context is destroyed",
    )
    assert rc == 1
    assert fact is None
    assert sep._ROCM_FAILURE_MARKER not in out


def test_r11_non_rocm_nvidia_never_emits_86():
    raised, rc, out, fact, _managed = _exec_load_block(
        loader=_make_wrapped_loader(
            lambda: RuntimeError(
                "CUDA error: unspecified launch failure\nSearch for hipErrorLaunchFailure"
            )
        ),
        rocm_auto=False,
    )
    assert isinstance(raised, SystemExit)
    assert rc == 1
    assert fact is None
    assert sep._ROCM_FAILURE_MARKER not in out
    assert out.startswith("@@CUDA_LOAD_ERROR@@")
    assert f":{os.getpid()} CUDA error: unspecified launch failure\n" in out
    assert out.endswith(" CUDA error: unspecified launch failure\n")


@pytest.mark.parametrize(("device", "error", "is_mps_oom"), [
    ("mps", "MPS backend out of memory (MPS allocated: 1.0 GB)", True),
    ("mps", "size mismatch for model weights", False),
    ("mps", None, False),
    ("cpu", "MPS backend out of memory", False),
])
def test_r11_mps_load_diagnostic(monkeypatch, tmp_path, device, error, is_mps_oom):
    token = secrets.token_hex(16)
    loader = _make_wrapped_loader(lambda: RuntimeError(error)) if error else lambda **kw: sys.exit(1)
    raised, rc, out, fact, managed = _exec_load_block(
        loader=loader, rocm_auto=False, actual_device=device, request_id=token,
    )
    assert isinstance(raised, SystemExit) and rc == 1
    assert fact is None and managed is None and sep._ROCM_FAILURE_MARKER not in out
    assert "@@CUDA_LOAD_ERROR@@" not in out
    monkeypatch.setattr(sys, "platform", "darwin")
    snapshot = sep.ModelSnapshot(sep._snapshot_manifest_digest({}), "dummy.ckpt", str(tmp_path), {})
    monkeypatch.setattr(sep, "verify_model_snapshot", lambda s: s.manifest)
    binding = {"device": "auto", "request_id": token, "model_digest": snapshot.digest}
    run = sep._ChildRun(os.getpid(), os.getpid(), rc, out, "Please re-download it.", "rocm_auto")
    job = sep._SeparationFallback("melband-roformer")

    def failure():
        with pytest.raises(sep.SeparationError) as exc:
            sep._parse_child_result(job, "人声分离", run, binding=binding, snapshot=snapshot, attempt_out=tmp_path)
        assert not job.used
        return str(exc.value)

    message = failure()
    if is_mps_oom:
        assert "MPS 内存不足" in message and "re-download" not in message
        run.stdout = out + out
        assert "MPS" not in failure()
        run.stdout = out
        run.execution_pid += 1
        assert "MPS" not in failure()
        run.execution_pid = os.getpid()
        binding["request_id"] = secrets.token_hex(16)
        assert "MPS" not in failure()
        binding["request_id"] = token
        monkeypatch.setattr(sys, "platform", "win32")
        assert "MPS" not in failure()
    else:
        assert "MPS" not in message and "退出码 1" in message


@pytest.mark.parametrize("error", [
    "CUDA error: unspecified launch failure",
    "CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0)",
])
def test_cuda_load_diagnostic_covers_cuda_error_and_oom(monkeypatch, tmp_path, error):
    token = secrets.token_hex(16)
    pid = os.getpid()
    loader = _make_wrapped_loader(lambda: RuntimeError(f"{error}\nextra stack line"))
    raised, rc, out, fact, managed = _exec_load_block(
        loader=loader, rocm_auto=False, actual_device="cuda", request_id=token,
    )
    assert isinstance(raised, SystemExit) and rc == 1
    assert fact is None and managed is None and sep._ROCM_FAILURE_MARKER not in out
    assert "@@SEPARATION_MPS_LOAD_OOM@@" not in out
    assert out == f"@@CUDA_LOAD_ERROR@@{token}:{pid} {error}\n"

    monkeypatch.setattr(sys, "platform", "win32")
    manifest = {"files": []}
    monkeypatch.setattr(sep, "verify_model_snapshot", lambda snap: snap.manifest)
    binding = {"device": "auto", "request_id": token, "model_digest": sep._snapshot_manifest_digest(manifest)}
    run = sep._ChildRun(pid, pid, rc, out, "delete and re-download", "rocm_auto")
    job = sep._SeparationFallback("melband-roformer")
    with pytest.raises(sep.SeparationError) as exc:
        sep._parse_child_result(
            job, "人声分离", run, binding=binding,
            snapshot=SimpleNamespace(manifest=manifest), attempt_out=tmp_path,
        )
    assert not job.used
    detail = str(exc.value)
    assert "NVIDIA" in detail and error in detail and "re-download" not in detail


@pytest.mark.parametrize("message", [
    "CUDA error: unspecified launch failure",
    "CUDA out of memory. Tried to allocate 2.00 GiB",
])
def test_cuda_hint_replaces_redownload_only_for_matching_attempt(monkeypatch, tmp_path, message):
    monkeypatch.setattr(sys, "platform", "win32")
    manifest = {"files": []}
    monkeypatch.setattr(sep, "verify_model_snapshot", lambda snap: snap.manifest)
    out = f"@@CUDA_LOAD_ERROR@@abc:123 {message}\n"
    run = sep._ChildRun(123, 123, 1, out, "delete and re-download", "rocm_auto")
    binding = dict(device="auto", request_id="abc", model_digest=sep._snapshot_manifest_digest(manifest))

    def parse_error():
        job = sep._SeparationFallback("melband-roformer")
        with pytest.raises(sep.SeparationError) as err:
            sep._parse_child_result(
                job, "人声分离", run, binding=binding,
                snapshot=SimpleNamespace(manifest=manifest), attempt_out=tmp_path,
            )
        assert not job.used
        return str(err.value)

    detail = parse_error()
    assert "NVIDIA" in detail and message in detail and "re-download" not in detail

    binding["request_id"] = "another-attempt"
    assert "NVIDIA" not in parse_error()
    binding["request_id"] = "abc"

    run.execution_pid = 456
    assert "NVIDIA" not in parse_error()
    run.execution_pid = 123

    run.stdout = out + out
    assert "NVIDIA" not in parse_error()

    run.stdout = "@@CUDA_LOAD_ERROR@@abc:123 size mismatch\n"
    assert "NVIDIA" not in parse_error()
    run.stdout = out

    binding["device"] = "cpu"
    assert "NVIDIA" not in parse_error()
    binding["device"] = "auto"

    run.returncode = 2
    assert "NVIDIA" not in parse_error()
    run.returncode = 1

    monkeypatch.setattr(sys, "platform", "darwin")
    assert "NVIDIA" not in parse_error()


@pytest.mark.parametrize(("kwargs", "loader"), [
    (dict(rocm_auto=False, actual_device="cuda"), _make_wrapped_loader(lambda: RuntimeError("size mismatch for layers.0.weight"))),
    (dict(rocm_auto=False, actual_device="cuda"), lambda **kw: sys.exit(1)),
    (dict(rocm_auto=False, actual_device="cpu"), _make_wrapped_loader(lambda: RuntimeError("CUDA error: unspecified launch failure"))),
    (dict(rocm_auto=False, actual_device="mps"), _make_wrapped_loader(lambda: RuntimeError("CUDA error: unspecified launch failure"))),
    (dict(rocm_auto=False, actual_device="cuda", requested_device="cpu"), _make_wrapped_loader(lambda: RuntimeError("CUDA out of memory"))),
    (dict(rocm_auto=False, actual_device="cuda", torch_cuda="12.8", torch_hip="7"), _make_wrapped_loader(lambda: RuntimeError("CUDA error: unspecified launch failure"))),
    (dict(rocm_auto=True, actual_device="cuda"), _make_wrapped_loader(lambda: RuntimeError("CUDA error: hipErrorNoDevice"))),
    (dict(rocm_auto=False, actual_device="cuda"), _make_wrapped_loader(lambda: RuntimeError("MPS backend out of memory"))),
    (
        dict(rocm_auto=False, actual_device="mps", managed_error_types={"WorkerJobUnavailable"}),
        _make_wrapped_loader(lambda: type("WorkerJobUnavailable", (RuntimeError,), {"reason_code": "windows_job_unavailable", "stage": "assign"})("MPS backend out of memory")),
    ),
    (dict(rocm_auto=False, actual_device="cuda", binding_override=None), _make_wrapped_loader(lambda: RuntimeError("CUDA error: unspecified launch failure"))),
    (dict(rocm_auto=False, actual_device="mps", binding_override=None), _make_wrapped_loader(lambda: RuntimeError("MPS backend out of memory"))),
])
def test_no_cuda_diagnostic_for_unrelated_exit_or_device(kwargs, loader):
    raised, rc, out, fact, managed = _exec_load_block(loader=loader, **kwargs)
    assert isinstance(raised, SystemExit) and rc == 1
    assert fact is None and managed is None
    assert "@@CUDA_LOAD_ERROR@@" not in out
    assert "@@SEPARATION_MPS_LOAD_OOM@@" not in out
    assert sep._ROCM_FAILURE_MARKER not in out


@pytest.mark.skipif(os.name != "nt", reason="Windows worker file handles")
def test_cancel_retries_locked_input_cleanup(tmp_path, monkeypatch):
    from kara_align import service
    from kara_align.interfaces import CancelToken

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project", "cancel")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 4410), np.float32) * 0.1, 44100, subtype="FLOAT")
    service.add_audio(h, src, "original")
    token = CancelToken()
    locked = []

    def cancel_with_open_file(src, dest, *a, **kw):
        locked.append((dest / "input.wav").open("wb"))
        token.cancel()
        token.check()

    monkeypatch.setattr(sep, "separate", cancel_with_open_file)
    monkeypatch.setattr(service, "time", SimpleNamespace(sleep=lambda _: locked[0].close()))
    try:
        with pytest.raises(Cancelled):
            service.run_separation(h, "melband-roformer", cancel=token)
        assert locked[0].closed and not Path(locked[0].name).parent.exists()
        assert [a.role for a in h.project.audio] == ["original"]
    finally:
        for handle in locked:
            handle.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows worker file handles")
def test_range_preview_cancel_retries_locked_temp_cleanup(tmp_path, monkeypatch):
    from kara_align import service
    from kara_align.interfaces import CancelToken

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project_range", "range-cancel")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 44100), np.float32) * 0.1, 44100, subtype="FLOAT")
    for role in ("original", "vocals", "instrumental"):
        service.add_audio(h, src, role)
    token = CancelToken()
    locked = []
    preview_dirs = []

    def cancel_with_open_file(src, dest, *a, **kw):
        preview_dirs.append(Path(dest).parent)
        locked.append((Path(dest) / "input.wav").open("wb"))
        token.cancel()
        token.check()

    delays = []

    def fake_sleep(delay):
        delays.append(delay)
        if locked and not locked[0].closed:
            locked[0].close()

    monkeypatch.setattr(sep, "separate", cancel_with_open_file)
    monkeypatch.setattr(service, "time", SimpleNamespace(sleep=fake_sleep, time=service.time.time))
    try:
        with pytest.raises(Cancelled):
            service.preview_separation_ranges(
                h,
                [{"start_ms": 0, "end_ms": 500, "source": "original", "preset": "melband-roformer"}],
                cancel=token,
            )
        assert delays == [0.05]
        assert locked[0].closed
        assert preview_dirs and not preview_dirs[0].exists()
    finally:
        for handle in locked:
            handle.close()


def test_run_separation_uses_unique_out_dirs_and_rmtree_skips_replaced_dir(tmp_path, monkeypatch):
    from kara_align import service
    from kara_align.interfaces import CancelToken

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project_unique", "unique")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 4410), np.float32) * 0.1, 44100, subtype="FLOAT")
    service.add_audio(h, src, "original")
    seen_dirs = []

    def fail_separate(_src, dest, *a, **kw):
        seen_dirs.append(Path(dest))
        raise sep.SeparationError("stop")

    monkeypatch.setattr(sep, "separate", fail_separate)
    for _ in range(2):
        with pytest.raises(sep.SeparationError):
            service.run_separation(h, "melband-roformer")
    assert len(seen_dirs) == 2
    assert seen_dirs[0] != seen_dirs[1]
    assert all(len(d.name) == 32 and not d.exists() for d in seen_dirs)

    if os.name == "nt":
        import shutil

        slot = tmp_path / "slot"
        slot.mkdir()
        locked_file = (slot / "locked.bin").open("wb")
        token = CancelToken()
        token.cancel()
        delays = []

        def swap_dir_on_sleep(delay):
            delays.append(delay)
            locked_file.close()
            shutil.rmtree(slot)
            slot.mkdir()
            (slot / "other_job.txt").write_bytes(b"keep")

        monkeypatch.setattr(service, "time", SimpleNamespace(sleep=swap_dir_on_sleep))
        try:
            service._rmtree_after_cancel(slot, token)
            assert delays == [0.05]
            assert slot.exists()
            assert (slot / "other_job.txt").read_bytes() == b"keep"
        finally:
            if not locked_file.closed:
                locked_file.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows worker file handles")
@pytest.mark.parametrize("fail_first", [True, False])
@pytest.mark.parametrize("exc_factory", [
    lambda: Cancelled("cancelled"),
    lambda: sep.SeparationError("boom"),
])
def test_cancel_retry_preserves_original_exception_on_stat_permission_error(
    tmp_path, monkeypatch, fail_first, exc_factory,
):
    from kara_align import service
    from kara_align.interfaces import CancelToken

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project_perm", "perm")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 4410), np.float32) * 0.1, 44100, subtype="FLOAT")
    service.add_audio(h, src, "original")
    token = CancelToken()
    locked = []
    real_lstat = os.lstat
    calls = 0

    def cancel_with_open_file(_src, dest, *a, **kw):
        locked.append((Path(dest) / "input.wav").open("wb"))
        token.cancel()
        raise exc_factory()

    def flaky_lstat(path, *a, **kw):
        nonlocal calls
        if locked and Path(path) == Path(locked[0].name).parent:
            calls += 1
            if (fail_first and calls == 1) or (not fail_first and calls >= 2):
                raise PermissionError("access denied")
        return real_lstat(path, *a, **kw)

    monkeypatch.setattr(sep, "separate", cancel_with_open_file)
    monkeypatch.setattr(service.os, "lstat", flaky_lstat)
    monkeypatch.setattr(service, "time", SimpleNamespace(sleep=lambda _: None))
    expected = type(exc_factory())
    try:
        with pytest.raises(expected):
            service.run_separation(h, "melband-roformer", cancel=token)
        assert calls >= 1
    finally:
        for handle in locked:
            handle.close()
        if locked:
            import shutil

            shutil.rmtree(Path(locked[0].name).parent, ignore_errors=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows worker file handles")
def test_cancel_retry_is_bounded_on_persistent_lock(tmp_path, monkeypatch):
    from kara_align import service
    from kara_align.interfaces import CancelToken

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project_persist", "persist")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 4410), np.float32) * 0.1, 44100, subtype="FLOAT")
    service.add_audio(h, src, "original")
    token = CancelToken()
    locked = []
    delays = []

    def cancel_with_open_file(_src, dest, *a, **kw):
        locked.append((Path(dest) / "input.wav").open("wb"))
        token.cancel()
        token.check()

    monkeypatch.setattr(sep, "separate", cancel_with_open_file)
    monkeypatch.setattr(service, "time", SimpleNamespace(sleep=delays.append))
    try:
        with pytest.raises(Cancelled):
            service.run_separation(h, "melband-roformer", cancel=token)
        assert delays == [0.05, 0.1, 0.2, 0.4]
        assert Path(locked[0].name).parent.exists()
    finally:
        for handle in locked:
            handle.close()
        if locked:
            import shutil

            shutil.rmtree(Path(locked[0].name).parent, ignore_errors=True)


@pytest.mark.parametrize(("raw", "expected_first_line"), [
    (
        'CUDA error: unspecified launch failure\r@@SEPARATION_PROVENANCE_ERROR@@{"stage":"x","detail":"y"}',
        "CUDA error: unspecified launch failure",
    ),
    (
        'CUDA out of memory. Tried to allocate 1 GiB\u2028@@SEPARATION_PROVENANCE_ERROR@@{}',
        "CUDA out of memory. Tried to allocate 1 GiB",
    ),
    ("\nCUDA out of memory", None),
    ("", None),
])
def test_cuda_diagnostic_handles_cr_unicode_separators_and_empty_first_line(raw, expected_first_line):
    token = secrets.token_hex(16)
    pid = os.getpid()
    raised, rc, out, fact, managed = _exec_load_block(
        loader=_make_wrapped_loader(lambda: RuntimeError(raw)),
        rocm_auto=False,
        actual_device="cuda",
        request_id=token,
    )
    assert isinstance(raised, SystemExit) and rc == 1
    assert fact is None and managed is None and sep._ROCM_FAILURE_MARKER not in out
    assert "@@SEPARATION_PROVENANCE_ERROR@@" not in out
    if expected_first_line is None:
        assert "@@CUDA_LOAD_ERROR@@" not in out
    else:
        assert out == f"@@CUDA_LOAD_ERROR@@{token}:{pid} {expected_first_line}\n"
        assert len(out.splitlines()) == 1


@pytest.mark.parametrize("mode", ["version_raises", "cuda_raises"])
def test_cuda_diagnostic_ignores_unreadable_torch_version(mode):
    class _BadVersion:
        @property
        def cuda(self):
            raise RuntimeError("cuda unreadable")

        hip = None

    class _BadTorchVersionProp:
        @property
        def version(self):
            raise RuntimeError("version unreadable")

    class _BadTorchCudaProp:
        version = _BadVersion()

    torch_obj = _BadTorchVersionProp() if mode == "version_raises" else _BadTorchCudaProp()
    raised, rc, out, fact, managed = _exec_load_block(
        loader=_make_wrapped_loader(lambda: RuntimeError("CUDA error: unspecified launch failure")),
        rocm_auto=False,
        actual_device="cuda",
        torch_override=torch_obj,
    )
    assert isinstance(raised, SystemExit) and rc == 1
    assert fact is None and managed is None
    assert "@@CUDA_LOAD_ERROR@@" not in out
    assert sep._ROCM_FAILURE_MARKER not in out


def test_range_preview_late_cancel_during_final_progress_cleans_preview_dir(tmp_path, monkeypatch):
    from kara_align import service
    from kara_align.interfaces import CancelToken
    from kara_align.project import store

    monkeypatch.setenv("KARA_ALIGN_HOME", str(tmp_path / "home"))
    h = service.create_dir(tmp_path / "project_late_cancel", "late-cancel")
    src = tmp_path / "input.wav"
    write_wav(src, np.ones((2, 44100), np.float32) * 0.1, 44100, subtype="FLOAT")
    for role in ("original", "vocals", "instrumental"):
        service.add_audio(h, src, role)
    token = CancelToken()

    def fake_separate(segment_path, dest, preset, *a, **kw):
        seg, sr = load_audio(segment_path)
        dest = Path(dest)
        voc = dest / "vocals.wav"
        inst = dest / "instrumental.wav"
        write_wav(voc, seg, sr, subtype="FLOAT")
        write_wav(inst, seg, sr, subtype="FLOAT")
        return sep.SeparationOutput(voc, inst, {"model_filename": "dummy.ckpt", "config": {}})

    def late_cancel_progress(value, _message):
        if value >= 1.0:
            token.cancel()
            token.check()

    monkeypatch.setattr(sep, "separate", fake_separate)
    with pytest.raises(Cancelled):
        service.preview_separation_ranges(
            h,
            [{"start_ms": 0, "end_ms": 500, "source": "original", "preset": "melband-roformer"}],
            cancel=token,
            progress=late_cancel_progress,
        )
    project_preview_root = store.cache_dir("separation") / "range-previews" / h.project.id
    assert not project_preview_root.exists() or list(project_preview_root.iterdir()) == []


# ---------------------------------------------------------------------------
# End-to-end parent + real separation_child.py subprocess integration test
# ---------------------------------------------------------------------------

def _write_fake_sep_pkg(pkg_root: Path) -> None:
    sep_dir = pkg_root / "audio_separator" / "separator"
    sep_dir.mkdir(parents=True)
    (pkg_root / "audio_separator" / "__init__.py").write_text("", encoding="utf-8")
    (sep_dir / "__init__.py").write_text(
        textwrap.dedent(
            """
            import json, os, sys
            from pathlib import Path

            class Separator:
                def __init__(self, output_dir, output_format="WAV", sample_rate=44100,
                             normalization_threshold=0.9, model_file_dir=None):
                    self.output_dir = output_dir
                    self.model_file_dir = model_file_dir
                    self.model_instance = None

                def load_model(self, model_filename):
                    mode = os.environ.get("FAKE_MDXC_MODE", "")
                    is_cpu = os.environ.get("HIP_VISIBLE_DEVICES", None) == ""
                    if not is_cpu:
                        try:
                            if mode == "hip":
                                raise RuntimeError(
                                    "CUDA error: unspecified launch failure\\nSearch for hipErrorLaunchFailure"
                                )
                            if mode == "host":
                                raise RuntimeError("invalid state_dict: missing model weights")
                            if mode == "provenance":
                                raise RuntimeError("dummy")
                        except RuntimeError:
                            print(
                                "An error occurred while loading the model file. "
                                "Please try deleting the model file and re-download it.",
                                file=sys.stderr, flush=True,
                            )
                            sys.exit(1)
                    self.model_instance = type("M", (), {"model_path": str(Path(self.model_file_dir) / model_filename)})()

                def separate(self, audio_path):
                    out = Path(self.output_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    raw = Path(audio_path).read_bytes()
                    v = out / "song_(Vocals)_m.wav"
                    i = out / "song_(Instrumental)_m.wav"
                    v.write_bytes(raw)
                    i.write_bytes(raw)
                    return [str(v), str(i)]
            """
        ),
        encoding="utf-8",
    )


def _write_fake_torch_site(pkg_root: Path) -> None:
    (pkg_root / "torch.py").write_text(
        textwrap.dedent(
            """
            import os, types
            version = types.SimpleNamespace(hip="7.17.26434", cuda=None)
            def _avail():
                return os.environ.get("HIP_VISIBLE_DEVICES", None) != ""
            class _Cuda:
                @staticmethod
                def is_available():
                    return _avail()
                @staticmethod
                def device_count():
                    return 1 if _avail() else 0
                @staticmethod
                def get_device_properties(_i):
                    return types.SimpleNamespace(is_integrated=False, total_memory=16 * 1024**3)
                @staticmethod
                def set_device(_d):
                    return None
            cuda = _Cuda()
            backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
            def device(x, idx=None):
                return (x, idx) if idx is not None else x
            def ones(*a, **k):
                class _T:
                    def __matmul__(self, o):
                        return self
                    def sum(self):
                        return 64 ** 3
                return _T()
            """
        ),
        encoding="utf-8",
    )


def test_r11_e2e_parent_child_sysexit_hip_triggers_single_isolated_cpu_fallback(tmp_path, monkeypatch):
    fake_site = tmp_path / "fake_site"
    _write_fake_sep_pkg(fake_site)
    _write_fake_torch_site(fake_site)

    model_dir = tmp_path / "models" / "separation"
    model_dir.mkdir(parents=True)
    preset = sep.get_preset("melband-roformer")
    yaml_name = Path(preset.model_filename).with_suffix(".yaml").name
    checks = {sec: {} for sec in sep._REQUIRED_DOWNLOAD_CHECKS_SECTIONS}
    checks["roformer_download_list"]["melband"] = {preset.model_filename: "x", yaml_name: "y"}
    (model_dir / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (model_dir / preset.model_filename).write_bytes(b"MOCK-CKPT-DATA")
    (model_dir / yaml_name).write_text("fake: true\n", encoding="utf-8")

    home = tmp_path / "home"
    home.mkdir()
    src = tmp_path / "input.wav"
    write_wav(src, np.zeros((2, 4410), np.float32), 44100, subtype="FLOAT")

    repo_root = Path(sep.__file__).resolve().parents[2]
    monkeypatch.setenv("KARA_ALIGN_HOME", str(home))
    monkeypatch.setenv("KARA_ALIGN_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("KARA_ALIGN_BUNDLED_MODELS", str(tmp_path / "no_bundled"))
    monkeypatch.setattr("kara_align.gpu._card_runs", lambda _i: True)
    monkeypatch.setattr(sep, "ensure_available", lambda: sys.executable)
    orig_env = sep._child_env

    def _patched_env(*, cpu_only=False):
        env = orig_env(cpu_only=cpu_only)
        env["PYTHONPATH"] = f"{fake_site}{os.pathsep}{repo_root}"
        env["FAKE_MDXC_MODE"] = "hip"
        return env

    monkeypatch.setattr(sep, "_child_env", _patched_env)

    # 1. Positive E2E: GPU child hits RuntimeError -> SystemExit(1) -> reports 86 -> single CPU fallback
    runs: list[tuple[str, int, int]] = []
    orig_sup = sep._supervise_child

    def _tap(*a, **kw):
        run = orig_sup(*a, **kw)
        runs.append((run.role, run.returncode, run.execution_pid))
        return run

    monkeypatch.setattr(sep, "_supervise_child", _tap)

    notes: list[dict] = []
    with notice_scope(notes.append):
        out = sep.separate(src, tmp_path / "out_hip", "melband-roformer", device="auto", python=sys.executable)

    assert len(runs) == 2
    assert [r[0] for r in runs] == ["rocm_auto", "cpu_fallback"]
    assert [r[1] for r in runs] == [86, 0]
    assert runs[0][2] != runs[1][2]
    assert [n["state"] for n in notes] == ["pending", "active", "resolved"]
    assert notes[-1]["meta"]["trigger_stage"] == "gpu_model_load"
    assert notes[-1]["meta"]["cause_kind"] == "transient_launch"
    assert notes[-1]["meta"]["reused_failed_process"] is False
    assert notes[-1]["meta"]["cleanup_confirmed"] is True
    assert Path(out.vocals_path).is_file() and Path(out.instrumental_path).is_file()
    assert unreaped_workers() == {}

    # 2. Negative E2E: ordinary weights error -> rc=1 -> zero CPU fallback, no notices
    def _patched_host_env(*, cpu_only=False):
        env = orig_env(cpu_only=cpu_only)
        env["PYTHONPATH"] = f"{fake_site}{os.pathsep}{repo_root}"
        env["FAKE_MDXC_MODE"] = "host"
        return env

    monkeypatch.setattr(sep, "_child_env", _patched_host_env)
    runs.clear()
    notes_host: list[dict] = []
    with pytest.raises(sep.SeparationError, match="退出码 1"):
        with notice_scope(notes_host.append):
            sep.separate(src, tmp_path / "out_host", "melband-roformer", device="auto", python=sys.executable)

    assert len(runs) == 1
    assert runs[0][0] == "rocm_auto" and runs[0][1] == 1
    assert notes_host == []
    assert unreaped_workers() == {}
