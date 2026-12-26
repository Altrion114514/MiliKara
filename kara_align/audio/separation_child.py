import builtins
import ctypes
import hashlib
import io
import json
import os
import re
import sys
import tempfile


_raw_arg = sys.argv[1]
if _raw_arg.startswith("@"):
    with open(_raw_arg[1:], "r", encoding="utf-8") as _req_handle:
        args = json.load(_req_handle)
else:
    args = json.loads(_raw_arg)

_ROCM_FAILURE_PROTOCOL = "milikara.separation.rocm-failure/1"
_ROCM_FAILURE_MARKER = "@@SEPARATION_STATUS@@"
_ROCM_FAILURE_EXIT = 86
_MANAGED_ERROR_MARKER = "@@SEPARATION_MANAGED_ERROR@@"
_MANAGED_ERROR_EXIT = 87
_PROVENANCE_ERROR_MARKER = "@@SEPARATION_PROVENANCE_ERROR@@"
_RESULT_PROTOCOL = "milikara.separation.result/2"
_BINDING_PROTOCOL = "milikara.separation.binding/1"
_RESULT_MARKER = "@@SEPARATION_RESULT@@"
_MPS_LOAD_OOM_MARKER = "@@SEPARATION_MPS_LOAD_OOM@@"
_CUDA_LOAD_ERROR_MARKER = "@@CUDA_LOAD_ERROR@@"
_ROCM_FAILURE_STAGES = frozenset({
    "gpu_availability", "gpu_device_probe", "gpu_device_select",
    "gpu_model_load", "gpu_forward",
})
_ROCM_CAUSES = frozenset({
    "transient_launch", "out_of_memory", "context_corruption",
    "gpu_incompatible", "gpu_execution_failure", "rocm_device_probe_failed",
})
_MANAGED_ERROR_TYPES = frozenset({
    "WorkerAdmissionBlocked", "WorkerSpawnCleanupError", "WorkerJobUnavailable",
})
_GPU_NOTIMPL_HINT = re.compile(
    r"\b(?:rocm|hip|cuda|gpu|accelerator|miopen|rocblas|hipblas(?:lt)?|kernel|bfloat16|float16|half|fp16|bf16)(?!-)\b"
    r"|not\s+implemented\s+for\s+['\"]?(?:cuda|hip|bfloat16|half|float16|complex|mps)",
    re.IGNORECASE,
)
_READ_GUARD_RAM_LIMIT = 64 * 1024 * 1024


class _SeparationProvenanceAbort(RuntimeError):
    """Raised when snapshot/input integrity fails before or during consumption."""


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _emit_provenance_error(stage, detail):
    payload = {"stage": str(stage or "unknown"), "detail": str(detail or "")[:1024]}
    try:
        print(_PROVENANCE_ERROR_MARKER + _canonical(payload), flush=True)
    except Exception:
        pass


def _raise_provenance(stage, message):
    _emit_provenance_error(stage, message)
    raise _SeparationProvenanceAbort(message)


def _strip_extended_prefix(raw):
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _WinReadLock:
    """Hold a Windows FILE_SHARE_READ-only handle (blocks write and delete sharing)."""

    def __init__(self, path, expected_size, expected_sha256, *, expected_parent=None, name="", stage="startup"):
        self.path = path
        self.name = name or os.path.basename(path)
        self.stage = stage
        self.handle = None
        self.os_locked = False
        self.size = None
        if os.name != "nt":
            if os.path.islink(path) or not os.path.isfile(path):
                _raise_provenance(stage, f"separation model snapshot file is missing: {self.name}")
            actual_size = os.path.getsize(path)
            self.size = actual_size
            if expected_size is not None and actual_size != expected_size:
                _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
            if _sha256_file(path) != expected_sha256:
                _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
            return
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        OPEN_EXISTING = 3
        FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
        FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        FILE_TYPE_DISK = 1
        FILE_ATTRIBUTE_DIRECTORY = 0x10
        FILE_ATTRIBUTE_REPARSE_POINT = 0x400

        class BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("dwFileAttributes", wintypes.DWORD),
                ("ftCreationTime", wintypes.FILETIME),
                ("ftLastAccessTime", wintypes.FILETIME),
                ("ftLastWriteTime", wintypes.FILETIME),
                ("dwVolumeSerialNumber", wintypes.DWORD),
                ("nFileSizeHigh", wintypes.DWORD),
                ("nFileSizeLow", wintypes.DWORD),
                ("nNumberOfLinks", wintypes.DWORD),
                ("nFileIndexHigh", wintypes.DWORD),
                ("nFileIndexLow", wintypes.DWORD),
            ]

        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
        k32.GetDriveTypeW.restype = wintypes.UINT
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        k32.GetFileType.restype = wintypes.DWORD
        k32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(BY_HANDLE_FILE_INFORMATION)]
        k32.GetFileInformationByHandle.restype = wintypes.BOOL
        k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        k32.ReadFile.argtypes = [
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
        ]
        k32.ReadFile.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        self._k32 = k32
        h = k32.CreateFileW(
            str(path), GENERIC_READ, FILE_SHARE_READ, None,
            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
        if not h or h == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            # Only allow fallback on synthetic/virtual FS probes (non-existent drive
            # or monkeypatched os.path.isfile), never WinError 2 on a real NTFS volume.
            drive = os.path.splitdrive(os.path.abspath(str(path)))[0]
            drive_root = (drive + "\\") if drive else ""
            synthetic_drive = bool(drive_root) and int(k32.GetDriveTypeW(drive_root)) <= 1
            patched_isfile = getattr(os.path.isfile, "__module__", "") != "genericpath"
            if err in (3, 15, 21) and (synthetic_drive or patched_isfile) and os.path.isfile(path):
                if os.path.islink(path):
                    _raise_provenance(stage, f"separation model snapshot file escaped via link/reparse: {self.name}")
                actual_size = os.path.getsize(path)
                self.size = actual_size
                if expected_size is not None and actual_size != expected_size:
                    _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
                if _sha256_file(path) != expected_sha256:
                    _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
                self.os_locked = False
                return
            _raise_provenance(stage, f"无法以独占只读共享模式锁定分离文件 {self.name} (WinError {err})")
        self.handle = h
        try:
            if k32.GetFileType(h) != FILE_TYPE_DISK:
                _raise_provenance(stage, f"分离文件不是常规磁盘文件：{self.name}")
            info = BY_HANDLE_FILE_INFORMATION()
            if not k32.GetFileInformationByHandle(h, ctypes.byref(info)):
                err = ctypes.get_last_error()
                _raise_provenance(stage, f"无法读取分离文件句柄信息 {self.name} (WinError {err})")
            attrs = int(info.dwFileAttributes)
            if attrs & FILE_ATTRIBUTE_DIRECTORY or attrs & FILE_ATTRIBUTE_REPARSE_POINT:
                _raise_provenance(stage, f"分离文件不得为目录或重解析点：{self.name}")
            actual_size = (int(info.nFileSizeHigh) << 32) | int(info.nFileSizeLow)
            self.size = actual_size
            if expected_size is not None and actual_size != expected_size:
                _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
            buf_len = 1024
            buf = ctypes.create_unicode_buffer(buf_len)
            got = k32.GetFinalPathNameByHandleW(h, buf, buf_len, 0)
            if got >= buf_len:
                buf_len = got + 2
                buf = ctypes.create_unicode_buffer(buf_len)
                got = k32.GetFinalPathNameByHandleW(h, buf, buf_len, 0)
            if got == 0:
                err = ctypes.get_last_error()
                _raise_provenance(stage, f"无法核验分离文件最终路径 {self.name} (WinError {err})")
            final_path = _strip_extended_prefix(buf.value)
            expected_real = _strip_extended_prefix(os.path.realpath(path))
            if os.path.normcase(final_path) != os.path.normcase(expected_real):
                _raise_provenance(stage, f"separation model snapshot file escaped via link/reparse: {self.name}")
            if expected_parent is not None:
                exp_parent_real = _strip_extended_prefix(os.path.realpath(expected_parent))
                if os.path.normcase(os.path.dirname(final_path)) != os.path.normcase(exp_parent_real):
                    _raise_provenance(stage, f"separation model snapshot file outside bound dir: {self.name}")
            digest = hashlib.sha256()
            chunk_size = 1024 * 1024
            chunk_buf = ctypes.create_string_buffer(chunk_size)
            bytes_read = wintypes.DWORD(0)
            while True:
                ok = k32.ReadFile(h, chunk_buf, chunk_size, ctypes.byref(bytes_read), None)
                if not ok:
                    err = ctypes.get_last_error()
                    _raise_provenance(stage, f"无法从锁定句柄读取分离文件 {self.name} (WinError {err})")
                n = int(bytes_read.value)
                if n == 0:
                    break
                digest.update(chunk_buf.raw[:n])
            if digest.hexdigest() != expected_sha256:
                _raise_provenance(stage, f"separation model snapshot content changed: {self.name}")
            self.os_locked = True
        except BaseException:
            self.close()
            raise

    def close(self):
        h = self.handle
        self.handle = None
        if h is not None:
            try:
                self._k32.CloseHandle(h)
            except Exception:
                pass


class _ScopedReadIntegrityGuard:
    """Layer-2 open()/io.open() integrity guard covering Separator init/load/separate."""

    def __init__(self, entries):
        # entries maps normcase path -> (name, expected_size, expected_sha256, os_locked)
        self._entries = entries
        self._orig_builtin_open = None
        self._orig_io_open = None

    def _lookup(self, file_arg):
        if isinstance(file_arg, int):
            return None
        try:
            raw = os.fspath(file_arg)
        except TypeError:
            return None
        if isinstance(raw, bytes):
            try:
                raw = os.fsdecode(raw)
            except Exception:
                return None
        if not isinstance(raw, str) or not raw:
            return None
        raw_clean = _strip_extended_prefix(raw)
        for key in (
            os.path.normcase(os.path.abspath(raw_clean)),
            os.path.normcase(_strip_extended_prefix(os.path.realpath(raw_clean))),
        ):
            hit = self._entries.get(key)
            if hit is not None:
                return hit
        return None

    def _guarded_open(self, orig_fn, file, mode="r", buffering=-1, encoding=None,
                      errors=None, newline=None, closefd=True, opener=None):
        hit = self._lookup(file)
        if hit is None:
            return orig_fn(file, mode, buffering, encoding, errors, newline, closefd, opener)
        name, expected_size, expected_sha, os_locked = hit
        mode_s = mode if isinstance(mode, str) else "r"
        if any(flag in mode_s for flag in ("w", "a", "x", "+")):
            _raise_provenance("write", f"separation model snapshot write refused: {name}")
        if os_locked:
            return orig_fn(file, mode, buffering, encoding, errors, newline, closefd, opener)
        if expected_size <= _READ_GUARD_RAM_LIMIT:
            with orig_fn(file, "rb") as raw_handle:
                raw = raw_handle.read()
            if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha:
                _raise_provenance("read", f"separation model snapshot content changed during read: {name}")
            if "b" in mode_s:
                return io.BytesIO(raw)
            return io.TextIOWrapper(
                io.BytesIO(raw),
                encoding=encoding or "utf-8",
                errors=errors,
                newline=newline,
            )
        # Verify large unlocked files into an anonymous temporary snapshot BEFORE returning,
        # so random-access seek()/read() callers (zipfile, torch.load) can never observe unverified bytes.
        tmp = tempfile.TemporaryFile()
        try:
            hasher = hashlib.sha256()
            total = 0
            with orig_fn(file, "rb") as raw_handle:
                for chunk in iter(lambda: raw_handle.read(4 * 1024 * 1024), b""):
                    hasher.update(chunk)
                    total += len(chunk)
                    tmp.write(chunk)
            if total != expected_size or hasher.hexdigest() != expected_sha:
                _raise_provenance("read", f"separation model snapshot content changed during read: {name}")
            tmp.seek(0)
        except BaseException:
            tmp.close()
            raise
        if "b" in mode_s:
            return tmp
        return io.TextIOWrapper(
            tmp,
            encoding=encoding or "utf-8",
            errors=errors,
            newline=newline,
        )

    def __enter__(self):
        self._orig_builtin_open = builtins.open
        self._orig_io_open = io.open
        orig_builtin = self._orig_builtin_open
        orig_io = self._orig_io_open

        def _builtin_wrapper(file, mode="r", buffering=-1, encoding=None,
                             errors=None, newline=None, closefd=True, opener=None):
            return self._guarded_open(
                orig_builtin, file, mode, buffering, encoding, errors, newline, closefd, opener,
            )

        def _io_wrapper(file, mode="r", buffering=-1, encoding=None,
                        errors=None, newline=None, closefd=True, opener=None):
            return self._guarded_open(
                orig_io, file, mode, buffering, encoding, errors, newline, closefd, opener,
            )

        builtins.open = _builtin_wrapper
        io.open = _io_wrapper
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig_builtin_open is not None:
            builtins.open = self._orig_builtin_open
            self._orig_builtin_open = None
        if self._orig_io_open is not None:
            io.open = self._orig_io_open
            self._orig_io_open = None
        return False


def hide(owner, name="is_available"):
    # An accelerator the separator must not use: reported unavailable. The
    # original stays reachable as __wrapped__ for torch._dynamo.
    real = getattr(owner, name)
    off = lambda *a, **k: False  # noqa: E731
    off.__wrapped__ = getattr(real, "__wrapped__", real)
    setattr(owner, name, off)


def _emit_managed_error(exc):
    payload = {
        "type": type(exc).__name__ if type(exc).__name__ in _MANAGED_ERROR_TYPES else "WorkerJobUnavailable",
        "reason_code": str(getattr(exc, "reason_code", "") or ""),
        "stage": str(getattr(exc, "stage", "") or ""),
        "detail": str(exc)[:1024],
    }
    print(_MANAGED_ERROR_MARKER + _canonical(payload), flush=True)
    raise SystemExit(_MANAGED_ERROR_EXIT)


def _is_managed_error(exc):
    try:
        from kara_align.gpu import _is_managed_worker_failure
        return bool(_is_managed_worker_failure(exc))
    except Exception:
        return (
            type(exc).__name__ in _MANAGED_ERROR_TYPES
            or getattr(exc, "reason_code", None) in {"cleanup_unconfirmed", "windows_job_unavailable"}
        )


def _emit_rocm_failure(kind, stage, cause_kind):
    # The parent owns this per-attempt nonce. A valid typed record is the only
    # thing that authorizes a fresh CPU process.
    wire = args.get("_milikara_separation_protocol")
    token = wire.get("request_id") if isinstance(wire, dict) else None
    if (not isinstance(wire, dict) or wire.get("protocol") != _ROCM_FAILURE_PROTOCOL
            or not isinstance(token, str) or len(token) != 32
            or any(ch not in "0123456789abcdef" for ch in token)):
        sys.stderr.write("ROCm 自动分离失败，但没有可用的父进程状态通道\n")
        sys.stderr.flush()
        raise SystemExit(_ROCM_FAILURE_EXIT)
    if (kind not in ("rocm_device_probe_failed", "rocm_hip_runtime_failure")
            or stage not in _ROCM_FAILURE_STAGES or cause_kind not in _ROCM_CAUSES):
        raise RuntimeError("invalid ROCm separation failure status")
    record = {"protocol": _ROCM_FAILURE_PROTOCOL, "request_id": token,
              "kind": kind, "stage": stage, "cause_kind": cause_kind,
              "pid": os.getpid()}
    print(_ROCM_FAILURE_MARKER + _canonical(record), flush=True)
    # Never continue with a hidden CUDA/HIP context in this process.
    raise SystemExit(_ROCM_FAILURE_EXIT)


def _rocm_cause(exc, *, allow_not_implemented_gpu=False, ambient=None):
    prov_cls = globals().get("_SeparationProvenanceAbort")
    if (prov_cls is not None and isinstance(exc, prov_cls)) or _is_managed_error(exc):
        return None
    from kara_align import gpu as _gpu
    classify_gpu_failure = _gpu.classify_gpu_failure
    gpu_failure_kind = getattr(_gpu, "GpuFailureKind", None)
    classify_single = getattr(_gpu, "_classify_single_exception", None)
    detach = getattr(_gpu, "_detach_ambient_context", None)
    restore = getattr(_gpu, "_restore_detached_context", None)
    has_explicit_fn = getattr(_gpu, "_has_explicit_cause", None)
    strong_fn = getattr(_gpu, "_strong_host_gpu_diagnosis", None) or getattr(_gpu, "_strong_parent_query_diagnosis", None)

    saved = detach(exc, ambient) if callable(detach) else ()
    try:
        local = None
        if callable(classify_single):
            try:
                local = classify_single(exc)
            except Exception:
                local = None
        has_explicit = bool(has_explicit_fn(exc)) if callable(has_explicit_fn) else (getattr(exc, "__cause__", None) is not None)
        if gpu_failure_kind is not None and local is gpu_failure_kind.NOT_GPU and not has_explicit:
            return None
        if callable(strong_fn):
            try:
                strong = strong_fn(exc, ambient_exc=ambient) if strong_fn is getattr(_gpu, "_strong_host_gpu_diagnosis", None) else strong_fn(exc)
            except Exception:
                strong = None
            value = getattr(strong, "value", None)
            if value in _ROCM_CAUSES:
                return value
        if not allow_not_implemented_gpu:
            return None if callable(strong_fn) else (
                getattr(classify_gpu_failure(exc), "value", None)
                if getattr(classify_gpu_failure(exc), "value", None) in _ROCM_CAUSES and not isinstance(exc, NotImplementedError)
                else None
            )
        if isinstance(exc, NotImplementedError):
            if has_explicit:
                try:
                    cause_kind = classify_gpu_failure(exc.__cause__)
                except Exception:
                    return None
                cause_value = getattr(cause_kind, "value", None)
                return cause_value if cause_value in _ROCM_CAUSES else None
            try:
                text = str(exc)
            except Exception:
                text = ""
            if not text:
                return None
            hint_re = globals().get("_GPU_NOTIMPL_HINT")
            if hint_re is not None and hint_re.search(text):
                return "gpu_incompatible"
            return None
        try:
            kind = classify_gpu_failure(exc)
        except Exception:
            return None
        value = getattr(kind, "value", None)
        return value if value in _ROCM_CAUSES else None
    finally:
        if callable(restore):
            restore(saved)


def _report_rocm_failure(stage, exc=None, *, allow_not_implemented_gpu=False, ambient=None):
    if isinstance(exc, _SeparationProvenanceAbort):
        return
    if exc is not None and _is_managed_error(exc):
        _emit_managed_error(exc)
    if exc is None:
        _emit_rocm_failure("rocm_device_probe_failed", stage, "rocm_device_probe_failed")
    cause = _rocm_cause(exc, allow_not_implemented_gpu=allow_not_implemented_gpu, ambient=ambient)
    if cause is not None:
        _emit_rocm_failure("rocm_hip_runtime_failure", stage, cause)


def _exception_chain_ids(exc):
    ids = set()
    stack = [exc]
    steps = 0
    while stack and steps < 64:
        cur = stack.pop()
        if cur is None or id(cur) in ids:
            continue
        ids.add(id(cur))
        steps += 1
        cause = getattr(cur, "__cause__", None)
        ctx = getattr(cur, "__context__", None)
        if isinstance(cause, BaseException):
            stack.append(cause)
        if isinstance(ctx, BaseException):
            stack.append(ctx)
    return ids


def _exc_callee_frames(tb):
    frames = set()
    cur = getattr(tb, "tb_next", None)
    steps = 0
    while cur is not None and steps < 256:
        frames.add(cur.tb_frame)
        cur = cur.tb_next
        steps += 1
    return frames


def _extract_load_system_exit_cause(exc, *, ambient=None):
    if not isinstance(exc, SystemExit):
        return None
    if type(exc.code) is not int or exc.code != 1:
        return None
    if getattr(exc, "__cause__", None) is not None or getattr(exc, "__suppress_context__", False):
        return None
    inner = getattr(exc, "__context__", None)
    if not isinstance(inner, RuntimeError):
        return None
    prov_cls = globals().get("_SeparationProvenanceAbort")
    if prov_cls is not None and isinstance(inner, prov_cls):
        return None
    if ambient is not None and id(inner) in _exception_chain_ids(ambient):
        return None
    inner_tb = getattr(inner, "__traceback__", None)
    if inner_tb is None:
        return None
    callee_frames = _exc_callee_frames(getattr(exc, "__traceback__", None))
    if inner_tb.tb_frame not in callee_frames:
        return None
    return inner


def _report_rocm_load_system_exit(exc, *, ambient=None):
    inner = _extract_load_system_exit_cause(exc, ambient=ambient)
    if inner is None:
        return
    if _is_managed_error(inner):
        _emit_managed_error(inner)
    cause = _rocm_cause(inner, allow_not_implemented_gpu=False, ambient=ambient)
    if cause is not None:
        _emit_rocm_failure("rocm_hip_runtime_failure", "gpu_model_load", cause)


def _is_cuda_load_error_detail(detail):
    return detail.startswith("CUDA error: ") or bool(re.match(r"^CUDA out of memory\b", detail))


def _is_native_cuda_torch(torch_mod):
    try:
        version = getattr(torch_mod, "version", None)
        return bool(getattr(version, "cuda", None)) and not getattr(version, "hip", None)
    except Exception:
        return False


def _same_path(left, right):
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _verify_binding(binding, *, stage, lock_handles=None, guard_entries=None):
    """Verify the immutable model snapshot and input bytes before/after load."""
    if not isinstance(binding, dict) or binding.get("protocol") != _BINDING_PROTOCOL:
        _raise_provenance(stage, "separation binding protocol mismatch at " + stage)
    if binding.get("request_id") != (args.get("_milikara_separation_protocol") or {}).get("request_id"):
        _raise_provenance(stage, "separation binding nonce mismatch at " + stage)
    if not isinstance(binding.get("input_sha256"), str) or len(binding["input_sha256"]) != 64:
        _raise_provenance(stage, "separation input binding is invalid")
    input_path = os.path.abspath(args["input"])
    if not _same_path(input_path, binding.get("input_path", "")):
        _raise_provenance(stage, "separation input path changed after binding")
    if os.path.islink(input_path) or not os.path.isfile(input_path):
        _raise_provenance(stage, "separation input file is missing at " + stage)
    if lock_handles is not None:
        input_lock = _WinReadLock(
            input_path, None, binding["input_sha256"],
            name=os.path.basename(input_path), stage=stage,
        )
        lock_handles.append(input_lock)
        input_size = input_lock.size if (input_lock.os_locked and input_lock.size is not None) else os.path.getsize(input_path)
        if not input_lock.os_locked and _sha256_file(input_path) != binding["input_sha256"]:
            _raise_provenance(stage, "separation input digest changed at " + stage)
        if guard_entries is not None:
            meta = (os.path.basename(input_path), input_size, binding["input_sha256"], input_lock.os_locked)
            guard_entries[os.path.normcase(os.path.abspath(input_path))] = meta
            guard_entries[os.path.normcase(os.path.realpath(input_path))] = meta
    elif _sha256_file(input_path) != binding["input_sha256"]:
        _raise_provenance(stage, "separation input digest changed at " + stage)
    model_dir = os.path.abspath(args["model_dir"])
    if not _same_path(model_dir, binding.get("model_dir", "")):
        _raise_provenance(stage, "separation model snapshot path changed at " + stage)
    if args.get("model_filename") != binding.get("model_filename"):
        _raise_provenance(stage, "separation model filename changed at " + stage)
    if os.path.islink(model_dir) or not os.path.isdir(model_dir):
        _raise_provenance(stage, "separation model snapshot is not a directory")
    manifest = binding.get("model_manifest")
    if (not isinstance(manifest, dict) or manifest.get("schema") != 1
            or manifest.get("model_filename") != binding.get("model_filename")
            or not isinstance(manifest.get("files"), list) or not manifest["files"]):
        _raise_provenance(stage, "separation model manifest is invalid at " + stage)
    digest = hashlib.sha256(_canonical(manifest).encode("ascii")).hexdigest()
    if digest != binding.get("model_digest"):
        _raise_provenance(stage, "separation model manifest digest mismatch at " + stage)
    expected_names = set()
    for record in manifest["files"]:
        if not isinstance(record, dict) or set(record) != {"path", "sha256", "size"}:
            _raise_provenance(stage, "separation model manifest record is invalid")
        name = record["path"]
        if (not isinstance(name, str) or not name or os.path.basename(name) != name
                or name in (".", "..") or name in expected_names):
            _raise_provenance(stage, "separation model manifest path is invalid")
        size = record["size"]
        if type(size) is not int or size < 0 or not isinstance(record["sha256"], str):
            _raise_provenance(stage, "separation model manifest size/hash is invalid")
        path = os.path.join(model_dir, name)
        if os.path.islink(path) or not os.path.isfile(path):
            _raise_provenance(stage, "separation model snapshot file is missing: " + name)
        if lock_handles is not None:
            lock = _WinReadLock(
                path, size, record["sha256"],
                expected_parent=model_dir, name=name, stage=stage,
            )
            lock_handles.append(lock)
            if not lock.os_locked:
                if os.path.getsize(path) != size or _sha256_file(path) != record["sha256"]:
                    _raise_provenance(stage, "separation model snapshot content changed: " + name)
            if guard_entries is not None:
                meta = (name, size, record["sha256"], lock.os_locked)
                guard_entries[os.path.normcase(os.path.abspath(path))] = meta
                guard_entries[os.path.normcase(os.path.realpath(path))] = meta
        else:
            if os.path.getsize(path) != size or _sha256_file(path) != record["sha256"]:
                _raise_provenance(stage, "separation model snapshot content changed: " + name)
        expected_names.add(name)
    actual_names = set(os.listdir(model_dir))
    if actual_names != expected_names:
        _raise_provenance(stage, "separation model snapshot layout changed at " + stage)
    return manifest


_BINDING = args.get("_milikara_separation_binding")
_LOCK_HANDLES = []
_GUARD_ENTRIES = {}
try:
    _VERIFIED_MANIFEST = (
        _verify_binding(_BINDING, stage="startup", lock_handles=_LOCK_HANDLES, guard_entries=_GUARD_ENTRIES)
        if _BINDING is not None else None
    )
except BaseException:
    for _lk in _LOCK_HANDLES:
        _lk.close()
    _LOCK_HANDLES.clear()
    raise
_BOUND_NAMES = {r["path"] for r in _VERIFIED_MANIFEST["files"]} if _VERIFIED_MANIFEST else set()

_actual_device = "cpu"
if args.get("device") == "cpu":
    # hide accelerators from the separator (its MPS path can hang on some setups)
    import torch
    hide(torch.backends.mps)
    hide(torch.cuda)
    _rocm_auto = False
    _actual_device = "cpu"
else:
    import torch
    from kara_align.gpu import cuda_device, is_rocm
    try:
        _rocm_auto = bool(is_rocm(torch))
    except Exception:
        _rocm_auto = False
    if _rocm_auto:
        try:
            _available = bool(torch.cuda.is_available())
        except Exception as exc:
            _report_rocm_failure("gpu_availability", exc)
            raise
    else:
        _available = bool(torch.cuda.is_available())
    if _available:
        if _rocm_auto:
            try:
                dev = cuda_device(torch)
            except Exception as exc:
                _report_rocm_failure("gpu_device_probe", exc)
                raise
            if dev is None:  # AMD (ROCm): every automatic device probe failed
                _report_rocm_failure("gpu_device_probe")
            if dev != "cuda":
                try:
                    torch.cuda.set_device(torch.device(dev))
                except Exception as exc:
                    _report_rocm_failure("gpu_device_select", exc)
                    raise
            _actual_device = "cuda"
        else:
            dev = cuda_device(torch)
            if dev is None:
                hide(torch.cuda)
                _mps = getattr(getattr(torch, "backends", None), "mps", None)
                _actual_device = "mps" if (_mps is not None and _mps.is_available()) else "cpu"
            else:
                if dev != "cuda":  # the separator runs on "cuda", the current device
                    torch.cuda.set_device(torch.device(dev))
                _actual_device = "cuda"
    else:
        _mps = getattr(getattr(torch, "backends", None), "mps", None)
        try:
            _mps_avail = bool(_mps is not None and _mps.is_available())
        except Exception:
            _mps_avail = False
        _actual_device = "mps" if _mps_avail else "cpu"

from audio_separator.separator import Separator


def _snapshot_only_download(self, url, output_path):
    # A worker operates strictly on an immutable read-only snapshot; never
    # hit the network or mutate the snapshot directory (e.g. writing .size).
    # Keep this function self-contained (os, args, _BOUND_NAMES only).
    raw = str(output_path or "")
    if not raw:
        raise RuntimeError("separation snapshot refused empty file path")
    model_dir = os.path.abspath(args["model_dir"])
    req_abs = os.path.abspath(raw)
    name = os.path.basename(req_abs)
    if os.path.normcase(os.path.dirname(req_abs)) != os.path.normcase(model_dir):
        raise RuntimeError("separation snapshot refused path outside bound model_dir: " + raw)
    if name not in _BOUND_NAMES or os.path.islink(req_abs) or not os.path.isfile(req_abs):
        raise RuntimeError(
            "separation snapshot missing required file (refusing network write in worker): " + name
        )
    real_dir = os.path.realpath(model_dir)
    real_req = os.path.realpath(req_abs)
    if os.path.normcase(os.path.dirname(real_req)) != os.path.normcase(real_dir):
        raise RuntimeError("separation snapshot file escaped bound model_dir via link/reparse: " + raw)
    return req_abs


def _resolve_bound_snapshot_file(raw_path, *, allow_bare=False):
    raw = str(raw_path or "")
    if not raw:
        raise RuntimeError("separation snapshot refused empty bound file path")
    model_dir = os.path.abspath(args["model_dir"])
    real_dir = os.path.realpath(model_dir)
    if allow_bare and not os.path.isabs(raw):
        if "/" in raw or "\\" in raw or raw in (".", ".."):
            raise RuntimeError("separation snapshot refused relative traversal path: " + raw)
        candidate = os.path.join(model_dir, raw)
    else:
        candidate = os.path.abspath(raw)
        if os.path.normcase(os.path.dirname(candidate)) != os.path.normcase(model_dir):
            raise RuntimeError("separation snapshot refused path outside bound dir: " + raw)
    name = os.path.basename(candidate)
    if name not in _BOUND_NAMES or os.path.islink(candidate) or not os.path.isfile(candidate):
        raise RuntimeError("separation snapshot missing required file: " + name)
    real_candidate = os.path.realpath(candidate)
    if os.path.normcase(os.path.dirname(real_candidate)) != os.path.normcase(real_dir):
        raise RuntimeError("separation snapshot file escaped bound dir via link/reparse: " + raw)
    return real_candidate


def _verify_separator_dirs(sep_obj):
    model_dir = os.path.abspath(args["model_dir"])
    real_model_dir = os.path.realpath(model_dir)
    actual_dir = getattr(sep_obj, "model_file_dir", None)
    if actual_dir is None:
        actual_dir = getattr(sep_obj, "model_dir", None)
    if actual_dir is None:
        raise RuntimeError("separator did not expose actual model_file_dir for provenance verification")
    actual_str = str(actual_dir)
    if os.path.islink(actual_str):
        raise RuntimeError("separator model_file_dir must not be a symlink: " + actual_str)
    if (os.path.normcase(os.path.abspath(actual_str)) != os.path.normcase(model_dir)
            or os.path.normcase(os.path.realpath(actual_str)) != os.path.normcase(real_model_dir)):
        raise RuntimeError("separator model_file_dir mismatch: expected bound snapshot directory")
    actual_out = getattr(sep_obj, "output_dir", None)
    if actual_out is not None and not _same_path(str(actual_out), args["out_dir"]):
        raise RuntimeError("separator output_dir mismatch: expected bound attempt directory")


os.environ.pop("AUDIO_SEPARATOR_MODEL_DIR", None)
Separator.download_file_if_not_exists = _snapshot_only_download
_read_guard = _ScopedReadIntegrityGuard(_GUARD_ENTRIES) if _GUARD_ENTRIES else None
try:
    if _read_guard is not None:
        _read_guard.__enter__()
    _ambient_init = sys.exc_info()[1]
    try:
        sep = Separator(output_dir=args["out_dir"], output_format="WAV",
                        sample_rate=args["sample_rate"],
                        normalization_threshold=args.get("normalization", 0.9),
                        model_file_dir=args["model_dir"])
        _verify_separator_dirs(sep)
        if callable(getattr(sep, "load_model_data_from_yaml", None)):
            _orig_load_yaml = sep.load_model_data_from_yaml

            def _bound_load_yaml(yaml_config_filename, _orig=_orig_load_yaml):
                return _orig(_resolve_bound_snapshot_file(yaml_config_filename, allow_bare=True))

            sep.load_model_data_from_yaml = _bound_load_yaml
        if callable(getattr(sep, "download_model_files", None)):
            _orig_download_files = sep.download_model_files

            def _bound_download_files(model_filename, _orig=_orig_download_files, _sep=sep):
                result = _orig(model_filename)
                _verify_separator_dirs(_sep)
                if isinstance(result, tuple) and len(result) >= 5:
                    fn, mtype, friendly, model_path, yaml_cfg = result[:5]
                    checked_model = _resolve_bound_snapshot_file(model_path, allow_bare=False)
                    checked_yaml = (
                        _resolve_bound_snapshot_file(yaml_cfg, allow_bare=True)
                        if yaml_cfg is not None else None
                    )
                    return (fn, mtype, friendly, checked_model, checked_yaml, *result[5:])
                return result

            sep.download_model_files = _bound_download_files
        if callable(getattr(sep, "load_model_data_using_hash", None)):
            _orig_load_hash = sep.load_model_data_using_hash

            def _bound_load_hash(model_path, _orig=_orig_load_hash):
                checked_model = _resolve_bound_snapshot_file(model_path, allow_bare=False)
                model_dir = os.path.abspath(args["model_dir"])
                _resolve_bound_snapshot_file(os.path.join(model_dir, "vr_model_data.json"), allow_bare=False)
                _resolve_bound_snapshot_file(os.path.join(model_dir, "mdx_model_data.json"), allow_bare=False)
                return _orig(checked_model)

            sep.load_model_data_using_hash = _bound_load_hash
    except Exception as exc:
        # Separator.__init__ is host construction: only report ROCm failure when
        # the exception carries an explicit GPU/HIP runtime diagnostic.
        if _rocm_auto:
            _report_rocm_failure("gpu_model_load", exc, allow_not_implemented_gpu=False, ambient=_ambient_init)
        raise

    _ambient_load = sys.exc_info()[1]
    _load_model_completed = False
    try:
        sep.load_model(model_filename=args["model_filename"])
        _load_model_completed = True
        _verify_separator_dirs(sep)
        _inst_model_path = getattr(getattr(sep, "model_instance", None), "model_path", None)
        if _inst_model_path is not None:
            _resolve_bound_snapshot_file(_inst_model_path, allow_bare=False)
        _verify_binding(_BINDING, stage="post-load")
    except SystemExit as exc:
        if _rocm_auto and not _load_model_completed:
            _report_rocm_load_system_exit(exc, ambient=_ambient_load)
        elif (not _load_model_completed and _actual_device == "mps"
              and isinstance(_BINDING, dict) and _BINDING.get("request_id")):
            # MDXC logs a re-download suggestion after the real error. Preserve
            # only a verified MPS allocation failure, without changing the exit.
            inner = _extract_load_system_exit_cause(exc, ambient=_ambient_load)
            if (inner is not None and not _is_managed_error(inner)
                    and re.match(r"^MPS backend out of memory\b", str(inner))):
                print(
                    f"{_MPS_LOAD_OOM_MARKER}{_BINDING['request_id']}:{os.getpid()}",
                    flush=True,
                )
        elif (not _load_model_completed and args.get("device") == "auto"
              and _actual_device == "cuda"
              and isinstance(_BINDING, dict) and _BINDING.get("request_id")
              and _is_native_cuda_torch(globals().get("torch"))):
            # MDXC logs a corrupt-file hint even for a failed CUDA transfer.
            # Keep its exit code, but preserve the direct device diagnostic.
            inner = _extract_load_system_exit_cause(exc, ambient=_ambient_load)
            if inner is not None and not _is_managed_error(inner):
                lines = str(inner).splitlines()
                detail = lines[0].strip() if lines else ""
                if _is_cuda_load_error_detail(detail):
                    print(
                        f"{_CUDA_LOAD_ERROR_MARKER}{_BINDING['request_id']}:{os.getpid()} {detail[:180]}",
                        flush=True,
                    )
        raise
    except Exception as exc:
        if _rocm_auto:
            _report_rocm_failure("gpu_model_load", exc, allow_not_implemented_gpu=True, ambient=_ambient_load)
        raise

    _ambient_sep = sys.exc_info()[1]
    try:
        files = sep.separate(args["input"])
        _verify_binding(_BINDING, stage="post-forward")
        out_dir = os.path.abspath(args["out_dir"])
        if not _same_path(out_dir, _BINDING.get("out_dir", "")):
            raise RuntimeError("separator output directory is not the bound attempt directory")
        records = []
        seen = set()
        for item in files:
            raw_path = item if os.path.isabs(item) else os.path.join(out_dir, item)
            canonical = os.path.realpath(raw_path)
            if os.path.commonpath([os.path.normcase(out_dir), os.path.normcase(canonical)]) != os.path.normcase(out_dir):
                raise RuntimeError("separator output escaped its attempt directory")
            if os.path.islink(raw_path) or not os.path.isfile(raw_path):
                raise RuntimeError("separator output is not a regular file")
            relative = os.path.relpath(canonical, out_dir).replace(os.sep, "/")
            if relative in seen:
                raise RuntimeError("separator returned a duplicate output")
            seen.add(relative)
            records.append({"path": canonical, "relative": relative,
                            "size": os.path.getsize(canonical), "sha256": _sha256_file(canonical)})
        if not records:
            raise RuntimeError("separator returned no output artifacts")
    except Exception as exc:
        if _rocm_auto:
            _report_rocm_failure("gpu_forward", exc, allow_not_implemented_gpu=True, ambient=_ambient_sep)
        raise
finally:
    if _read_guard is not None:
        _read_guard.__exit__(None, None, None)
    for _lk in _LOCK_HANDLES:
        _lk.close()
    _LOCK_HANDLES.clear()

receipt = {
    "protocol": _RESULT_PROTOCOL,
    "request_id": _BINDING["request_id"],
    "execution_pid": os.getpid(),
    "device": _actual_device,
    "input_sha256": _BINDING["input_sha256"],
    "model_digest": _BINDING["model_digest"],
    "model_files": [dict(record) for record in _BINDING["model_manifest"]["files"]],
    "out_dir": out_dir,
    "files": records,
}
print(_RESULT_MARKER + _canonical(receipt), flush=True)
