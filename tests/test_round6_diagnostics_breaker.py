"""Diagnostics must not touch HIP again after a process-local ROCm fault."""

from __future__ import annotations

import builtins
import sys
import types

from kara_align import diagnostics
from kara_align.align.backends import rocm_recovery


def test_torch_diagnostics_skips_driver_queries_after_breaker(monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    real_import = builtins.__import__
    attempts = {"torch": 0, "available": 0, "count": 0, "props": 0, "name": 0}

    class ProbeCuda:
        def is_available(self):
            attempts["available"] += 1
            raise AssertionError("post-fault diagnostics queried is_available")

        def device_count(self):
            attempts["count"] += 1
            raise AssertionError("post-fault diagnostics queried device_count")

        def get_device_properties(self, _index):
            attempts["props"] += 1
            raise AssertionError("post-fault diagnostics queried device properties")

        def get_device_name(self, _index):
            attempts["name"] += 1
            raise AssertionError("post-fault diagnostics queried device name")

    fake = types.SimpleNamespace(
        __version__="fake+rocm",
        version=types.SimpleNamespace(hip="7.test"),
        cuda=ProbeCuda(),
        backends=types.SimpleNamespace(),
    )

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" and not fromlist:
            attempts["torch"] += 1
            return fake
        return real_import(name, globals, locals, fromlist, level)

    # State must already be visible before any torch query module is loaded.
    rocm_recovery.enter_rocm_failure(
        "cuda:0", RuntimeError("HIP error: an illegal memory access was encountered")
    )
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    text = diagnostics._torch()
    assert "已隔离" in text and "cuda:0" in text
    assert attempts == {"torch": 0, "available": 0, "count": 0, "props": 0, "name": 0}
    rocm_recovery._reset_rocm_recovery_state_for_tests()


def test_torch_diagnostics_normal_path_still_reports_runtime(monkeypatch):
    rocm_recovery._reset_rocm_recovery_state_for_tests()
    fake = types.SimpleNamespace(
        __version__="fake-cpu",
        version=types.SimpleNamespace(hip=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert diagnostics._torch() == "fake-cpu · CPU"
