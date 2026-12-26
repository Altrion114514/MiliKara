"""Contract tests for the retired legacy ROCm retry API boundary.

The legacy GPU-retry helper is diagnostic-only.  These tests pin the public
rejection contract and make sure production code keeps using the unified CPU
fallback instead of reaching for either the retired name or its private
diagnostic successor.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest

from kara_align.align.backends import rocm_recovery as recovery

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKENDS_DIR = REPO_ROOT / "kara_align" / "align" / "backends"
RETIRED = "retry_emissions_in_fresh_process"
DIAGNOSTIC = "_diagnostic_retry_emissions_in_fresh_process"
FORBIDDEN_NAMES = {RETIRED, DIAGNOSTIC}

PRODUCTION_MODULES = (
    REPO_ROOT / "kara_align" / "gpu.py",
    REPO_ROOT / "kara_align" / "reading" / "asr.py",
    BACKENDS_DIR / "rocm_fallback.py",
    BACKENDS_DIR / "rocm_process.py",
    BACKENDS_DIR / "wav2vec2_ctc.py",
    BACKENDS_DIR / "__init__.py",
)


class _Untouchable:
    """Any inspection of this sentinel means the public shim did work too early."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"retired entry must not inspect attribute {name!r}")

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("retired entry must not convert audio")


def _referenced_names(source: str) -> set[str]:
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            found.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES:
                    found.add(alias.name)
                if alias.asname in FORBIDDEN_NAMES:
                    found.add(alias.asname)
    return found


def _function_named(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node  # type: ignore[return-value]
    raise AssertionError(f"missing production function {name}")


def test_retired_public_entry_unconditionally_rejects_without_side_effects(monkeypatch):
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("retired public entry must have no side effects")

    monkeypatch.setenv(recovery._CHILD_FLAG, "1")
    monkeypatch.setattr(recovery, "spawn_worker", forbidden)
    monkeypatch.setattr(recovery, "_retry_in_workspace", forbidden)
    monkeypatch.setattr(recovery, "_write_progress", forbidden)
    monkeypatch.setattr(recovery.os, "urandom", forbidden)
    monkeypatch.setattr(recovery.tempfile, "TemporaryDirectory", forbidden)

    backend = _Untouchable()
    audio = _Untouchable()
    cancel = _Untouchable()

    def progress(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("retired public entry must not call progress")

    with pytest.raises(recovery.RecoveryApiRetiredError) as caught:
        recovery.retry_emissions_in_fresh_process(
            backend,
            audio,
            origin_samples=123,
            cancel=cancel,
            progress=progress,
            first_error=RuntimeError("must stay untouched"),
            budgets=_Untouchable(),
        )
    exc = caught.value
    assert type(exc) is recovery.RecoveryApiRetiredError
    assert isinstance(exc, recovery.GpuInferenceError)
    assert "已退役" in str(exc)
    assert "run_cpu_fallback_in_fresh_process" in str(exc)
    assert DIAGNOSTIC in str(exc)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((), {}),
        ((object(),), {"unexpected": object()}),
        ((1, 2, 3), {"origin_samples": None}),
    ],
)
def test_retired_public_entry_rejects_any_call_shape(args: tuple[Any, ...], kwargs: dict[str, Any]):
    with pytest.raises(recovery.RecoveryApiRetiredError):
        recovery.retry_emissions_in_fresh_process(*args, **kwargs)


def test_public_exports_exclude_retired_and_diagnostic_names():
    exported = list(recovery.__all__)
    assert len(exported) == len(set(exported))
    assert "RecoveryApiRetiredError" in exported
    assert not FORBIDDEN_NAMES.intersection(exported)
    assert all(hasattr(recovery, name) for name in exported)

    namespace: dict[str, Any] = {}
    exec("from kara_align.align.backends.rocm_recovery import *", {"__builtins__": __builtins__}, namespace)
    assert not FORBIDDEN_NAMES.intersection(namespace)
    assert namespace["RecoveryApiRetiredError"] is recovery.RecoveryApiRetiredError

    backends = importlib.import_module("kara_align.align.backends")
    assert not hasattr(backends, RETIRED)
    assert not hasattr(backends, DIAGNOSTIC)
    assert not FORBIDDEN_NAMES.intersection(backends.__all__)

    # The old spelling is retained only as an explicit rejecting shim; the real
    # protocol harness is reachable by its private diagnostic name alone.
    assert inspect.isfunction(recovery.retry_emissions_in_fresh_process)
    assert inspect.isfunction(getattr(recovery, DIAGNOSTIC))
    assert getattr(recovery, DIAGNOSTIC).__name__ == DIAGNOSTIC


def test_module_and_private_docstrings_state_diagnostic_only_contract():
    module_doc = " ".join((recovery.__doc__ or "").lower().split())
    assert "retired" in module_doc and "diagnostic" in module_doc
    assert "never runs another rocm forward" in module_doc
    private_doc = " ".join((getattr(recovery, DIAGNOSTIC).__doc__ or "").lower().split())
    assert "diagnostic-only" in private_doc
    assert "not a product recovery api" in private_doc
    retired_doc = " ".join((recovery.retry_emissions_in_fresh_process.__doc__ or "").lower().split())
    assert "unconditionally reject" in retired_doc and "no worker" in retired_doc


@pytest.mark.parametrize("path", PRODUCTION_MODULES, ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_production_modules_do_not_reference_retired_or_diagnostic_entry(path: Path):
    assert path.is_file(), path
    source = path.read_text(encoding="utf-8")
    assert _referenced_names(source) == set()


def test_backend_failure_handoff_targets_unified_cpu_fallback_only():
    backend_tree = ast.parse((BACKENDS_DIR / "wav2vec2_ctc.py").read_text(encoding="utf-8"))
    fallback_tree = ast.parse((BACKENDS_DIR / "rocm_fallback.py").read_text(encoding="utf-8"))
    chunking_tree = ast.parse((BACKENDS_DIR / "chunking.py").read_text(encoding="utf-8"))

    handoff = _function_named(backend_tree, "_emissions_with_real_cpu_fallback")
    handoff_names = {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(handoff)
        if isinstance(node, (ast.Name, ast.Attribute))
    }
    assert "run_cpu_fallback_in_fresh_process" in handoff_names
    assert not FORBIDDEN_NAMES.intersection(handoff_names)

    fallback_names = {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(fallback_tree)
        if isinstance(node, (ast.Name, ast.Attribute))
    }
    assert "chunk_plan" in fallback_names
    assert FORBIDDEN_NAMES.isdisjoint(fallback_names)
    assert any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_cpu_fallback_in_fresh_process"
        for node in fallback_tree.body
    )
    assert any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "chunk_plan"
        for node in chunking_tree.body
    )
