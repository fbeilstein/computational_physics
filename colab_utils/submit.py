"""Lightweight %%submit cell magic and standalone .py submission exporter."""

from __future__ import annotations

import ast
import importlib.util
import os
import pprint
import time
import traceback
from typing import Callable, Iterable

SUBMITTED: dict[str, str] = {}
_LAST_CELL_ID: str | None = None
_HOOK_REGISTERED: bool = False


def clear_submissions() -> None:
    """Clear all recorded %%submit cells."""
    SUBMITTED.clear()


def _pre_run_cell(info) -> None:
    global _LAST_CELL_ID
    _LAST_CELL_ID = getattr(info, "cell_id", None)


def _get_current_cell_id(ip) -> str | None:
    """Extract the executing cell ID from Colab/Jupyter request metadata or IPython hook."""
    headers = []
    parent_header = getattr(ip, "parent_header", None)
    if isinstance(parent_header, dict):
        headers.append(parent_header)
    kernel = getattr(ip, "kernel", None)
    if kernel is not None and hasattr(kernel, "get_parent"):
        try:
            k_parent = kernel.get_parent()
            if isinstance(k_parent, dict):
                headers.append(k_parent)
        except Exception:
            pass

    for hdr in headers:
        meta = hdr.get("metadata") or {}
        colab_meta = meta.get("colab") or {}
        cid = (
            colab_meta.get("cell_id")
            or colab_meta.get("cellId")
            or meta.get("cellId")
            or meta.get("cell_id")
        )
        if cid:
            return str(cid)

    return str(_LAST_CELL_ID) if _LAST_CELL_ID else None


def _extract_defined_symbols(code: str) -> list[str]:
    """Collect top-level function/class names (or simple assignment targets if none)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    defs: list[str] = []
    assigns: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigns.append(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigns.append(node.target.id)
    return defs if defs else assigns


def submit_section(key: str, code: str, ns: dict | None = None) -> None:
    """Execute a code block inside `ns` and store its source under `key`."""
    key = (key or "").strip()
    if not key:
        raise ValueError("key must be a non-empty string.")
    target_ns = {} if ns is None else ns
    compiled = compile(code, f"<submit:{key}>", "exec")
    exec(compiled, target_ns)
    SUBMITTED[key] = code.rstrip() + "\n"
    syms = _extract_defined_symbols(code)
    label = ", ".join(syms) if syms else f"{len(code.splitlines())} lines"
    print(f"[%%submit] Saved ({label}) — {len(SUBMITTED)} cell(s) queued.")


def setup_submit(reset: bool = False) -> bool:
    """Register the bare `%%submit` cell magic in IPython/Colab.

    Returns True if registered in an active IPython shell, False otherwise.
    """
    global _HOOK_REGISTERED
    if reset:
        clear_submissions()
    try:
        from IPython import get_ipython
    except ImportError:
        return False

    ip = get_ipython()
    if ip is None:
        return False

    events = getattr(ip, "events", None)
    if events is not None and not _HOOK_REGISTERED:
        callbacks = getattr(events, "callbacks", {}).get("pre_run_cell", [])
        if _pre_run_cell not in callbacks:
            events.register("pre_run_cell", _pre_run_cell)
        _HOOK_REGISTERED = True

    def _submit_magic(line: str, cell: str) -> None:
        explicit = line.strip()
        cell_id = _get_current_cell_id(ip)
        syms = _extract_defined_symbols(cell)
        if explicit:
            key = explicit
        elif cell_id:
            key = f"cell:{cell_id}"
        elif syms:
            key = "sym:" + ",".join(syms)
        else:
            key = f"cell:{len(SUBMITTED) + 1}"

        compiled = compile(cell, f"<submit:{key}>", "exec")
        exec(compiled, ip.user_ns)
        SUBMITTED[key] = cell.rstrip() + "\n"
        label = ", ".join(syms) if syms else f"{len(cell.splitlines())} lines"
        print(f"[%%submit] Saved ({label}) — {len(SUBMITTED)} cell(s) queued.")

    ip.register_magic_function(_submit_magic, magic_kind="cell", magic_name="submit")
    print("[%%submit] Ready. Put `%%submit` at the top of any cell you want included in your submission.")
    return True


def _load_module_isolated(filepath: str):
    abs_path = os.path.abspath(filepath)
    mod_name = f"_submission_check_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(mod_name, abs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {abs_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export_submission(
    expected_symbols: Iterable[str] | None = None,
    tests: Iterable[tuple[str, Callable]] | None = None,
    filename: str = "submission.py",
    header_imports: str = "import numpy as np\n",
    answers: dict | None = None,
    download: bool = True,
):
    """Bundle %%submit cells into a standalone .py file, verify in isolation, and download.

    Args:
        expected_symbols: Optional iterable of top-level names expected on the imported module.
        tests: Optional iterable of (label, fn) where `fn(module)` raises on failure.
        filename: Output Python filename.
        header_imports: Import block placed at the top of the standalone file.
        answers: Optional dict of short reflection answers embedded as `ANSWERS = ...`.
        download: If True and running in Google Colab, trigger browser download.

    Returns:
        (all_passed: bool, imported_module_or_None)
    """
    print("=" * 60)
    print(f"Building submission file: {filename}")
    print("=" * 60)
    if not SUBMITTED:
        print("[WARN] No `%%submit` cells have been executed yet.")
        print("       Make sure you ran every `%%submit` cell after restarting runtime.")

    parts = [
        '"""Auto-generated lab submission exported by colab_utils.submit."""\n',
        header_imports.rstrip() + "\n",
    ]
    for idx, code in enumerate(SUBMITTED.values(), start=1):
        parts.append(f"\n# {'=' * 56}\n# SUBMITTED CELL {idx}\n# {'=' * 56}\n")
        parts.append(code)

    if answers is not None:
        parts.append(f"\n# {'=' * 56}\n# REFLECTION ANSWERS\n# {'=' * 56}\n")
        parts.append("ANSWERS = " + pprint.pformat(answers, width=88, sort_dicts=False) + "\n")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"[OK] Wrote {filename} ({os.path.getsize(filename)} bytes).")

    # Isolated re-import catches hidden globals from non-submitted scratch cells
    print("\nIsolated re-import check:")
    try:
        mod = _load_module_isolated(filename)
        print("  [PASS] Standalone import succeeded (no hidden notebook globals).")
    except Exception:
        print("  [FAIL] Standalone import failed! Check that all helpers/imports are submitted.")
        traceback.print_exc(limit=4)
        return False, None

    all_passed = bool(SUBMITTED)
    if expected_symbols is not None:
        missing = [s for s in expected_symbols if not hasattr(mod, s)]
        if missing:
            all_passed = False
            print(f"[WARN] Missing required symbol(s): {', '.join(missing)}")
            print("       Make sure you ran every `%%submit` cell and kept the function names intact.")

    if tests:
        print("\nPre-Submission Scorecard:")
        for label, fn in tests:
            try:
                fn(mod)
                print(f"  [PASS] {label}")
            except Exception as exc:
                all_passed = False
                print(f"  [FAIL] {label} -> {type(exc).__name__}: {exc}")

    print("-" * 60)
    if all_passed:
        print("READY TO SUBMIT: All checks passed.")
    else:
        print("NOT READY YET: Fix the warnings/failures above and re-run.")
    print("-" * 60)

    if download:
        try:
            from google.colab import files  # type: ignore

            files.download(filename)
        except ImportError:
            print(f"[INFO] Saved locally at {os.path.abspath(filename)} (download only runs in Colab).")

    return all_passed, mod
