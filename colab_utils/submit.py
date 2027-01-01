"""Lightweight %%submit cell magic and standalone .py submission exporter."""

from __future__ import annotations

import importlib.util
import os
import pprint
import re
import time
import traceback
from typing import Callable, Iterable

SUBMITTED: dict[str, str] = {}
_SECTION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def clear_submissions() -> None:
    """Clear all recorded %%submit sections."""
    SUBMITTED.clear()


def submit_section(name: str, code: str, ns: dict | None = None) -> None:
    """Execute a code section inside `ns` and store its source under `name`."""
    name = (name or "").strip()
    if not name or not _SECTION_NAME_RE.match(name):
        raise ValueError(
            "Usage: %%submit <section_name>  (use letters, digits, and underscores; e.g. %%submit task_1)"
        )
    target_ns = {} if ns is None else ns
    compiled = compile(code, f"<submit:{name}>", "exec")
    exec(compiled, target_ns)
    SUBMITTED[name] = code.rstrip() + "\n"
    n_lines = len(code.splitlines())
    print(f"[%%submit] Saved section '{name}' ({n_lines} lines).")


def setup_submit(reset: bool = False) -> bool:
    """Register the `%%submit <section_name>` cell magic in IPython/Colab.

    Returns True if registered in an active IPython shell, False otherwise.
    """
    if reset:
        clear_submissions()
    try:
        from IPython import get_ipython
    except ImportError:
        return False

    ip = get_ipython()
    if ip is None:
        return False

    def _submit_magic(line: str, cell: str) -> None:
        name = line.strip()
        if not name:
            print(
                "[%%submit] ERROR: Give this cell a name, e.g. `%%submit task_1` "
                "or `%%submit helper_1`, so cells don't overwrite each other."
            )
            return
        if not _SECTION_NAME_RE.match(name):
            print(
                f"[%%submit] ERROR: Invalid section name '{name}'. "
                "Use letters, digits, and underscores only (e.g. task_1)."
            )
            return
        submit_section(name, cell, ns=ip.user_ns)

    ip.register_magic_function(_submit_magic, magic_kind="cell", magic_name="submit")
    print("[%%submit] Ready. Mark solution cells with `%%submit <section_name>`.")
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
    expected_sections: Iterable[str],
    tests: Iterable[tuple[str, Callable]] | None = None,
    filename: str = "submission.py",
    header_imports: str = "import numpy as np\n",
    answers: dict | None = None,
    download: bool = True,
):
    """Bundle %%submit sections into a standalone .py file, verify in isolation, and download.

    Args:
        expected_sections: Required section names in output order (e.g. ["task_1", "task_2"]).
        tests: Optional iterable of (label, fn) where `fn(module)` raises on failure.
        filename: Output Python filename.
        header_imports: Import block placed at the top of the standalone file.
        answers: Optional dict of short reflection answers embedded as `ANSWERS = ...`.
        download: If True and running in Google Colab, trigger browser download.

    Returns:
        (all_passed: bool, imported_module_or_None)
    """
    expected = list(expected_sections)
    missing = [s for s in expected if s not in SUBMITTED]
    extra = [s for s in SUBMITTED if s not in expected]

    print("=" * 60)
    print(f"Building submission file: {filename}")
    print("=" * 60)
    if missing:
        print(f"[WARN] Missing expected section(s): {', '.join(missing)}")
        print("       Make sure you ran every `%%submit ...` cell after restarting runtime.")
    if extra:
        print(f"[INFO] Including extra section(s): {', '.join(extra)}")

    parts = [
        '"""Auto-generated lab submission exported by colab_utils.submit."""\n',
        header_imports.rstrip() + "\n",
    ]
    for name in expected:
        if name in SUBMITTED:
            parts.append(f"\n# {'=' * 56}\n# SECTION: {name}\n# {'=' * 56}\n")
            parts.append(SUBMITTED[name])
    for name in extra:
        parts.append(f"\n# {'=' * 56}\n# EXTRA SECTION: {name}\n# {'=' * 56}\n")
        parts.append(SUBMITTED[name])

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

    all_passed = not missing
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

