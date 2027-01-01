"""Human-readable diagnostic check tables for Computational Physics Colab labs."""

from __future__ import annotations

import html
from typing import Any, Callable


def safe_call(fn: Callable, *args, **kwargs) -> tuple[bool, Any]:
    """Call `fn(*args, **kwargs)` and catch exceptions so diagnostic plots still render."""
    try:
        return True, fn(*args, **kwargs)
    except Exception as exc:
        return False, exc


def render_check_table(
    title: str,
    rows: list[dict[str, Any]],
    summary_note: str | None = None,
) -> bool:
    """Render a styled Expected-vs-Your-Output HTML table in Colab/Jupyter.

    Each row dict supports:
        check (str): Short description of the physics or numerical check.
        expected (str): Expected value or physical behavior.
        actual (str): Student function's output (or formatted error).
        passed (bool): Whether the check passed.
        hint (str, optional): Helpful amber note shown below the check name on failure.

    Returns:
        True if all rows passed, False otherwise.
    """
    n_total = len(rows)
    n_pass = sum(1 for r in rows if r.get("passed"))
    all_passed = n_pass == n_total and n_total > 0

    badge_bg = "#16a34a" if all_passed else "#dc2626"
    badge_text = f"{n_pass} / {n_total} passed"

    tr_parts: list[str] = []
    for r in rows:
        ok = bool(r.get("passed"))
        check_html = html.escape(str(r.get("check", "")))
        expected_html = html.escape(str(r.get("expected", "")))
        actual_html = html.escape(str(r.get("actual", "")))
        hint = r.get("hint")
        if not ok and hint:
            check_html += (
                f'<div style="color:#fbbf24;font-size:11px;margin-top:3px;">'
                f"Hint: {html.escape(str(hint))}</div>"
            )
        pill_bg = "#14532d" if ok else "#7f1d1d"
        pill_fg = "#86efac" if ok else "#fca5a5"
        pill_border = "#16a34a" if ok else "#dc2626"
        pill_txt = "PASS" if ok else "FAIL"
        tr_parts.append(
            f'<tr style="border-top:1px solid #1e293b;">'
            f'<td style="padding:8px 10px;vertical-align:top;color:#f1f5f9;">{check_html}</td>'
            f'<td style="padding:8px 10px;vertical-align:top;font-family:monospace;font-size:12px;color:#cbd5e1;">{expected_html}</td>'
            f'<td style="padding:8px 10px;vertical-align:top;font-family:monospace;font-size:12px;color:{("#e2e8f0" if ok else "#fecaca")};">{actual_html}</td>'
            f'<td style="padding:8px 10px;vertical-align:top;text-align:center;">'
            f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;'
            f'background:{pill_bg};color:{pill_fg};border:1px solid {pill_border};">{pill_txt}</span></td>'
            f"</tr>"
        )

    note_html = ""
    if summary_note:
        note_html = (
            f'<div style="margin-top:8px;font-size:12px;color:#94a3b8;line-height:1.4;">'
            f"{html.escape(str(summary_note))}</div>"
        )

    card_html = (
        f'<div style="background:#0f172a;color:#e2e8f0;border:1px solid #1e293b;border-radius:8px;'
        f'padding:12px 14px;max-width:900px;margin:6px 0 12px 0;'
        f'font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:8px;">'
        f'<strong style="font-size:13.5px;color:#f8fafc;">{html.escape(title)}</strong>'
        f'<span style="background:{badge_bg};color:#ffffff;padding:2px 10px;border-radius:999px;'
        f'font-size:11px;font-weight:700;white-space:nowrap;">{badge_text}</span>'
        f"</div>"
        f'<table style="width:100%;border-collapse:collapse;font-size:12.5px;">'
        f'<thead><tr style="color:#94a3b8;text-align:left;font-size:11.5px;text-transform:uppercase;letter-spacing:0.4px;">'
        f'<th style="padding:6px 10px;">Check</th>'
        f'<th style="padding:6px 10px;">Expected</th>'
        f'<th style="padding:6px 10px;">Your Output</th>'
        f'<th style="padding:6px 10px;text-align:center;">Status</th>'
        f"</tr></thead>"
        f"<tbody>{''.join(tr_parts)}</tbody>"
        f"</table>"
        f"{note_html}"
        f"</div>"
    )

    try:
        from IPython.display import HTML, display

        display(HTML(card_html))
    except ImportError:
        print(f"=== {title} ({badge_text}) ===")
        for r in rows:
            status = "PASS" if r.get("passed") else "FAIL"
            print(f"[{status}] {r.get('check')}: expected={r.get('expected')} | actual={r.get('actual')}")
            if not r.get("passed") and r.get("hint"):
                print(f"       Hint: {r.get('hint')}")
        if summary_note:
            print(summary_note)

    return all_passed

