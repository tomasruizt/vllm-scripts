"""Prints which candidate `when` clauses really hold in each focus state.

Context keys behave unexpectedly while a webview has the focus (e.g. `auxiliaryBarFocus` stays
false in the Claude pane), so check a clause here before using it in keybindings.json.
Usage: python explore.py "editorAreaFocus" "focusedView != ''"
"""

import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import CLAUDE_VIEW, CODEX_VIEW, VSCode, launch

PROBE_COMMAND = "workbench.action.toggleStatusbarVisibility"
DEFAULT_CLAUSES = ["editorAreaFocus", "auxiliaryBarFocus", "focusedView != ''", "view =~ /claude|chatgpt/i"]


def main() -> None:
    clauses = sys.argv[1:] or DEFAULT_CLAUSES
    chords = {clause: f"ctrl+alt+shift+f{10 + i}" for i, clause in enumerate(clauses)}
    rules = [{"key": chord, "command": PROBE_COMMAND, "when": clause} for clause, chord in chords.items()]
    with sync_playwright() as playwright, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        vscode = launch(playwright, Path(tmp_dir), rules)
        try:
            explore(vscode, chords)
        finally:
            vscode.close()


def explore(vscode: VSCode, chords: dict[str, str]) -> None:
    vscode.open_file("a.py")
    report(vscode, chords, "python file focused")
    vscode.show_aux_view(CLAUDE_VIEW)
    report(vscode, chords, "claude focused, python tab active")
    vscode.show_aux_view(CODEX_VIEW)
    report(vscode, chords, "codex focused, python tab active")
    vscode.open_preview("pr_body.md")
    report(vscode, chords, "markdown preview focused")
    vscode.click_part("auxiliarybar")
    report(vscode, chords, "codex focused, preview tab active")
    vscode.show_aux_view(CLAUDE_VIEW)
    report(vscode, chords, "claude focused, preview tab active")


def report(vscode: VSCode, chords: dict[str, str], state: str) -> None:
    print(f"\n== {state} (focused_part={vscode.focused_part()})")
    for clause, chord in chords.items():
        print(f"{holds(vscode, chord)!s:5} {clause}")


def holds(vscode: VSCode, chord: str) -> bool:
    before = vscode.status_bar_visible()
    vscode.press(chord)
    fired = vscode.status_bar_visible() != before
    if fired:
        vscode.press(chord)
    return fired


if __name__ == "__main__":
    main()
