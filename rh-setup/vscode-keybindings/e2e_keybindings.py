"""End-to-end tests of the live keybindings.json, run in an isolated VS Code instance.

It takes minutes and opens a VS Code window, so it is not collected by default. Run it after an
update of VS Code or of the Claude/Codex extensions, to check that focus_states.py still holds:
~/.venv/bin/python -m pytest rh-setup/vscode-keybindings/e2e_keybindings.py
"""

import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from harness import CLAUDE_VIEW, CODEX_VIEW, LIVE_USER_DIR, VSCode, launch

EDITOR_STATES = ["python", "preview"]
CHAT_STATES = ["claude", "codex", "claude_with_preview_tab", "codex_with_preview_tab"]


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_ctrl_tab_cycles_editor_tabs(vscode: VSCode, state: str) -> None:
    enter(vscode, state)
    tab = vscode.active_tab()
    aux_view = vscode.aux_view()
    vscode.press("ctrl+tab")
    assert vscode.active_tab() != tab
    assert vscode.aux_view() == aux_view
    vscode.press("ctrl+shift+tab")
    assert vscode.active_tab() == tab


@pytest.mark.parametrize("state", CHAT_STATES)
def test_ctrl_tab_cycles_chat_views(vscode: VSCode, state: str) -> None:
    enter(vscode, state)
    tab = vscode.active_tab()
    aux_view = vscode.aux_view()
    vscode.press("ctrl+tab")
    assert vscode.aux_view() != aux_view
    assert vscode.active_tab() == tab
    vscode.press("ctrl+shift+tab")
    assert vscode.aux_view() == aux_view


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_cmd_9_moves_focus_from_editor_to_chat(vscode: VSCode, state: str) -> None:
    enter(vscode, state)
    vscode.press("cmd+9")
    assert vscode.focused_part() == "auxiliarybar"


@pytest.mark.parametrize("state", CHAT_STATES)
def test_cmd_9_moves_focus_from_chat_to_editor(vscode: VSCode, state: str) -> None:
    enter(vscode, state)
    tab = vscode.active_tab()
    vscode.press("cmd+9")
    assert vscode.focused_part() == "editor"
    assert vscode.active_tab() == tab


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_cmd_n_opens_new_file_from_editor(vscode: VSCode, state: str) -> None:
    enter(vscode, state)
    vscode.press("cmd+n")
    assert vscode.active_tab().startswith("Untitled")


@pytest.mark.parametrize("state", CHAT_STATES)
def test_cmd_n_opens_no_file_from_chat(vscode: VSCode, state: str) -> None:
    """In the chat pane cmd+n starts a new conversation, so no untitled editor tab may appear."""
    enter(vscode, state)
    tab = vscode.active_tab()
    vscode.press("cmd+n")
    assert vscode.active_tab() == tab
    assert vscode.focused_part() == "auxiliarybar"


@pytest.fixture(scope="session")
def vscode() -> Iterator[VSCode]:
    live_before = live_profile_files()
    # Not pytest's tmp_path: its long paths break the instance's IPC socket, and it never starts.
    with sync_playwright() as playwright, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        instance = launch(playwright, Path(tmp_dir))
        yield instance
        instance.close()
    assert live_profile_files() == live_before, "the test instance modified the live profile"


def live_profile_files() -> dict[str, str]:
    return {name: (LIVE_USER_DIR / name).read_text() for name in ["settings.json", "keybindings.json"]}


def enter(vscode: VSCode, state: str) -> None:
    """Brings the window into a named focus state, and checks that the setup worked."""
    vscode.run("workbench.action.closeAllEditors")
    vscode.open_file("a.py")
    vscode.open_file("b.py")
    expected_part = STATES[state](vscode)
    assert vscode.focused_part() == expected_part, f"setup of state {state!r} failed"


def python(vscode: VSCode) -> str:
    vscode.show_aux_view(CLAUDE_VIEW)
    vscode.click_part("editor")
    return "editor"


def preview(vscode: VSCode) -> str:
    vscode.show_aux_view(CLAUDE_VIEW)
    vscode.open_preview("pr_body.md")
    return "editor"


def claude(vscode: VSCode) -> str:
    vscode.show_aux_view(CLAUDE_VIEW)
    return "auxiliarybar"


def codex(vscode: VSCode) -> str:
    vscode.show_aux_view(CODEX_VIEW)
    return "auxiliarybar"


def claude_with_preview_tab(vscode: VSCode) -> str:
    vscode.open_preview("pr_body.md")
    return claude(vscode)


def codex_with_preview_tab(vscode: VSCode) -> str:
    vscode.open_preview("pr_body.md")
    return codex(vscode)


STATES: dict[str, Callable[[VSCode], str]] = {
    "python": python,
    "preview": preview,
    "claude": claude,
    "codex": codex,
    "claude_with_preview_tab": claude_with_preview_tab,
    "codex_with_preview_tab": codex_with_preview_tab,
}
