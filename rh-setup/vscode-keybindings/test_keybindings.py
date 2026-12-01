"""Fast tests of the live keybindings.json. They never start VS Code.

Each test resolves a key to a command against the context keys recorded per focus state
in focus_states.py. Run with: ~/.venv/bin/python -m pytest rh-setup/vscode-keybindings
"""

import pytest

from focus_states import CHAT_STATES, CLAUDE_STATES, CODEX_STATES, EDITOR_STATES, STATES
from resolver import load_user_rules, resolve

# Default bindings of the tested keys. User rules win over them.
DEFAULTS: dict[str, str] = {"cmd+n": "workbench.action.files.newUntitledFile"}
RULES = load_user_rules()


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_ctrl_tab_cycles_editor_tabs(state: str) -> None:
    assert command("ctrl+tab", state) == "workbench.action.nextEditor"
    assert command("ctrl+shift+tab", state) == "workbench.action.previousEditor"


@pytest.mark.parametrize("state", CHAT_STATES)
def test_ctrl_tab_cycles_chat_views(state: str) -> None:
    assert command("ctrl+tab", state) == "workbench.action.nextAuxiliaryBarView"
    assert command("ctrl+shift+tab", state) == "workbench.action.previousAuxiliaryBarView"


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_cmd_9_moves_focus_from_editor_to_chat(state: str) -> None:
    assert command("cmd+9", state) == "workbench.action.focusAuxiliaryBar"


@pytest.mark.parametrize("state", CHAT_STATES)
def test_cmd_9_moves_focus_from_chat_to_editor(state: str) -> None:
    assert command("cmd+9", state) == "workbench.action.focusActiveEditorGroup"


@pytest.mark.parametrize("state", EDITOR_STATES)
def test_cmd_n_opens_new_file_from_editor(state: str) -> None:
    assert command("cmd+n", state) == "workbench.action.files.newUntitledFile"


@pytest.mark.parametrize("state", CLAUDE_STATES)
def test_cmd_n_starts_new_claude_conversation(state: str) -> None:
    assert command("cmd+n", state) == "claude-vscode.newConversation"


@pytest.mark.parametrize("state", CODEX_STATES)
def test_cmd_n_starts_new_codex_chat(state: str) -> None:
    assert command("cmd+n", state) == "chatgpt.newChat"


def command(key: str, state: str) -> str | None:
    return resolve(RULES, key, STATES[state], DEFAULTS)
