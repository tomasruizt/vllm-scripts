"""Context keys of VS Code per focus state. They are the ground truth of the fast tests.

Recorded with explore.py and e2e_keybindings.py on VS Code 1.148.0, Claude Code 2.1.333 and
Codex 26.1120. Record them again after an update of VS Code or of these extensions.

While a webview has the focus, `editorFocus`, `auxiliaryBarFocus` and `focusedView` are all
unset, both in the Claude/Codex pane and in a markdown preview. Only `editorAreaFocus` tells
the two apart.
"""

CLAUDE_VIEW = "workbench.view.extension.claude-sidebar-secondary"
CODEX_VIEW = "workbench.view.extension.codexSecondaryViewContainer"

EDITOR_STATES = ["python", "preview"]
CLAUDE_STATES = ["claude", "claude_with_preview_tab"]
CODEX_STATES = ["codex", "codex_with_preview_tab"]
CHAT_STATES = CLAUDE_STATES + CODEX_STATES

Context = dict[str, object]

WINDOW: Context = {
    "auxiliaryBarVisible": True,
    "auxiliaryBarFocus": False,
    "focusedView": "",
    "sideBarFocus": False,
    "panelFocus": False,
    "inQuickOpen": False,
    "activeWebviewPanelId": "",
    "config.claudeCode.enableNewConversationShortcut": True,
}
CLAUDE_SHOWN: Context = {"activeAuxiliary": CLAUDE_VIEW, "claude-vscode.sideBarActive": True}
CODEX_SHOWN: Context = {"activeAuxiliary": CODEX_VIEW, "claude-vscode.sideBarActive": False}
TEXT_EDITOR_FOCUSED: Context = {"editorAreaFocus": True, "editorFocus": True, "textInputFocus": True}
PREVIEW_TAB_ACTIVE: Context = {"activeWebviewPanelId": "markdown.preview"}
PREVIEW_FOCUSED: Context = {"editorAreaFocus": True, "editorFocus": False, **PREVIEW_TAB_ACTIVE}
CHAT_FOCUSED: Context = {"editorAreaFocus": False, "editorFocus": False}

STATES: dict[str, Context] = {
    "python": {**WINDOW, **CLAUDE_SHOWN, **TEXT_EDITOR_FOCUSED},
    "preview": {**WINDOW, **CLAUDE_SHOWN, **PREVIEW_FOCUSED},
    "claude": {**WINDOW, **CLAUDE_SHOWN, **CHAT_FOCUSED},
    "codex": {**WINDOW, **CODEX_SHOWN, **CHAT_FOCUSED},
    "claude_with_preview_tab": {**WINDOW, **CLAUDE_SHOWN, **CHAT_FOCUSED, **PREVIEW_TAB_ACTIVE},
    "codex_with_preview_tab": {**WINDOW, **CODEX_SHOWN, **CHAT_FOCUSED, **PREVIEW_TAB_ACTIVE},
}
