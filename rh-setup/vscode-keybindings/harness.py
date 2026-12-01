"""Drives an isolated VS Code instance that uses the live user keybindings.

The instance gets its own blank user-data-dir with a copy of the live keybindings and settings,
so it never touches the windows or the profile the user is working in. Keys are sent over the Chrome DevTools
Protocol, and the results are read from the workbench DOM.
"""

import json
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from playwright.sync_api import Browser, Page, Playwright

APP = Path("/Applications/Visual Studio Code.app/Contents")
LIVE_USER_DIR = Path.home() / "Library/Application Support/Code/User"
EXTENSIONS_DIR = Path.home() / ".vscode/extensions"
CLAUDE_VIEW = "workbench.view.extension.claude-sidebar-secondary"
CODEX_VIEW = "workbench.view.extension.codexSecondaryViewContainer"

# Setup commands get their own chords, because the user rebinds the defaults (e.g. the palette).
SETUP_CHORDS: dict[str, str] = {
    "markdown.showPreview": "ctrl+alt+shift+f1",
    CLAUDE_VIEW: "ctrl+alt+shift+f2",
    CODEX_VIEW: "ctrl+alt+shift+f3",
    "workbench.action.closeAllEditors": "ctrl+alt+shift+f4",
}
WORKSPACE_FILES: dict[str, str] = {
    "a.py": "a = 1\n",
    "b.py": "b = 2\n",
    "pr_body.md": "# Title\n\nSome text.\n",
}
FILE_CHORDS: dict[str, str] = {name: f"ctrl+alt+shift+f{5 + i}" for i, name in enumerate(WORKSPACE_FILES)}
# Chromium pauses rendering and timers of hidden windows by default.
NO_THROTTLING_FLAGS = ["--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"]
NO_THROTTLING_FLAGS += ["--disable-background-timer-throttling"]


@dataclass
class VSCode:
    page: Page
    user_data_dir: Path
    workspace: Path

    def press(self, chord: str) -> None:
        """Presses a chord written like in keybindings.json, e.g. 'ctrl+shift+tab'."""
        self.page.keyboard.press(to_playwright_chord(chord))
        self.page.wait_for_timeout(400)

    def run(self, command: str) -> None:
        self.press(SETUP_CHORDS[command])

    def open_file(self, name: str) -> None:
        # Quick open instead of the `code` CLI, because the CLI brings the window to the front.
        self.press(FILE_CHORDS[name])
        self.page.wait_for_timeout(600)
        self.press("enter")
        self.wait_for_tab(lambda tab: tab == name)
        self.page.wait_for_timeout(300)

    def open_preview(self, name: str) -> None:
        self.open_file(name)
        self.run("markdown.showPreview")
        self.wait_for_tab(lambda tab: tab.startswith("Preview"))
        self.click_part("editor")

    def wait_for_tab(self, is_expected: Callable[[str], bool], timeout_s: float = 10) -> None:
        deadline = time.monotonic() + timeout_s
        while not is_expected(self.active_tab()):
            if time.monotonic() > deadline:
                raise TimeoutError(f"unexpected active tab {self.active_tab()!r}")
            self.page.wait_for_timeout(100)

    def show_aux_view(self, command: str) -> None:
        self.click_part("editor")  # the command hides the view if it already has the focus
        self.run(command)
        self.page.wait_for_timeout(1500)
        self.click_part("auxiliarybar")

    def click_part(self, part: str) -> None:
        """Clicks the middle of a workbench part, which also focuses a webview that covers it."""
        box = self.page.evaluate(PART_BOX_JS, part)
        self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.page.wait_for_timeout(400)

    def focused_part(self) -> str:
        return self.page.evaluate(FOCUSED_PART_JS)

    def active_tab(self) -> str:
        return self.page.evaluate(ACTIVE_TAB_JS)

    def aux_view(self) -> str:
        return self.page.evaluate(AUX_VIEW_JS)

    def status_bar_visible(self) -> bool:
        return self.page.evaluate(STATUS_BAR_VISIBLE_JS)

    def close(self) -> None:
        pattern = f"--user-data-dir={self.user_data_dir}"
        subprocess.run(["pkill", "-f", "--", pattern], check=False)
        deadline = time.monotonic() + 10
        while subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True).returncode == 0:
            if time.monotonic() > deadline:
                subprocess.run(["pkill", "-9", "-f", "--", pattern], check=False)
                break
            time.sleep(0.2)


def launch(playwright: Playwright, tmp_dir: Path, extra_rules: list[dict] | None = None) -> VSCode:
    workspace = make_workspace(tmp_dir / "workspace")
    rules = setup_rules(workspace) + (extra_rules or [])
    user_data_dir = make_user_data_dir(tmp_dir / "user-data", rules)
    port = free_port()
    flags = [f"--remote-debugging-port={port}", "--new-window", "--skip-welcome", "--skip-release-notes"]
    flags += ["--disable-workspace-trust", "--disable-updates", *NO_THROTTLING_FLAGS]
    # `open -g -j` starts the instance in the background and hidden, so it never covers the user's windows.
    open_app = ["open", "-g", "-j", "-n", "-a", str(APP.parent), "--args"]
    subprocess.run([*open_app, *profile_flags(user_data_dir), *flags, str(workspace)], check=True)
    browser = connect(playwright, port)
    page = workbench_page(browser)
    page.context.new_cdp_session(page).send("Emulation.setFocusEmulationEnabled", {"enabled": True})
    page.wait_for_selector(".part.editor", timeout=30_000)
    page.wait_for_timeout(5_000)  # extensions activate
    return VSCode(page, user_data_dir, workspace)


def make_user_data_dir(user_data_dir: Path, rules: list[dict]) -> Path:
    """Copies only settings and keybindings into a blank profile.

    Never copy globalStorage/state.vscdb: it holds the Settings Sync login, and a second
    instance that syncs overwrites the settings and keybindings of the live profile.
    """
    user = user_data_dir / "User"
    user.mkdir(parents=True)
    shutil.copy(LIVE_USER_DIR / "settings.json", user / "settings.json")
    live_keybindings = (LIVE_USER_DIR / "keybindings.json").read_text()
    (user / "keybindings.json").write_text(with_rules(live_keybindings, rules))
    return user_data_dir


def setup_rules(workspace: Path) -> list[dict]:
    commands = [{"key": key, "command": command} for command, key in SETUP_CHORDS.items()]
    # Quick open finds an absolute path right away, a bare file name only once the workspace is indexed.
    quick_open = "workbench.action.quickOpen"
    files = [{"key": key, "command": quick_open, "args": str(workspace / name)} for name, key in FILE_CHORDS.items()]
    return commands + files


def with_rules(keybindings: str, rules: list[dict]) -> str:
    """Appends rules to a keybindings.json text, without parsing its comments."""
    extra = ",\n".join(json.dumps(rule) for rule in rules)
    body = keybindings.rstrip().removesuffix("]").rstrip().removesuffix(",")
    return f"{body},\n{extra}\n]\n"


def make_workspace(workspace: Path) -> Path:
    workspace.mkdir(parents=True)
    for name, text in WORKSPACE_FILES.items():
        (workspace / name).write_text(text)
    return workspace


def profile_flags(user_data_dir: Path) -> list[str]:
    return [f"--user-data-dir={user_data_dir}", f"--extensions-dir={EXTENSIONS_DIR}"]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def connect(playwright: Playwright, port: int, timeout_s: float = 30) -> Browser:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def workbench_page(browser: Browser, timeout_s: float = 30) -> Page:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        pages = [page for context in browser.contexts for page in context.pages]
        workbenches = [page for page in pages if "workbench" in page.url]
        if workbenches:
            return workbenches[0]
        time.sleep(0.5)
    raise TimeoutError("no workbench window found")


def to_playwright_chord(chord: str) -> str:
    names = {"ctrl": "Control", "cmd": "Meta", "shift": "Shift", "alt": "Alt", "tab": "Tab", "enter": "Enter"}
    keys = [names.get(key, key.upper() if key.startswith("f") else key) for key in chord.split("+")]
    return "+".join(keys)


PARTS_JS = "({editor: '.part.editor', auxiliarybar: '.part.auxiliarybar', sidebar: '.part.sidebar', panel: '.part.panel'})"

PART_BOX_JS = f"(part) => {{ const r = document.querySelector({PARTS_JS}[part]).getBoundingClientRect(); return {{x: r.x, y: r.y, width: r.width, height: r.height}}; }}"

STATUS_BAR_VISIBLE_JS = "(document.querySelector('.part.statusbar')?.getBoundingClientRect().height ?? 0) > 0"

# Webviews are overlays outside of their part's DOM, so fall back to where the focused element is.
FOCUSED_PART_JS = f"""(() => {{
  const el = document.activeElement;
  const parts = Object.entries({PARTS_JS}).map(([name, sel]) => [name, document.querySelector(sel)]).filter(([, p]) => p);
  for (const [name, part] of parts) if (part.contains(el)) return name;
  const r = el.getBoundingClientRect();
  const cx = r.x + r.width / 2;
  const cy = r.y + r.height / 2;
  for (const [name, part] of parts) {{
    const p = part.getBoundingClientRect();
    if (p.width > 0 && cx >= p.left && cx <= p.right && cy >= p.top && cy <= p.bottom) return name;
  }}
  return 'other:' + el.tagName + '.' + el.className;
}})()"""

ACTIVE_TAB_JS = "(document.querySelector('.part.editor .editor-group-container.active .tab.active .label-name')?.textContent ?? '')"

AUX_VIEW_JS = "(document.querySelector('.part.auxiliarybar .composite.title .title-label')?.textContent ?? document.querySelector('.part.auxiliarybar .action-item.checked .action-label')?.getAttribute('aria-label') ?? '')"
