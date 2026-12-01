"""Resolves a key to a command like VS Code does, from keybindings.json and a set of context keys."""

import json
import re
from pathlib import Path

from when_clause import Context, evaluate

TRAILING_COMMA = re.compile(r",\s*[\]}]")
LIVE_KEYBINDINGS = Path.home() / "Library/Application Support/Code/User/keybindings.json"


def resolve(rules: list[dict], key: str, context: Context, defaults: dict[str, str]) -> str | None:
    """Returns the command of the last matching user rule, else the default binding of the key."""
    for_key = [rule for rule in rules if rule["key"] == key]
    matching = [rule for rule in for_key if not is_removal(rule) and evaluate(rule.get("when", ""), context)]
    if matching:
        return command_name(matching[-1])
    removed = {rule["command"].removeprefix("-") for rule in for_key if is_removal(rule)}
    default = defaults.get(key)
    return None if default in removed else default


def is_removal(rule: dict) -> bool:
    return rule["command"].startswith("-")


def command_name(rule: dict) -> str:
    """Unwraps `runCommands` rules that run a single command."""
    if rule["command"] != "runCommands":
        return rule["command"]
    return ",".join(rule["args"]["commands"])


def load_user_rules(path: Path = LIVE_KEYBINDINGS) -> list[dict]:
    return json.loads(strip_jsonc(path.read_text()))


def strip_jsonc(text: str) -> str:
    """Removes `//` comments and trailing commas, which keybindings.json allows and JSON does not."""
    out: list[str] = []
    in_string = False
    i = 0
    while i < len(text):
        char = text[i]
        if in_string:
            out.append(text[i : i + 2] if char == "\\" else char)
            i += 2 if char == "\\" else 1
            in_string = char != '"'
        elif text.startswith("//", i):
            i = text.find("\n", i) if "\n" in text[i:] else len(text)
        elif char == "," and TRAILING_COMMA.match(text, i):
            i += 1
        else:
            out.append(char)
            in_string = char == '"'
            i += 1
    return "".join(out)
