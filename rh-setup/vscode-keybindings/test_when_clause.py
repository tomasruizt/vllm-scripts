import pytest

from resolver import load_user_rules
from when_clause import evaluate, parse

CONTEXT = {"a": True, "b": False, "view": "chat.main", "index": 1, "empty": "", "list": ["x", "y"], "item": "x"}

CASES: list[tuple[str, bool]] = [
    ("", True),
    ("a", True),
    ("b", False),
    ("missing", False),
    ("!missing", True),
    ("empty", False),
    ("a && b", False),
    ("a || b", True),
    ("b || a && !b", True),
    ("!(a || b)", False),
    ("a && !(b || missing)", True),
    ("view == 'chat.main'", True),
    ("view == chat.main", True),
    ("view != 'other'", True),
    ("missing == 'x'", False),
    ("missing != 'x'", True),
    ("a == true", True),
    ("b == false", True),
    ("index == 1", True),
    ("index > 0 && index <= 1", True),
    ("view =~ /^chat\\./", True),
    ("view =~ /CHAT|other/i", True),
    ("view =~ /CHAT/", False),
    ("missing =~ /x/", False),
    ("item in list", True),
    ("item not in list", False),
    ("a && view == 'chat.main' || b", True),
]


@pytest.mark.parametrize(("clause", "expected"), CASES)
def test_evaluate(clause: str, expected: bool) -> None:
    assert evaluate(clause, CONTEXT) is expected


def test_all_live_when_clauses_parse() -> None:
    clauses = [rule["when"] for rule in load_user_rules() if "when" in rule]
    assert clauses
    for clause in clauses:
        parse(clause)
