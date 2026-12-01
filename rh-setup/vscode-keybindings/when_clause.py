"""Evaluates VS Code `when` clauses against a dict of context keys.

Covers the operators of https://code.visualstudio.com/api/references/when-clause-contexts:
`||`, `&&`, `!`, parentheses, `==`, `!=`, `=~`, `<`, `<=`, `>`, `>=`, `in` and `not in`.
A key that is missing from the context is falsy, like in VS Code.
"""

import re
from collections.abc import Callable

Context = dict[str, object]
Expr = Callable[[Context], bool]

COMPARISONS: dict[str, Callable[[object, object], bool]] = {
    "==": lambda left, right: loose_equal(left, right),
    "===": lambda left, right: loose_equal(left, right),
    "!=": lambda left, right: not loose_equal(left, right),
    "!==": lambda left, right: not loose_equal(left, right),
    "<": lambda left, right: number(left) < number(right),
    "<=": lambda left, right: number(left) <= number(right),
    ">": lambda left, right: number(left) > number(right),
    ">=": lambda left, right: number(left) >= number(right),
}
OPERATORS = ["||", "&&", "!==", "===", "!=", "==", "=~", "<=", ">=", "<", ">", "!", "(", ")"]
REGEX_LITERAL = re.compile(r"/((?:\\.|[^/\\])+)/([a-z]*)")
QUOTED = re.compile(r"'((?:\\.|[^'\\])*)'")
WORD = re.compile(r"[^\s()!=<>&|']+")
REGEX_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}


def evaluate(clause: str, context: Context) -> bool:
    """An empty clause always holds."""
    if not clause.strip():
        return True
    return parse(clause)(context)


def parse(clause: str) -> Expr:
    parser = Parser(tokenize(clause))
    expr = parser.or_expr()
    if parser.peek() is not None:
        raise ValueError(f"unexpected token {parser.peek()!r} in when clause: {clause}")
    return expr


class Parser:
    def __init__(self, tokens: list[tuple[str, object]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def or_expr(self) -> Expr:
        terms = [self.and_expr()]
        while self.accept("||"):
            terms.append(self.and_expr())
        return lambda context: any(term(context) for term in terms)

    def and_expr(self) -> Expr:
        terms = [self.unary()]
        while self.accept("&&"):
            terms.append(self.unary())
        return lambda context: all(term(context) for term in terms)

    def unary(self) -> Expr:
        if self.accept("!"):
            inner = self.unary()
            return lambda context: not inner(context)
        if self.accept("("):
            inner = self.or_expr()
            self.expect(")")
            return inner
        return self.comparison()

    def comparison(self) -> Expr:
        key = self.value()
        op = self.peek()
        if op is None or op[0] != "op" or op[1] in ("&&", "||", ")"):
            return self.key_or_membership(key)
        self.pos += 1
        if op[1] == "=~":
            pattern = self.next("regex")
            return lambda context: isinstance(context.get(key), str) and bool(pattern.search(context[key]))
        right = literal(self.value())
        compare = COMPARISONS[op[1]]
        return lambda context: compare(context.get(key), right)

    def key_or_membership(self, key: str) -> Expr:
        negated = self.accept_word("not")
        if not self.accept_word("in"):
            return lambda context: bool(context.get(key))
        container = self.value()
        return lambda context: (context.get(key) in (context.get(container) or [])) != negated

    def value(self) -> str:
        kind, value = self.tokens[self.pos]
        if kind not in ("word", "string"):
            raise ValueError(f"expected a key or value, got {value!r}")
        self.pos += 1
        return value

    def next(self, kind: str) -> object:
        actual, value = self.tokens[self.pos]
        if actual != kind:
            raise ValueError(f"expected a {kind}, got {value!r}")
        self.pos += 1
        return value

    def peek(self) -> tuple[str, object] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def accept(self, op: str) -> bool:
        return self.accept_token(("op", op))

    def accept_word(self, word: str) -> bool:
        return self.accept_token(("word", word))

    def accept_token(self, token: tuple[str, str]) -> bool:
        if self.peek() != token:
            return False
        self.pos += 1
        return True

    def expect(self, op: str) -> None:
        if not self.accept(op):
            raise ValueError(f"expected {op!r}, got {self.peek()!r}")


def tokenize(clause: str) -> list[tuple[str, object]]:
    tokens: list[tuple[str, object]] = []
    pos = 0
    while pos < len(clause):
        if clause[pos].isspace():
            pos += 1
            continue
        after_match_operator = bool(tokens) and tokens[-1] == ("op", "=~")
        token, pos = next_token(clause, pos, after_match_operator)
        tokens.append(token)
    return tokens


def next_token(clause: str, pos: int, after_match_operator: bool) -> tuple[tuple[str, object], int]:
    regex = REGEX_LITERAL.match(clause, pos) if after_match_operator else None
    if regex:
        return ("regex", compile_regex(regex.group(1), regex.group(2))), regex.end()
    op = next((op for op in OPERATORS if clause.startswith(op, pos)), None)
    if op:
        return ("op", op), pos + len(op)
    quoted = QUOTED.match(clause, pos)
    if quoted:
        return ("string", quoted.group(1)), quoted.end()
    word = WORD.match(clause, pos)
    if not word:
        raise ValueError(f"cannot parse when clause at position {pos}: {clause}")
    return ("word", word.group()), word.end()


def compile_regex(pattern: str, flags: str) -> re.Pattern:
    combined = re.NOFLAG
    for flag in flags:
        combined |= REGEX_FLAGS.get(flag, re.NOFLAG)
    return re.compile(pattern, combined)


def literal(value: str) -> object:
    return {"true": True, "false": False}.get(value, value)


def loose_equal(left: object, right: object) -> bool:
    """JavaScript `==` for the types that context keys have: 1 == '1', but true != 'true'."""
    if left is None or isinstance(left, bool) or isinstance(right, bool):
        return left is right if isinstance(right, bool) else left == right
    return str(left) == str(right)


def number(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
