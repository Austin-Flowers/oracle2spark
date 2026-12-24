"""Do two result sets say the same thing? Strict about values, relaxed about how an engine happens to type them."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

# Oracle computes with 38 digits. Spark stops decimal division at about six places and falls back to doubles elsewhere.
# One second is 0.0000116 of a day, so an answer that is a second off still counts as different.
ABSOLUTE = Decimal("0.000002")
RELATIVE = Decimal("0.000000001")


def plain(v: Any) -> Any:
    """One spelling per value: numbers as decimals, dates as timestamps, '' left alone.

    An empty string is not turned into a null. Oracle never returns one, so a translation that does has a real bug.
    """
    if isinstance(v, bool):
        return Decimal(int(v))
    if isinstance(v, int | float | Decimal):
        d = Decimal(str(v))
        return d if d.is_finite() else str(d)
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    if isinstance(v, timedelta):
        return ("interval", v.total_seconds())
    return v


def is_ordered(sql: str) -> bool:
    """Does the outermost query promise an order? WITH TIES doesn't: tied rows come in any order."""
    depth, out = 0, []
    for ch in " ".join(sql.lower().split()):
        depth += ch == "("
        if depth == 0:
            out.append(ch)
        depth -= ch == ")"
    return " order by " in "".join(out) and "with ties" not in "".join(out)


def _key(row: tuple) -> tuple:
    return tuple((v is None, type(v).__name__, float(v) if isinstance(v, Decimal) else str(v)) for v in row)


def _equal(x: Any, y: Any) -> bool:
    if isinstance(x, Decimal) and isinstance(y, Decimal):
        return abs(x - y) <= max(ABSOLUTE, RELATIVE * max(abs(x), abs(y)))
    return type(x) is type(y) and x == y


def _equal_rows(a: tuple, b: tuple) -> bool:
    return len(a) == len(b) and all(map(_equal, a, b))


def _unmatched(a: list[tuple], b: list[tuple]) -> tuple[list[tuple], list[tuple]]:
    """The rows of each side that have no partner on the other."""
    a, b = sorted(a, key=_key), sorted(b, key=_key)
    if len(a) == len(b) and all(map(_equal_rows, a, b)):
        return [], []
    extra = []
    for r in b:  # slower, but not fooled by near-equal numbers that sort differently on each side
        i = next((i for i, x in enumerate(a) if _equal_rows(x, r)), None)
        if i is None:
            extra.append(r)
        else:
            a.pop(i)
    return a, extra


def _rows(rs: list[tuple]) -> list[tuple]:
    return [tuple(map(plain, r)) for r in rs]


def same(expected: list[tuple], got: list[tuple], ordered: bool) -> bool:
    """Equal as lists when the query asks for an order, as bags of rows when it doesn't. Column names don't matter."""
    a, b = _rows(expected), _rows(got)
    if len(a) != len(b):
        return False
    return all(map(_equal_rows, a, b)) if ordered else _unmatched(a, b) == ([], [])


def difference(expected: list[tuple], got: list[tuple], ordered: bool, show: int = 3) -> str:
    """What differs, briefly, for a person or a model to act on. Empty when nothing does."""
    if same(expected, got, ordered):
        return ""
    if expected and got and len(expected[0]) != len(got[0]):
        return f"expected {len(expected[0])} columns, got {len(got[0])}"
    a, b = _rows(expected), _rows(got)
    missing, extra = _unmatched(a, b)
    if ordered and not missing and not extra:
        i = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if not _equal_rows(x, y))
        return f"same rows, wrong order: row {i + 1} should be {_show(a[i])}, is {_show(b[i])}"
    parts = [f"expected {len(a)} rows, got {len(b)}"]
    if missing:
        parts.append("missing: " + "; ".join(map(_show, missing[:show])))
    if extra:
        parts.append("unexpected: " + "; ".join(map(_show, extra[:show])))
    return ". ".join(parts)


def _show(row: tuple) -> str:
    return (
        "("
        + ", ".join(
            "NULL"
            if v is None
            else format(v, "f")
            if isinstance(v, Decimal)
            else str(v)
            if isinstance(v, datetime)
            else repr(v)
            for v in row
        )
        + ")"
    )
