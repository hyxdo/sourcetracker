"""Conservative checks for disagreements between similar numerical statements.

This is not an entailment model. Only compare explicit, single-valued
quantities with matching units and overlapping wording; skip ranges and
inequalities. A disagreement means the citation needs review.
"""
from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal

_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety".split(),
    [*range(21), *range(30, 100, 10)],
))
_NUM = r"(?:[+-]?\d+(?:,\d{3})*(?:\.\d+)?|" + "|".join(_WORDS) + ")"
_UNIT = {
    "km": r"kilometers?|kilometres?|km",
    "m": r"meters?|metres?|m",
    "kg": r"kilograms?|kg",
    "hour": r"hours?|hrs?",
    "minute": r"minutes?|mins?",
    "day": r"(?:earth )?days?",
    "degree c": r"degrees? celsius|°\s*c",
    "percent": r"percent|%",
    "layer": r"layers?",
    "segment": r"segments?",
    "moon": r"moons?",
    "times": r"times",
}
_QUANTITY = re.compile(
    r"(?<![\w.])(?P<value>" + _NUM + r")[-\s]*(?P<unit>"
    + "|".join("(?P<u%d>%s)" % (i, pattern) for i, pattern in enumerate(_UNIT.values()))
    + r")(?!\w)", re.I,
)
_DATE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(\d{1,2}),?\s+(\d{4})\b", re.I,
)
# Comparisons require different reasoning from single exact values.
_COMPLEX = re.compile(
    r"\b(?:at least|at most|more than|less than|up to|between|from\s+\d+|over\s+\d+|under\s+\d+)\b"
    r"|\d\s*[-–—]\s*\d", re.I,
)
_STOP = set("a an the of in on at for is are was were has have had to and or from by it its approximately about roughly every".split())


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - _STOP - _WORDS.keys()


def _quantities(text: str) -> dict[str, set[Decimal]]:
    out: dict[str, set[Decimal]] = defaultdict(set)
    for match in _QUANTITY.finditer(text):
        word = match["value"].lower()
        value = Decimal(_WORDS[word]) if word in _WORDS else Decimal(word.replace(",", ""))
        unit = next(unit for i, unit in enumerate(_UNIT) if match[f"u{i}"] is not None)
        out[unit].add(value)
    return out


def numerical_disagreement(claim: str, evidence: str) -> bool:
    """Return True only for a likely conflict, not proof a claim is false."""
    a, b = _terms(claim), _terms(evidence)
    if len(a & b) < 3 or len(a & b) / max(1, min(len(a), len(b))) < 0.6:
        return False
    if _COMPLEX.search(claim) or _COMPLEX.search(evidence):
        return False
    dates_a = _DATE.findall(claim.lower())
    dates_b = _DATE.findall(evidence.lower())
    if len(dates_a) == len(dates_b) == 1:
        month_a, day_a, year_a = dates_a[0]
        month_b, day_b, year_b = dates_b[0]
        if (month_a, int(day_a)) == (month_b, int(day_b)) and year_a != year_b:
            return True
    qa, qb = _quantities(claim), _quantities(evidence)
    for unit in qa.keys() & qb.keys():
        if len(qa[unit]) != 1 or len(qb[unit]) != 1:
            continue
        x, y = next(iter(qa[unit])), next(iter(qb[unit]))
        # Rounded measurements may legitimately differ slightly.
        if abs(x - y) > max(abs(x), abs(y)) * Decimal("0.01"):
            return True
    return False
