"""Correctness metrics.

EX  (execution accuracy) — the predicted and gold result sets are equal as
    multisets of rows, ignoring row order and column order.  Integers must
    match exactly; floats match with a small tolerance so that ROUND(x, 2)
    is accepted.  Extra or missing columns count as a mismatch.

EX on empty-result questions — test-suite style: the comparison is done on
    the original database AND on an augmented copy where `probe` rows make
    the gold answer non-empty.  A prediction that returns "nothing" for the
    wrong reason fails on the augmented copy.

PCM — partial clause match, kept from the original paper for continuity.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from itertools import combinations
from typing import Any, List, Optional, Sequence, Tuple

import sqlparse

FLOAT_ABS_TOL = 0.006
FLOAT_REL_TOL = 1e-3


def _norm_cell(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if v.is_integer() and abs(v) < 1e15:
            return int(v)
        return v
    try:  # decimal.Decimal, numpy scalars
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        pass
    return str(v).strip().lower()


def _cells_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL)
        return False
    return a == b


_MIDNIGHT = re.compile(r"^(\d{4}-\d{2}-\d{2})[ t]00:00:00(?:\.0+)?$")


def _norm_cell_relaxed(v: Any) -> Any:
    """As _norm_cell, but a timestamp at midnight equals the corresponding DATE
    (DATE_TRUNC('day', ts) and CAST(ts AS DATE) give the same answer)."""
    n = _norm_cell(v)
    if isinstance(n, str):
        m = _MIDNIGHT.match(n)
        if m:
            return m.group(1)
    return n


def _row_key(row: Sequence[Any], norm=_norm_cell) -> Tuple:
    # order-insensitive within the row (column order is not meaningful)
    return tuple(sorted((norm(c) for c in row), key=lambda x: (str(type(x)), str(x))))


def results_match(pred: Optional[List[Sequence[Any]]], gold: List[Sequence[Any]], norm=_norm_cell) -> bool:
    if pred is None:
        return False
    if len(pred) != len(gold):
        return False
    if len(gold) == 0:
        return True
    if len(pred[0]) != len(gold[0]):
        return False
    p = sorted((_row_key(r, norm) for r in pred), key=str)
    g = sorted((_row_key(r, norm) for r in gold), key=str)
    if all(not any(isinstance(c, float) for c in r) for r in g):
        return Counter(p) == Counter(g)
    # tolerant comparison: greedy matching row by row
    remaining = list(g)
    for r in p:
        hit = next((i for i, gr in enumerate(remaining)
                    if len(gr) == len(r) and all(_cells_equal(a, b) for a, b in zip(r, gr))), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


MAX_EXTRA_COLS = 12


def results_match_relaxed(pred: Optional[List[Sequence[Any]]], gold: List[Sequence[Any]]) -> bool:
    """Relaxed EX (reported alongside strict EX).

    * Extra columns are allowed: the prediction is correct if SOME choice of
      len(gold columns) of its columns matches the gold result (row count must
      still be equal).  E.g. returning the top component together with its
      failure count answers "which component failed most?".  This follows the
      column-superset convention of Spider 2.0.
    * A timestamp at midnight equals the corresponding date.
    Rows, values and float tolerance are compared exactly as in strict EX."""
    if pred is None:
        return False
    if len(pred) != len(gold):
        return False
    if len(gold) == 0:
        return True
    kp, kg = len(pred[0]), len(gold[0])
    if kp < kg:
        return False
    if kp == kg:
        return results_match(pred, gold, norm=_norm_cell_relaxed)
    if kp > MAX_EXTRA_COLS:
        return False
    for cols in combinations(range(kp), kg):
        proj = [tuple(r[i] for i in cols) for r in pred]
        if results_match(proj, gold, norm=_norm_cell_relaxed):
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Partial Clause Match (as defined in the original paper)
# ─────────────────────────────────────────────────────────────────────────────
_CLAUSES = ["select", "from", "where", "group by", "order by"]


def _clause_tokens(sql: str, clause: str) -> List[str]:
    s = re.sub(r"\s+", " ", sqlparse.format(sql or "", keyword_case="lower", strip_comments=True)).strip()
    nxt = "|".join(re.escape(c) for c in _CLAUSES + ["limit", "having"] if c != clause)
    m = re.search(rf"\b{re.escape(clause)}\b(.*?)(?=\b(?:{nxt})\b|$)", s)
    return sorted(re.sub(r"[^\w]", " ", m.group(1)).split()) if m else []


def pcm(pred_sql: Optional[str], gold_sql: str) -> float:
    if not pred_sql:
        return 0.0
    score = 0
    for c in _CLAUSES:
        a, b = _clause_tokens(pred_sql, c), _clause_tokens(gold_sql, c)
        score += int(a == b)
    has_join = lambda s: bool(re.search(r"\bjoin\b", (s or "").lower()))
    score += int(has_join(pred_sql) == has_join(gold_sql))
    return score / 6.0
