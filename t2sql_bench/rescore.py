"""Offline re-scoring of a results CSV.

Every generated SQL is stored in the CSV, so the metric can be recomputed
without calling any model.  For each row this module re-executes the final
SQL (and the first attempt) and adds:

* ``ex_strict_check`` — strict EX recomputed here; must equal the ``ex``
  written during the run (sanity check of the re-execution);
* ``ex_relaxed`` / ``ex_first_relaxed`` — relaxed EX (see
  ``evaluate.results_match_relaxed``) against the gold query OR one of the
  documented alternative golds below.

Alternative golds (fixed after a post-hoc audit of the most-failed questions,
reported in the paper):

* month answers: ``DATE_TRUNC('month', x)`` and ``STRFTIME(x, '%Y-%m')`` denote
  the same month;
* WISE "how many readings": every ``reading_id`` has one row per axis
  (X, Y, Z), and the schema documentation given to the models says so.
  Counting rows (``COUNT(*)``) and counting readings
  (``COUNT(DISTINCT reading_id)``) are both defensible readings of "leituras".
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import pandas as pd

from .bench import QUESTIONS, augmented_copy
from .datasets import DATASETS
from .evaluate import results_match, results_match_relaxed
from .pipeline import execute

WISE_READING_COUNT = {"wise_02", "wise_04", "wise_05", "wise_08", "wise_10", "wise_14", "wise_25", "wise_27"}
_MONTH = re.compile(r"date_trunc\('month',\s*([^)]+)\)", re.I)


def alternatives(ds_name: str, q: dict) -> List[str]:
    """Alternative gold queries (canonical-language SQL) accepted by relaxed EX."""
    g, alts = q["gold"], []
    if _MONTH.search(g):
        alts.append(_MONTH.sub(lambda m: f"strftime({m.group(1).strip()}, '%Y-%m')", g))
    if ds_name == "wise" and q["id"] in WISE_READING_COUNT:
        alts.append(g.replace("COUNT(*)", "COUNT(DISTINCT reading_id)"))
    return alts


class Rescorer:
    def __init__(self, paths: Dict[str, str]):
        self.paths = paths
        self.q = {(d, q["id"]): q for d, qs in QUESTIONS.items() for q in qs}
        self._con, self._aug, self._gold, self._exec = {}, {}, {}, {}

    def con(self, d, lang, qid=None):
        if qid is None:
            if (d, lang) not in self._con:
                self._con[(d, lang)] = DATASETS[d].build(self.paths, lang)
            return self._con[(d, lang)]
        k = (d, lang, qid)
        if k not in self._aug:
            self._aug[k] = augmented_copy(DATASETS[d], self.paths, lang, self.q[(d, qid)]["probe"])
        return self._aug[k]

    def golds(self, d, lang, qid, aug: bool) -> List[list]:
        """[gold result, alt results...] on the original or augmented database."""
        k = (d, lang, qid, aug)
        if k not in self._gold:
            q, ds = self.q[(d, qid)], DATASETS[d]
            con = self.con(d, lang, qid if aug else None)
            out = [con.execute(ds.sql(q["gold"], lang)).fetchall()]
            for a in alternatives(d, q):
                out.append(con.execute(ds.sql(a, lang)).fetchall())
            self._gold[k] = out
        return self._gold[k]

    def run_sql(self, d, lang, sql, qid=None) -> Optional[list]:
        k = (d, lang, qid, sql)
        if k not in self._exec:
            rows, err = execute(self.con(d, lang, qid), sql)
            self._exec[k] = None if err else rows
        return self._exec[k]

    def score(self, d, lang, qid, sql) -> tuple:
        """(strict, relaxed) correctness of one SQL string."""
        if not isinstance(sql, str) or not sql.strip():
            return False, False
        rows = self.run_sql(d, lang, sql)
        if rows is None:
            return False, False
        g = self.golds(d, lang, qid, False)
        strict = results_match(rows, g[0])
        relaxed = any(results_match_relaxed(rows, x) for x in g)
        if self.q[(d, qid)]["cat"] == "empty":
            arows = self.run_sql(d, lang, sql, qid)
            ga = self.golds(d, lang, qid, True)
            strict = strict and arows is not None and results_match(arows, ga[0])
            # an alternative must hold on BOTH databases, like the gold itself
            relaxed = arows is not None and any(
                results_match_relaxed(rows, g[i]) and results_match_relaxed(arows, ga[i]) for i in range(len(g)))
        return strict, relaxed

    def rescore(self, df: pd.DataFrame, log_every: int = 2000) -> pd.DataFrame:
        df = df.copy()
        strict, relaxed, first_rel = [], [], []
        for i, r in enumerate(df.itertuples(index=False), 1):
            valid = int(r.valid) == 1
            s, x = self.score(r.dataset, r.lang, r.qid, r.pred_sql) if valid else (False, False)
            try:
                first_ok = not json.loads(r.attempts_json)[0].get("error")
            except Exception:  # noqa: BLE001
                first_ok = False
            fx = self.score(r.dataset, r.lang, r.qid, r.first_sql)[1] if first_ok else False
            strict.append(int(s)); relaxed.append(int(x)); first_rel.append(int(fx))
            if log_every and i % log_every == 0:
                print(f"  {i}/{len(df)}")
        df["ex_strict_check"], df["ex_relaxed"], df["ex_first_relaxed"] = strict, relaxed, first_rel
        return df


def relaxed_view(df: pd.DataFrame) -> pd.DataFrame:
    """Copy where the analysis columns ``ex``/``ex_first`` hold relaxed EX."""
    out = df.copy()
    out["ex_strict"], out["ex_first_strict"] = out["ex"], out["ex_first"]
    out["ex"], out["ex_first"] = out["ex_relaxed"], out["ex_first_relaxed"]
    return out
