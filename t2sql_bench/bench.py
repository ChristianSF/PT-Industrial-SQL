"""Benchmark registry and gold verification."""
from __future__ import annotations

from typing import Dict, List

import duckdb

from .datasets import DATASETS, Dataset
from .evaluate import results_match
from .questions_pdm_wise import PDM_QUESTIONS, POOL_PDM, POOL_WISE, WISE_QUESTIONS

try:
    from .questions_os import OS_QUESTIONS, POOL_OS
except ImportError:  # OS questions require the Kaggle CSV to be verified
    OS_QUESTIONS, POOL_OS = [], []

QUESTIONS: Dict[str, List[dict]] = {"os": OS_QUESTIONS, "pdm": PDM_QUESTIONS, "wise": WISE_QUESTIONS}
POOLS: Dict[str, List[dict]] = {"os": POOL_OS, "pdm": POOL_PDM, "wise": POOL_WISE}


def augmented_copy(ds: Dataset, paths: Dict[str, str], lang: str, probe: List[str]) -> duckdb.DuckDBPyConnection:
    con = ds.build(paths, lang)
    for stmt in probe:
        con.execute(ds.sql(stmt, lang))
    return con


def verify(ds_name: str, paths: Dict[str, str], verbose: bool = True) -> List[str]:
    """Check every gold query in both schema languages.  Returns a list of problems."""
    ds = DATASETS[ds_name]
    qs = QUESTIONS[ds_name]
    problems: List[str] = []
    cons = {lang: ds.build(paths, lang) for lang in ("pt", "en")}

    ids = [q["id"] for q in qs]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")
    pool_q = {p["q"].strip().lower() for p in POOLS[ds_name]}
    for q in qs:
        if q["q"].strip().lower() in pool_q:
            problems.append(f"{q['id']}: question also in few-shot pool")

    for q in qs:
        res = {}
        for lang, con in cons.items():
            try:
                res[lang] = con.execute(ds.sql(q["gold"], lang)).fetchall()
            except Exception as e:  # noqa: BLE001
                problems.append(f"{q['id']} [{lang}] gold fails: {e}")
        if len(res) < 2:
            continue
        inv = ds.to_other.inverse().values if ds.canonical_lang == "pt" else ds.to_other.values
        en_back = [tuple(inv.get(c, c) if isinstance(c, str) else c for c in row) for row in res["en"]] \
            if ds.canonical_lang == "pt" else res["en"]
        pt_cmp = res["pt"] if ds.canonical_lang == "pt" else \
            [tuple(ds.to_other.inverse().values.get(c, c) if isinstance(c, str) else c for c in row) for row in res["pt"]]
        if not results_match(pt_cmp, en_back):
            problems.append(f"{q['id']}: PT and EN schema give different results")
        r = res[ds.canonical_lang]
        empty = (len(r) == 0) or (len(r) == 1 and len(r[0]) == 1 and r[0][0] in (0, None))
        if q["cat"] == "empty":
            if not empty:
                problems.append(f"{q['id']}: expected empty/zero result, got {r[:3]}")
            if not q.get("probe"):
                problems.append(f"{q['id']}: empty question without probe rows")
            else:
                for lang in ("pt", "en"):
                    aug = augmented_copy(ds, paths, lang, q["probe"])
                    ra = aug.execute(ds.sql(q["gold"], lang)).fetchall()
                    if results_match(ra, r):
                        problems.append(f"{q['id']} [{lang}]: probe rows do not change the gold answer")
        elif empty:
            problems.append(f"{q['id']}: gold returns empty/zero ({r})")
        if q["cat"] == "top_k" or " limit " in q["gold"].lower():
            tie = _tie_at_limit(cons[ds.canonical_lang], q["gold"])
            if tie:
                problems.append(f"{q['id']}: tie at LIMIT boundary ({tie})")
        if verbose:
            shown = r if len(r) <= 4 else r[:3] + [f"... ({len(r)} rows)"]
            print(f"{q['id']:8s} [{q['cat']:15s}] {shown}")

    for p in POOLS[ds_name]:
        for lang, con in cons.items():
            try:
                con.execute(ds.sql(p["sql"], lang)).fetchall()
            except Exception as e:  # noqa: BLE001
                problems.append(f"pool example fails [{lang}]: {p['q']} -> {e}")
    return problems


def _tie_at_limit(con, sql: str) -> str:
    """If the query has ORDER BY ... LIMIT k, check that row k and k+1 differ in the sort key."""
    import re
    m = re.search(r"order by\s+(.+?)\s+(desc|asc)?\s*limit\s+(\d+)\s*$", sql, flags=re.I | re.S)
    if not m:
        return ""
    key, k = m.group(1).strip(), int(m.group(3))
    base = re.sub(r"\s+limit\s+\d+\s*$", "", sql, flags=re.I)
    try:
        cur = con.execute(base + f" LIMIT {k + 1}")
        cols = [d[0].lower() for d in cur.description]
        rows = cur.fetchall()
        if key.lower() in cols:                       # ORDER BY <alias>
            idx = cols.index(key.lower())
            vals = [r[idx] for r in rows]
        else:                                         # ORDER BY <expression>
            sel = re.sub(r"^\s*select\s+", f"SELECT ({key}) AS __k, ", base, count=1, flags=re.I)
            vals = [r[0] for r in con.execute(sel + f" LIMIT {k + 1}").fetchall()]
    except Exception as e:  # noqa: BLE001
        return f"could not check: {e}"
    if len(vals) > k and vals[k - 1] == vals[k]:
        return f"key {vals[k - 1]} repeated"
    return ""
