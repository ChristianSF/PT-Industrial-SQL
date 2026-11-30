"""Experiment runner with resumable, append-only CSV logging.

One CSV row = one (model, dataset, schema language, configuration, run, question).
The full question, gold SQL, generated SQL of every attempt and all metrics
are stored, so every table and figure of the paper can be regenerated from
this file alone.  Point `out_csv` to Google Drive so nothing is lost when the
Colab runtime is recycled.
"""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

from .bench import POOLS, QUESTIONS, augmented_copy
from .datasets import DATASETS
from .evaluate import pcm, results_match
from .llm import MODELS, LLM, ModelUnavailable, load_llm
from .pipeline import CONFIGS, Knowledge, answer, build_graph, execute

FIELDS = [
    "model", "group", "dataset", "lang", "schema_variant", "config", "run", "qid", "cat",
    "question", "gold_sql", "pred_sql", "first_sql",
    "valid", "ex", "ex_first", "ex_orig", "ex_aug", "pcm",
    "first_failed", "first_error_stage", "final_error_stage", "error",
    "retries", "llm_calls", "prompt_tokens", "completion_tokens", "llm_ms", "latency_ms",
    "n_pred_rows", "n_gold_rows", "attempts_json", "timestamp",
]


def _done_keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["model"], r["dataset"], r["lang"], r["config"], r["run"], r["qid"]) for r in csv.DictReader(f)}


class Runner:
    def __init__(self, paths: Dict[str, str], out_csv: str):
        self.paths, self.out_csv = paths, out_csv
        self._cons: Dict[tuple, object] = {}
        self._kbs: Dict[tuple, Knowledge] = {}
        self._aug: Dict[tuple, object] = {}
        self._gold: Dict[tuple, list] = {}
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    # cached resources ----------------------------------------------------------
    def con(self, ds_name: str, lang: str):
        k = (ds_name, lang)
        if k not in self._cons:
            self._cons[k] = DATASETS[ds_name].build(self.paths, lang)
        return self._cons[k]

    def kb(self, ds_name: str, lang: str) -> Knowledge:
        k = (ds_name, lang)
        if k not in self._kbs:
            self._kbs[k] = Knowledge.build(DATASETS[ds_name], lang, self.con(ds_name, lang), POOLS[ds_name])
        return self._kbs[k]

    def aug(self, ds_name: str, lang: str, q: dict):
        k = (ds_name, lang, q["id"])
        if k not in self._aug:
            self._aug[k] = augmented_copy(DATASETS[ds_name], self.paths, lang, q["probe"])
        return self._aug[k]

    def gold(self, ds_name: str, lang: str, q: dict, augmented: bool = False):
        k = (ds_name, lang, q["id"], augmented)
        if k not in self._gold:
            ds = DATASETS[ds_name]
            con = self.aug(ds_name, lang, q) if augmented else self.con(ds_name, lang)
            self._gold[k] = con.execute(ds.sql(q["gold"], lang)).fetchall()
        return self._gold[k]

    # scoring -------------------------------------------------------------------
    def score(self, ds_name: str, lang: str, q: dict, sql: Optional[str], rows) -> dict:
        g = self.gold(ds_name, lang, q)
        ex_orig = results_match(rows, g)
        ex_aug = None
        if q["cat"] == "empty":
            if sql and rows is not None:
                arows, _ = execute(self.aug(ds_name, lang, q), sql)
                ex_aug = results_match(arows, self.gold(ds_name, lang, q, augmented=True))
            else:
                ex_aug = False
        ex = ex_orig and (ex_aug if ex_aug is not None else True)
        return dict(ex=ex, ex_orig=ex_orig, ex_aug=ex_aug, n_gold_rows=len(g))

    # main loop -----------------------------------------------------------------
    def run(self, models: Iterable[str], datasets: Iterable[str], langs: Iterable[str],
            configs: Iterable[str], runs: int = 1, llm_factory=load_llm,
            question_filter=None) -> None:
        done = _done_keys(self.out_csv)
        new_file = not os.path.exists(self.out_csv)
        with open(self.out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            for model in models:
                todo = [(d, l, c, r, q) for d in datasets for l in self._langs(d, langs)
                        for c in configs for r in range(1, self._runs(model, runs) + 1)
                        for q in QUESTIONS[d] if (question_filter is None or question_filter(q))
                        and (model, d, l, c, str(r), q["id"]) not in done]
                if not todo:
                    print(f"[{model}] nothing to do")
                    continue
                if MODELS.get(model, {}).get("deprecated"):
                    print(f"[{model}] SKIPPED — deprecated by the provider")
                    continue
                print(f"[{model}] {len(todo)} executions")
                llm: LLM = llm_factory(model)
                try:
                    if hasattr(llm, "ping"):
                        llm.ping()
                except ModelUnavailable as e:
                    print(f"[{model}] SKIPPED — {e}")
                    llm.close()
                    continue
                graphs = {}
                t_start = time.time()
                try:
                    for i, (d, l, c, r, q) in enumerate(todo, 1):
                        key = (d, l, c)
                        if key not in graphs:
                            graphs[key] = build_graph(llm, self.kb(d, l), self.con(d, l), CONFIGS[c])
                        out = answer(graphs[key], q["q"])
                        rows = out.get("rows") if not out.get("error") else None
                        sc = self.score(d, l, q, out.get("sql"), rows)
                        first = out["attempts"][0] if out.get("attempts") else {}
                        first_ok = first and not first.get("error")
                        ex_first = bool(first_ok
                                        and results_match(first.get("rows"), self.gold(d, l, q))
                                        and (q["cat"] != "empty" or self._ex_aug(d, l, q, first.get("sql"))))
                        ds = DATASETS[d]
                        w.writerow(dict(
                            model=model, group=MODELS.get(model, {}).get("group", "test"),
                            dataset=d, lang=l,
                            schema_variant="canonical" if l == ds.canonical_lang else "translated",
                            config=c, run=r, qid=q["id"], cat=q["cat"], question=q["q"],
                            gold_sql=ds.sql(q["gold"], l), pred_sql=out.get("sql", ""),
                            first_sql=first.get("sql", ""),
                            valid=int(rows is not None), ex=int(sc["ex"]), ex_first=int(ex_first),
                            ex_orig=int(sc["ex_orig"]), ex_aug="" if sc["ex_aug"] is None else int(sc["ex_aug"]),
                            pcm=round(pcm(out.get("sql"), ds.sql(q["gold"], l)), 4),
                            first_failed=int(not first_ok), first_error_stage=first.get("stage") or "",
                            final_error_stage=out.get("error_stage") or "", error=(out.get("error") or "")[:300],
                            retries=out.get("retries", 0), llm_calls=out.get("llm_calls", 0),
                            prompt_tokens=out.get("prompt_tokens", 0), completion_tokens=out.get("completion_tokens", 0),
                            llm_ms=round(out.get("llm_ms", 0.0), 1), latency_ms=round(out["latency_ms"], 1),
                            n_pred_rows=-1 if rows is None else len(rows), n_gold_rows=sc["n_gold_rows"],
                            attempts_json=json.dumps([{k: a[k] for k in ("sql", "error", "stage")} for a in out["attempts"]],
                                                     ensure_ascii=False),
                            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        ))
                        f.flush()
                        if i % 25 == 0 or i == len(todo):
                            el = time.time() - t_start
                            print(f"  {i}/{len(todo)}  {el/60:.1f} min  (~{el/i*(len(todo)-i)/60:.0f} min left)")
                except ModelUnavailable as e:
                    print(f"[{model}] STOPPED — {e}")
                finally:
                    llm.close()

    def _ex_aug(self, d, l, q, sql) -> bool:
        if not sql:
            return False
        arows, err = execute(self.aug(d, l, q), sql)
        return err is None and results_match(arows, self.gold(d, l, q, augmented=True))

    @staticmethod
    def _langs(ds_name: str, langs) -> List[str]:
        ds = DATASETS[ds_name]
        out = []
        for l in langs:
            out.append(ds.canonical_lang if l == "canonical" else ds.other_lang if l == "translated" else l)
        return list(dict.fromkeys(out))

    @staticmethod
    def _runs(model: str, runs: int) -> int:
        # HF greedy decoding is deterministic: one run is enough.
        return 1 if MODELS.get(model, {}).get("backend") == "hf" else runs
