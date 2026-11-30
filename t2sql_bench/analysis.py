"""Statistics, LaTeX tables and figures for the revised paper.

Every number reported in the paper should come from this module, computed from
the raw per-question CSV.  Group means are computed from the explicit group
labels in `llm.MODELS`, never by hand (Reviewer 1, Comment 4).

Usage (Colab or local):
    from t2sql_bench.analysis import Report
    rep = Report.from_csv("/content/drive/MyDrive/eis_revision/results.csv")
    rep.write_all("/content/drive/MyDrive/eis_revision/report")
"""
from __future__ import annotations

import os
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .llm import MODELS
from .pipeline import ABLATION_ORDER

RNG = np.random.default_rng(20261108)
N_BOOT = 5000
GROUP_LABEL = {"A": "Proprietary APIs", "B": "Maritaca AI", "C-multi": "Open-weight multilingual",
               "C-pt": "Open-weight Portuguese"}
CAT_ORDER = ["count", "time_filter", "group_by", "top_k", "distinct", "multi_condition", "join", "empty"]


# ─────────────────────────────────────────────────────────────────────────────
# Core statistics
# ─────────────────────────────────────────────────────────────────────────────

def per_question(df: pd.DataFrame, keys: Sequence[str], col: str = "ex") -> pd.DataFrame:
    """Mean correctness of each question over repeated runs."""
    return df.groupby(list(keys) + ["qid"], as_index=False)[col].mean()


def bootstrap_ci(values: np.ndarray, n: int = N_BOOT, alpha: float = 0.05) -> tuple:
    """Percentile bootstrap over questions."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, n: int = N_BOOT) -> tuple:
    """Mean of (b - a) over paired questions, 95% CI and two-sided p (sign of resampled deltas)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    idx = RNG.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return d.mean(), lo, hi, min(1.0, p)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple:
    """Exact McNemar test on binarised per-question correctness (majority over runs)."""
    a, b = np.asarray(a) >= 0.5, np.asarray(b) >= 0.5
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

class Report:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["group"] = df["model"].map(lambda m: MODELS.get(m, {}).get("group", "?"))
        for c in ("ex", "ex_first", "valid", "first_failed", "retries", "pcm", "latency_ms", "llm_ms"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        self.df = df

    @classmethod
    def from_csv(cls, *paths: str) -> "Report":
        return cls(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))

    # sanity -------------------------------------------------------------------
    def coverage(self) -> pd.DataFrame:
        """Number of questions and runs per cell — must be complete before reporting."""
        g = self.df.groupby(["model", "dataset", "lang", "config"])
        return g.agg(questions=("qid", "nunique"), runs=("run", "nunique"), rows=("qid", "size")).reset_index()

    # main table -----------------------------------------------------------------
    def main_table(self, config: str = "full", schema_variant: str = "canonical") -> pd.DataFrame:
        d = self.df[(self.df.config == config) & (self.df.schema_variant == schema_variant)]
        rows = []
        for (m, ds), g in d.groupby(["model", "dataset"]):
            pq = g.groupby("qid").agg(ex=("ex", "mean"), valid=("valid", "mean"), pcm=("pcm", "mean"))
            lo, hi = bootstrap_ci(pq.ex.values)
            run_ex = g.groupby("run")["ex"].mean()
            rows.append(dict(model=m, group=MODELS.get(m, {}).get("group", "?"), dataset=ds,
                             n_questions=len(pq), n_runs=g.run.nunique(),
                             VSR=100 * pq.valid.mean(), EX=100 * pq.ex.mean(), EX_lo=100 * lo, EX_hi=100 * hi,
                             EX_run_sd=100 * run_ex.std(ddof=1) if len(run_ex) > 1 else np.nan,
                             unstable_q=100 * ((pq.ex > 0) & (pq.ex < 1)).mean(),
                             PCM=100 * pq.pcm.mean(),
                             lat_med_s=g.latency_ms.median() / 1000,
                             lat_iqr_s=(g.latency_ms.quantile(.75) - g.latency_ms.quantile(.25)) / 1000))
        return pd.DataFrame(rows).sort_values(["dataset", "group", "EX"], ascending=[True, True, False])

    def group_means(self, config: str = "full", schema_variant: str = "canonical") -> pd.DataFrame:
        t = self.main_table(config, schema_variant)
        out = t.groupby(["dataset", "group"]).agg(models=("model", lambda s: ", ".join(sorted(s))),
                                                   EX=("EX", "mean")).reset_index()
        out["group_label"] = out.group.map(GROUP_LABEL)
        return out

    # RQ1: schema language ---------------------------------------------------------
    def language_effect(self, config: str = "full") -> pd.DataFrame:
        d = self.df[self.df.config == config]
        rows = []
        for (m, ds), g in d.groupby(["model", "dataset"]):
            pq = per_question(g, ["schema_variant"]).pivot(index="qid", columns="schema_variant", values="ex").dropna()
            if not {"canonical", "translated"} <= set(pq.columns):
                continue
            canon_lang = g[g.schema_variant == "canonical"].lang.iloc[0]
            # delta = EN-schema minus PT-schema, whatever the canonical language is
            pt = pq["canonical"] if canon_lang == "pt" else pq["translated"]
            en = pq["translated"] if canon_lang == "pt" else pq["canonical"]
            delta, lo, hi, p_boot = paired_bootstrap_delta(pt.values, en.values)
            n01, n10, p = mcnemar_exact(pt.values, en.values)
            rows.append(dict(model=m, group=MODELS.get(m, {}).get("group", "?"), dataset=ds,
                             EX_pt_schema=100 * pt.mean(), EX_en_schema=100 * en.mean(),
                             delta_en_minus_pt=100 * delta, d_lo=100 * lo, d_hi=100 * hi,
                             only_en_correct=n01, only_pt_correct=n10, p_mcnemar=p))
        out = pd.DataFrame(rows)
        if len(out):
            out["p_holm"] = holm(out.p_mcnemar)
        return out

    # RQ2/RQ3: pairwise model comparisons --------------------------------------
    def pairwise(self, models: Sequence[str], dataset: str, config: str = "full",
                 schema_variant: str = "canonical") -> pd.DataFrame:
        d = self.df[(self.df.config == config) & (self.df.dataset == dataset) &
                    (self.df.schema_variant == schema_variant) & self.df.model.isin(models)]
        pq = per_question(d, ["model"]).pivot(index="qid", columns="model", values="ex").dropna()
        rows = []
        for a, b in combinations([m for m in models if m in pq.columns], 2):
            n01, n10, p = mcnemar_exact(pq[a].values, pq[b].values)
            rows.append(dict(a=a, b=b, EX_a=100 * pq[a].mean(), EX_b=100 * pq[b].mean(),
                             b_only=n01, a_only=n10, p_mcnemar=p))
        out = pd.DataFrame(rows)
        if len(out):
            out["p_holm"] = holm(out.p_mcnemar)
        return out

    # Ablation -----------------------------------------------------------------------
    def ablation(self, schema_variant: str = "canonical") -> pd.DataFrame:
        d = self.df[(self.df.schema_variant == schema_variant) & self.df.config.isin(ABLATION_ORDER + ["rag2sql"])]
        rows = []
        for (m, ds), g in d.groupby(["model", "dataset"]):
            pq = per_question(g, ["config"]).pivot(index="qid", columns="config", values="ex")
            prev = None
            for c in ABLATION_ORDER + ["rag2sql"]:
                if c not in pq.columns:
                    continue
                r = dict(model=m, dataset=ds, config=c, EX=100 * pq[c].mean())
                # each step vs the previous one; rag2sql vs the full framework
                ref = "full" if c == "rag2sql" else prev
                if ref is not None and ref in pq.columns:
                    both = pq[[ref, c]].dropna()
                    delta, lo, hi, p = paired_bootstrap_delta(both[ref].values, both[c].values)
                    r.update(vs=ref, delta=100 * delta, d_lo=100 * lo, d_hi=100 * hi, p_boot=p,
                             p_mcnemar=mcnemar_exact(both[ref].values, both[c].values)[2])
                rows.append(r)
                if c != "rag2sql":
                    prev = c
        return pd.DataFrame(rows)

    # Error recovery (Reviewer 1, Comment 6) ------------------------------------
    def error_recovery(self, config: str = "full") -> pd.DataFrame:
        d = self.df[(self.df.config == config) & (self.df.schema_variant == "canonical")]
        rows = []
        for (m, ds), g in d.groupby(["model", "dataset"]):
            f = g[g.first_failed == 1]
            rows.append(dict(model=m, dataset=ds, executions=len(g),
                             first_attempt_failed=len(f),
                             mean_retries=g.retries.mean(),
                             ERR_exec=100 * f.valid.mean() if len(f) else np.nan,
                             ERR_correct=100 * f.ex.mean() if len(f) else np.nan,
                             EX_first=100 * g.ex_first.mean(), EX_final=100 * g.ex.mean(),
                             retry_gain_pp=100 * (g.ex.mean() - g.ex_first.mean())))
        return pd.DataFrame(rows)

    def by_category(self, config: str = "full", schema_variant: str = "canonical") -> pd.DataFrame:
        d = self.df[(self.df.config == config) & (self.df.schema_variant == schema_variant)]
        t = d.groupby(["dataset", "model", "cat"]).agg(EX=("ex", "mean"), n=("qid", "nunique")).reset_index()
        t["EX"] *= 100
        return t

    # Output -------------------------------------------------------------------------
    def write_all(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        tables = {
            "coverage": self.coverage(),
            "main_full_canonical": self.main_table("full", "canonical"),
            "main_rag2sql_canonical": self.main_table("rag2sql", "canonical"),
            "group_means_full": self.group_means("full"),
            "language_effect_full": self.language_effect("full"),
            "ablation": self.ablation(),
            "error_recovery_full": self.error_recovery("full"),
            "by_category_full": self.by_category("full"),
        }
        for ds in sorted(self.df.dataset.unique()):
            ms = sorted(self.df[(self.df.dataset == ds) & (self.df.config == "full")].model.unique())
            tables[f"pairwise_{ds}"] = self.pairwise(ms, ds)
        for name, t in tables.items():
            t.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
            with open(os.path.join(out_dir, f"{name}.tex"), "w", encoding="utf-8") as f:
                f.write(t.to_latex(index=False, float_format="%.1f", escape=True))
        self.figures(out_dir)
        print(f"Tables and figures written to {out_dir}")

    def figures(self, out_dir: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = self.main_table("full", "canonical")
        for ds, g in t.groupby("dataset"):
            g = g.sort_values("EX")
            fig, ax = plt.subplots(figsize=(7, 0.42 * len(g) + 1))
            ax.barh(g.model, g.EX, xerr=[g.EX - g.EX_lo, g.EX_hi - g.EX], color="#4C72B0", capsize=3)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Execution accuracy (%) — 95% bootstrap CI")
            ax.set_title(f"{ds.upper()} — full pipeline, canonical schema")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"fig_ex_ci_{ds}.png"), dpi=200, bbox_inches="tight")
            plt.close(fig)

        ab = self.ablation()
        if len(ab):
            for ds, g in ab[ab.config.isin(ABLATION_ORDER)].groupby("dataset"):
                fig, ax = plt.subplots(figsize=(7, 4))
                for m, gm in g.groupby("model"):
                    gm = gm.set_index("config").reindex(ABLATION_ORDER)
                    ax.plot(ABLATION_ORDER, gm.EX, marker="o", label=m)
                ax.set_ylim(0, 100)
                ax.set_ylabel("Execution accuracy (%)")
                ax.set_title(f"Ablation — {ds.upper()}")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, f"fig_ablation_{ds}.png"), dpi=200, bbox_inches="tight")
                plt.close(fig)

        le = self.language_effect()
        if len(le):
            fig, ax = plt.subplots(figsize=(7, 0.35 * len(le) + 1))
            le = le.sort_values(["dataset", "delta_en_minus_pt"])
            labels = le.dataset.str.upper() + " · " + le.model
            ax.errorbar(le.delta_en_minus_pt, range(len(le)),
                        xerr=[le.delta_en_minus_pt - le.d_lo, le.d_hi - le.delta_en_minus_pt],
                        fmt="o", capsize=3)
            ax.axvline(0, color="grey", lw=1)
            ax.set_yticks(range(len(le)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("EX(English schema) − EX(Portuguese schema), pp — same data, same questions")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "fig_language_effect.png"), dpi=200, bbox_inches="tight")
            plt.close(fig)
