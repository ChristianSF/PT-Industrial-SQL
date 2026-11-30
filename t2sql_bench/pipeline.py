"""Text-to-SQL pipeline with switchable components (ablation study).

Configurations (each adds one component to the previous one):

  llm_only        schema (CREATE TABLE) + question
  +rules          + domain rules in the system prompt
  +rag            + top-k curated domain documents (MiniLM retrieval)
  +validation     + 5-rule static validation (reject unsafe / wrong tables, add LIMIT)
  full            + bounded auto-correction loop (MAX_RETRIES = 2)  == proposed framework
  rag2sql         rules + retrieved column descriptions + retrieved similar NL->SQL
                  examples (DAIL-SQL-style example selection) + validation + retry;
                  no full schema dump.  This is the module of the deployed system.

Conversational memory is NOT part of any configuration: every question is
answered in a fresh session (see paper, Section on limitations).

The graph is compiled with LangGraph; disabled components are routed around,
so the code path for a given configuration is identical across models.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

import numpy as np
import sqlparse
from langgraph.graph import END, StateGraph

from .datasets import Dataset
from .llm import LLM, ModelUnavailable

CONFIGS: Dict[str, dict] = {
    "llm_only":   dict(ddl=True, rules=False, rag=False, validate=False, retry=False, rag2sql=False),
    "+rules":     dict(ddl=True, rules=True,  rag=False, validate=False, retry=False, rag2sql=False),
    "+rag":       dict(ddl=True, rules=True,  rag=True,  validate=False, retry=False, rag2sql=False),
    "+validation": dict(ddl=True, rules=True, rag=True,  validate=True,  retry=False, rag2sql=False),
    "full":       dict(ddl=True, rules=True,  rag=True,  validate=True,  retry=True,  rag2sql=False),
    "rag2sql":    dict(ddl=False, rules=True, rag=False, validate=True,  retry=True,  rag2sql=True),
}
ABLATION_ORDER = ["llm_only", "+rules", "+rag", "+validation", "full"]

MAX_RETRIES = 2
RAG_TOP_K = 3
R2S_TOP_COLUMNS = 6
R2S_TOP_EXAMPLES = 4
QUERY_TIMEOUT_S = 30
LIMIT_DEFAULT = 200

FORBIDDEN = re.compile(
    r"\b(attach|copy|pragma|install|load|export|import|create|drop|alter|update|delete|insert"
    r"|call|set|truncate|grant|revoke|detach|vacuum|checkpoint)\b", re.I)

BASE_SYSTEM = (
    "Você é um analista de dados. Escreva UMA consulta SQL para DuckDB que responda à pergunta. "
    "Responda apenas com um bloco ```sql ... ```."
)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class Retriever:
    """MiniLM retrieval over documents, column descriptions and example pools."""

    _model = None

    @classmethod
    def model(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return cls._model

    def __init__(self, texts: List[str]):
        self.texts = texts
        self.emb = self.model().encode(texts, normalize_embeddings=True) if texts else np.zeros((0, 384))

    def top(self, query: str, k: int) -> List[int]:
        if not self.texts:
            return []
        q = self.model().encode([query], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.emb @ q))[:k])


@dataclass
class Knowledge:
    """Everything the prompt may use for one (dataset, schema language)."""
    ds: Dataset
    lang: str
    ddl: str
    rules: str
    docs: List[str]
    doc_ret: Retriever
    col_texts: List[str]
    col_ret: Retriever
    pool: List[dict]
    pool_ret: Retriever
    allowed_tables: List[str]

    @classmethod
    def build(cls, ds: Dataset, lang: str, con, pool: List[dict]) -> "Knowledge":
        docs = [ds.text(d, lang) for d in ds.docs]
        m = ds.schema_map(lang).identifiers
        col_texts = []
        for c in ds.columns:
            t, col = m.get(c["table"], c["table"]), m.get(c["column"], c["column"])
            samples = ", ".join(ds.text(s, lang) for s in c.get("samples", []))
            col_texts.append(f"{t}.{col} ({c['type']}): {c['desc']}" + (f" | exemplos: {samples}" if samples else ""))
        pool_l = [dict(q=p["q"], sql=ds.sql(p["sql"], lang)) for p in pool]
        return cls(ds, lang, ds.ddl(con, lang), ds.text(ds.rules, lang), docs, Retriever(docs),
                   col_texts, Retriever(col_texts), pool_l, Retriever([p["q"] for p in pool_l]),
                   ds.table_names(lang))


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

def build_messages(question: str, kb: Knowledge, cfg: dict,
                   failed_sql: Optional[str] = None, error: Optional[str] = None) -> List[dict]:
    system = BASE_SYSTEM
    if cfg["rules"]:
        system += "\n\nREGRAS (OBRIGATÓRIO):\n" + kb.rules + "- Não explique nada fora do bloco de SQL.\n"
    parts = []
    if cfg["ddl"]:
        parts.append("Schema do banco:\n" + kb.ddl)
    if cfg["rag"]:
        idx = kb.doc_ret.top(question, RAG_TOP_K)
        parts.append("Contexto recuperado:\n" + "\n".join("- " + kb.docs[i] for i in idx))
    if cfg["rag2sql"]:
        cidx = kb.col_ret.top(question, R2S_TOP_COLUMNS)
        tables = sorted({kb.col_texts[i].split(".")[0] for i in cidx})
        parts.append("Tabelas relevantes: " + ", ".join(tables) +
                     "\nColunas relevantes:\n" + "\n".join("- " + kb.col_texts[i] for i in cidx))
        eidx = kb.pool_ret.top(question, R2S_TOP_EXAMPLES)
        parts.append("Exemplos de perguntas similares:\n" + "\n\n".join(
            f"Pergunta: {kb.pool[i]['q']}\n```sql\n{kb.pool[i]['sql']}\n```" for i in eidx))
    parts.append("Pergunta:\n" + question)
    if failed_sql is not None:
        parts.append(f"O SQL anterior falhou.\nSQL: {failed_sql}\nErro: {error}\n"
                     "Corrija o SQL respeitando todas as regras.")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql|duckdb)?\s*(.*?)```", text or "", flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"((?:with|select)\b.*)", text or "", flags=re.S | re.I)
    return m.group(1).strip() if m else (text or "").strip()


# ─────────────────────────────────────────────────────────────────────────────
# Validation and safe execution
# ─────────────────────────────────────────────────────────────────────────────

def _statements(sql: str) -> List[str]:
    return [s for s in sqlparse.split(sql or "") if s.strip().strip(";").strip()]


def safety_check(sql: str) -> Optional[str]:
    """Minimal guard applied in EVERY configuration (the benchmark must never write)."""
    if len(_statements(sql)) != 1:
        return "exactly one SQL statement is required"
    if not re.match(r"^\s*(select|with)\b", sql, flags=re.I):
        return "only SELECT statements are allowed"
    if FORBIDDEN.search(re.sub(r"'(?:[^']|'')*'", "''", sql)):
        return "statement contains a forbidden command"
    return None


def validate(sql: str, kb: Knowledge) -> (str, Optional[str]):
    """The framework's 5-rule validation layer. Returns (sql, error)."""
    err = safety_check(sql)                                           # rules 1, 2, 4
    if err:
        return sql, err
    clean = re.sub(r"'(?:[^']|'')*'", "''", sql)
    # EXTRACT(YEAR FROM col), TRIM(x FROM col), SUBSTRING(s FROM n): the FROM
    # inside these calls is not a table reference.  (Fixed after the November
    # 2026 runs, where it caused 75 false rejections; see the paper.)
    clean = re.sub(r"\b(?:extract|trim|substring)\s*\([^()]*\)", "0", clean, flags=re.I)
    ctes = {c.lower() for c in re.findall(r"(\w+)\s+as\s*\(", clean, flags=re.I)}
    used = {t.lower() for t in re.findall(r"\b(?:from|join)\s+\"?(\w+)", clean, flags=re.I)}
    allowed = {t.lower() for t in kb.allowed_tables} | ctes
    bad = used - allowed
    if bad:                                                           # rule 3
        return sql, f"tables not allowed: {sorted(bad)}; use only {kb.allowed_tables}"
    if not re.search(r"\blimit\s+\d+", sql, flags=re.I):              # rule 5
        sql = sql.strip().rstrip(";") + f" LIMIT {LIMIT_DEFAULT}"
    return sql, None


def execute(con, sql: str, timeout_s: int = QUERY_TIMEOUT_S):
    """Run read-only inside a transaction that is always rolled back."""
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        con.execute("BEGIN TRANSACTION")
        try:
            return con.execute(sql.strip().rstrip(";")).fetchall(), None
        finally:
            try:
                con.execute("ROLLBACK")
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
    finally:
        timer.cancel()


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph
# ─────────────────────────────────────────────────────────────────────────────

class State(TypedDict, total=False):
    question: str
    raw_sql: str
    sql: str
    rows: Any
    error: Optional[str]
    error_stage: Optional[str]      # "validation" | "execution" | "generation"
    attempts: List[dict]
    retries: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    llm_ms: float


def build_graph(llm: LLM, kb: Knowledge, con, cfg: dict):
    def gen(state: State) -> State:
        prev = state.get("attempts") or []
        failed = prev[-1] if prev and state.get("error") else None
        msgs = build_messages(state["question"], kb, cfg,
                              failed_sql=failed["sql"] if failed else None,
                              error=state.get("error") if failed else None)
        try:
            c = llm.chat(msgs)
            raw = extract_sql(c.text)
            err, stage = None, None
        except ModelUnavailable:
            raise  # not a model mistake — abort this model's run, write no row
        except Exception as e:  # noqa: BLE001
            c, raw, err, stage = None, "", f"generation error: {e}", "generation"
        return {
            "raw_sql": raw, "sql": raw, "error": err, "error_stage": stage, "rows": None,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "prompt_tokens": state.get("prompt_tokens", 0) + (c.prompt_tokens if c else 0),
            "completion_tokens": state.get("completion_tokens", 0) + (c.completion_tokens if c else 0),
            "llm_ms": state.get("llm_ms", 0.0) + (c.latency_ms if c else 0.0),
        }

    def val(state: State) -> State:
        if state.get("error"):
            return {}
        if cfg["validate"]:
            sql, err = validate(state["sql"], kb)
            return {"sql": sql, "error": err, "error_stage": "validation" if err else None}
        err = safety_check(state["sql"])
        return {"error": err, "error_stage": "validation" if err else None}

    def run(state: State) -> State:
        rows, err = (None, state["error"]) if state.get("error") else execute(con, state["sql"])
        stage = state.get("error_stage") if state.get("error") else ("execution" if err else None)
        attempts = (state.get("attempts") or []) + [dict(sql=state["sql"], error=err, stage=stage, rows=rows)]
        return {"rows": rows, "error": err, "error_stage": stage, "attempts": attempts}

    def retry(state: State) -> State:
        return {"retries": state.get("retries", 0) + 1}

    def route(state: State) -> str:
        if state.get("error") and cfg["retry"] and state.get("retries", 0) < MAX_RETRIES:
            return "retry"
        return "end"

    g = StateGraph(State)
    g.add_node("gen_sql", gen)
    g.add_node("validate", val)
    g.add_node("exec", run)
    g.add_node("retry", retry)
    g.set_entry_point("gen_sql")
    g.add_edge("gen_sql", "validate")
    g.add_edge("validate", "exec")
    g.add_conditional_edges("exec", route, {"retry": "retry", "end": END})
    g.add_edge("retry", "gen_sql")
    return g.compile()


def answer(graph, question: str) -> State:
    t0 = time.time()
    out = graph.invoke({"question": question, "attempts": [], "retries": 0, "llm_calls": 0,
                        "prompt_tokens": 0, "completion_tokens": 0, "llm_ms": 0.0})
    out["latency_ms"] = (time.time() - t0) * 1000
    return out
