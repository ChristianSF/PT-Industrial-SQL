"""Schema-language translation for the controlled RQ1 experiment.

Each dataset has a *canonical* schema (the language it was originally
published in) and a translated variant.  A translation map renames
tables, columns and natural-language categorical values; code-like
values (model1, comp3, error2, WISE2410_147, X/Y/Z) are left untouched.

The same map is applied to gold SQL, RAG documents, rule prompts,
few-shot example pools and probe rows, so the only factor that changes
between variants is the language of the schema and of its values.
The questions themselves are always in Brazilian Portuguese.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class SchemaMap:
    identifiers: Dict[str, str] = field(default_factory=dict)  # tables + columns
    values: Dict[str, str] = field(default_factory=dict)       # quoted literals

    def inverse(self) -> "SchemaMap":
        return SchemaMap({v: k for k, v in self.identifiers.items()},
                         {v: k for k, v in self.values.items()})


_QUOTED = re.compile(r"('(?:[^']|'')*')")


def _replace_identifiers(text: str, ids: Dict[str, str]) -> str:
    if not ids:
        return text
    # longest first so that e.g. `tipo_de_manutencao` wins over `os`
    keys = sorted(ids, key=len, reverse=True)
    pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(k) for k in keys) + r")(?!\w)",
                     flags=re.IGNORECASE)
    lower_map = {k.lower(): v for k, v in ids.items()}
    return pat.sub(lambda m: lower_map[m.group(1).lower()], text)


def _qualified_identifiers(text: str, ids: Dict[str, str]) -> str:
    # alias.column  ->  alias.translated_column
    keys = sorted(ids, key=len, reverse=True)
    pat = re.compile(r"(?<=\.)(" + "|".join(re.escape(k) for k in keys) + r")(?!\w)",
                     flags=re.IGNORECASE)
    lower_map = {k.lower(): v for k, v in ids.items()}
    return pat.sub(lambda m: lower_map[m.group(1).lower()], text)


def _replace_value(lit: str, values: Dict[str, str]) -> str:
    inner = lit[1:-1].replace("''", "'")
    for src, dst in values.items():
        if inner.lower() == src.lower():
            out = dst if inner == src else (dst.lower() if inner == inner.lower() else
                                            dst.upper() if inner == inner.upper() else dst)
            return "'" + out.replace("'", "''") + "'"
    return lit


def translate_sql(sql: str, m: SchemaMap) -> str:
    """Translate identifiers outside quotes and values inside quotes."""
    parts = _QUOTED.split(sql)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 1:  # quoted literal
            out.append(_replace_value(p, m.values))
        else:
            p = _qualified_identifiers(p, m.identifiers)
            out.append(_replace_identifiers(p, m.identifiers))
    return "".join(out)


_BACKTICK = re.compile(r"(`[^`]*`)")


def translate_text(text: str, m: SchemaMap) -> str:
    """Translate RAG documents / prompts written in prose.

    Convention: every identifier or SQL fragment in prose is wrapped in
    backticks (`pdm_errors`, `SELECT ...`).  Backticked spans are
    translated as SQL; outside backticks only categorical values are
    replaced (case-sensitive, whole word), so Portuguese words such as the
    article "os" are never mistaken for the table `os`.
    """
    parts = _BACKTICK.split(text)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 1:
            out.append("`" + translate_sql(p[1:-1], m) + "`")
        else:
            for src, dst in sorted(m.values.items(), key=lambda kv: len(kv[0]), reverse=True):
                p = re.sub(r"(?<!\w)" + re.escape(src) + r"(?!\w)", dst, p)
            out.append(p)
    return "".join(out)
