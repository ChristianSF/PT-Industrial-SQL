"""Dataset loaders, schema variants and per-dataset knowledge (rules, RAG
documents, column descriptions).

Every dataset is defined once in its canonical schema language.  The
translated variant is obtained with `translate.SchemaMap`, so both variants
share exactly the same rows, questions, documents and examples.

Datasets
--------
os   : Brazilian fleet work orders (Kaggle, Boni Ambiental), canonical PT.
pdm  : Azure Predictive Maintenance (simulated), canonical EN.
wise : Real vibration-sensor telemetry (Advantech WISE-2410), canonical EN.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import duckdb
import pandas as pd
import unicodedata

from .translate import SchemaMap, translate_sql, translate_text

# ─────────────────────────────────────────────────────────────────────────────
# Generic container
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Dataset:
    name: str
    canonical_lang: str                      # "pt" | "en"
    tables: List[str]                        # canonical table names
    loader: Callable[[Dict[str, str]], Dict[str, pd.DataFrame]]
    rules: str                               # canonical-language rule block
    docs: List[str]                          # RAG documents (canonical)
    columns: List[dict]                      # column descriptions for RAG2SQL
    to_other: SchemaMap                      # canonical -> other language
    allowed_tables: List[str] = field(default_factory=list)

    @property
    def other_lang(self) -> str:
        return "en" if self.canonical_lang == "pt" else "pt"

    def schema_map(self, lang: str) -> SchemaMap:
        return SchemaMap() if lang == self.canonical_lang else self.to_other

    # translation helpers -----------------------------------------------------
    def sql(self, sql: str, lang: str) -> str:
        return translate_sql(sql, self.schema_map(lang))

    def text(self, txt: str, lang: str) -> str:
        return translate_text(txt, self.schema_map(lang))

    def table_names(self, lang: str) -> List[str]:
        m = self.schema_map(lang).identifiers
        return [m.get(t, t) for t in (self.allowed_tables or self.tables)]

    # database ----------------------------------------------------------------
    def build(self, paths: Dict[str, str], lang: str,
              con: Optional[duckdb.DuckDBPyConnection] = None) -> duckdb.DuckDBPyConnection:
        """Create an in-memory DuckDB with real tables in the requested language."""
        con = con or duckdb.connect(database=":memory:")
        frames = self.loader(paths)
        m = self.schema_map(lang)
        for tname, df in frames.items():
            df = df.copy()
            df.columns = [m.identifiers.get(c, c) for c in df.columns]
            for c in df.columns:
                if df[c].dtype == object and m.values:
                    df[c] = df[c].map(lambda v: _map_value(v, m.values))
            tgt = m.identifiers.get(tname, tname)
            con.register("_tmp_df", df)
            con.execute(f'CREATE OR REPLACE TABLE "{tgt}" AS SELECT * FROM _tmp_df')
            con.unregister("_tmp_df")
        return con

    def ddl(self, con: duckdb.DuckDBPyConnection, lang: str) -> str:
        """Schema as CREATE TABLE statements (used by every configuration)."""
        out = []
        for t in self.table_names(lang):
            cols = con.execute(f'DESCRIBE "{t}"').fetchall()
            body = ",\n  ".join(f"{c[0]} {c[1]}" for c in cols)
            out.append(f"CREATE TABLE {t} (\n  {body}\n);")
        return "\n".join(out)


def _map_value(v, values: Dict[str, str]):
    if isinstance(v, str):
        return values.get(v, v)
    return v


# ─────────────────────────────────────────────────────────────────────────────
# PdM — Azure Predictive Maintenance (canonical EN)
# ─────────────────────────────────────────────────────────────────────────────

def _load_pdm(paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    d = Path(paths["pdm_dir"])
    out = {"pdm_machines": pd.read_csv(d / "PdM_machines.csv")}
    for t in ("errors", "failures", "maint"):
        out[f"pdm_{t}"] = pd.read_csv(d / f"PdM_{t}.csv", parse_dates=["datetime"])
    return out


PDM = Dataset(
    name="pdm",
    canonical_lang="en",
    tables=["pdm_machines", "pdm_errors", "pdm_failures", "pdm_maint"],
    loader=_load_pdm,
    rules=(
        "- Use somente as tabelas `pdm_machines`, `pdm_errors`, `pdm_failures` e `pdm_maint`.\n"
        "- JOINs entre tabelas são feitos pela coluna `machineID`.\n"
        "- Para filtros de texto use LOWER(), ex.: `LOWER(model) = LOWER('model1')`.\n"
        "- Datas no padrão intervalar [início, fim): `datetime >= '2015-06-01' AND datetime < '2015-07-01'`.\n"
    ),
    docs=[
        "Tabela `pdm_machines`: colunas `machineID` (INT), `model` (VARCHAR), `age` (INT, anos de uso). "
        "100 máquinas. Valores de `model`: 'model1', 'model2', 'model3', 'model4'.",
        "Tabela `pdm_errors`: colunas `datetime` (TIMESTAMP), `machineID` (INT), `errorID` (VARCHAR). "
        "Valores de `errorID`: 'error1' a 'error5'. Exemplo: "
        "`SELECT COUNT(*) FROM pdm_errors WHERE LOWER(errorID) = LOWER('error3') AND datetime >= '2015-06-01' AND datetime < '2015-07-01'`.",
        "Tabela `pdm_failures`: colunas `datetime` (TIMESTAMP), `machineID` (INT), `failure` (VARCHAR). "
        "Registra falhas de componentes. Valores de `failure`: 'comp1' a 'comp4'.",
        "Tabela `pdm_maint`: colunas `datetime` (TIMESTAMP), `machineID` (INT), `comp` (VARCHAR). "
        "Registra manutenções (substituição de componente), NÃO falhas. Valores de `comp`: 'comp1' a 'comp4'.",
        "Falhas de componente estão em `pdm_failures.failure`; manutenções estão em `pdm_maint.comp`. "
        "Perguntas sobre 'falhas' usam `pdm_failures`; perguntas sobre 'manutenções' usam `pdm_maint`.",
        "Para filtrar por modelo ou idade da máquina, faça JOIN com `pdm_machines`: "
        "`SELECT COUNT(*) FROM pdm_failures f JOIN pdm_machines m ON f.machineID = m.machineID WHERE LOWER(m.model) = LOWER('model2')`.",
        "Os dados cobrem o ano de 2015 (erros e falhas); manutenções incluem registros de 2014. "
        "Use intervalos de data semiabertos, ex.: 2º semestre de 2015 = `datetime >= '2015-07-01' AND datetime < '2016-01-01'`.",
    ],
    columns=[
        dict(table="pdm_machines", column="machineID", type="INT", desc="identificador da máquina; chave de junção com as demais tabelas"),
        dict(table="pdm_machines", column="model", type="VARCHAR", desc="modelo da máquina", samples=["model1", "model2", "model3", "model4"]),
        dict(table="pdm_machines", column="age", type="INT", desc="idade da máquina em anos de uso"),
        dict(table="pdm_errors", column="datetime", type="TIMESTAMP", desc="data e hora do erro registrado"),
        dict(table="pdm_errors", column="machineID", type="INT", desc="máquina onde o erro ocorreu"),
        dict(table="pdm_errors", column="errorID", type="VARCHAR", desc="tipo de erro", samples=["error1", "error3", "error5"]),
        dict(table="pdm_failures", column="datetime", type="TIMESTAMP", desc="data e hora da falha de componente"),
        dict(table="pdm_failures", column="machineID", type="INT", desc="máquina onde a falha ocorreu"),
        dict(table="pdm_failures", column="failure", type="VARCHAR", desc="componente que falhou", samples=["comp1", "comp2", "comp3", "comp4"]),
        dict(table="pdm_maint", column="datetime", type="TIMESTAMP", desc="data e hora da manutenção (troca de componente)"),
        dict(table="pdm_maint", column="machineID", type="INT", desc="máquina que recebeu a manutenção"),
        dict(table="pdm_maint", column="comp", type="VARCHAR", desc="componente substituído na manutenção", samples=["comp1", "comp2", "comp3", "comp4"]),
    ],
    to_other=SchemaMap(
        identifiers={
            "pdm_machines": "pdm_maquinas", "pdm_errors": "pdm_erros",
            "pdm_failures": "pdm_falhas", "pdm_maint": "pdm_manutencoes",
            "machineID": "id_maquina", "model": "modelo", "age": "idade",
            "datetime": "data_hora", "errorID": "id_erro",
            "failure": "componente_falha", "comp": "componente",
        },
        values={},  # categorical values are codes (model1, error3, comp2)
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# WISE — real vibration-sensor telemetry (canonical EN)
# ─────────────────────────────────────────────────────────────────────────────
# Raw export columns (no header, ';'-separated) as observed in wisedata.csv:
#   0 reading id | 3 timestamp | 4 device | 6 axis | 7 rms | 8 oa velocity |
#   9 peak | 16 temperature (°C) | 17 battery voltage (V)

def _load_wise(paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    raw = pd.read_csv(paths["wise_csv"], sep=";", header=None)
    ts = pd.to_datetime(raw[3], utc=True, format="mixed").dt.tz_localize(None).dt.floor("s")
    readings = pd.DataFrame({
        "reading_id": raw[0].astype(int),
        "device_id": raw[4].astype(str),
        "axis": raw[6].astype(str),
        "reading_ts": ts,
        "rms_accel": raw[7].astype(float),
        "oa_velocity": raw[8].astype(float),
        "peak_accel": raw[9].astype(float),
    }).dropna(subset=["rms_accel"])
    status = (pd.DataFrame({
        "reading_id": raw[0].astype(int),
        "device_id": raw[4].astype(str),
        "temperature_c": raw[16].astype(float),
        "battery_v": raw[17].astype(float),
    }).drop_duplicates(subset=["reading_id"]))
    return {"wise_readings": readings, "wise_status": status}


WISE = Dataset(
    name="wise",
    canonical_lang="en",
    tables=["wise_readings", "wise_status"],
    loader=_load_wise,
    rules=(
        "- Use somente as tabelas `wise_readings` e `wise_status`.\n"
        "- JOINs entre as tabelas são feitos pela coluna `reading_id`.\n"
        "- Datas no padrão intervalar [início, fim): `reading_ts >= '2025-11-03' AND reading_ts < '2025-11-04'`.\n"
        "- Os identificadores de sensor e de eixo devem ser usados exatamente como armazenados.\n"
    ),
    docs=[
        "Tabela `wise_readings`: uma linha por leitura e por eixo de vibração. Colunas `reading_id` (INT), "
        "`device_id` (VARCHAR, identificador do sensor), `axis` (VARCHAR: 'X', 'Y' ou 'Z'), "
        "`reading_ts` (TIMESTAMP, UTC), `rms_accel` (aceleração RMS), `oa_velocity` (velocidade global, mm/s) "
        "e `peak_accel` (pico de aceleração).",
        "Tabela `wise_status`: uma linha por leitura com o estado do sensor. Colunas `reading_id` (INT), "
        "`device_id` (VARCHAR), `temperature_c` (temperatura em °C) e `battery_v` (tensão da bateria em volts).",
        "Os sensores são 'WISE2410_145', 'WISE2410_147' e 'WISE2410_149'. Cada `reading_id` aparece três vezes em "
        "`wise_readings` (eixos X, Y e Z) e uma vez em `wise_status`.",
        "A data/hora da leitura está apenas em `wise_readings.reading_ts`. Para filtrar temperatura ou bateria por data, "
        "faça JOIN: `SELECT MAX(s.temperature_c) FROM wise_status s JOIN wise_readings r ON s.reading_id = r.reading_id "
        "WHERE r.reading_ts >= '2025-11-04' AND r.reading_ts < '2025-11-05'`.",
        "Os dados cobrem de 1 a 9 de novembro de 2025. Use intervalos semiabertos, ex.: dia 5 de novembro = "
        "`reading_ts >= '2025-11-05' AND reading_ts < '2025-11-06'`.",
        "Exemplo de agregação por eixo: `SELECT axis, AVG(oa_velocity) FROM wise_readings GROUP BY axis`.",
    ],
    columns=[
        dict(table="wise_readings", column="reading_id", type="INT", desc="identificador da leitura; chave de junção com o estado do sensor"),
        dict(table="wise_readings", column="device_id", type="VARCHAR", desc="identificador do sensor de vibração", samples=["WISE2410_145", "WISE2410_147", "WISE2410_149"]),
        dict(table="wise_readings", column="axis", type="VARCHAR", desc="eixo de medição da vibração", samples=["X", "Y", "Z"]),
        dict(table="wise_readings", column="reading_ts", type="TIMESTAMP", desc="data e hora da leitura (UTC)"),
        dict(table="wise_readings", column="rms_accel", type="DOUBLE", desc="aceleração RMS da vibração"),
        dict(table="wise_readings", column="oa_velocity", type="DOUBLE", desc="velocidade global de vibração em mm/s"),
        dict(table="wise_readings", column="peak_accel", type="DOUBLE", desc="pico de aceleração da vibração"),
        dict(table="wise_status", column="reading_id", type="INT", desc="identificador da leitura"),
        dict(table="wise_status", column="device_id", type="VARCHAR", desc="identificador do sensor"),
        dict(table="wise_status", column="temperature_c", type="DOUBLE", desc="temperatura medida pelo sensor em graus Celsius"),
        dict(table="wise_status", column="battery_v", type="DOUBLE", desc="tensão da bateria do sensor em volts"),
    ],
    to_other=SchemaMap(
        identifiers={
            "wise_readings": "leituras_vibracao", "wise_status": "estado_sensor",
            "reading_id": "id_leitura", "device_id": "id_sensor", "axis": "eixo",
            "reading_ts": "data_hora_leitura", "rms_accel": "aceleracao_rms",
            "oa_velocity": "velocidade_global", "peak_accel": "pico_aceleracao",
            "temperature_c": "temperatura_c", "battery_v": "tensao_bateria_v",
        },
        values={},
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# OS — Brazilian work orders (canonical PT)
# ─────────────────────────────────────────────────────────────────────────────

def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _normalize_col(col: str) -> str:
    col = _strip_accents(col).strip().lower()
    col = re.sub(r"[^a-z0-9]+", "_", col).strip("_")
    return col.replace("data_", "dt_").replace("entrada_data", "entrada_dt")


def _parse_dates(s: pd.Series) -> pd.Series:
    # The CSV uses Brazilian dd/mm/yyyy.  An explicit format is required:
    # pandas' default month-first parsing silently turns 01/09/2021 into
    # 9 January 2021 (this affected the v1 benchmark).
    return pd.to_datetime(s.astype(str).str.strip(), format="%d/%m/%Y", errors="coerce").dt.date


def _parse_br_number(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def _load_os(paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    df = pd.read_csv(paths["os_csv"], sep=";", dtype=str)
    df.columns = [_normalize_col(c) for c in df.columns]
    rename = {"dt_entrada": "entrada_dt", "data_entrada": "entrada_dt"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip().replace({"nan": None, "": None})
    for c in ("entrada_dt", "dt_saida"):
        if c in df.columns:
            df[c] = _parse_dates(df[c])
    for c in ("km_atual", "hr_atual"):
        if c in df.columns:
            df[c] = _parse_br_number(df[c])
    df["ordem_de_servico"] = pd.to_numeric(df["ordem_de_servico"], errors="coerce").astype("Int64")
    # The Kaggle CSV ends with ~870 empty lines (only separators); they are not work orders.
    content = [c for c in df.columns if c != "ordem_de_servico"]
    df = df.dropna(subset=content, how="all").reset_index(drop=True)
    return {"os": df}


OS_EQUIPMENT_EN = {
    "CAMINHAO HIPERVACUO HIDROJATO": "HIGH VACUUM JETTER TRUCK",
    "CAMINHAO BASCULANTE": "DUMP TRUCK",
    "CAMINHAO PIPA": "WATER TANKER TRUCK",
    "CAVALO MECANICO": "TRACTOR UNIT",
    "CAMINHAO HIDROJATO": "JETTER TRUCK",
    "REBOQUE TANQUE": "TANK TRAILER",
    "CAMINHAO HIPERVACUO": "HIGH VACUUM TRUCK",
    "CAMINHAO VACUO": "VACUUM TRUCK",
    "CAMINHAO POLIGUINDASTE": "SKIP LOADER TRUCK",
    "CAMINHAO ROLL ON": "ROLL ON TRUCK",
    "VEICULO LEVE": "LIGHT VEHICLE",
    "PA CARREGADEIRA": "WHEEL LOADER",
    "ESCAVADEIRA HIDRAULICA": "HYDRAULIC EXCAVATOR",
    "RETRO CASE": "BACKHOE LOADER",
    "CAMINHAO MUNCK": "CRANE TRUCK",
    "REBOQUE CARROCERIA": "CARGO TRAILER",
    "PMP": "PMP",
}

OS = Dataset(
    name="os",
    canonical_lang="pt",
    tables=["os"],
    loader=_load_os,
    rules=(
        "- Use exatamente a tabela `os`; não use outros nomes de tabela.\n"
        "- Para contagens use COUNT(*).\n"
        "- Datas no padrão intervalar [início, fim): `entrada_dt >= DATE '2021-10-01' AND entrada_dt < DATE '2021-11-01'`.\n"
        "- Para filtros de texto use lower(), ex.: `lower(tipo_de_manutencao) = lower('Elétrico')`.\n"
    ),
    docs=[
        "A tabela `os` possui as colunas `ordem_de_servico`, `tag_equipamento`, `tipo_de_equipamento`, "
        "`tipo_de_evento`, `tipo_de_manutencao`, `km_atual`, `hr_atual`, `entrada_dt`, `hora_entrada`, "
        "`dt_saida` e `hora_saida`.",
        "Os 7 valores de `tipo_de_manutencao` são: Borracharia, Carroceria, Diversos, Elétrico, Hidráulico, Mecânico, PMP.",
        "Os 6 valores de `tipo_de_evento` são: Adequação, Calibragem, Corretiva, Lavagem, Lubrificação, Preventiva.",
        "A coluna `tipo_de_equipamento` contém categorias de veículos como CAMINHAO BASCULANTE, "
        "CAMINHAO HIPERVACUO HIDROJATO, ESCAVADEIRA HIDRAULICA, REBOQUE TANQUE e VEICULO LEVE.",
        "O dataset contém ordens de setembro/2021 a março/2022. Use intervalos: "
        "`entrada_dt >= DATE '2021-09-01' AND entrada_dt < DATE '2021-10-01'`.",
        "A coluna `dt_saida` armazena a data de saída do equipamento da oficina.",
        "Exemplo de contagem por tipo: `SELECT tipo_de_manutencao, COUNT(*) FROM os GROUP BY tipo_de_manutencao`.",
        "Exemplo multicondição: `SELECT COUNT(*) FROM os WHERE lower(tipo_de_evento) = lower('Corretiva') "
        "AND lower(tipo_de_manutencao) = lower('Elétrico')`.",
    ],
    columns=[
        dict(table="os", column="ordem_de_servico", type="VARCHAR", desc="número identificador da ordem de serviço"),
        dict(table="os", column="tag_equipamento", type="VARCHAR", desc="código (tag) do equipamento/veículo atendido"),
        dict(table="os", column="tipo_de_equipamento", type="VARCHAR", desc="categoria do veículo ou equipamento", samples=["CAMINHAO BASCULANTE", "VEICULO LEVE"]),
        dict(table="os", column="tipo_de_evento", type="VARCHAR", desc="tipo de evento da ordem", samples=["Corretiva", "Preventiva", "Lavagem"]),
        dict(table="os", column="tipo_de_manutencao", type="VARCHAR", desc="área da manutenção", samples=["Mecânico", "Elétrico", "Hidráulico", "PMP"]),
        dict(table="os", column="km_atual", type="NUMERIC", desc="quilometragem do veículo na entrada"),
        dict(table="os", column="hr_atual", type="NUMERIC", desc="horímetro do equipamento na entrada"),
        dict(table="os", column="entrada_dt", type="DATE", desc="data de abertura/entrada da ordem de serviço"),
        dict(table="os", column="hora_entrada", type="VARCHAR", desc="hora de entrada"),
        dict(table="os", column="dt_saida", type="DATE", desc="data de saída do equipamento"),
        dict(table="os", column="hora_saida", type="VARCHAR", desc="hora de saída"),
    ],
    to_other=SchemaMap(
        identifiers={
            "os": "work_orders",
            "ordem_de_servico": "work_order_id", "tag_equipamento": "equipment_tag",
            "tipo_de_equipamento": "equipment_type", "tipo_de_evento": "event_type",
            "tipo_de_manutencao": "maintenance_type", "km_atual": "current_km",
            "hr_atual": "current_hours", "entrada_dt": "entry_date",
            "hora_entrada": "entry_time", "dt_saida": "exit_date", "hora_saida": "exit_time",
        },
        values={
            "Borracharia": "Tire Service", "Carroceria": "Bodywork", "Diversos": "Miscellaneous",
            "Elétrico": "Electrical", "Hidráulico": "Hydraulic", "Mecânico": "Mechanical",
            "Adequação": "Adaptation", "Calibragem": "Tire Inflation", "Corretiva": "Corrective",
            "Lavagem": "Washing", "Lubrificação": "Lubrication", "Preventiva": "Preventive",
            **OS_EQUIPMENT_EN,
        },
    ),
)

DATASETS = {"os": OS, "pdm": PDM, "wise": WISE}


def check_translation_coverage(ds: Dataset, paths: Dict[str, str]) -> List[str]:
    """Categorical values present in the data but missing from the value map."""
    if not ds.to_other.values:
        return []
    missing = []
    frames = ds.loader(paths)
    for tname, df in frames.items():
        for c in df.columns:
            if df[c].dtype == object and df[c].nunique() <= 40:
                for v in df[c].dropna().unique():
                    if isinstance(v, str) and re.search(r"[A-Za-zÀ-ú]{3,}", v) and v not in ds.to_other.values:
                        missing.append(f"{tname}.{c} = {v!r}")
    return missing
