# PT-Industrial-SQL

Benchmark, code and raw results for the paper

> **Text-to-SQL for Brazilian Portuguese Industrial Databases: A Controlled Study of Schema Language, Pipeline Components and Local Deployment**
> Christian Freitas, Didier A. Vega-Oliveros, Lilian Berton — Universidade Federal de São Paulo (UNIFESP)

The benchmark has **124 questions in Brazilian Portuguese** over three industrial maintenance databases, each paired with a verified gold SQL query. Every database is available with a **Portuguese and an English schema built from the same rows**, so that schema language is the only factor that changes between the two variants.

| Database | Description | Questions | Tables | Data |
|---|---|---|---|---|
| OS | Fleet maintenance work orders of a Brazilian sanitation company (real) | 44 | 1 | public, see [`data/`](data/README.md) |
| PdM | Microsoft Azure predictive-maintenance logs (simulated) | 52 | 4 | public, see [`data/`](data/README.md) |
| WISE | Telemetry of three wireless vibration sensors on industrial equipment (real) | 28 | 2 | not redistributed, see [`data/`](data/README.md) |

## Contents

```
t2sql_bench/          benchmark and pipeline (Python package)
  questions_os.py         OS questions, gold SQL, probe rows, few-shot pool
  questions_pdm_wise.py   PdM and WISE questions, gold SQL, probe rows, few-shot pools
  datasets.py             loaders, schema documentation, PT<->EN schema maps
  translate.py            identifier/value translation of SQL and text
  bench.py                gold verification (both schema variants, ties, probes)
  pipeline.py             LangGraph pipeline: generation, validation, DuckDB execution, retry
  llm.py                  API (OpenAI-compatible) and HuggingFace backends
  runner.py               resumable experiment runner (one CSV row per execution)
  evaluate.py             strict and relaxed execution accuracy, PCM
  rescore.py              offline re-scoring of a results CSV
  analysis.py             bootstrap CIs, McNemar + Holm, tables and figures
notebooks/benchmark_colab.ipynb   notebook used to run the main experiments on Google Colab
notebooks/qwen14b_colab.ipynb     notebook used to run Qwen2.5-14B-Instruct (separate results file, merged afterwards)
notebooks/qwen3_4b_colab.ipynb    notebook used to run Qwen3-4B, the multilingual counterpart of Tucano2 (same base model)
results/results.csv               all 13,392 executions of eleven models (one row per question x model x config x run)
report/relaxed, report/strict     tables (.csv, .tex) and figures for both forms of EX
```

## Reproducing

```bash
pip install -r requirements.txt
```

1. Download the OS and PdM files as described in [`data/README.md`](data/README.md).
2. Verify the gold queries:

```python
from t2sql_bench.bench import verify
paths = {"os_csv": "data/ordem_de_servico_da_manutencao_2021_bonisambiental.csv",
         "pdm_dir": "data", "wise_csv": "data/wisedata.csv"}
for db in ["os", "pdm"]:
    print(db, verify(db, paths, verbose=False))   # [] means no problems
```

3. Run models. API keys are read from the environment variables `OPENAI_API_KEY`, `GEMINI_API_KEY` and `MARITACA_API_KEY`; never write them in code.

```python
from t2sql_bench.runner import Runner
runner = Runner(paths, "results/my_results.csv")      # append-only and resumable
runner.run(["gpt-4.1-mini"], ["os", "pdm"], ["canonical", "translated"],
           ["full", "rag2sql"], runs=3)
```

4. Re-score and analyse:

```python
import pandas as pd
from t2sql_bench.rescore import Rescorer, relaxed_view
from t2sql_bench.analysis import Report

df = pd.read_csv("results/my_results.csv", keep_default_na=False, low_memory=False)
for c in ["ex", "ex_first", "valid", "run"]:
    df[c] = df[c].astype(int)
out = Rescorer(paths).rescore(df)
relaxed_view(out).to_csv("results/my_results_relaxed.csv", index=False)
Report.from_csv("results/my_results_relaxed.csv").write_all("report/mine")
```

The published tables and figures can be regenerated from `results/results.csv` without any model call: the `ex` column holds strict EX as recorded during the runs, and `ex_relaxed` / `ex_first_relaxed` hold relaxed EX.

## Configurations

| Configuration | Schema DDL | Rules | Document retrieval | Column + example retrieval | Validation | Retry |
|---|---|---|---|---|---|---|
| `llm_only` | ✓ | | | | | |
| `+rules` | ✓ | ✓ | | | | |
| `+rag` | ✓ | ✓ | ✓ | | | |
| `+validation` | ✓ | ✓ | ✓ | | ✓ | |
| `full` | ✓ | ✓ | ✓ | | ✓ | ✓ |
| `rag2sql` | | ✓ | | ✓ | ✓ | ✓ |

## Metrics

- **Strict EX**: the predicted result equals the gold result as a multiset of rows (row and column order ignored, float tolerance rel. 1e-3 / abs. 0.006).
- **Relaxed EX** (primary metric in the paper): as strict EX, but extra columns are allowed if a subset of the predicted columns matches the gold result, a timestamp at midnight equals the corresponding date, and 14 documented alternative gold queries are accepted (`rescore.alternatives`).
- **Empty-result questions** are scored on the original database and on a copy augmented with probe rows, so that a query returning nothing for the wrong reason fails.

## Notes

- Fixes made after the November 2026 runs are documented in the code: `evaluate.results_match_relaxed`, `rescore.alternatives`, and the `EXTRACT(... FROM column)` rule in `pipeline.validate`, which rejected 75 valid queries during the runs. The published results are those of the runs.
- Sabiá-3 and Sabiá-3.1 were deprecated by their provider before the runs and are marked as such in `llm.py`.

## Citation

If you use this benchmark, please cite the paper (citation to be added upon publication).
