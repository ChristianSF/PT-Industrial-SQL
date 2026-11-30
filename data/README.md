# Data

The raw data files are not redistributed in this repository. Place them in this folder with the file names below.

## OS — fleet maintenance work orders (public)

Source: Boni Ambiental, *Ordem de Serviço da Manutenção*, Kaggle —
https://www.kaggle.com/datasets/bonisvc/ordem-de-servico-da-manutencao

Expected file: `data/ordem_de_servico_da_manutencao_2021_bonisambiental.csv` (semicolon-separated). The loader parses dates as day/month/year and drops content-empty lines, leaving 1,023 work orders.

## PdM — Microsoft Azure predictive maintenance (public, simulated)

Source: Microsoft Azure, *Predictive Maintenance Dataset*, Kaggle —
https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

Expected files: `data/PdM_machines.csv`, `data/PdM_errors.csv`, `data/PdM_failures.csv`, `data/PdM_maint.csv`. The telemetry file is not used.

## WISE — vibration-sensor telemetry (not redistributed)

Readings of three Advantech WISE-2410 wireless vibration sensors installed on industrial equipment, collected between 1 and 9 November 2025. The data come from an industrial partner and are not redistributed; they may be made available upon reasonable request to the authors, subject to the partner's agreement.

The questions, gold queries, schema documentation and translation maps for WISE are included in `t2sql_bench/`, and the per-question results are included in `results/results.csv`. The loader (`datasets.py`, `_load_wise`) documents the expected file format: `data/wisedata.csv`, semicolon-separated, without header.
