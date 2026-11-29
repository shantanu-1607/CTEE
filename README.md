# Electrical load models

This repository keeps exactly three dataset projects: **Excel**, **Drive** and **ZIP**.
Earlier fitted alternatives and the abandoned ZIP building-recognition experiment
have been removed from the current files. Existing Git history remains available.

| Project | Folder | Current model and output |
| --- | --- | --- |
| Excel | [models/simulated-loads](models/simulated-loads/README.md) | Final 26-feature Histogram Gradient Boosting pipeline; behaviour CC/CP/CZ and seven circuit categories |
| Drive | [models/timestamped-loads](models/timestamped-loads/README.md) | 400-tree Extra Trees classifier; R/I/RC/RLC per complete recording |
| ZIP | [models/model3_khusboo](models/model3_khusboo/README.md) | Building demand forecasting: hourly gradient boosting and monthly ridge regression, with hourly peak flags |

A project can contain more than one estimator: Excel has one classifier per target,
and ZIP has hourly/monthly models with separate evaluation and operational fits.
These are parts of their respective projects, not additional dataset projects.
The ZIP data does not provide verified circuit/behaviour labels; its forecasts do
not fulfil the same prediction task as the Excel and Drive classifiers.

## Set up and run

Use Python 3.12 for Excel and Drive:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

ZIP requires a separate environment because its saved models use scikit-learn
1.7.1, while Excel and Drive use 1.8.0. Python 3.12 or 3.13 can run its pinned
packages; the original ZIP training used 3.13.3.

```sh
python3.12 -m venv models/model3_khusboo/.venv
models/model3_khusboo/.venv/bin/python -m pip install -r models/model3_khusboo/requirements.txt
python run_model.py list
python run_model.py all info
python run_model.py all test
python run_model.py all verify
```

On Windows, use the corresponding `Scripts/python.exe` and activation paths.
The launcher selects ZIP's separate environment automatically. Verification
replays saved predictions and checks results without retraining or rewriting
saved artifacts. To demonstrate inference:

```sh
python run_model.py simulated demo
python run_model.py timestamped demo
python run_model.py zip demo
```

`simulated` means Excel and `timestamped` means Drive in the launcher. ZIP's demo
replays forecasts from the dataset endpoint in January 2018, not present-day
forecasts. Demo outputs go to ignored model-local `outputs/demo/` directories.

## Current results

| Project | Evaluation | Saved result |
| --- | --- | --- |
| Excel | Previously examined holdout, descriptive re-evaluation | Both labels correct: 97.17% (3,401/3,500) |
| Drive | Held-out houses, re-evaluated after duplicate-group correction | Accuracy: 93.95% (202/215) |
| ZIP hourly | Retrospective 2017 demand forecast | MAE: 2.749 kW; WAPE: 12.19% |
| ZIP monthly | Retrospective 2017 demand forecast | MAE: 2.127 kW; WAPE: 9.10% |

Excel is simulated; real-appliance performance has not been established. Drive
predicts supplied annotations, not independently verified circuit topology.
ZIP's 2017 data had previously been inspected for an abandoned experiment.
Its monthly forecast is effectively tied with the seasonal baseline and has
worse RMSE. Do not convert WAPE to accuracy or rank these different tasks by
comparing their headline scores.

## Reports and chart data

- [Excel final model report](models/simulated-loads/runs/final-20261127/report.md)
- [Drive final model report](models/timestamped-loads/runs/timestamped/report.md)
- [Drive Word report](models/timestamped-loads/outputs/timestamped-report-20261127/electrical_load_classification_report.docx)
- [Drive Excel chart data](models/timestamped-loads/outputs/timestamped-report-20261127/chart_data.xlsx)
- [ZIP forecast report](models/model3_khusboo/forecasting/outputs/report.md)
- [ZIP Excel results and charts](models/model3_khusboo/forecasting/outputs/forecast_results.xlsx)
- [Excel/Drive feature assignment Word report](docs/feature_assignment_submission.docx)
- [Presentation checklist](docs/SHOW-FIRST.md)
- [Current project handoff](docs/project-handoff.md)

The existing consolidated feature-assignment report and presentation cover
Excel and Drive. ZIP has its own forecast report and workbook. Numerical
comparisons used to explain Excel feature improvements remain under
`models/simulated-loads/outputs/development-comparison/`, without older trained
models. Model comparisons are evaluation evidence, not additional active models.

## Layout

```text
models/
  simulated-loads/                Excel data, code, final model, results and tests
    runs/final-20261127/           Only retained fitted Excel experiment
    outputs/development-comparison/  Numerical evidence for feature comparisons
  timestamped-loads/              Drive data, code, final model, results and tests
    runs/timestamped/             Only retained fitted Drive experiment
  model3_khusboo/                 ZIP project and source audit
    results/dataset_audit.json    Original archive fingerprint and inspection
    forecasting/                 Current code, saved forecasts, models and reports
      artifacts/                 Evaluation and operational bundles/preprocessing
      results/                   Source aggregates, predictions and metrics
      outputs/                   Report, charts and workbook
```

Each project keeps its own data, dependencies, preprocessing and model artifacts.
Do not overwrite the saved experiments when reproducing training. Use the
model-local README commands and new output directories. Load only trusted joblib
files. The large Drive raw CSV and original ZIP remain outside Git; prepared
features/aggregates and source fingerprints are included.
