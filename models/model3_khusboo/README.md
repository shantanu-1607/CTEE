# ZIP dataset: building demand forecasting

This is one of the three retained dataset projects, alongside the Excel and
Drive classifiers. Its current work is under [forecasting/](forecasting/README.md).
The abandoned Academic/Facilities/Mess SVM classifier and its fitted artifacts,
results and reports have been removed from the current project files.

The current ZIP task forecasts tomorrow's 24 hourly mean-power values and the
next three months' average power for three known buildings. Hourly demand uses
gradient boosting; monthly demand uses ridge regression. Peak flags are derived
using development-data 90th-percentile thresholds. These are components of one
ZIP project, not three independent dataset projects.

The source ZIP does not contain verified R/L/C/RL/RC/LC/RLC or CC/CP/CZ labels.
No circuit/behaviour classification accuracy is claimed for this dataset.

- [Method, setup and inference commands](forecasting/README.md)
- [Forecast report and results](forecasting/outputs/report.md)
- [Excel data and editable charts](forecasting/outputs/forecast_results.xlsx)
- [Original source audit](results/dataset_audit.json)
- [Forecast protocol](forecasting/results/protocol.json)

Use a separate environment with the pinned [requirements](requirements.txt),
which include scikit-learn 1.7.1. The original training used Python 3.13.3;
Python 3.12 also runs the saved-model verification and tests.

```sh
python3.12 -m venv models/model3_khusboo/.venv
models/model3_khusboo/.venv/bin/python -m pip install -r models/model3_khusboo/requirements.txt
python run_model.py zip info
python run_model.py zip test
python run_model.py zip verify
python run_model.py zip demo
```

Run these from the repository root; on Windows use `Scripts/python.exe`.
Saved models and predictions are unchanged by the repository cleanup. The raw
ZIP is not uploaded; its exact SHA-256 remains in the audit and forecast protocol.
Evaluation artifacts are fitted before 2017. Separate operational artifacts are
refitted through December 2017; they are needed to reproduce the issued January
2018 forecasts. Keep both sets so reported evaluation and operational inference
remain reproducible.

For deliberate training reproduction, copy this project into a fresh experiment
location. Preserve `results/dataset_audit.json` at the project root, clear only
the copied `forecasting/results`, `forecasting/artifacts` and `forecasting/outputs`,
then run `forecasting/train_forecasts.py /path/to/_zip.zip` there with the pinned
environment. Never clear the retained experiment to reproduce it.
