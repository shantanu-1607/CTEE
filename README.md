# Electrical load classification

Two independent models share this repository. The third model is deferred.

| Model folder | Classifier | Prediction task |
| --- | --- | --- |
| [models/timestamped-loads/](models/timestamped-loads/README.md) | Extra Trees, 400 trees | R/I/RC/RLC for a complete recording |
| [models/simulated-loads/](models/simulated-loads/README.md) | Two Histogram Gradient Boosting classifiers | Behaviour and circuit category for one simulated load |

Each model owns its code, input data, trained artifacts, tests, dependency files
and reports. The archived neural-network branch is unchanged and is not an
active third project in this layout.

## Quick start

Use Python 3.12 from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_model.py list
python run_model.py all info
python run_model.py all verify
python run_model.py all test
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The root dependency file includes each model's dependency file. Independent
model environments are also supported; the launcher prefers a model's own
`.venv` when present.

## Demonstrate to the professor

For the common feature extraction assignment, submit the
[consolidated Word report](docs/feature_assignment_submission.docx). It includes
the nine required sections in 19 pages, with formula references, verification
findings, class balance, ranking charts, voltage-response curves, feature-set
comparison, architecture, all three confusion matrices, accuracy bars, demo
commands and a proposed two-member review split. A page-by-page explanation is
in [the demonstration guide](docs/professor-demo.md).
The long calculated-value tables have been removed from Word and remain in CSV
evidence, together with all 274 input rankings and the 44 analytic checks.
The [complete feature catalogue](docs/feature_assignment_feature_catalogue.csv)
and [Python verification implementation](docs/feature_assignment_analysis.py)
provide supporting evidence. See the checklist below for all output locations.

Start with [the presentation checklist](docs/SHOW-FIRST.md), then open
[the illustrated presentation](docs/professor-presentation.pdf) in Preview.
It includes the architectures, feature experiment, evaluation charts, confusion
matrices and the live demonstration sequence. The ten standalone figures stay
beside each model's saved results; no model or dataset was moved for this update.

```sh
python run_model.py simulated demo
python run_model.py timestamped demo
```

Each demonstration shows saved results, verifies the trained artifact and
predictions, then performs live inference on a small unlabelled development
example. It writes a new probabilities CSV under that model's `outputs/demo/`.
It does not retrain or overwrite the saved result records.

Use `python run_model.py all demo` to run both. The complete presentation
sequence, architecture diagrams, file roles, training commands and caveats are
in the [professor demonstration guide](docs/professor-demo.md).

## Saved results

| Model | Evaluation | Accuracy |
| --- | --- | ---: |
| Timestamped | Saved evaluation on held-out houses | 93.95% (202/215 recordings) |
| Simulated, final 26 features | Mean development validation, both labels correct | 96.98% |
| Simulated, final 26 features | Previously examined holdout, descriptive re-evaluation, both correct | 97.17% (3,401/3,500 loads) |

The timestamped holdout was re-evaluated after a duplicate-group correction.
The simulated holdout had been examined for the earlier model and is not a
fresh independent test. The two tasks/datasets differ, so their raw accuracies
do not rank the classifiers against one another.

- [Timestamped report](models/timestamped-loads/runs/timestamped/report.md)
- [Timestamped result figure](models/timestamped-loads/runs/timestamped/test_results.png)
- [Workbook final report](models/simulated-loads/runs/final-20261127/report.md)
- [Workbook final confusion matrices](models/simulated-loads/runs/final-20261127/confusion_matrices.png)

The workbook model uses only the supplied simulated dataset. Its final pipeline
retains all 19 original inputs plus seven calculated features. Real-appliance
performance has not been established. The timestamped model uses the previously
supplied recording features and annotations; neither model is a validated
future-demand forecasting system.

## Repository layout

```text
CTEE/
  README.md
  run_model.py                    Shared command launcher, no model logic
  requirements.txt                Optional shared environment
  .github/workflows/tests.yml      Separate test jobs for each model
  docs/
    SHOW-FIRST.md                  Files and pages to show the professor
    professor-presentation.pdf     Illustrated presentation with verified charts
    professor-demo.md              Demo, architectures and file map
    build_professor_presentation.py Rebuild charts/PDF from saved results
    presentation_data.json         Chart values and independent numerical checks
    organization-verification.json File preservation checks
  models/
    timestamped-loads/
      README.md
      pyproject.toml
      requirements.txt
      load_classifier/
      data/
      examples/
      runs/timestamped/
      tests/
      scripts/
      docs/
      outputs/
    simulated-loads/
      README.md
      pyproject.toml
      requirements.txt
      workbook_classifier/
      data/
      examples/
      runs/final-20261127/
      runs/workbook-20261127/       Preserved earlier experiment
      runs/feature-study-20261127/  Preserved feature comparison
      tests/
      outputs/
```

Model-local CLI commands are run from the respective model folder. From the
repository root, use `run_model.py` so relative paths and imports stay isolated.
Large raw recording CSVs, caches, virtual environments and live demo outputs
are ignored by Git. Prepared recording summaries and saved models are included.

## Repeat training without overwriting results

```sh
python run_model.py simulated reproduce --run runs/professor-reproduction
python run_model.py timestamped reproduce --run runs/professor-reproduction
```

Reproduction destinations must be new directories inside the selected model's
`runs/`. Re-evaluating an old holdout does not create a fresh independent test.
Load only trusted model files; the saved joblib artifacts use Python pickle.
