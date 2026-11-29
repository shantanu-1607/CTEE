# Final simulated electrical load classifier

This model is contained in `models/simulated-loads/` inside the shared CTEE
repository. Its data, code, dependencies, tests and results are independent of
the other models. Run the commands below from this folder.

The final model is **`runs/final-20261127/model.joblib`**. The prediction command
uses it by default. Earlier model runs remain preserved as experiment history.

## Final feature set

The classifier receives **26 features: all 19 original electrical inputs plus
7 calculated features**, reduced from the earlier 32-feature representation.

| Retained addition | Meaning |
| --- | --- |
| current_voltage_exponent | Current response to voltage, fitted in log space |
| power_voltage_exponent | Real-power response to voltage, fitted in log space |
| harmonic_ratio | Current distortion divided by voltage distortion |
| current_relative_L0 | Current at about 90% voltage divided by normal current |
| power_relative_L0 | Power at about 90% voltage divided by normal power |
| current_relative_L3 | Current at about 105% voltage divided by normal current |
| power_relative_L3 | Power at about 105% voltage divided by normal power |

The two response-fit errors, two phase encodings and two 95%-level response
ratios were removed from the classifier. No ID, timestamp, hour, label,
normal/tough flag or source-generation field enters the classifier.

Both targets are retained: behaviour **CC/CP/CZ**, and circuit
**R/L/C/RL/RC/LC/RLC**. The saved pipeline contains feature calculation and
selection, training-median imputation, and one histogram gradient boosting
classifier for each target.

## Results

| Evaluation | Behaviour accuracy | Circuit accuracy | Both labels correct |
| --- | ---: | ---: | ---: |
| Development validation, mean over four folds | 99.18% | 97.79% | 96.98% |
| Previously examined holdout, descriptive re-evaluation | 99.23% | 97.94% | 97.17% |

Eight declared configurations with six or seven additions were compared using
the same classifier settings and the same four expanding-date development
folds. Selection maximized mean macro-F1 across both targets and folds. The
selected validation mean macro-F1 is **0.9847**. No target accuracy was imposed.

The original 19-feature baseline had 89.73% joint validation accuracy; the
earlier 32-feature version had 96.83%. These reference figures use the same
classifier and folds. Small differences do not establish statistical significance.

The final model is fitted on all **13,300 development rows**, August 1–24, 2022.
The 3,500 August 25–31 rows remain excluded from training. That holdout had
already been examined for the earlier model, so its current score is **not a
fresh independent test**. Compact features were selected using development
folds before the descriptive holdout re-evaluation. Repeated development
comparisons can also make validation results optimistic.

## Use

From the repository root, enter this folder and create a separate Python 3.12 environment:

```sh
cd models/simulated-loads
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m workbook_classifier verify-final --refit
python -m workbook_classifier predict --input examples/loads.csv --output predictions.csv
```

The five example loads come from development data and have labels removed.
They demonstrate inference, rather than provide an independent evaluation.
Prediction refuses to overwrite an existing output.

Provide these **19 measured input columns** in a CSV, with the same units and
measurement procedure as the workbook. The seven additions are calculated
internally.

```text
Vrms, Irms, P, Q1, S, PF, phi_deg, Zmag, THD_V, THD_I,
V_L0, I_L0, P_L0, V_L1, I_L1, P_L1, V_L3, I_L3, P_L3
```

`sample_id` is optional and is copied to the predictions. The output contains
both predicted labels and their class probabilities. These probabilities
are not independently calibrated. Load only trusted joblib files.

RMS voltage, current, real power and impedance must be positive. Power factor
must be in 0–1 and distortion values nonnegative. Missing columns, infinity
and completely empty rows cause errors. Partially missing values use training
medians, but severely incomplete sweeps have not been validated separately.
The exact duplicate source columns V_L2, I_L2 and P_L2 are unnecessary.

## Reproduce the final model

Use a new output directory inside this model folder:

```sh
python -m workbook_classifier finalize --run runs/final-reproduction
python -m workbook_classifier verify-final --run runs/final-reproduction --refit
```

Finalization refuses a populated directory. It writes the candidate list before
fitting, compares development folds, freezes the selection, fits the model,
and then performs the explicitly labelled holdout re-evaluation. Verification
recounts scores, checks the feature budget and source/model fingerprints,
replays saved predictions, and optionally repeats final training.

Each target uses 250 boosting iterations, at most 15 leaves, learning rate 0.07,
L2 regularization 1, no early stopping and seed 42.

## Files

```text
workbook_classifier/             Independent training and inference package
tests/                          Feature, leakage, selection and inference tests
requirements.txt                Pinned environment for this model
pyproject.toml                  Independent package and test configuration
data/workbook/source.xlsx       Unchanged supplied workbook
examples/loads.csv              Five unlabelled development examples
runs/final-20261127/
    model.joblib                Final preprocessing and two-target classifier
    selection.json              Retained columns and frozen selection
    features.csv                All 26 model features
    comparison.csv              Eight compact candidate configurations
    cv_folds.csv                Per-fold validation scores
    cv_predictions.csv          Every development validation answer
    protocol.json               Candidate list and evaluation disclosures
    audit.json                  Source checks and fold boundaries
    splits.csv                  Unchanged partition assignments
    training.json               Model fingerprint and actual input count
    test_predictions.csv        Descriptive reused-holdout predictions/probabilities
    test_metrics.json           Per-class scores, conditions and uncertainty
    confusion_matrices.png      Reused-holdout confusion matrices
    report.md                   Final method, results and limitations
    verification.json           Replay, recount and deterministic-refit evidence
    isolation_verification.json Existing repository/history preservation checks
runs/workbook-20261127/          Archived initial 32-feature experiment
runs/feature-study-20261127/     Archived 19-configuration feature study
```

The old `train`, `evaluate` and `verify` commands retain the original 32-feature
workflow. Use `finalize` and `verify-final` for the final compact version.
To inspect an earlier model, pass its path explicitly with `predict --model`.

## Dataset scope

Only the supplied workbook is used. Its documentation describes **simulated
electrical loads and simulated behaviour/circuit labels**. The source profiles
provide size/time context; they do not establish measured electrical labels.
No external dataset, generator script or raw waveform is substituted.

The unchanged workbook SHA-256 is
`d03aa7ebf6d6c0f4a0118d9bc91b4cb0d2ab00282df8da4fdf622c95f5686b9f`.

This is an offline classifier requiring a complete voltage sweep. Real measured
appliance performance has not been established. Fewer features do not change
the origin of the data.
