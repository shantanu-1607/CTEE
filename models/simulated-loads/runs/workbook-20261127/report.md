# Simulated electrical load model

Selected model: **boosting_response**. Trained on 13,300 rows; evaluated once on 3,500 later-date rows.

| Target | Accuracy | Macro-F1 | Majority baseline accuracy |
| --- | ---: | ---: | ---: |
| behaviour | 99.26% | 0.9925 | 32.29% |
| circuit | 98.06% | 0.9805 | 13.43% |

Both labels correct: **97.31%** (3,406/3,500).

## Data and validation

The supplied workbook describes simulated loads. CC/CP/CZ behaviour and seven circuit labels were produced by its simulation. According to the workbook documentation, source load profiles supplied size and time context, rather than measured labels. Those external profiles were not independently verified here. No generator script or raw waveform was supplied with this workbook.

The workbook SHA-256 is `d03aa7ebf6d6c0f4a0118d9bc91b4cb0d2ab00282df8da4fdf622c95f5686b9f`. Its 16,800 rows contain all 21 label pairs, 800 rows per pair, with no missing electrical values, duplicate input rows, or reused (source timestamp, source column) readings.

August 1–24, 2022 is development data. August 25–31 is the reserved test set. All samples from a calendar date remain together. Four expanding-window validation folds use strictly earlier dates for training. Six predefined candidates were compared using the mean of behaviour and circuit macro-F1, averaged equally over folds. Selection and final fitting occurred before test scoring. The saved model remains fitted only on development data.

Selected mean validation macro-F1: **0.9839**. See comparison.csv and cv_folds.csv for all candidates and folds.

## Inputs and model

The model predicts two labels from one load's complete four-level voltage sweep. It is an offline load classifier. It requires measurements at approximately 90%, 95%, 100%, and 105% voltage, including positive RMS current and real power. It does not forecast future demand.

Nineteen electrical columns are allowed. V_L2, I_L2 and P_L2 are exact duplicates of Vrms, Irms and P and are excluded. The response variants add 13 row-local features: current/power log-voltage slopes and fit errors, normalized current/power at three sweep levels, harmonic ratio, and phase sine/cosine. Feature engineering never reads labels or other samples. A median imputer is fitted inside each training fold. Metadata, timestamps, hour, sample ID, source columns and normal/tough condition never enter the classifier.

## Per-class results

| Target | Class | Precision | Recall | F1 | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| behaviour | CC | 0.9851 | 0.9920 | 0.9885 | 1130 |
| behaviour | CP | 0.9975 | 0.9951 | 0.9963 | 1223 |
| behaviour | CZ | 0.9947 | 0.9904 | 0.9926 | 1147 |
| circuit | R | 1.0000 | 0.9981 | 0.9990 | 515 |
| circuit | L | 0.9957 | 0.9957 | 0.9957 | 470 |
| circuit | C | 0.9819 | 1.0000 | 0.9909 | 488 |
| circuit | RL | 0.9867 | 0.9924 | 0.9895 | 523 |
| circuit | RC | 0.9331 | 0.9944 | 0.9628 | 533 |
| circuit | LC | 0.9958 | 0.9734 | 0.9845 | 488 |
| circuit | RLC | 0.9777 | 0.9068 | 0.9409 | 483 |

## Condition breakdown

| Condition | Rows | Behaviour accuracy | Circuit accuracy | Both correct |
| --- | ---: | ---: | ---: | ---: |
| normal | 1729 | 99.77% | 98.21% | 97.98% |
| tough | 1771 | 98.76% | 97.91% | 96.67% |

## Limits and uncertainty

These scores measure agreement with labels from this simulator. They do not establish performance on physical appliances or prove circuit identifiability from these measurements. Later source dates test separation within the same simulation and one calendar month, not independent future field measurements. Circuit errors and every test prediction are retained.

Approximate 95% accuracy intervals from 2,000 resamples of the seven whole test dates:

- behaviour: 99.00%–99.51%
- circuit: 97.51%–98.59%
- joint: 96.55%–97.99%

Seven dates provide limited uncertainty evidence. Probabilities have not been independently calibrated. Additional tuning should use development data; a fresh external test set is needed for claims after substantial model development.

## Verification

Run `python -m workbook_classifier verify --run runs/workbook-20261127` to replay held-out predictions, recount scores, check source/model fingerprints and confirm inference ignores labels and metadata. Add `--refit` to check deterministic training against the saved model. Evidence is saved in verification.json.
