# Final electrical load classifier

The final model uses **19 original inputs plus 7 calculated features (26 total)**. It contains two histogram gradient boosting classifiers, one for behaviour and one for circuit, with shared feature selection and training-median imputation.

## Retained additions

1. `current_voltage_exponent`
2. `power_voltage_exponent`
3. `harmonic_ratio`
4. `current_relative_L0`
5. `power_relative_L0`
6. `current_relative_L3`
7. `power_relative_L3`

All original 19 electrical inputs are retained. No ID, timestamp, hour, label or source-generation metadata is a predictor. Only the retained feature columns enter the classifier; see features.csv.

## Selection and training

Eight declared six/seven-addition configurations were compared using identical gradient boosting settings and the original four expanding-date development folds. Selection maximizes mean macro-F1 across the two targets and four folds. No target accuracy was imposed. The previous feature study informed the candidate list using development results. Repeated development comparisons can make validation results optimistic.

Selected configuration: `seven_outer_response`. The final pipeline was fitted on all 13,300 development rows (August 1–24, 2022), then saved. The 3,500 August 25–31 rows remain excluded from fitting. The source workbook, original split IDs and numerical development comparisons are preserved.

Each target uses 250 boosting iterations, at most 15 leaves, learning rate 0.07, L2 regularization 1, no early stopping and seed 42. Validation imputation is fitted separately inside each training fold.

## Results

| Evaluation | Behaviour accuracy | Circuit accuracy | Both labels correct | Mean target macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Development validation, mean of four folds | 99.18% | 97.79% | 96.98% | 0.9847 |
| Previously examined holdout, descriptive re-evaluation | 99.23% | 97.94% | 97.17% | 0.9857 |

The original 19-feature baseline had 89.73% mean validation accuracy for both labels together; the previous 32-feature model had 96.83%. These reference figures use the same classifier and folds.

The holdout had already been examined for the earlier 32-feature experiment. The retained features were frozen using development folds before this re-evaluation, but this is **not a fresh independent test**. Do not describe it as untouched. No test result was used to choose between compact candidates.

## Data limits

Only the supplied workbook is used. Its documentation describes simulated loads and simulated behaviour/circuit labels. This model predicts those annotations from a complete four-level voltage sweep; it is not a demand forecasting model. Real appliance performance has not been established. Class probabilities are uncalibrated. Full per-class scores, every holdout prediction and uncertainty estimates are saved separately. The whole-date bootstrap describes variability within the reused holdout and does not correct for repeated model development.

## Use

Run from models/simulated-loads/:

```sh
python -m workbook_classifier predict --input examples/loads.csv --output predictions.csv
python -m workbook_classifier verify-final --run runs/final-20261127 --refit
```

The model bundle contains the retained columns, trained imputer and both estimators. Its raw input schema stays at 19 measured columns; the extra features are calculated internally. Read verification.json for saved-prediction replay, independent recount, feature-count and reproducibility checks.
