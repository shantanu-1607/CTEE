# Feature additions and accuracy

The original model uses 19 electrical measurement columns plus 13 calculated features, for 32 model features. These calculations reuse the existing measurements; they add no new sensor data. Three duplicated workbook measurement columns are excluded.

## Added features

| Feature group | Count | Meaning |
| --- | ---: | --- |
| Voltage slopes | 2 | How current and real power change relative to voltage |
| Sweep fit errors | 2 | Departures from a simple log-voltage response |
| Relative responses | 6 | Current and power at 90%, 95%, 105% divided by their normal values |
| Harmonic ratio | 1 | Current distortion divided by voltage distortion |
| Phase encoding | 2 | Sine and cosine of the supplied phase angle |

## Controlled comparison

Every row below uses the identical histogram gradient boosting settings (250 iterations, 15 maximum leaves, learning rate 0.07, L2=1, seed 42), identical imputation pipeline, and the original four expanding-date development folds. Accuracy is the unweighted mean over the four folds. Both correct requires both labels to be correct on a row.

The original test results were already known before this study. This study does not score the test set again or use it to select features. All results here are development validation results, not fresh test estimates. No scores or labels were altered to obtain a lower result.

| Feature set | Features | Behaviour accuracy | Circuit accuracy | Both correct | Change in both-correct accuracy (percentage points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| original_19 | 19 | 95.84% | 93.70% | 89.73% | +0.00 |
| add_current_voltage_exponent | 20 | 98.52% | 93.47% | 92.06% | +2.33 |
| add_power_voltage_exponent | 20 | 97.78% | 93.56% | 91.42% | +1.68 |
| add_current_log_fit_error | 20 | 95.64% | 93.56% | 89.42% | -0.31 |
| add_power_log_fit_error | 20 | 95.81% | 93.59% | 89.55% | -0.18 |
| add_current_relative_L0 | 20 | 98.25% | 93.46% | 91.77% | +2.04 |
| add_current_relative_L1 | 20 | 94.58% | 93.43% | 88.31% | -1.43 |
| add_current_relative_L3 | 20 | 94.57% | 93.54% | 88.52% | -1.21 |
| add_power_relative_L0 | 20 | 98.06% | 93.41% | 91.54% | +1.81 |
| add_power_relative_L1 | 20 | 94.84% | 93.60% | 88.71% | -1.02 |
| add_power_relative_L3 | 20 | 95.01% | 93.46% | 88.76% | -0.97 |
| add_harmonic_ratio | 20 | 95.93% | 97.89% | 93.94% | +4.21 |
| add_sin_phase | 20 | 95.84% | 93.70% | 89.73% | +0.00 |
| add_cos_phase | 20 | 95.88% | 93.68% | 89.78% | +0.05 |
| group_voltage_slopes | 21 | 98.95% | 93.49% | 92.46% | +2.72 |
| group_sweep_fit_errors | 21 | 95.65% | 93.38% | 89.20% | -0.53 |
| group_relative_responses | 25 | 99.16% | 93.25% | 92.44% | +2.70 |
| group_phase_encoding | 21 | 95.88% | 93.68% | 89.78% | +0.05 |
| all_32 | 32 | 99.18% | 97.64% | 96.83% | +7.10 |

Adding all 13 features changes behaviour accuracy from 95.84% to 99.18%, circuit accuracy from 93.70% to 97.64%, and both-correct accuracy from 89.73% to 96.83% (+7.10 percentage points).

Each single-feature row adds only that feature to the original 19. Group rows add the named group to the original 19. The effects cannot be added together because features overlap in information and interact with the classifier. This study does not establish statistical significance or the contribution of removing one feature from the full model.

## Simpler baseline

baseline_19_features.joblib is a separately trained alternative using the original 19 features and the same gradient boosting settings. It is fitted on the 13,300 development rows. It has no new test score and does not replace the original model or its report.

Use fewer features when they meet a measurement, interpretability or deployment constraint. A lower number alone does not make accuracy more trustworthy. Because this dataset is simulated, real-world claims require independent measured data.

Example inference from models/simulated-loads/:

```sh
python -m workbook_classifier predict --model runs/feature-study-20261127/baseline_19_features.joblib --input examples/loads.csv --output baseline_predictions.csv
```

The shared input validator still requests the same 19 measured columns; only the added 13 calculations are excluded from this baseline's classifier. See verification.json for the control reproduction and development/test separation checks.
