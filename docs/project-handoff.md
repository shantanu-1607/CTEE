# Current project handoff

Updated: 29 November 2026.

The project keeps three dataset projects in one repository:
<https://github.com/shantanu-1607/CTEE>.

1. **Excel** — `models/simulated-loads/`: supplied timestamped workbook,
   16,800 simulated loads, final 26-feature pipeline with two Histogram Gradient
   Boosting classifiers for behaviour and circuit labels. Both labels correct
   on 97.17% of the previously examined holdout; this is descriptive re-evaluation.
2. **Drive** — `models/timestamped-loads/`: JSON labels plus Drive feature CSV,
   1,074 recordings from 55 houses, 184 timestamp-aware summaries plus 64 missing
   flags, 400-tree Extra Trees. Held-out-house accuracy 93.95%; evaluation was
   repeated after a duplicate-group correction.
3. **ZIP** — `models/model3_khusboo/forecasting/`: supplied building measurements,
   hourly gradient boosting and monthly ridge demand forecasts. 2017 MAE is
   2.749 kW hourly and 2.127 kW monthly. Forecasting is the current ZIP objective;
   circuit/behaviour labels are absent. The old building-identity SVM is removed.

Excel and Drive were trained on the original laptop. ZIP was developed on the
other device and is now included in this checkout. Multiple targets, forecast
horizons and evaluation/operational fits are parts of these three projects.
Do not count historical experiments as additional current projects.

Read the root README for environments, limitations, report links and the current
folder layout. The root `run_model.py` lists and verifies all three projects.
ZIP uses a separate environment with scikit-learn 1.7.1; Excel/Drive use 1.8.0.
Do not overwrite saved artifacts or select features using holdout scores.
Numerical comparisons supporting the report remain without older fitted models.

Students: Shantanu Singh, BTECH/10232/24; Aanyaa Sinha, BTECH/10789/24.
Institution and supervisor details have not been confirmed. Explain the models
in simple language, report honest limitations and retain reproducible results.
