# Files to show the professor

The repository now keeps three projects: Excel, Drive and ZIP. The existing Word
submission and PDF below cover Excel and Drive. For ZIP, open its
[forecast report](../models/model3_khusboo/forecasting/outputs/report.md) and
[Excel results](../models/model3_khusboo/forecasting/outputs/forecast_results.xlsx),
then run `python run_model.py zip info` and `python run_model.py zip demo`.
The abandoned ZIP building classifier and superseded fitted Excel alternatives
are removed. ZIP forecasts do not predict circuit/behaviour labels.


## Current assignment submission

Open **[the consolidated Word submission](feature_assignment_submission.docx)**
for the feature extraction and dataset analysis assignment. It includes all nine
requested sections: Introduction, Objective, Dataset and Feature Design,
Literature Survey, Literature Summary and Research Gap, The Solution, Architecture,
Conclusion and References. It contains concise formulas, Python examples,
verification findings and feature-ranking charts. Full calculated-value listings
are retained separately in the CSV evidence, not printed in the report.

The report now embeds seven figures: class balance, both feature rankings,
voltage-response curves, the controlled feature comparison, architecture, and
a results panel with all three confusion matrices and saved accuracy scores.
For a page-by-page explanation and rehearsal pitch, use the assignment-report
walkthrough in [professor-demo.md](professor-demo.md).

The report follows the supplied college-report reference, with revised prose,
a cover page, blue headings and all nine required sections. The visually
checked report has **19 pages**, including cover and references:

| Pages | What to show |
| --- | --- |
| 1 to 2 | Cover, group names and contents |
| 3 | Introduction and objective |
| 4 to 5 | Datasets, timestamps, features and class balance |
| 6 to 8 | Key formulas and their meaning |
| 9 | Python example, verification summary and discrepancies |
| 10 to 11 | Feature ranking and charts |
| 12 | Literature and research gap |
| 13 | Voltage response and the 19/26/32-feature experiment |
| 14 to 15 | Classifiers, saved metrics and architecture |
| 16 | Three confusion matrices, accuracy bars and error interpretation |
| 17 | Demo commands, code guide, conclusion and proposed review split |
| 18 to 19 | References |

The existing `build_feature_assignment_document.py` produces the base technical
report. `revise_feature_assignment_report.py --compact --reference /path/to/reference.docx`
applies the supplied format and the concise content in
`compact_feature_assignment_content.py` to the existing submission.
The reference file is kept unchanged.
`build_compact_report_graphs.py` draws the compact feature-comparison and results
panels from existing scores and independently recounted prediction files.

- [Complete feature catalogue](feature_assignment_feature_catalogue.csv): all
  274 fitted input columns, with formulas, units, example values and ranking.
- [Independent Python analysis](feature_assignment_analysis.py): recomputes
  features, runs analytic checks and ranks using development folds only.
- [Expected value checks](feature_assignment_analytic_tests.csv): 44 passing
  tests, including RMS, power, harmonics, quantiles and ideal response slopes.
- [Source identity checks and discrepancies](feature_assignment_verification.csv).

Full calculated values are in
[timestamped model outputs](../models/timestamped-loads/outputs/assignment_model_feature_values.csv)
and [workbook model outputs](../models/simulated-loads/outputs/assignment_model_feature_values.csv).
The Word document proposes a review split between Shantanu Singh and Aanyaa
Sinha; each member should review their assigned material before submission.
The proposal does not claim completed individual contributions.

For the live model demonstration, continue with the earlier presentation below.

Everything stays inside the existing local CTEE folder. The trained models,
source data and earlier results remain in their existing locations.

## Open these three items

1. **[professor-presentation.pdf](professor-presentation.pdf)** - the main visual presentation. Open it in Preview on the Mac. It contains the architecture, verified charts, results, errors, limitations and demo commands.
2. **[run_model.py](../run_model.py)** - the live demonstration launcher. Run it in Terminal using the commands below.
3. **[professor-demo.md](professor-demo.md)** - your detailed reference for classifier explanations, rehearsal steps and the role of every code file.

Do not present a `model.joblib` file as source code. It stores the trained
parameters and pipeline; open the Python files below to explain the implementation.

## Page order for the presentation

| PDF page | Show | Explain |
| --- | --- | --- |
| 1 | Project and dataset overview | Two independent tasks, two model folders |
| 2 | Workbook architecture and retained features | 19 original + 7 calculated = 26 model inputs; two gradient boosting estimators |
| 3 | Final workbook results | Development validation and previously examined holdout are separate evaluations |
| 4 | Feature experiment | Same classifier/folds: joint validation accuracy increased from 89.73% to 96.98% |
| 5 | Workbook confusion matrices | Diagonal = correct; 38 RLC loads were predicted as RC |
| 6 | Class recall | RLC recall is 90.48%; headline accuracy does not describe every class equally |
| 7 | Conditions and validation folds | Normal/tough behaviour and the four development validation results |
| 8 | Initial classifier comparison | Why gradient boosting was chosen among the tested pipelines |
| 9 | Timestamped model results | Separate Extra Trees task; 93.95% accuracy on 215 held-out-house recordings |
| 10 | Terminal demonstration and code | Verify saved results, then predict unlabelled examples |

For a short presentation, prioritize pages **1, 2, 3, 4, 5 and 10**. Show page 9
when discussing the second model. Keep the remaining pages for questions.

## Live commands on this Mac

```sh
cd /Users/shantanusingh/Documents/ChatGPT/CTEE
source .venv/bin/activate
open docs/professor-presentation.pdf
python run_model.py list
python run_model.py simulated demo
python run_model.py timestamped demo
```

Each demo prints saved results, verifies their consistency with the trained
model, and generates live predictions on the small unlabelled development
examples. Those examples demonstrate inference; they are not another test set.
Fresh output CSVs are stored under the selected model's `outputs/demo/`.

If asked to demonstrate reproducibility:

```sh
python run_model.py simulated verify --refit
```

This repeats the final training configuration and checks its predictions
without replacing the saved model or verification record. Ordinary inference
does not need retraining.

## Open these source files when asked about implementation

Start with the workbook model, under `models/simulated-loads/workbook_classifier/`:

1. **[data.py](../models/simulated-loads/workbook_classifier/data.py)** - reads and validates inputs, defines targets and the date splits.
2. **[features.py](../models/simulated-loads/workbook_classifier/features.py)** - the feature formulas and retained-column selection.
3. **[experiment.py](../models/simulated-loads/workbook_classifier/experiment.py)** - `candidates()` defines `boosting_response`, including `HistGradientBoostingClassifier`; also contains metrics and CSV inference.
4. **[compact.py](../models/simulated-loads/workbook_classifier/compact.py)** - the eight six/seven-feature candidates, validation selection, final fitting and verification.
5. **[__main__.py](../models/simulated-loads/workbook_classifier/__main__.py)** - the CLI used by the launcher.

For the timestamped classifier, start with
[models.py](../models/timestamped-loads/load_classifier/models.py) and its
`extra_trees_half` setting, then
[features.py](../models/timestamped-loads/load_classifier/features.py) for
recording summaries. The complete file map is in the detailed guide.

## Supporting evidence if the professor asks

- [Exact final 26-feature list](../models/simulated-loads/runs/final-20261127/features.csv)
- [Eight compact candidate configurations and scores](../models/simulated-loads/runs/final-20261127/comparison.csv)
- [Final workbook report](../models/simulated-loads/runs/final-20261127/report.md)
- [Every workbook holdout answer and probability](../models/simulated-loads/runs/final-20261127/test_predictions.csv)
- [Workbook fixed-seed verification](../models/simulated-loads/runs/final-20261127/verification.json)
- [Timestamped report](../models/timestamped-loads/runs/timestamped/report.md)
- [Presentation chart data and independent recount checks](presentation_data.json)

The existing [timestamped Word report](../models/timestamped-loads/outputs/timestamped-report-20261127/electrical_load_classification_report.docx)
and [editable chart workbook](../models/timestamped-loads/outputs/timestamped-report-20261127/chart_data.xlsx)
cover that model only. They are not reports for the final workbook classifier.

## Standalone chart files

Workbook charts are stored beside the final model in
`models/simulated-loads/runs/final-20261127/`:

- [Architecture](../models/simulated-loads/runs/final-20261127/presentation_architecture.png)
- [Validation and reused-holdout results](../models/simulated-loads/runs/final-20261127/presentation_results.png)
- [Controlled feature comparison](../models/simulated-loads/runs/final-20261127/presentation_feature_effects.png)
- [Confusion matrices](../models/simulated-loads/runs/final-20261127/presentation_confusion_matrices.png)
- [Per-class recall](../models/simulated-loads/runs/final-20261127/presentation_class_recall.png)
- [Normal/tough conditions and validation folds](../models/simulated-loads/runs/final-20261127/presentation_conditions_and_folds.png)
- [Initial pipeline comparison](../models/simulated-loads/runs/final-20261127/presentation_classifier_selection.png)

Timestamped charts are stored beside its trained model:

- [Architecture](../models/timestamped-loads/runs/timestamped/presentation_architecture.png)
- [Confusion matrix and class recall](../models/timestamped-loads/runs/timestamped/presentation_results.png)
- [House-grouped classifier comparison](../models/timestamped-loads/runs/timestamped/presentation_classifier_selection.png)

These charts were generated from saved scores and predictions. They do not
introduce new training experiments or invented epoch-by-epoch learning curves.

## Statements to keep accurate

- The workbook describes simulated electrical loads. The final model has not been validated on real measured appliances.
- Its holdout was previously inspected; report the final holdout score as descriptive re-evaluation, not a fresh independent test.
- The timestamped evaluation was repeated after a duplicate-group correction.
- Training fit is 100% for the final workbook model. Validation and evaluation results, together with their limitations, are the performance evidence.
- Seven additions narrowly exceeded the strongest six-addition candidate. No statistical superiority or globally optimal feature subset has been established.
- The two model tasks and datasets differ. Their raw accuracy numbers are not a fair head-to-head classifier ranking.
