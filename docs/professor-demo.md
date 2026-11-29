> Current scope: three dataset projects are retained. This guide and its PDF
> cover Excel and Drive. ZIP's current forecasting report and commands are in
> `models/model3_khusboo/README.md`; use `python run_model.py zip demo`.
> Earlier fitted alternatives and ZIP's abandoned SVM have been removed.

# Professor demonstration and code guide

This repository currently has two active, independent models. The third model
is deferred; no model has been restored from the archived neural-network branch.

For the presentation, open [SHOW-FIRST.md](SHOW-FIRST.md) and
[professor-presentation.pdf](professor-presentation.pdf). The PDF contains the
verified figures in presentation order; this document remains the detailed
rehearsal and code reference.

## Assignment report walkthrough

This guide follows the current **19-page Word assignment report**, counting the
cover as page 1. The separate presentation PDF has a different page order.
The report embeds seven figures, including the results and confusion matrices.

### Page 1 — Cover

Introduce the project and the two members. Say: “Our project studies electrical
load classification and checks the features used by two separate classifiers.”
The names are Shantanu Singh and Aanyaa Sinha. The page also identifies the
department, guide and submission date.

### Page 2 — Contents

Explain the order: data, features, mathematical verification, importance,
literature, classifiers, architecture and results. You do not need to read the
contents aloud. Keep this page available to navigate to a question.

### Page 3 — Introduction and objective

A feature is a numerical clue such as current, power or distortion. A label is
the answer the model learns to predict. A classifier learns relationships
between these clues and known labels during training, then predicts labels
for inputs presented in the same format.

There are two tasks. The recording task predicts R, I, RC or RLC; the meaning
of I is preserved from the source and is not independently confirmed. The
workbook task predicts both behaviour and circuit composition. CC means
constant current, CP constant power and CZ constant impedance. Circuit labels
refer to R, L, C and their listed combinations. The ideal response table assumes
fixed power factor; the actual workbook contains noisy mixtures.

Say: “Our objective includes explaining and checking the inputs, rather than
reporting only an accuracy number.”

### Page 4 — Dataset description and timestamps

There are two datasets, supplied as three main source files: the recording CSV,
its JSON metadata and the workbook. The CSV contains 209,554 analysis windows,
which are grouped into 1,074 complete recordings from 55 houses. A window is
not an independent recording-level classification sample. The workbook has
16,800 simulated load rows.

Both contain time information. The CSV has elapsed window times and sample
indices; the workbook has calendar timestamps from August 2022. A timestamp
does not prove that electrical load values were measured physically. The
workbook explicitly describes simulation. Its date fields provide demand-profile
context and are excluded from classifier inputs.

The recording development/evaluation sizes are 859/215 with separate houses.
The workbook sizes are 13,300/3,500 with later dates used for evaluation. The
report also records unresolved source lineage and profile-interval differences.

### Page 5 — Feature counts and class-balance graph

The left chart shows recording class counts: R 305, I 191, RC 347 and RLC 231.
The right chart shows 2,400 workbook rows for each circuit class. There are
800 rows for each of the 21 behaviour/circuit combinations. Balance helps
describe the data, but does not establish measurement authenticity.

For recordings, 23 selected channels each receive eight summaries: 184 values.
The fitted imputer adds 64 missing-value indicators, producing 248 inputs.
These indicators describe availability, not additional physical measurements.

For the workbook, three electrical columns duplicate nominal values. Removing
those aliases leaves 19 distinct original inputs. Seven additions make 26:
current and power voltage exponents; low-voltage current and power ratios;
high-voltage current and power ratios; and the current-to-voltage THD ratio.
They use only measurements in the same row, without labels or calendar fields.

### Page 6 — Basic electrical formulas

RMS expresses the effective magnitude of voltage or current. Real power P is
the average of instantaneous voltage times current, in watts. Apparent power
S is RMS voltage times RMS current, in volt-amperes. True power factor P/S
compares real power with apparent power.

Crest factor measures peak size relative to RMS, and form factor compares RMS
with mean rectified magnitude. They describe waveform shape. Zmag = Vrms/Irms
is a magnitude ratio in ohms. Under distortion, it does not specify a complete
complex impedance. The nonactive magnitude is nonnegative and does not carry
a leading/lagging sign. Do not equate it with signed fundamental Q1.

Say: “These features describe magnitude, power usage and waveform shape.”

### Page 7 — Phase, harmonics and spectral features

Skewness describes asymmetry; kurtosis describes relative peak and tail
concentration. Zero-crossing count describes strict changes of sign in the
declared reference implementation. Fourier analysis separates frequency
components. Phase describes the timing relation between voltage and current.
Its sine and cosine preserve phase information numerically.

Third, fifth and seventh harmonic ratios describe selected components relative
to the fundamental. THD describes combined harmonic distortion. Spectral
centroid locates the energy balance in frequency; entropy describes how spread
out that energy is; the high-frequency ratio describes the fraction above a
cutoff. These clues can distinguish loads with similar RMS magnitudes.

Original extraction conventions are partly unavailable. The report identifies
our tested reference choices rather than claiming to recreate missing raw
waveform processing exactly.

### Page 8 — Recording summaries and seven additions

The eight summaries are p10, median, p90, interquartile range, early median,
late median, overall slope and typical adjacent change rate. They capture
low/typical/high levels, spread and change through a recording. Early and late
use the first and last 20% of elapsed time. Missing summaries are filled with
training medians, with flags indicating missingness.

The voltage exponents fit a straight line to log(current) or log(power) against
log(voltage) at four supplied voltage levels. A slope near zero means little
change; positive means increasing; negative means decreasing. Under ideal
fixed-PF conditions, current/power exponent pairs are CC (0,1), CP (-1,0) and
CZ (1,2). Four other additions compare low/high current and power with nominal
values. The seventh divides current THD by voltage THD, using a small denominator
floor. Real workbook mixtures need not match the ideal exponent pairs exactly.

### Page 9 — Implementation and verification

The short Python example shows the log-regression calculation and selected
ratios. The full independent implementation is retained in the repository.
All 184 summaries across 1,074 recordings and all 117,600 added workbook
values were reproduced within numerical tolerance. All 44 known mathematical
test cases passed. Generated test signals check calculations only; they are
not extra training data.

Tiny floating-point and stored-rounding differences are expected and tested
against declared tolerances. PF can differ from cosine of phase under
distortion. Workbook Q1 cannot be reconstructed correctly from total RMS using
a sinusoidal assumption; a THD-based approximation reduces but does not remove
the residual. The cause remains unresolved without source waveforms/generator.
Do not say that every supplied physical feature was independently certified.

### Page 10 — Recording feature importance

Explain permutation importance: keep the fitted model fixed, shuffle an input
on development validation data, and measure how much the score falls. A larger
drop means the fitted model depends more on that information in this analysis.
For this graph, all summaries and missing flags of a measurement are shuffled
together. Sine of phase leads, followed by third and fifth current harmonics.

The score is macro-F1, which gives each class equal weight. Four development
folds and five shuffles per fold give 20 measurements; error bars show their
standard deviation. Houses and duplicate-linked houses remain grouped. No
evaluation rows are scored for this ranking. Correlated features can hide one
another's importance, so this is not a causal ranking or proof that small bars
can be deleted safely.

### Page 11 — Workbook feature importance

The same shuffle principle is used, scoring the average of behaviour and
circuit macro-F1. PF, phase angle and the added harmonic ratio lead the ranking.
The low-voltage power ratio and current-voltage exponent also appear in the
top five. This supports the usefulness of both original and added information
for the chosen model.

Four validation folds train on earlier dates and validate on later dates,
within days 1–24. The held-out days are excluded. A permutation score drop is
different from the accuracy change after retraining with another feature set;
the latter is shown on page 13.

### Page 12 — Literature and research gap

The references explain electrical signatures, Extra Trees, gradient boosting,
mathematics and source context. The methods are established; our contribution
is their application with documented features, checks and ranking.

The main gap is independent measured-load validation for the workbook model.
Simulation can generate repeatable class patterns and high scores. Missing
waveforms and original extraction settings also limit what can be verified
about the recording source. Say: “The next step is a separate, independently
labelled measured collection.” That collection has not been added to this work.

### Page 13 — Voltage response and feature comparison

In the top curves, both axes are divided by nominal values. A value of 1 means
the nominal operating point. CC current stays approximately flat; CP current
falls as voltage rises while power stays approximately flat; CZ current and
power rise. The three rows were deliberately selected near ideal current
exponents from normal R-circuit examples. They illustrate the mechanism and
are not class averages or measured-waveform plots.

The lower graph uses the same gradient boosting settings and development
folds. Original 19 inputs give 89.73% joint accuracy; final 26 inputs give
96.98%; the earlier full 32 give 96.83%. Joint means both output labels must
be correct for a row. The seven additions improve the average joint validation
score by 7.25 percentage points. The small difference between 26 and 32 inputs
does not establish statistical superiority or a globally optimal subset.

### Page 14 — Classifiers and why the score is high

The recording classifier is ExtraTreesClassifier with 400 randomized trees.
Each tree asks threshold questions about features. Random feature choices and
thresholds produce varied trees; the ensemble averages their class probabilities.
It uses balanced class weights and half the available features as the candidate
feature setting for splits.

The workbook uses MultiOutputClassifier containing two separate
HistGradientBoostingClassifier estimators: behaviour and circuit. Numeric
features are placed into bins for efficient split searches. Small trees are
added in sequence to improve class scores and reduce classification loss.
Each estimator uses 250 boosting iterations, learning rate 0.07, at most
15 leaves per tree and L2 regularization of 1. Multiclass boosting may create
several trees in each iteration, so do not describe this as exactly 250 trees.

The workbook's simulation rules make phase, distortion and voltage response
informative about its labels. This helps explain high accuracy. It does not
establish equal accuracy on real field loads. The workbook holdout had already
been examined and the recording evaluation was repeated after duplicate
correction; present their saved results with those limits.

### Page 15 — Architecture

Follow each arrow. Recording windows become 184 summaries; training-median
imputation and 64 indicators produce 248 inputs; Extra Trees returns one label.
For a workbook row, 19 distinct original inputs plus seven calculations produce
26 inputs; two boosted estimators return behaviour and circuit labels.

Preprocessing is fitted only on training rows within each validation fold.
At inference, the saved pipeline repeats the same input order and processing.
model.joblib holds trained parameters; the Python files contain source code.
Both models are tree ensembles, with separate folders and saved pipelines.

### Page 16 — Confusion matrices and saved scores

Rows are actual labels and columns are predictions. Diagonal cells are correct;
off-diagonal cells show mistakes. The recording model gets 202/215 right
(93.95%). Its errors are three R and ten I recordings classified as RLC.
It recovers only 30/40 I examples, giving 75% I recall despite high overall
accuracy.

Workbook behaviour gets 3,473/3,500 right (99.23%), circuit 3,428/3,500
(97.94%), and both together 3,401/3,500 (97.17%). The circuit matrix contains
38 actual RLC examples predicted as RC. RLC recall is 437/483 = 90.48%.
Recall asks how many actual members of a class were recovered. Accuracy asks
how many predictions overall were correct. These different tasks and datasets
are not a fair head-to-head model contest.

### Page 17 — Demo, code and conclusion

Use the existing environment and the five commands printed in the report.
The launcher lists the two models; each demo checks saved results and predicts
unlabelled development examples. Those live predictions are inference, not a
new evaluation set. Training again is unnecessary for the ordinary demo.

Open workbook_classifier/features.py for workbook feature calculations and
compact.py for the final settings. For recordings, load_classifier/features.py
defines summaries and models.py defines classifier pipelines. The independent
verification script is docs/feature_assignment_analysis.py. The runs folders
hold fitted pipelines, predictions and metrics; outputs hold analysis CSVs.

Conclude that the feature calculations were checked and ranked, while measured
generalization remains unproven for the workbook. The member allocation is a
proposed review split; do not claim review or contribution sign-off that has
not happened.

### Page 18 — Electrical and waveform references

These are the references supporting RMS, power, shape, moments, zero crossings,
Fourier analysis and spectral descriptors. The [Rxx] tags on earlier pages map
to these entries. Explain that formulas have traceable sources and declared
conventions. The IEEE entry is publisher-catalogue context, not a claim that
the full standard was audited.

### Page 19 — Statistics, data and classifier references

The remaining entries support entropy, quantiles, least squares, permutation
importance, source context, imputation, Extra Trees and gradient boosting.
Source-context references do not mean those external datasets were downloaded
and added to model training. Keep these pages available for formula or method
questions rather than reading every URL aloud.

### One-minute closing pitch

“We studied two supplied datasets as separate classification tasks. For the
recording data, we converted windows into 184 summaries and added 64 missingness
indicators. For the workbook, we kept 19 distinct original inputs and added
seven features describing voltage response and distortion. We independently
reproduced the available calculations and passed 44 mathematical test cases.
We ranked inputs using development data and compared feature sets under the
same validation settings. The final 26-feature workbook model reached 96.98%
joint validation accuracy and 97.17% on its previously examined holdout. The
recording model reached 93.95% on its saved evaluation. We also show class-level
errors, because overall accuracy can conceal weak classes. Our contribution
is an explainable, checked application of tree classifiers. The workbook score
describes the supplied simulation; a separately measured dataset is still
needed to establish real-world performance.”

## 1. Prepare before presenting

From the repository root, use Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_model.py list
python run_model.py all test
python run_model.py all verify
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The shared dependency file includes the two model-specific files. Each model
can alternatively have its own `.venv`; the launcher prefers that interpreter.
Each subprocess runs in its own model folder so imports and relative data paths
remain separate. Run the two model test suites through the launcher.

The included saved models and prepared data support the demonstration offline
once dependencies are installed. No data download or training is required.

## 2. A five-minute live demonstration

Keep the terminal in the repository root.

**Step 1 — show the separate projects and actual saved results.**

```sh
python run_model.py list
python run_model.py all info
```

Say: "These are two different datasets and prediction tasks. Their accuracy
numbers are evaluated separately and do not rank one model universally above
the other. Each folder contains its own code, data, dependencies and results."

**Step 2 — run the final workbook model.**

```sh
python run_model.py simulated demo
```

This prints the classifier, feature count and saved evaluation results, checks
the saved predictions against the model, then performs live inference on five
unlabelled development examples. It shows both predicted labels and writes a
new CSV with probabilities under that model's `outputs/demo/`. Repeating the
demo creates a fresh output file and preserves previous results.

Say: "The 26 classifier inputs comprise 19 original electrical measurements and
seven calculated features. The example predictions demonstrate using the model;
the reported evaluation scores come from the saved validation/holdout records."

**Step 3 — show the result figure and feature list.**

- [Workbook confusion matrices](../models/simulated-loads/runs/final-20261127/confusion_matrices.png)
- [Exact 26-feature list](../models/simulated-loads/runs/final-20261127/features.csv)
- [Final workbook report](../models/simulated-loads/runs/final-20261127/report.md)
- [Eight compact candidate comparisons](../models/simulated-loads/runs/final-20261127/comparison.csv)

For a confusion matrix, rows are actual labels and columns are predictions.
Diagonal values are correct predictions. For example, 38 actual RLC loads were
predicted as RC. This is a specific limitation, despite high overall accuracy.

**Step 4 — demonstrate the timestamped model.**

```sh
python run_model.py timestamped demo
```

This verifies the saved results and predicts four complete development
recordings. Its output is one R/I/RC/RLC label per recording.

- [Timestamped results figure](../models/timestamped-loads/runs/timestamped/test_results.png)
- [Timestamped report](../models/timestamped-loads/runs/timestamped/report.md)
- [Existing detailed professor guide](../models/timestamped-loads/docs/professor-guide.md)

Both demonstrations can also be run with `python run_model.py all demo`.

**Step 5 — show reproducibility if asked.**

```sh
python run_model.py simulated verify --refit
```

This repeats the selected training configuration, checks all 16,800 class
predictions and probabilities against the saved model, and does not overwrite
the saved verification record. A quick verification without `--refit` reports
the refit field as null because retraining was not requested for that check.

## 3. Workbook classifier and architecture

The final workbook model uses scikit-learn's `HistGradientBoostingClassifier`.
`MultiOutputClassifier` fits two separate estimators using the same features:
one for three behaviour classes, one for seven circuit categories. One output
is not fed into the other classifier.

```mermaid
flowchart LR
  A[CSV: 19 electrical measurements] --> B[Calculate features and retain 7 additions]
  B --> C[26 columns]
  C --> D[Training-median imputation]
  D --> E[Behaviour gradient boosting]
  D --> F[Circuit gradient boosting]
  E --> G[CC / CP / CZ and probabilities]
  F --> H[R / L / C / RL / RC / LC / RLC and probabilities]
```

A decision tree asks threshold questions about input values. Gradient boosting
adds small trees in stages to improve the current class scores. Histogram
binning groups numerical values for efficient split searches. Each estimator
uses 250 boosting rounds, at most 15 leaves per tree, learning rate 0.07,
L2 regularization 1, and seed 42. In multiclass learning there are multiple
class-specific trees per round, so 250 rounds is not the total tree count.

The seven additions are two current/power response exponents, four normalized
current/power ratios at approximately 90% and 105% voltage, and the current-to-
voltage distortion ratio. The 95% measurements remain among the original
inputs and contribute to the response-exponent calculation.

Gradient boosting was selected through development comparisons against the
tested Extra Trees, random forest and majority settings. It captures nonlinear
relationships in this numerical table. The feature budget was later reduced
from 32 to 26 inputs using the same development folds and classifier settings.

| Workbook evaluation | Behaviour | Circuit | Both correct |
| --- | ---: | ---: | ---: |
| Mean development validation | 99.18% | 97.79% | 96.98% |
| Previously examined holdout, re-evaluated | 99.23% | 97.94% | 97.17% |

The high score is consistent with the supplied simulation: voltage-response
features capture the behaviour definitions. All 21 label combinations have
800 examples. Original-input joint validation accuracy was 89.73%; the final
26-feature representation scored 96.98% with the same classifier and folds.
This is an observed increase of 7.25 percentage points, not a significance test.

The final model was fitted on 13,300 development rows. Its 3,500 holdout rows
were excluded from fitting but had already been examined for the earlier model.
Report the holdout result as a descriptive re-evaluation. The workbook explicitly
describes simulated loads; accuracy on real measured appliances is unestablished.
Training fit was 100%; repeated development searches can make validation scores
optimistic. The model requires a complete voltage sweep and does not forecast
future demand.

## 4. Timestamped classifier and architecture

The other model uses `ExtraTreesClassifier` with 400 randomized decision trees.
Each tree learns splits on subsets of the inputs; the ensemble averages class
probabilities. The selected setting considers half of the available features
at each split and uses balanced class weights.

```mermaid
flowchart LR
  A[Complete recording: feature windows] --> B[Validate and order by timestamp]
  B --> C[23 measurements x 8 recording summaries = 184 features]
  C --> D[Training-median imputation and 64 missing-value flags]
  D --> E[248 numeric inputs]
  E --> F[400 Extra Trees]
  F --> G[One R / I / RC / RLC label and probabilities]
```

The eight summaries are p10, median, p90, interquartile range, early median,
late median, slope per second and typical adjacent change per second. The full
recording is needed. House grouping and duplicate connections keep related
recordings together during validation. Saved evaluation accuracy is 93.95%
(202/215), with macro-F1 0.9275. The held-out-house evaluation was repeated after
a duplicate-group correction; its history is documented in the model report.

This dataset has supplied R/I/RC/RLC annotations. Preserve `I` exactly as given;
do not silently rename it L. The input contains precomputed measurements, not
the raw waveforms or their extraction code. Physical circuit identification
and performance across arbitrary unseen conditions have not been established.

## 5. Code file map

All paths in the next table are relative to `models/simulated-loads/`.

| File | Role |
| --- | --- |
| `workbook_classifier/__main__.py` | CLI; default prediction points to the final 26-feature model |
| `workbook_classifier/data.py` | Reads the supplied workbook, validates it, defines labels/19 inputs, and creates date-based folds |
| `workbook_classifier/features.py` | Calculates response features and selects the retained classifier columns |
| `workbook_classifier/experiment.py` | Defines tested classifiers, including gradient boosting; contains metrics, saved-model loading and CSV inference |
| `workbook_classifier/feature_study.py` | Controlled original/additional-feature study; provides the fixed pipeline helper used by finalization |
| `workbook_classifier/compact.py` | Compares six/seven-addition candidates, selects the final set, trains/saves it and verifies results |
| `workbook_classifier/__init__.py` | Marks the independent Python package |
| `tests/test_workbook_model.py` | Feature laws, validation separation, feature budget, selection and inference tests |

All paths in this table are relative to `models/timestamped-loads/`.

| File | Role |
| --- | --- |
| `load_classifier/__main__.py` | Prepare/compare/train/evaluate/verify/predict CLI |
| `load_classifier/data.py` | Validates windows/metadata and protects house/duplicate separation |
| `load_classifier/features.py` | Produces timestamp-aware recording summaries |
| `load_classifier/models.py` | Defines candidate classifiers and selected Extra Trees settings |
| `load_classifier/experiment.py` | Data preparation, development comparison and final training |
| `load_classifier/predict.py` | Loads the trained pipeline and predicts new recordings |
| `load_classifier/metrics.py` | Accuracy, macro-F1, confusion matrices and house bootstrap |
| `load_classifier/evaluate.py` | Evaluation reports, plots and read-only saved-result replay |
| `load_classifier/__init__.py` | Marks the independent Python package |
| `tests/` | Twenty data, feature, metric and end-to-end checks |
| `scripts/download_data.py` | Downloads and fingerprints the exact previously supplied Drive CSV when needed |
| `scripts/build_submission.py` | Builds the existing academic Word report; needs its reference and authoring dependencies |
| `scripts/build_chart_workbook.mjs` | Builds the existing editable Excel charts with the authoring runtime |

Common supporting files in each model:

| File or folder | Role |
| --- | --- |
| `README.md` | Model-specific setup, task, results and limits |
| `requirements.txt` / `pyproject.toml` | Model-specific dependencies/package/test settings |
| `data/` | Supplied source files, prepared inputs, source provenance and fixed split records |
| `examples/` | Small unlabelled development examples for a live demonstration |
| `runs/.../model.joblib` | Learned preprocessing and estimator parameters; the trained artifact |
| `runs/.../selection.json` | Why the chosen classifier/features were selected |
| `runs/.../comparison.csv` / `cv_folds.csv` | Development comparison evidence |
| `runs/.../test_metrics.json` | Exact saved evaluation scores and per-class results |
| `runs/.../test_predictions.csv` | Every saved answer and probability |
| `runs/.../report.md` / result PNG files | Human-readable findings and result figures |
| `runs/.../verification.json` | Previously recorded verification evidence |
| `outputs/demo/` | Fresh demonstration CSVs; ignored by Git |

At the repository root, `run_model.py` only routes commands to the appropriate
model folder and interpreter. It does not contain either classifier or retrain
models during a demo. Root `requirements.txt` is an optional shared environment;
`.github/workflows/tests.yml` tests the two projects in separate CI jobs.
The timestamped model's older handoff document is historical and uses paths
relative to its former repository-root layout; use this guide for current paths.

## 6. Train again only when requested

For the ordinary presentation, use the saved-model demonstration. To show the
training process, use a new run directory inside the selected model:

```sh
python run_model.py simulated reproduce --run runs/professor-reproduction
python run_model.py timestamped reproduce --run runs/professor-reproduction
```

The first command repeats eight compact feature candidates and final fitting.
The second repeats the timestamped candidate comparison, training and evaluation.
They take longer than live inference. Neither overwrites the existing trained
run, and neither creates a new independent test set.

For a new input CSV, paths are relative to the terminal's current directory:

```sh
python run_model.py simulated predict --input models/simulated-loads/examples/loads.csv --output models/simulated-loads/outputs/professor_predictions.csv
```

Choose a new output filename on a repeat run. Output labels are predictions;
the demonstration examples are not a new estimate of model accuracy.
