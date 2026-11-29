"""Declared comparison, frozen training, one held-out evaluation, and replay checks."""

import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import INPUTS, LABELS, TARGETS, fingerprint, load_dataset
from .features import ElectricalFeatures, numeric_inputs

SEED = 42


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def candidates():
    def pipeline(model, engineered=True):
        return Pipeline([("features", ElectricalFeatures(engineered)),
                         ("impute", SimpleImputer(strategy="median", add_indicator=True,
                                                  keep_empty_features=True)), ("classifier", model)])
    return {
        "majority": pipeline(MultiOutputClassifier(DummyClassifier(strategy="most_frequent"))),
        "extra_trees_raw": pipeline(ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
                    max_features=.7, random_state=SEED, n_jobs=4), engineered=False),
        "extra_trees_response": pipeline(ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
                    max_features=.7, random_state=SEED, n_jobs=4)),
        "random_forest_response": pipeline(RandomForestClassifier(n_estimators=350, min_samples_leaf=1,
                    max_features=.8, random_state=SEED, n_jobs=4)),
        "boosting_response": pipeline(MultiOutputClassifier(HistGradientBoostingClassifier(
                    max_iter=250, max_leaf_nodes=15, learning_rate=.07, l2_regularization=1,
                    early_stopping=False, random_state=SEED))),
        "boosting_response_deep": pipeline(MultiOutputClassifier(HistGradientBoostingClassifier(
                    max_iter=300, max_leaf_nodes=31, learning_rate=.06, l2_regularization=3,
                    early_stopping=False, random_state=SEED))),
    }


def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] != 2 or len(actual) == 0:
        raise ValueError("Expected matching nonempty two-target predictions")
    result = {"rows": len(actual), "joint_correct": int(np.all(actual == predicted, axis=1).sum()),
              "joint_accuracy": float(np.all(actual == predicted, axis=1).mean())}
    for i, target in enumerate(TARGETS):
        labels = LABELS[target]
        if not set(actual[:, i]) <= set(labels) or not set(predicted[:, i]) <= set(labels):
            raise ValueError("Unexpected prediction labels")
        report = classification_report(actual[:, i], predicted[:, i], labels=labels,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(actual[:, i], predicted[:, i], labels=labels)
        result[target] = {"accuracy": float((actual[:, i] == predicted[:, i]).mean()),
                          "correct": int((actual[:, i] == predicted[:, i]).sum()),
                          "macro_f1": float(f1_score(actual[:, i], predicted[:, i], labels=labels,
                                                     average="macro", zero_division=0)),
                          "labels": labels, "confusion_matrix": matrix.tolist(),
                          "per_class": {label: report[label] for label in labels}}
    result["mean_macro_f1"] = float(np.mean([result[t]["macro_f1"] for t in TARGETS]))
    return result


def compact_scores(result):
    return {"joint_accuracy": result["joint_accuracy"], "mean_macro_f1": result["mean_macro_f1"],
            **{f"{t}_{metric}": result[t][metric] for t in TARGETS for metric in ("accuracy", "macro_f1")}}


def prediction_table(frame, prediction, pipeline=None):
    result = frame[["sample_id", "timestamp", "condition", *TARGETS]].copy()
    for i, name in enumerate(TARGETS):
        result[f"predicted_{name}"] = prediction[:, i]
    if pipeline is not None:
        for i, probability in enumerate(pipeline.predict_proba(frame[INPUTS])):
            for j, label in enumerate(pipeline.named_steps["classifier"].classes_[i]):
                result[f"{TARGETS[i]}_probability_{label}"] = probability[:, j]
    return result


def train(source, run):
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError("Choose a new, empty run directory")
    frame, splits, cv, audit = load_dataset(source)
    numeric_inputs(frame)
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "audit.json", audit)
    splits.to_csv(run / "splits.csv", index=False)
    X, y = frame[INPUTS], frame[TARGETS]
    comparison, fold_scores, cv_predictions = [], [], []
    declared = candidates()
    write_json(run / "protocol.json", {
        "selection_metric": "mean of the two target macro-F1 scores, averaged equally over four folds",
        "split": "expanding calendar-day validation, final seven calendar days held out",
        "candidates": {name: str(model) for name, model in declared.items()},
        "seed": SEED, "test_used_in_selection": False,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
    })
    with threadpool_limits(limits=4):
        for name, model in declared.items():
            started, results = time.monotonic(), []
            for fold, (tr, va) in enumerate(cv):
                fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
                predicted = fitted.predict(X.iloc[va])
                result = compact_scores(scores(y.iloc[va], predicted))
                results.append(result)
                fold_scores.append({"model": name, "fold": fold, **result})
                table = prediction_table(frame.iloc[va], predicted)
                table["model"], table["fold"] = name, fold
                cv_predictions.append(table)
                print(f"{name} fold {fold + 1}/4: mean macro-F1={result['mean_macro_f1']:.4f}", flush=True)
            summary = {"model": name, **{key: float(np.mean([r[key] for r in results])) for key in results[0]},
                       "std_mean_macro_f1": float(np.std([r["mean_macro_f1"] for r in results])),
                       "seconds": time.monotonic() - started}
            comparison.append(summary)
            pd.DataFrame(fold_scores).to_csv(run / "cv_folds.csv", index=False)
            pd.DataFrame(comparison).to_csv(run / "comparison.csv", index=False)
    ranking = pd.DataFrame(comparison).sort_values("mean_macro_f1", ascending=False, kind="stable")
    ranking.to_csv(run / "comparison.csv", index=False)
    pd.concat(cv_predictions).to_csv(run / "cv_predictions.csv", index=False)
    selected = ranking.iloc[0].model
    development = np.flatnonzero(splits.partition.eq("development"))
    selection = {"selected_model": selected, "selection_metric": "mean_macro_f1",
                 "validation_mean_macro_f1": float(ranking.iloc[0].mean_macro_f1),
                 "test_used_in_selection": False, "training_rows": len(development),
                 "source_sha256": audit["source_sha256"]}
    write_json(run / "selection.json", selection)
    with threadpool_limits(limits=4):
        fitted = clone(declared[selected]).fit(X.iloc[development], y.iloc[development])
    bundle = {"pipeline": fitted, "targets": TARGETS, "input_columns": INPUTS,
              "labels": LABELS, "selection": selection, "sklearn_version": sklearn.__version__}
    joblib.dump(bundle, run / "model.joblib", compress=3)
    write_json(run / "training.json", {**selection, "model_sha256": fingerprint(run / "model.joblib"),
              "feature_names": fitted.named_steps["features"].get_feature_names_out().tolist(),
              "training_fit": scores(y.iloc[development], fitted.predict(X.iloc[development]))})
    print(f"Selected and trained {selected}; held-out test has not been scored.", flush=True)
    return selection


def load_bundle(path):
    bundle = joblib.load(path)  # Only load trusted, locally trained model files.
    if bundle.get("input_columns") != INPUTS or bundle.get("targets") != TARGETS:
        raise ValueError("Model schema differs from this package")
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Use the scikit-learn version recorded with the model")
    return bundle


def bootstrap_days(frame, prediction, repetitions=2000):
    actual = frame[TARGETS].to_numpy()
    days = frame.timestamp.dt.normalize().to_numpy()
    groups = np.unique(days)
    indices = [np.flatnonzero(days == day) for day in groups]
    correct = np.column_stack([actual == prediction, np.all(actual == prediction, axis=1)])
    rng, values = np.random.default_rng(2026), []
    for _ in range(repetitions):
        rows = np.concatenate([indices[i] for i in rng.integers(len(groups), size=len(groups))])
        values.append(correct[rows].mean(axis=0))
    intervals = np.quantile(values, [.025, .975], axis=0)
    return {"method": "resample whole test dates with replacement", "dates": len(groups),
            "repetitions": repetitions, "seed": 2026,
            "accuracy_95_percent": {name: intervals[:, i].tolist() for i, name in
                                    enumerate([*TARGETS, "joint"])}}


def evaluate(source, run):
    run = Path(run)
    if (run / "test_metrics.json").exists():
        raise FileExistsError("This run was already evaluated; use verify to replay it")
    frame, splits, _, audit = load_dataset(source)
    bundle = load_bundle(run / "model.joblib")
    if bundle["selection"]["source_sha256"] != audit["source_sha256"]:
        raise ValueError("Source differs from the training workbook")
    saved_splits = pd.read_csv(run / "splits.csv", parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(splits, saved_splits)
    tr = splits.partition.eq("development")
    test = frame.loc[~tr]
    model = bundle["pipeline"]
    prediction = model.predict(test[INPUTS])
    baseline = clone(candidates()["majority"]).fit(frame.loc[tr, INPUTS], frame.loc[tr, TARGETS])
    metrics = {"test": scores(test[TARGETS], prediction),
               "baseline": scores(test[TARGETS], baseline.predict(test[INPUTS])),
               "by_condition": {condition: scores(test.loc[test.condition.eq(condition), TARGETS],
                              prediction[test.condition.eq(condition)]) for condition in sorted(test.condition.unique())},
               "uncertainty": bootstrap_days(test, prediction)}
    prediction_table(test, prediction, model).to_csv(run / "test_predictions.csv", index=False)
    write_json(run / "test_metrics.json", metrics)
    plot_results(run, metrics)
    write_report(run, audit, bundle["selection"], metrics)
    print(json.dumps(compact_scores(metrics["test"]), indent=2), flush=True)
    return metrics


def plot_results(run, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, target in zip(axes, TARGETS):
        result = metrics["test"][target]
        matrix = np.asarray(result["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(len(result["labels"])), yticks=range(len(result["labels"])),
               xticklabels=result["labels"], yticklabels=result["labels"],
               xlabel="Predicted", ylabel="Actual", title=f"{target.capitalize()} ({result['accuracy']:.1%} accuracy)")
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, str(value), ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black")
    title = ("Previously examined simulated holdout, August 25–31, 2022"
             if metrics.get("fresh_independent_test") is False
             else "Held-out simulated loads, August 25–31, 2022")
    fig.suptitle(title)
    fig.savefig(run / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def write_report(run, audit, selection, metrics):
    result = metrics["test"]
    lines = ["# Simulated electrical load model", "",
        f"Selected model: **{selection['selected_model']}**. Trained on {audit['development_rows']:,} rows; "
        f"evaluated once on {audit['test_rows']:,} later-date rows.", "",
        "| Target | Accuracy | Macro-F1 | Majority baseline accuracy |", "| --- | ---: | ---: | ---: |"]
    for target in TARGETS:
        lines.append(f"| {target} | {result[target]['accuracy']:.2%} | {result[target]['macro_f1']:.4f} | "
                     f"{metrics['baseline'][target]['accuracy']:.2%} |")
    lines += ["", f"Both labels correct: **{result['joint_accuracy']:.2%}** "
              f"({result['joint_correct']:,}/{result['rows']:,}).", "", "## Data and validation", "",
        "The supplied workbook describes simulated loads. CC/CP/CZ behaviour and seven circuit labels "
        "were produced by its simulation. According to the workbook documentation, source load profiles "
        "supplied size and time context, rather than measured labels. Those external profiles were not "
        "independently verified here. No generator script or raw waveform was supplied with this workbook.", "",
        f"The workbook SHA-256 is `{audit['source_sha256']}`. Its {audit['rows']:,} rows contain all 21 "
        "label pairs, 800 rows per pair, with no missing electrical values, duplicate input rows, or reused "
        "(source timestamp, source column) readings.", "",
        "August 1–24, 2022 is development data. August 25–31 is the reserved test set. All samples from "
        "a calendar date remain together. Four expanding-window validation folds use strictly earlier "
        "dates for training. Six predefined candidates were compared using the mean of behaviour and "
        "circuit macro-F1, averaged equally over folds. Selection and final fitting occurred before "
        "test scoring. The saved model remains fitted only on development data.", "",
        f"Selected mean validation macro-F1: **{selection['validation_mean_macro_f1']:.4f}**. "
        "See comparison.csv and cv_folds.csv for all candidates and folds.", "",
        "## Inputs and model", "",
        "The model predicts two labels from one load's complete four-level voltage sweep. It is an "
        "offline load classifier. It requires measurements at approximately 90%, 95%, 100%, and 105% "
        "voltage, including positive RMS current and real power. It does not forecast future demand.", "",
        "Nineteen electrical columns are allowed. V_L2, I_L2 and P_L2 are exact duplicates of Vrms, "
        "Irms and P and are excluded. The response variants add 13 row-local features: current/power "
        "log-voltage slopes and fit errors, normalized current/power at three sweep levels, harmonic "
        "ratio, and phase sine/cosine. Feature engineering never reads labels or other samples. "
        "A median imputer is fitted inside each training fold. Metadata, timestamps, hour, sample ID, "
        "source columns and normal/tough condition never enter the classifier.", "",
        "## Per-class results", "", "| Target | Class | Precision | Recall | F1 | Support |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for target in TARGETS:
        for label, row in result[target]["per_class"].items():
            lines.append(f"| {target} | {label} | {row['precision']:.4f} | {row['recall']:.4f} | "
                         f"{row['f1-score']:.4f} | {int(row['support'])} |")
    lines += ["", "## Condition breakdown", "", "| Condition | Rows | Behaviour accuracy | Circuit accuracy | Both correct |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for condition, row in metrics["by_condition"].items():
        lines.append(f"| {condition} | {row['rows']} | {row['behaviour']['accuracy']:.2%} | "
                     f"{row['circuit']['accuracy']:.2%} | {row['joint_accuracy']:.2%} |")
    lines += ["", "## Limits and uncertainty", "",
        "These scores measure agreement with labels from this simulator. They do not establish "
        "performance on physical appliances or prove circuit identifiability from these measurements. "
        "Later source dates test separation within the same simulation and one calendar month, not "
        "independent future field measurements. Circuit errors and every test prediction are retained.", "",
        "Approximate 95% accuracy intervals from 2,000 resamples of the seven whole test dates:", ""]
    for name, (low, high) in metrics["uncertainty"]["accuracy_95_percent"].items():
        lines.append(f"- {name}: {low:.2%}–{high:.2%}")
    lines += ["", "Seven dates provide limited uncertainty evidence. Probabilities have not been "
              "independently calibrated. Additional tuning should use development data; a fresh external "
              "test set is needed for claims after substantial model development.", "",
              "## Verification", "", "Run `python -m workbook_classifier verify --run " + str(run) + "` "
              "to replay held-out predictions, recount scores, check source/model fingerprints and "
              "confirm inference ignores labels and metadata. Add `--refit` to check deterministic "
              "training against the saved model. Evidence is saved in verification.json.", ""]
    (run / "report.md").write_text("\n".join(lines))


def verify(source, run, refit=False):
    run = Path(run)
    frame, splits, _, audit = load_dataset(source)
    bundle = load_bundle(run / "model.joblib")
    training = json.loads((run / "training.json").read_text())
    if fingerprint(run / "model.joblib") != training["model_sha256"]:
        raise AssertionError("Model file fingerprint changed")
    if audit["source_sha256"] != bundle["selection"]["source_sha256"]:
        raise AssertionError("Source file fingerprint changed")
    saved_splits = pd.read_csv(run / "splits.csv", parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(splits, saved_splits)
    test = frame.loc[splits.partition.eq("test")]
    saved = pd.read_csv(run / "test_predictions.csv", parse_dates=["timestamp"])
    predicted = bundle["pipeline"].predict(test[INPUTS])
    pd.testing.assert_frame_equal(prediction_table(test, predicted, bundle["pipeline"]).reset_index(drop=True), saved)
    metrics = json.loads((run / "test_metrics.json").read_text())
    if scores(test[TARGETS], predicted) != metrics["test"]:
        raise AssertionError("Recounted metrics differ")
    # Recount independently from saved answers without sklearn's metric functions.
    joint_correct = np.ones(len(saved), dtype=bool)
    for target in TARGETS:
        actual, answer = saved[target], saved[f"predicted_{target}"]
        labels = LABELS[target]
        counts = np.asarray([[int(((actual == a) & (answer == b)).sum()) for b in labels] for a in labels])
        np.testing.assert_array_equal(counts, metrics["test"][target]["confusion_matrix"])
        denominator = counts.sum(axis=0) + counts.sum(axis=1)
        f1 = np.divide(2 * np.diag(counts), denominator, out=np.zeros(len(labels)), where=denominator > 0)
        np.testing.assert_allclose(f1.mean(), metrics["test"][target]["macro_f1"], atol=1e-14, rtol=0)
        assert int((actual == answer).sum()) == metrics["test"][target]["correct"]
        joint_correct &= (actual == answer).to_numpy()
        probability = saved.filter(like=f"{target}_probability_").to_numpy()
        assert np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-12, rtol=0)
    assert int(joint_correct.sum()) == metrics["test"]["joint_correct"]
    fold_scores = pd.read_csv(run / "cv_folds.csv")
    cv_mean = fold_scores.groupby("model").mean_macro_f1.mean()
    assert cv_mean.idxmax() == bundle["selection"]["selected_model"]
    np.testing.assert_allclose(cv_mean.max(), bundle["selection"]["validation_mean_macro_f1"], atol=1e-14, rtol=0)
    contaminated = test.copy()
    contaminated["behaviour"], contaminated["circuit"] = "ignored", "ignored"
    contaminated["sample_id"], contaminated["condition"], contaminated["hour_of_day"] = "ignored", "ignored", -999
    contaminated["timestamp"] = pd.Timestamp("1900-01-01")
    np.testing.assert_array_equal(bundle["pipeline"].predict(contaminated), predicted)
    evidence = {"passed": True, "rows_replayed": len(test), "source_hash_matches": True,
                "model_hash_matches": True, "split_manifest_matches": True,
                "predictions_match": True, "metrics_recount_match": True,
                "independent_saved_answer_recount": True, "probabilities_valid": True,
                "selection_matches_validation_winner": True,
                "labels_and_metadata_ignored": True, "refit_predictions_match": None}
    if refit:
        tr = splits.partition.eq("development")
        with threadpool_limits(limits=4):
            repeated = clone(candidates()[bundle["selection"]["selected_model"]]).fit(
                frame.loc[tr, INPUTS], frame.loc[tr, TARGETS])
        np.testing.assert_array_equal(repeated.predict(frame[INPUTS]), bundle["pipeline"].predict(frame[INPUTS]))
        a, b = repeated.predict_proba(frame[INPUTS]), bundle["pipeline"].predict_proba(frame[INPUTS])
        for first, second in zip(a, b):
            np.testing.assert_allclose(first, second, rtol=0, atol=1e-14)
        evidence["refit_predictions_match"] = True
        evidence["refit_probability_tolerance"] = 1e-14
        evidence["refit_rows"] = len(frame)
    write_json(run / "verification.json", evidence)
    return evidence


def predict_csv(model, input_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("Prediction output exists; choose a new file")
    frame = pd.read_csv(input_path)
    bundle = load_bundle(model)
    X = numeric_inputs(frame)
    result = pd.DataFrame({"sample_id": frame.sample_id if "sample_id" in frame else np.arange(len(frame))})
    predicted = bundle["pipeline"].predict(X)
    probabilities = bundle["pipeline"].predict_proba(X)
    for i, target in enumerate(TARGETS):
        result[f"predicted_{target}"] = predicted[:, i]
        for j, label in enumerate(bundle["pipeline"].named_steps["classifier"].classes_[i]):
            result[f"{target}_probability_{label}"] = probabilities[i][:, j]
    result.to_csv(output_path, index=False)
    return result
