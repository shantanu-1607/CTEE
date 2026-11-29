"""Metrics, inference and pipeline helpers for the final Excel classifier."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import INPUTS, LABELS, TARGETS
from .features import ElectricalFeatures, numeric_inputs

SEED = 42


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def candidates():
    """Classifier configuration retained for the final feature comparison."""
    return {"boosting_response": Pipeline([
        ("features", ElectricalFeatures()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("classifier", MultiOutputClassifier(HistGradientBoostingClassifier(
            max_iter=250, max_leaf_nodes=15, learning_rate=.07, l2_regularization=1,
            early_stopping=False, random_state=SEED))),
    ])}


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
