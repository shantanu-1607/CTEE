"""Controlled feature additions with a fixed classifier and existing development folds.

This study never scores the previously examined test set, changes its split,
or replaces the original selected model. Lower accuracy is not a selection objective.
"""

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .data import INPUTS, TARGETS, LABELS, fingerprint, load_dataset
from .experiment import candidates, compact_scores, prediction_table, scores, write_json
from .features import SelectedElectricalFeatures, make_features


GROUPS = {
    "voltage_slopes": ["current_voltage_exponent", "power_voltage_exponent"],
    "sweep_fit_errors": ["current_log_fit_error", "power_log_fit_error"],
    "relative_responses": [f"{name}_relative_L{level}" for name in ("current", "power") for level in (0, 1, 3)],
    "harmonic_ratio": ["harmonic_ratio"],
    "phase_encoding": ["sin_phase", "cos_phase"],
}


def feature_sets():
    result = {"original_19": list(INPUTS)}
    for group in GROUPS.values():
        for column in group:
            result[f"add_{column}"] = [*INPUTS, column]
    for name, columns in GROUPS.items():
        if len(columns) > 1:
            result[f"group_{name}"] = [*INPUTS, *columns]
    result["all_32"] = [*INPUTS, *[name for group in GROUPS.values() for name in group]]
    return result


def study_pipeline(columns):
    pipeline = clone(candidates()["boosting_response"])
    pipeline.set_params(features=SelectedElectricalFeatures(tuple(columns)))
    return pipeline


def study(source, original, output):
    output, original = Path(output), Path(original)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Feature study requires a new empty output directory")
    frame, splits, cv, audit = load_dataset(source)
    original_audit = json.loads((original / "audit.json").read_text())
    if audit["source_sha256"] != original_audit["source_sha256"]:
        raise ValueError("Source differs from the original experiment")
    pd.testing.assert_frame_equal(splits, pd.read_csv(original / "splits.csv", parse_dates=["timestamp"]))
    original_fold_results = pd.read_csv(original / "cv_folds.csv")
    original_predictions = pd.read_csv(original / "cv_predictions.csv")
    development = splits.partition.eq("development")
    allowed_ids = set(frame.loc[development, "sample_id"])
    configurations = feature_sets()
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {
        "objective": "Measure changes caused by feature additions with a fixed classifier",
        "source_sha256": audit["source_sha256"], "seed": 42,
        "classifier": str(candidates()["boosting_response"].named_steps["classifier"]),
        "validation": "Reuse the four original expanding-date development folds",
        "test_scored": False, "previous_test_results_already_known": True,
        "configurations": configurations, "groups": GROUPS,
        "original_model_replaced": False, "lower_accuracy_is_selection_objective": False,
        "accuracy_metrics": ["behaviour_accuracy", "circuit_accuracy", "joint_accuracy"],
        "comparison": "Each addition is compared with the same original 19-feature baseline",
    })
    fold_rows, predictions, summary = [], [], []
    with threadpool_limits(limits=4):
        for name, columns in configurations.items():
            started, rows = time.monotonic(), []
            for fold, (train_rows, valid_rows) in enumerate(cv):
                assert set(frame.iloc[train_rows].sample_id) <= allowed_ids
                assert set(frame.iloc[valid_rows].sample_id) <= allowed_ids
                fitted = study_pipeline(columns).fit(frame.iloc[train_rows][INPUTS], frame.iloc[train_rows][TARGETS])
                predicted = fitted.predict(frame.iloc[valid_rows][INPUTS])
                metrics = compact_scores(scores(frame.iloc[valid_rows][TARGETS], predicted))
                rows.append(metrics)
                fold_rows.append({"configuration": name, "features": len(columns), "fold": fold, **metrics})
                table = prediction_table(frame.iloc[valid_rows], predicted)
                table["configuration"], table["fold"] = name, fold
                predictions.append(table)
            summary.append({"configuration": name, "features": len(columns),
                            **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
                            "joint_accuracy_fold_sd": float(np.std([r["joint_accuracy"] for r in rows])),
                            "seconds": time.monotonic() - started})
            pd.DataFrame(fold_rows).to_csv(output / "fold_results.csv", index=False)
            pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)
            print(f"{name}: {len(columns)} features; behaviour={summary[-1]['behaviour_accuracy']:.2%}; "
                  f"circuit={summary[-1]['circuit_accuracy']:.2%}; both={summary[-1]['joint_accuracy']:.2%}", flush=True)
    comparison = pd.DataFrame(summary).set_index("configuration", drop=False)
    baseline = comparison.loc["original_19"]
    for metric in ("behaviour_accuracy", "circuit_accuracy", "joint_accuracy", "mean_macro_f1"):
        comparison[f"delta_{metric}_points"] = 100 * (comparison[metric] - baseline[metric])
    comparison.to_csv(output / "comparison.csv", index=False)
    cv_predictions = pd.concat(predictions, ignore_index=True)
    cv_predictions.to_csv(output / "validation_predictions.csv", index=False)
    assert set(cv_predictions.sample_id) <= allowed_ids
    # The all-feature control must reproduce the original configuration.
    for fold in range(len(cv)):
        old = original_fold_results.loc[original_fold_results.model.eq("boosting_response") & original_fold_results.fold.eq(fold)].iloc[0]
        new = pd.DataFrame(fold_rows).loc[lambda d: d.configuration.eq("all_32") & d.fold.eq(fold)].iloc[0]
        for metric in ("behaviour_accuracy", "circuit_accuracy", "joint_accuracy", "mean_macro_f1"):
            np.testing.assert_allclose(old[metric], new[metric], rtol=0, atol=1e-14)
        old_p = original_predictions.loc[original_predictions.model.eq("boosting_response") & original_predictions.fold.eq(fold)]
        new_p = cv_predictions.loc[cv_predictions.configuration.eq("all_32") & cv_predictions.fold.eq(fold)]
        for column in ("sample_id", "predicted_behaviour", "predicted_circuit"):
            np.testing.assert_array_equal(old_p[column].to_numpy(), new_p[column].to_numpy())
    # Save a genuinely simpler alternative, explicitly as a baseline, not a replacement.
    simpler = study_pipeline(INPUTS)
    with threadpool_limits(limits=4):
        simpler.fit(frame.loc[development, INPUTS], frame.loc[development, TARGETS])
    selection = {"selected_model": "boosting_original_19_baseline", "training_rows": int(development.sum()),
                 "source_sha256": audit["source_sha256"], "test_used_in_selection": False,
                 "purpose": "Simpler baseline for transparent comparison; not the official selected model",
                 "validation_mean_macro_f1": float(baseline.mean_macro_f1)}
    bundle = {"pipeline": simpler, "targets": TARGETS, "input_columns": INPUTS, "labels": LABELS,
              "selection": selection, "sklearn_version": sklearn.__version__}
    model_path = output / "baseline_19_features.joblib"
    joblib.dump(bundle, model_path, compress=3)
    replay = joblib.load(model_path)["pipeline"]
    np.testing.assert_array_equal(simpler.predict(frame.loc[development, INPUTS]),
                                  replay.predict(frame.loc[development, INPUTS]))
    features = make_features(frame.loc[development, INPUTS])
    guide = []
    for column in features:
        group = next((g for g, names in GROUPS.items() if column in names), "original_measurement")
        guide.append({"feature": column, "group": group, "added": column not in INPUTS})
    pd.DataFrame(guide).to_csv(output / "feature_inventory.csv", index=False)
    verification = {
        "passed": True, "test_rows_scored": 0, "development_rows": int(development.sum()),
        "validation_rows_per_configuration": len(cv_predictions.loc[cv_predictions.configuration.eq("original_19")]),
        "configurations": len(configurations), "same_classifier_and_folds": True,
        "all_feature_control_matches_original_predictions": True,
        "all_feature_control_matches_original_metrics": True,
        "no_test_ids_in_validation_predictions": True,
        "baseline_saved_model_replay_matches": True, "baseline_model_sha256": fingerprint(model_path),
        "original_model_replaced": False,
    }
    write_json(output / "verification.json", verification)
    make_plot(output, comparison)
    make_report(output, comparison)
    return comparison


def make_plot(output, comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["original_19", "group_voltage_slopes", "group_sweep_fit_errors", "group_relative_responses",
             "add_harmonic_ratio", "group_phase_encoding", "all_32"]
    labels = ["Original 19", "+ 2 voltage slopes", "+ 2 fit errors", "+ 6 response ratios",
              "+ 1 harmonic ratio", "+ 2 phase features", "All 32"]
    fig, ax = plt.subplots(figsize=(10, 6.4), layout="constrained")
    positions = np.arange(len(names))
    for offset, metric, label, color in ((-.25, "behaviour_accuracy", "Behaviour", "#2563eb"),
                                        (0., "circuit_accuracy", "Circuit", "#0f766e"),
                                        (.25, "joint_accuracy", "Both correct", "#d97706")):
        values = comparison.loc[names, metric].to_numpy() * 100
        bars = ax.barh(positions + offset, values, height=.24, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(yticks=positions, yticklabels=labels, xlim=(0, 110),
           xlabel="Mean validation accuracy (%)", title="Feature additions with the same gradient boosting classifier")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.15)
    fig.savefig(output / "feature_effects.png", dpi=160)
    plt.close(fig)


def make_report(output, comparison):
    raw, full = comparison.loc["original_19"], comparison.loc["all_32"]
    lines = ["# Feature additions and accuracy", "",
             "The original model uses 19 electrical measurement columns plus 13 calculated features, "
             "for 32 model features. These calculations reuse the existing measurements; they add no "
             "new sensor data. Three duplicated workbook measurement columns are excluded.", "",
             "## Added features", "", "| Feature group | Count | Meaning |",
             "| --- | ---: | --- |",
             "| Voltage slopes | 2 | How current and real power change relative to voltage |",
             "| Sweep fit errors | 2 | Departures from a simple log-voltage response |",
             "| Relative responses | 6 | Current and power at 90%, 95%, 105% divided by their normal values |",
             "| Harmonic ratio | 1 | Current distortion divided by voltage distortion |",
             "| Phase encoding | 2 | Sine and cosine of the supplied phase angle |", "",
             "## Controlled comparison", "",
             "Every row below uses the identical histogram gradient boosting settings (250 iterations, "
             "15 maximum leaves, learning rate 0.07, L2=1, seed 42), identical imputation pipeline, "
             "and the original four expanding-date development folds. Accuracy is the unweighted mean "
             "over the four folds. Both correct requires both labels to be correct on a row.", "",
             "The original test results were already known before this study. This study does not score "
             "the test set again or use it to select features. All results here are development validation "
             "results, not fresh test estimates. No scores or labels were altered to obtain a lower result.", "",
             "| Feature set | Features | Behaviour accuracy | Circuit accuracy | Both correct | Change in both-correct accuracy (percentage points) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for _, row in comparison.iterrows():
        lines.append(f"| {row.configuration} | {row.features} | {row.behaviour_accuracy:.2%} | "
                     f"{row.circuit_accuracy:.2%} | {row.joint_accuracy:.2%} | {row.delta_joint_accuracy_points:+.2f} |")
    lines += ["", f"Adding all 13 features changes behaviour accuracy from {raw.behaviour_accuracy:.2%} "
              f"to {full.behaviour_accuracy:.2%}, circuit accuracy from {raw.circuit_accuracy:.2%} to "
              f"{full.circuit_accuracy:.2%}, and both-correct accuracy from {raw.joint_accuracy:.2%} to "
              f"{full.joint_accuracy:.2%} ({full.delta_joint_accuracy_points:+.2f} percentage points).", "",
              "Each single-feature row adds only that feature to the original 19. Group rows add the "
              "named group to the original 19. The effects cannot be added together because features "
              "overlap in information and interact with the classifier. This study does not establish "
              "statistical significance or the contribution of removing one feature from the full model.", "",
              "## Simpler baseline", "",
              "baseline_19_features.joblib is a separately trained alternative using the original 19 "
              "features and the same gradient boosting settings. It is fitted on the 13,300 development "
              "rows. It has no new test score and does not replace the original model or its report.", "",
              "Use fewer features when they meet a measurement, interpretability or deployment constraint. "
              "A lower number alone does not make accuracy more trustworthy. Because this dataset is "
              "simulated, real-world claims require independent measured data.", "",
              "Example inference from models/simulated-loads/:", "", "```sh",
              f"python -m workbook_classifier predict --model {output / 'baseline_19_features.joblib'} "
              "--input examples/loads.csv --output baseline_predictions.csv", "```", "",
              "The shared input validator still requests the same 19 measured columns; only the added "
              "13 calculations are excluded from this baseline's classifier. See verification.json for "
              "the control reproduction and development/test separation checks.", ""]
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/workbook/source.xlsx"))
    parser.add_argument("--original", type=Path, default=Path("runs/workbook-20261127"))
    parser.add_argument("--output", type=Path, default=Path("runs/feature-study-20261127"))
    args = parser.parse_args()
    study(args.source, args.original, args.output)


if __name__ == "__main__":
    main()
