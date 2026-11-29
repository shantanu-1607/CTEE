"""Finalize a model retaining all original inputs and six or seven added features."""

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .data import INPUTS, LABELS, TARGETS, fingerprint, load_dataset
from .experiment import (bootstrap_days, compact_scores, load_bundle, plot_results,
                         prediction_table, scores, write_json)
from .feature_study import study_pipeline

METRIC_KEYS = ("joint_accuracy", "mean_macro_f1",
               *[f"{target}_{metric}" for target in TARGETS for metric in ("accuracy", "macro_f1")])


def configurations():
    """Small declared comparison informed only by the previous development study."""
    core = ["current_voltage_exponent", "power_voltage_exponent", "harmonic_ratio",
            "current_relative_L0", "power_relative_L0"]
    ratios = [f"{name}_relative_L{level}" for name in ("current", "power") for level in (0, 1, 3)]
    additions = {
        "six_current_high": [*core, "current_relative_L3"],
        "six_power_high": [*core, "power_relative_L3"],
        "six_current_low": [*core, "current_relative_L1"],
        "six_power_low": [*core, "power_relative_L1"],
        "six_single_slope": ["current_voltage_exponent", "harmonic_ratio", "current_relative_L0",
                             "current_relative_L3", "power_relative_L0", "power_relative_L3"],
        "seven_outer_response": [*core, "current_relative_L3", "power_relative_L3"],
        "seven_inner_response": [*core, "current_relative_L1", "power_relative_L1"],
        "seven_all_ratios": ["harmonic_ratio", *ratios],
    }
    return {name: [*INPUTS, *features] for name, features in additions.items()}


def choose(comparison):
    # The primary criterion is unchanged from the original experiment.
    return comparison.sort_values(["mean_macro_f1", "features", "configuration"],
                                  ascending=[False, True, True], kind="stable").iloc[0]


def finalize(source, original, run):
    run, original = Path(run), Path(original)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError("Finalization requires a new, empty run directory")
    frame, splits, cv, audit = load_dataset(source)
    if json.loads((original / "audit.json").read_text())["source_sha256"] != audit["source_sha256"]:
        raise ValueError("Source differs from the original experiment")
    pd.testing.assert_frame_equal(splits, pd.read_csv(original / "splits.csv", parse_dates=["timestamp"]))
    declared = configurations()
    run.mkdir(parents=True)
    write_json(run / "protocol.json", {
        "objective": "Keep all 19 original features plus six or seven calculated features",
        "configurations": declared, "source_sha256": audit["source_sha256"],
        "classifier": str(study_pipeline(INPUTS).named_steps["classifier"]), "seed": 42,
        "selection": "Highest mean of the two target macro-F1 scores over the four development folds",
        "tie_break": "Fewer features, then alphabetical configuration name",
        "prior_feature_study": "outputs/development-comparison",
        "split": "Original four expanding-date development folds and unchanged test IDs",
        "test_used_in_selection": False, "previous_test_results_already_known": True,
        "test_interpretation": "Descriptive re-evaluation on a previously examined holdout, not a fresh independent test",
        "data_is_simulated": True, "external_datasets_used": False,
    })
    write_json(run / "audit.json", audit)
    splits.to_csv(run / "splits.csv", index=False)
    development = splits.partition.eq("development")
    allowed_ids = set(frame.loc[development, "sample_id"])
    folds, summary, predictions = [], [], []
    with threadpool_limits(limits=4):
        for name, columns in declared.items():
            results, started = [], time.monotonic()
            for fold, (tr, va) in enumerate(cv):
                assert set(frame.iloc[tr].sample_id) <= allowed_ids
                assert set(frame.iloc[va].sample_id) <= allowed_ids
                fitted = study_pipeline(columns).fit(frame.iloc[tr][INPUTS], frame.iloc[tr][TARGETS])
                predicted = fitted.predict(frame.iloc[va][INPUTS])
                result = compact_scores(scores(frame.iloc[va][TARGETS], predicted))
                results.append(result)
                folds.append({"configuration": name, "features": len(columns), "fold": fold, **result})
                table = prediction_table(frame.iloc[va], predicted)
                table["configuration"], table["fold"] = name, fold
                predictions.append(table)
            row = {"configuration": name, "features": len(columns), "added_features": len(columns) - len(INPUTS),
                   **{key: float(np.mean([r[key] for r in results])) for key in results[0]},
                   "seconds": time.monotonic() - started}
            summary.append(row)
            pd.DataFrame(folds).to_csv(run / "cv_folds.csv", index=False)
            pd.DataFrame(summary).to_csv(run / "comparison.csv", index=False)
            print(f"{name}: {row['added_features']} additions; behaviour={row['behaviour_accuracy']:.2%}; "
                  f"circuit={row['circuit_accuracy']:.2%}; both={row['joint_accuracy']:.2%}; "
                  f"mean macro-F1={row['mean_macro_f1']:.4f}", flush=True)
    comparison = pd.DataFrame(summary)
    winner = choose(comparison)
    comparison.sort_values("mean_macro_f1", ascending=False).to_csv(run / "comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(run / "cv_predictions.csv", index=False)
    columns = declared[winner.configuration]
    selected = {
        "selected_model": "compact_histogram_gradient_boosting", "configuration": winner.configuration,
        "input_columns": INPUTS, "model_features": columns,
        "added_features": [name for name in columns if name not in INPUTS],
        "feature_count": len(columns), "added_feature_count": len(columns) - len(INPUTS),
        "source_sha256": audit["source_sha256"], "training_rows": int(development.sum()),
        "validation": {key: float(winner[key]) for key in METRIC_KEYS},
        "test_used_in_selection": False, "previous_test_results_already_known": True,
        "seed": 42,
    }
    # Persist the final selection before any holdout inference takes place.
    write_json(run / "selection.json", selected)
    fitted = study_pipeline(columns)
    with threadpool_limits(limits=4):
        fitted.fit(frame.loc[development, INPUTS], frame.loc[development, TARGETS])
    bundle = {"pipeline": fitted, "targets": TARGETS, "input_columns": INPUTS,
              "labels": LABELS, "selection": selected, "sklearn_version": sklearn.__version__}
    joblib.dump(bundle, run / "model.joblib", compress=3)
    write_json(run / "training.json", {
        "selection": selected, "model_sha256": fingerprint(run / "model.joblib"),
        "feature_names": fitted.named_steps["features"].get_feature_names_out().tolist(),
        "classifier_input_count": int(fitted.named_steps["classifier"].n_features_in_),
        "training_fit": scores(frame.loc[development, TARGETS], fitted.predict(frame.loc[development, INPUTS])),
    })
    pd.DataFrame([{"feature": name, "type": "original" if name in INPUTS else "added"}
                  for name in columns]).to_csv(run / "features.csv", index=False)
    test = frame.loc[~development]
    prediction = fitted.predict(test[INPUTS])
    metrics = {
        "evaluation_status": "Previously examined holdout; descriptive re-evaluation after development-only selection",
        "fresh_independent_test": False, "test_used_in_selection": False,
        "test": scores(test[TARGETS], prediction), "uncertainty": bootstrap_days(test, prediction),
        "by_condition": {condition: scores(test.loc[test.condition.eq(condition), TARGETS],
                         prediction[test.condition.eq(condition)]) for condition in sorted(test.condition.unique())},
    }
    prediction_table(test, prediction, fitted).to_csv(run / "test_predictions.csv", index=False)
    write_json(run / "test_metrics.json", metrics)
    plot_results(run, metrics)
    write_report(run, selected, metrics)
    print(f"Trained final model: {selected['feature_count']} features ({selected['added_feature_count']} added).", flush=True)
    return selected


def write_report(run, selected, metrics):
    validation, holdout = selected["validation"], metrics["test"]
    lines = ["# Final electrical load classifier", "",
             f"The final model uses **19 original inputs plus {selected['added_feature_count']} calculated features "
             f"({selected['feature_count']} total)**. It contains two histogram gradient boosting classifiers, "
             "one for behaviour and one for circuit, with shared feature selection and training-median imputation.", "",
             "## Retained additions", ""]
    lines.extend(f"{i}. `{name}`" for i, name in enumerate(selected["added_features"], start=1))
    lines += ["", "All original 19 electrical inputs are retained. No ID, timestamp, hour, label or source-generation "
              "metadata is a predictor. Only the retained feature columns enter the classifier; see features.csv.", "",
              "## Selection and training", "",
              "Eight declared six/seven-addition configurations were compared using identical gradient boosting settings "
              "and the original four expanding-date development folds. Selection maximizes mean macro-F1 across the "
              "two targets and four folds. No target accuracy was imposed. The previous feature study informed the "
              "candidate list using development results. Repeated development comparisons can make validation results optimistic.", "",
              f"Selected configuration: `{selected['configuration']}`. The final pipeline was fitted on all "
              "13,300 development rows (August 1–24, 2022), then saved. The 3,500 August 25–31 rows remain excluded "
              "from fitting. The source workbook, original split IDs and numerical development comparisons are preserved.", "",
              "Each target uses 250 boosting iterations, at most 15 leaves, learning rate 0.07, L2 regularization 1, "
              "no early stopping and seed 42. Validation imputation is fitted separately inside each training fold.", "",
              "## Results", "",
              "| Evaluation | Behaviour accuracy | Circuit accuracy | Both labels correct | Mean target macro-F1 |",
              "| --- | ---: | ---: | ---: | ---: |",
              f"| Development validation, mean of four folds | {validation['behaviour_accuracy']:.2%} | "
              f"{validation['circuit_accuracy']:.2%} | {validation['joint_accuracy']:.2%} | {validation['mean_macro_f1']:.4f} |",
              f"| Previously examined holdout, descriptive re-evaluation | {holdout['behaviour']['accuracy']:.2%} | "
              f"{holdout['circuit']['accuracy']:.2%} | {holdout['joint_accuracy']:.2%} | {holdout['mean_macro_f1']:.4f} |", "",
              "The original 19-feature baseline had 89.73% mean validation accuracy for both labels together; "
              "the previous 32-feature model had 96.83%. These reference figures use the same classifier and folds.", "",
              "The holdout had already been examined for the earlier 32-feature experiment. The retained features "
              "were frozen using development folds before this re-evaluation, but this is **not a fresh independent "
              "test**. Do not describe it as untouched. No test result was used to choose between compact candidates.", "",
              "## Data limits", "",
              "Only the supplied workbook is used. Its documentation describes simulated loads and simulated "
              "behaviour/circuit labels. This model predicts those annotations from a complete four-level voltage "
              "sweep; it is not a demand forecasting model. Real appliance performance has not been established. "
              "Class probabilities are uncalibrated. Full per-class scores, every holdout prediction and uncertainty "
              "estimates are saved separately. The whole-date bootstrap describes variability within the reused holdout "
              "and does not correct for repeated model development.", "",
              "## Use", "", "Run from models/simulated-loads/:", "", "```sh",
              "python -m workbook_classifier predict --input examples/loads.csv --output predictions.csv",
              f"python -m workbook_classifier verify-final --run {run} --refit", "```", "",
              "The model bundle contains the retained columns, trained imputer and both estimators. Its raw input "
              "schema stays at 19 measured columns; the extra features are calculated internally. Read verification.json "
              "for saved-prediction replay, independent recount, feature-count and reproducibility checks.", ""]
    (run / "report.md").write_text("\n".join(lines))


def verify_final(source, run, refit=False, write_record=True):
    run = Path(run)
    frame, splits, cv, audit = load_dataset(source)
    bundle = load_bundle(run / "model.joblib")
    selection = json.loads((run / "selection.json").read_text())
    training = json.loads((run / "training.json").read_text())
    assert bundle["selection"] == selection
    assert selection["source_sha256"] == audit["source_sha256"]
    assert training["model_sha256"] == fingerprint(run / "model.joblib")
    assert 6 <= selection["added_feature_count"] <= 7
    assert selection["model_features"][:len(INPUTS)] == INPUTS
    assert training["classifier_input_count"] == selection["feature_count"] == 19 + selection["added_feature_count"]
    assert bundle["pipeline"].named_steps["features"].get_feature_names_out().tolist() == selection["model_features"]
    assert selection["model_features"] == configurations()[selection["configuration"]]
    pd.testing.assert_frame_equal(splits, pd.read_csv(run / "splits.csv", parse_dates=["timestamp"]))
    comparison = pd.read_csv(run / "comparison.csv")
    assert choose(comparison).configuration == selection["configuration"]
    fold_results = pd.read_csv(run / "cv_folds.csv")
    cv_predictions = pd.read_csv(run / "cv_predictions.csv")
    for name in configurations():
        for fold, (_, valid_rows) in enumerate(cv):
            saved = cv_predictions.loc[cv_predictions.configuration.eq(name) & cv_predictions.fold.eq(fold)]
            np.testing.assert_array_equal(saved.sample_id.to_numpy(), frame.iloc[valid_rows].sample_id.to_numpy())
            np.testing.assert_array_equal(saved[TARGETS].to_numpy(), frame.iloc[valid_rows][TARGETS].to_numpy())
            recount = compact_scores(scores(saved[TARGETS], saved[[f"predicted_{t}" for t in TARGETS]]))
            row = fold_results.loc[fold_results.configuration.eq(name) & fold_results.fold.eq(fold)].iloc[0]
            for key, value in recount.items():
                np.testing.assert_allclose(row[key], value, atol=1e-14, rtol=0)
        row = comparison.loc[comparison.configuration.eq(name)].iloc[0]
        for key in recount:
            np.testing.assert_allclose(row[key], fold_results.loc[fold_results.configuration.eq(name), key].mean(), atol=1e-14, rtol=0)
    test = frame.loc[splits.partition.eq("test")]
    predicted = bundle["pipeline"].predict(test[INPUTS])
    saved = pd.read_csv(run / "test_predictions.csv", parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(prediction_table(test, predicted, bundle["pipeline"]).reset_index(drop=True), saved)
    metrics = json.loads((run / "test_metrics.json").read_text())
    assert metrics["test"] == scores(test[TARGETS], predicted)
    assert metrics["fresh_independent_test"] is False
    joint = np.ones(len(saved), dtype=bool)
    for target in TARGETS:
        actual, answer = saved[target], saved[f"predicted_{target}"]
        labels = LABELS[target]
        counts = np.asarray([[int(((actual == a) & (answer == b)).sum()) for b in labels] for a in labels])
        np.testing.assert_array_equal(counts, metrics["test"][target]["confusion_matrix"])
        denominator = counts.sum(axis=0) + counts.sum(axis=1)
        f1 = np.divide(2 * np.diag(counts), denominator, out=np.zeros(len(labels)), where=denominator > 0)
        np.testing.assert_allclose(f1.mean(), metrics["test"][target]["macro_f1"], atol=1e-14, rtol=0)
        joint &= (actual == answer).to_numpy()
        probability = saved.filter(like=f"{target}_probability_").to_numpy()
        assert np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-12, rtol=0)
    assert int(joint.sum()) == metrics["test"]["joint_correct"]
    contaminated = test.copy()
    for column in ("sample_id", *TARGETS, "condition", "timestamp", "hour_of_day"):
        contaminated[column] = "ignored"
    np.testing.assert_array_equal(bundle["pipeline"].predict(contaminated), predicted)
    evidence = {"passed": True, "model_and_source_hashes_match": True, "splits_unchanged": True,
                "original_19_inputs_retained": True, "added_feature_count": selection["added_feature_count"],
                "classifier_input_count": selection["feature_count"], "cv_predictions_and_scores_recounted": True,
                "selection_matches_development_winner": True, "test_rows_replayed": len(test),
                "independent_confusion_matrix_recount": True, "probabilities_valid": True,
                "labels_and_metadata_ignored": True, "holdout_reuse_disclosed": True,
                "deterministic_refit_matches": None}
    if refit:
        development = splits.partition.eq("development")
        with threadpool_limits(limits=4):
            repeated = study_pipeline(selection["model_features"]).fit(frame.loc[development, INPUTS], frame.loc[development, TARGETS])
        np.testing.assert_array_equal(repeated.predict(frame[INPUTS]), bundle["pipeline"].predict(frame[INPUTS]))
        for a, b in zip(repeated.predict_proba(frame[INPUTS]), bundle["pipeline"].predict_proba(frame[INPUTS])):
            np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
        evidence["deterministic_refit_matches"] = True
        evidence["refit_rows_compared"] = len(frame)
        evidence["probability_tolerance"] = 1e-14
    if write_record:
        write_json(run / "verification.json", evidence)
    return evidence
