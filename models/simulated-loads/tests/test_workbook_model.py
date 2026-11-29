from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from workbook_classifier.data import INPUTS, TARGETS, load_dataset
from workbook_classifier.experiment import predict_csv, scores
from workbook_classifier.features import ElectricalFeatures, SelectedElectricalFeatures, make_features, numeric_inputs


@pytest.fixture(scope="session")
def supplied():
    return load_dataset(Path(__file__).resolve().parents[1] / "data/workbook/source.xlsx")


@pytest.mark.parametrize("exponent", [-1., 0., 1.])
def test_voltage_response_exponents_match_known_load_laws(exponent):
    voltage = np.array([207., 218.5, 230., 241.5])
    current = 10 * (voltage / 230) ** exponent
    power = voltage * current
    row = {"Vrms": voltage[2], "Irms": current[2], "P": power[2], "Q1": 0., "S": power[2],
           "PF": 1., "phi_deg": 0., "Zmag": voltage[2] / current[2], "THD_V": .03, "THD_I": .04}
    for i in (0, 1, 3):
        row.update({f"V_L{i}": voltage[i], f"I_L{i}": current[i], f"P_L{i}": power[i]})
    features = make_features(pd.DataFrame([row]))
    assert features.current_voltage_exponent.iloc[0] == pytest.approx(exponent, abs=1e-10)
    assert features.power_voltage_exponent.iloc[0] == pytest.approx(1 + exponent, abs=1e-10)
    assert features.current_log_fit_error.iloc[0] < 1e-12


def test_source_audit_and_every_date_boundary(supplied):
    frame, splits, cv, audit = supplied
    assert (audit["rows"], audit["development_rows"], audit["test_rows"]) == (16800, 13300, 3500)
    assert splits.groupby(frame.timestamp.dt.normalize()).partition.nunique().max() == 1
    assert frame.loc[splits.partition.eq("development"), "timestamp"].max() < frame.loc[splits.partition.eq("test"), "timestamp"].min()
    used = set()
    for train, valid in cv:
        assert frame.iloc[train].timestamp.max() < frame.iloc[valid].timestamp.min()
        assert not set(train) & set(valid)
        assert not used & set(valid)
        assert splits.iloc[valid].partition.eq("development").all()
        used.update(valid)


def test_features_ignore_labels_ids_time_condition_and_duplicate_columns(supplied):
    frame = supplied[0].iloc[:20].copy()
    expected = make_features(frame)
    for name in ("behaviour", "circuit", "sample_id", "condition", "timestamp", "hour_of_day", "V_L2", "I_L2", "P_L2"):
        frame[name] = "untrusted metadata"
    pd.testing.assert_frame_equal(expected, make_features(frame))
    assert expected.shape[1] == 32
    assert set(expected) >= set(INPUTS)


def test_input_validation_exposes_missing_invalid_and_empty_rows(supplied):
    frame = supplied[0].iloc[:3][INPUTS].copy()
    with pytest.raises(ValueError, match="Missing required"):
        numeric_inputs(frame.drop(columns=["I_L3"]))
    with pytest.raises(ValueError, match="positive"):
        numeric_inputs(frame.assign(Irms=0))
    with pytest.raises(ValueError, match="infinite"):
        numeric_inputs(frame.assign(P=np.inf))
    with pytest.raises(ValueError, match="entirely missing"):
        numeric_inputs(frame * np.nan)
    with pytest.raises(ValueError, match="distinct voltage"):
        make_features(frame.assign(V_L0=230, V_L1=230, Vrms=230, V_L3=230))


def test_two_target_training_roundtrip_unlabelled_csv_and_probabilities(tmp_path, supplied):
    frame = supplied[0].iloc[:100].copy()
    model = Pipeline([("features", ElectricalFeatures()),
                      ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                      ("classifier", ExtraTreesClassifier(n_estimators=12, random_state=42))])
    training = frame.iloc[:80].copy()
    training.loc[training.index[0], "THD_I"] = np.nan
    model.fit(training[INPUTS], training[TARGETS])
    assert model.named_steps["impute"].statistics_[INPUTS.index("THD_I")] == pytest.approx(training.THD_I.median())
    before = model.named_steps["impute"].statistics_.copy()
    expected = model.predict(frame.iloc[80:][INPUTS])
    bundle = {"pipeline": model, "targets": TARGETS, "input_columns": INPUTS,
              "sklearn_version": sklearn.__version__}
    path, source, output = [tmp_path / name for name in ("model.joblib", "inputs.csv", "answers.csv")]
    joblib.dump(bundle, path)
    frame.iloc[80:][["sample_id", *INPUTS]].to_csv(source, index=False)
    actual = predict_csv(path, source, output)
    np.testing.assert_array_equal(actual[["predicted_behaviour", "predicted_circuit"]], expected)
    for target in TARGETS:
        assert actual.filter(like=f"{target}_probability_").sum(axis=1).to_numpy() == pytest.approx(np.ones(20))
    np.testing.assert_array_equal(before, model.named_steps["impute"].statistics_)
    with pytest.raises(FileExistsError):
        predict_csv(path, source, output)


def test_metrics_count_both_targets_instead_of_averaging_accuracy():
    actual = np.array([["CC", "R"], ["CP", "L"], ["CZ", "C"], ["CC", "RL"]])
    predicted = np.array([["CC", "R"], ["CP", "R"], ["CC", "C"], ["CC", "RL"]])
    result = scores(actual, predicted)
    assert result["behaviour"]["accuracy"] == .75
    assert result["circuit"]["accuracy"] == .75
    assert result["joint_accuracy"] == .5
    assert result["joint_correct"] == 2


def test_feature_study_selects_only_declared_features_and_rejects_metadata(supplied):
    frame = supplied[0].iloc[:10]
    chosen = ("Vrms", "current_voltage_exponent")
    transformer = SelectedElectricalFeatures(chosen).fit(frame)
    np.testing.assert_allclose(transformer.transform(frame), make_features(frame).loc[:, chosen])
    assert transformer.get_feature_names_out().tolist() == list(chosen)
    with pytest.raises(ValueError, match="non-electrical"):
        SelectedElectricalFeatures(("Vrms", "behaviour")).fit(frame)
    with pytest.raises(ValueError, match="unique"):
        SelectedElectricalFeatures(("Vrms", "Vrms")).fit(frame)


def test_feature_study_changes_representation_without_changing_classifier(supplied):
    from workbook_classifier.feature_study import GROUPS, feature_sets, study_pipeline
    configurations = feature_sets()
    assert len([name for name in configurations if name.startswith("add_")]) == 13
    assert len(configurations["original_19"]) == 19
    assert len(configurations["all_32"]) == 32
    assert sum(map(len, GROUPS.values())) == 13
    raw = study_pipeline(configurations["original_19"])
    full = study_pipeline(configurations["all_32"])
    assert raw.named_steps["classifier"].estimator.get_params() == full.named_steps["classifier"].estimator.get_params()
    frame = supplied[0].iloc[:10]
    assert raw.named_steps["features"].fit_transform(frame).shape == (10, 19)
    assert full.named_steps["features"].fit_transform(frame).shape == (10, 32)


def test_compact_candidates_retain_originals_and_respect_feature_budget(supplied):
    from workbook_classifier.compact import configurations
    from workbook_classifier.feature_study import GROUPS, study_pipeline
    allowed = {name for group in GROUPS.values() for name in group}
    frame = supplied[0].iloc[:8]
    for columns in configurations().values():
        assert columns[:19] == INPUTS
        assert len(columns) in (25, 26)
        assert len(set(columns)) == len(columns)
        assert set(columns[19:]) <= allowed
        transformed = study_pipeline(columns).named_steps["features"].fit_transform(frame)
        assert transformed.shape == (len(frame), len(columns))


def test_compact_selection_uses_macro_f1_and_prefers_fewer_features_only_on_ties():
    from workbook_classifier.compact import choose
    comparison = pd.DataFrame([
        {"configuration": "seven", "features": 26, "mean_macro_f1": .98, "joint_accuracy": .94},
        {"configuration": "six", "features": 25, "mean_macro_f1": .98, "joint_accuracy": .93},
        {"configuration": "lower_f1", "features": 25, "mean_macro_f1": .97, "joint_accuracy": .99},
    ])
    assert choose(comparison).configuration == "six"
    comparison.loc[0, "mean_macro_f1"] = .981
    assert choose(comparison).configuration == "seven"
