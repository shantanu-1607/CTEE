"""Recompute features, audit formulas and rank frozen models using development folds.

Only the two supplied datasets are used. No saved estimator, split or source
file is changed. Reference waveforms are implementation tests, not extra data.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TIM = ROOT / "models/timestamped-loads"
SIM = ROOT / "models/simulated-loads"
sys.path[:0] = [str(TIM), str(SIM)]
from load_classifier.data import MEASUREMENTS
from load_classifier.features import FEATURE_NAMES, STATISTICS
from workbook_classifier.data import INPUTS, TARGETS, load_dataset
from workbook_classifier.features import make_features


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def quantile(values, probability):
    """Independent Hyndman-Fan type 7 linear interpolation."""
    ordered = sorted(float(x) for x in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def independent_summary(times, values):
    times, values = np.asarray(times, float), np.asarray(values, float)
    elapsed = times - times[0]
    pairs = [(float(t), float(x)) for t, x in zip(elapsed, values) if math.isfinite(x)]
    if not pairs:
        return dict.fromkeys(STATISTICS, float("nan"))
    good_t, good_x = zip(*pairs)
    mean_t, mean_x = statistics.mean(good_t), statistics.mean(good_x)
    denominator = math.fsum((t - mean_t) ** 2 for t in good_t)
    slope = math.fsum((t - mean_t) * (x - mean_x) for t, x in pairs) / denominator if denominator else float("nan")
    early = [x for t, x in pairs if t <= .2 * elapsed[-1]]
    late = [x for t, x in pairs if t >= .8 * elapsed[-1]]
    rates = [abs((values[i] - values[i - 1]) / (elapsed[i] - elapsed[i - 1]))
             for i in range(1, len(values)) if math.isfinite(values[i]) and math.isfinite(values[i - 1])]
    return dict(zip(STATISTICS, [quantile(good_x, .1), statistics.median(good_x), quantile(good_x, .9),
                                quantile(good_x, .75) - quantile(good_x, .25),
                                statistics.median(early) if early else float("nan"),
                                statistics.median(late) if late else float("nan"), slope,
                                statistics.median(rates) if rates else float("nan")]))


def independent_added(frame):
    result = pd.DataFrame(index=frame.index)
    voltages = frame[["V_L0", "V_L1", "Vrms", "V_L3"]].to_numpy(float)
    for name, prefix, normal in (("current", "I", "Irms"), ("power", "P", "P")):
        values = frame[[f"{prefix}_L0", f"{prefix}_L1", normal, f"{prefix}_L3"]].to_numpy(float)
        slopes = []
        for v, x in zip(voltages, values):
            # An independent least-squares solve rather than the production dot-product formula.
            lv, lx = np.log(v), np.log(x)
            slopes.append(float(np.linalg.lstsq(np.column_stack((lv, np.ones(4))), lx, rcond=None)[0][0]))
        result[f"{name}_voltage_exponent"] = slopes
        for level in (0, 3):
            result[f"{name}_relative_L{level}"] = frame[f"{prefix}_L{level}"] / frame[normal]
    result["harmonic_ratio"] = frame.THD_I / np.maximum(frame.THD_V, 1e-6)
    return result


def identity(name, supplied, calculated, tolerance, assumption, *, diagnostic=False):
    a, b = np.asarray(supplied, float), np.asarray(calculated, float)
    good = np.isfinite(a) & np.isfinite(b)
    residual = np.abs(a[good] - b[good])
    bounds = np.broadcast_to(tolerance, a.shape)[good]
    return {"check": name, "rows_checked": int(good.sum()),
            "max_abs_error": float(residual.max()) if len(residual) else None,
            "mean_abs_error": float(residual.mean()) if len(residual) else None,
            "outside_tolerance": int((residual > bounds).sum()), "assumption": assumption,
            "type": "diagnostic only" if diagnostic else "identity check"}


def reference_waveform(voltage, current, fs, cutoff=1000.):
    """Declared reference conventions; original waveform extractor was not supplied."""
    voltage, current = np.asarray(voltage), np.asarray(current)
    vrms, irms = np.sqrt(np.mean(voltage ** 2)), np.sqrt(np.mean(current ** 2))
    power = float(np.mean(voltage * current))
    spectrum = np.fft.rfft(current)
    frequencies = np.fft.rfftfreq(len(current), 1 / fs)
    energy = np.abs(spectrum) ** 2
    if len(current) % 2 == 0:
        energy[1:-1] *= 2
    else:
        energy[1:] *= 2
    energy[0] = 0
    probabilities = energy / energy.sum()
    good = probabilities > 0
    voltage_spectrum = np.fft.rfft(voltage)
    voltage_energy = np.abs(voltage_spectrum) ** 2
    if len(voltage) % 2 == 0:
        voltage_energy[1:-1] *= 2
    else:
        voltage_energy[1:] *= 2
    voltage_energy[0] = 0
    search = np.flatnonzero((frequencies >= 45) & (frequencies <= 65))
    fundamental = search[np.argmax(np.abs(voltage_spectrum[search]))]
    phase = np.angle(voltage_spectrum[fundamental] * np.conj(spectrum[fundamental]))
    harmonic_indices = np.arange(2 * fundamental, len(spectrum), fundamental)
    centered = current - current.mean()
    second = np.mean(centered ** 2)
    return {"v_rms": float(vrms), "i_rms": float(irms), "P_real_W": power,
            "S_apparent_VA": float(vrms * irms), "pf": power / (vrms * irms),
            "Q_nonactive_var": math.sqrt(max(0., (vrms * irms) ** 2 - power ** 2)),
            "i_crest_factor": float(np.max(np.abs(current)) / irms),
            "v_crest_factor": float(np.max(np.abs(voltage)) / vrms),
            "i_form_factor": float(irms / np.mean(np.abs(current))),
            "i_skew": float(np.mean(centered ** 3) / second ** 1.5),
            "i_kurtosis": float(np.mean(centered ** 4) / second ** 2),
            "i_zero_cross": int(np.sum(current[1:] * current[:-1] < 0)),
            "f0_Hz": float(frequencies[fundamental]),
            "cos_phi": float(np.cos(phase)), "sin_phi": float(np.sin(phase)),
            "i_h3_ratio": float(abs(spectrum[3 * fundamental]) / abs(spectrum[fundamental])),
            "i_h5_ratio": float(abs(spectrum[5 * fundamental]) / abs(spectrum[fundamental])),
            "i_h7_ratio": float(abs(spectrum[7 * fundamental]) / abs(spectrum[fundamental])),
            "i_thd": float(np.sqrt(np.sum(energy[harmonic_indices]) / energy[fundamental])),
            "v_thd": float(np.sqrt(np.sum(voltage_energy[harmonic_indices]) / voltage_energy[fundamental])),
            "i_spec_centroid_Hz": float(np.sum(frequencies * probabilities)),
            "i_spec_entropy": float(-np.sum(probabilities[good] * np.log(probabilities[good]))),
            "i_hf_energy_ratio": float(np.sum(energy[frequencies >= cutoff]) / energy.sum())}


def analytic_tests():
    rows = []

    def record(name, expected, actual, tolerance):
        passed = abs(expected - actual) <= tolerance
        rows.append({"test": name, "expected": float(expected), "calculated": float(actual),
                     "absolute_error": float(abs(expected - actual)), "tolerance": tolerance, "passed": bool(passed)})
        if not passed:
            raise AssertionError(rows[-1])

    fs = 12000
    time = np.arange(fs) / fs
    angle = 2 * np.pi * 50 * time + .23
    voltage = np.sqrt(2) * 230 * np.sin(angle)
    current = np.sqrt(2) * 10 * np.sin(angle - np.pi / 3)
    calculated = reference_waveform(voltage, current, fs)
    for name, expected, tolerance in [("v_rms", 230, 1e-10), ("i_rms", 10, 1e-11),
                                      ("P_real_W", 1150, 1e-8), ("S_apparent_VA", 2300, 1e-8),
                                      ("pf", .5, 1e-12), ("Q_nonactive_var", 2300 * np.sin(np.pi / 3), 1e-8),
                                      ("i_crest_factor", np.sqrt(2), 2e-4), ("v_crest_factor", np.sqrt(2), 2e-4),
                                      ("i_form_factor", np.pi / (2 * np.sqrt(2)), 2e-4),
                                      ("i_skew", 0, 1e-12), ("i_kurtosis", 1.5, 1e-12),
                                      ("cos_phi", .5, 1e-12), ("sin_phi", np.sin(np.pi / 3), 1e-12),
                                      ("f0_Hz", 50, 0), ("i_zero_cross", 100, 0),
                                      ("i_h3_ratio", 0, 1e-12), ("i_h5_ratio", 0, 1e-12), ("i_h7_ratio", 0, 1e-12),
                                      ("i_thd", 0, 1e-12), ("v_thd", 0, 1e-12), ("i_spec_centroid_Hz", 50, 1e-10),
                                      ("i_spec_entropy", 0, 1e-10), ("i_hf_energy_ratio", 0, 1e-12)]:
        record("ideal sine " + name, expected, calculated[name], tolerance)
    harmonic = np.sqrt(2) * 10 * (np.sin(angle) + .1 * np.sin(3 * angle))
    result = reference_waveform(voltage, harmonic, fs)
    record("third harmonic ratio", .1, result["i_h3_ratio"], 1e-12)
    record("total harmonic ratio", .1, result["i_thd"], 1e-12)
    harmonic_voltage = np.sqrt(2) * 230 * (np.sin(angle) + .1 * np.sin(3 * angle))
    record("voltage harmonic ratio", .1, reference_waveform(harmonic_voltage, current, fs)["v_thd"], 1e-12)
    record("power weighted spectral centroid", (50 + .01 * 150) / 1.01, result["i_spec_centroid_Hz"], 1e-10)
    high_frequency = np.sqrt(2) * 10 * (np.sin(angle) + .2 * np.sin(2 * np.pi * 2000 * time))
    record("declared 1000 Hz band energy", .04 / 1.04, reference_waveform(voltage, high_frequency, fs)["i_hf_energy_ratio"], 1e-12)
    nyquist = np.sqrt(2) * 10 * np.sin(angle) + 2 * np.cos(np.pi * np.arange(fs))
    nyquist_result = reference_waveform(voltage, nyquist, fs)
    record("one-sided Nyquist energy weighting", .04 / 1.04, nyquist_result["i_hf_energy_ratio"], 1e-12)
    record("Nyquist harmonic RMS ratio", .2, nyquist_result["i_thd"], 1e-12)
    fixture = independent_summary([0, 1, 2, 3, 4], [3, 5, 7, 9, 11])
    for name, expected in zip(STATISTICS, [3.8, 7, 10.2, 4, 3, 11, 2, 2]):
        record("linear sequence " + name, expected, fixture[name], 1e-12)
    for exponent, label in [(-1, "CP"), (0, "CC"), (1, "CZ")]:
        v = np.array([207., 218.5, 230., 241.5])
        i = 10 * (v / 230) ** exponent
        expected_power = v * i
        i_slope = np.linalg.lstsq(np.column_stack((np.log(v), np.ones(4))), np.log(i), rcond=None)[0][0]
        p_slope = np.linalg.lstsq(np.column_stack((np.log(v), np.ones(4))), np.log(expected_power), rcond=None)[0][0]
        record(label + " current exponent", exponent, i_slope, 1e-12)
        record(label + " power exponent", 1 + exponent, p_slope, 1e-12)
    return rows


def compute():
    raw_path, meta_path = TIM / "data/raw/all_features.csv", TIM / "data/meta_labeled.json"
    raw = pd.read_csv(raw_path).sort_values(["id", "t_start_s"])
    saved = pd.read_csv(TIM / "data/processed/recordings.csv").sort_values("id").reset_index(drop=True)
    results = []
    for count, (recording, part) in enumerate(raw.groupby("id", sort=True), start=1):
        times = (part.t_start_s.to_numpy() + part.t_end_s.to_numpy()) / 2
        row = {"id": int(recording)}
        for measurement in MEASUREMENTS:
            for statistic, value in independent_summary(times, part[measurement].to_numpy()).items():
                row[f"{measurement}__{statistic}"] = value
        results.append(row)
        if count % 200 == 0:
            print(f"Independent recording summaries: {count}/1074", flush=True)
    recomputed = pd.DataFrame(results)
    np.testing.assert_array_equal(recomputed.id, saved.id)
    a, b = recomputed[list(FEATURE_NAMES)].to_numpy(), saved[list(FEATURE_NAMES)].to_numpy()
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-8, equal_nan=True)
    differences = np.abs(a - b)
    pd.DataFrame([{"feature": name, "max_abs_error": float(np.nanmax(differences[:, i])),
                   "missing_count": int(np.isnan(a[:, i]).sum()), "verified": True}
                  for i, name in enumerate(FEATURE_NAMES)]).to_csv(TIM / "outputs/assignment_summary_verification.csv", index=False)
    recomputed.to_csv(TIM / "outputs/assignment_recomputed_summaries.csv", index=False)
    bundle = joblib.load(TIM / "runs/timestamped/model.joblib")
    imputer = bundle["pipeline"].named_steps["impute"]
    transformed = imputer.transform(saved[list(FEATURE_NAMES)])
    transformed_names = imputer.get_feature_names_out(FEATURE_NAMES).tolist()
    assert len(transformed_names) == 248
    model_inputs = pd.DataFrame(transformed, columns=transformed_names)
    model_inputs.insert(0, "id", saved.id)
    model_inputs.to_csv(TIM / "outputs/assignment_model_feature_values.csv", index=False)
    for index in imputer.indicator_.features_:
        column = f"missingindicator_{FEATURE_NAMES[index]}"
        np.testing.assert_array_equal(model_inputs[column], saved[FEATURE_NAMES[index]].isna().astype(int))
    partition = pd.read_csv(TIM / "data/processed/splits.csv").set_index("id").partition
    development = saved.id.map(partition).eq("development")
    np.testing.assert_allclose(imputer.statistics_, np.nanmedian(saved.loc[development, list(FEATURE_NAMES)], axis=0),
                               rtol=1e-12, atol=1e-12)
    frame, splits, _, audit = load_dataset(SIM / "data/workbook/source.xlsx")
    selected = json.loads((SIM / "runs/final-20261127/selection.json").read_text())
    features = make_features(frame)[selected["model_features"]]
    independent = independent_added(frame)
    workbook_checks = []
    for feature in selected["added_features"]:
        np.testing.assert_allclose(independent[feature], features[feature], rtol=1e-10, atol=1e-10)
        workbook_checks.append({"feature": feature, "max_abs_error": float(np.max(np.abs(independent[feature] - features[feature]))),
                                "rows": len(frame), "verified": True})
    pd.DataFrame(workbook_checks).to_csv(SIM / "outputs/assignment_added_verification.csv", index=False)
    full = features.copy()
    full.insert(0, "sample_id", frame.sample_id)
    full.to_csv(SIM / "outputs/assignment_model_feature_values.csv", index=False)
    checks = []
    checks.append(identity("A S equals Vrms times Irms", raw.S_apparent_VA, raw.v_rms * raw.i_rms,
                           1e-8 + 1e-9 * np.abs(raw.S_apparent_VA), "Total RMS apparent power"))
    checks.append(identity("A nonactive magnitude", raw.Q_nonactive_var,
                           np.sqrt(np.maximum(0., raw.S_apparent_VA ** 2 - raw.P_real_W ** 2)),
                           1e-6 + 1e-8 * np.abs(raw.Q_nonactive_var), "Nonnegative residual magnitude, not signed fundamental reactive power"))
    checks.append(identity("A true power factor", raw.pf, raw.P_real_W / raw.S_apparent_VA,
                           1e-8, "True power factor includes waveform distortion"))
    for prefix in ("i", "v"):
        checks.append(identity(f"A {prefix} crest factor", raw[f"{prefix}_crest_factor"], raw[f"{prefix}_peak"] / raw[f"{prefix}_rms"],
                               1e-8, "Assumes supplied peak is maximum absolute waveform value"))
    for function, name in ((np.sin, "sin_phi"), (np.cos, "cos_phi")):
        checks.append(identity("A " + name, raw[name], function(np.deg2rad(raw.phase_deg)), 1e-8,
                               "Supplied fundamental phase angle in degrees"))
    checks.append(identity("A true PF compared with displacement cosine", raw.pf, raw.cos_phi,
                           1e-3, "Equality is not expected for distorted waveforms", diagnostic=True))
    dt = raw.t_end_s - raw.t_start_s
    checks.append(identity("A elapsed window duration", dt, (raw.end_sample - raw.start_sample + 1) / 30000,
                           1e-12, "Sample end inclusive; elapsed-time end exclusive"))
    rounding = 5e-5
    checks.append(identity("B S from rounded voltage and current", frame.S, frame.Vrms * frame.Irms,
                           rounding * (np.abs(frame.Vrms) + np.abs(frame.Irms)) + rounding + rounding ** 2,
                           "Propagated nearest-four-decimal rounding bound"))
    checks.append(identity("B true PF from rounded P and S", frame.PF, frame.P / frame.S,
                           rounding + rounding / (frame.S - rounding) + np.abs(frame.P) * rounding / (frame.S * (frame.S - rounding)),
                           "Propagated four-decimal rounding bound"))
    checks.append(identity("B RMS voltage-current ratio", frame.Zmag, frame.Vrms / frame.Irms,
                           rounding + rounding / (frame.Irms - rounding) + np.abs(frame.Vrms) * rounding / (frame.Irms * (frame.Irms - rounding)),
                           "Magnitude ratio under distortion, not a complete complex impedance"))
    checks.append(identity("B PF compared with cosine of phase", frame.PF, np.cos(np.deg2rad(frame.phi_deg)),
                           1e-3, "Sinusoidal equality is not assumed under distortion", diagnostic=True))
    checks.append(identity("B Q1 compared with total RMS sine relation", frame.Q1, frame.S * np.sin(np.deg2rad(frame.phi_deg)),
                           .1, "Fundamental Q1 need not equal total RMS S sin phase", diagnostic=True))
    fundamental_approximation = frame.S / np.sqrt((1 + frame.THD_V ** 2) * (1 + frame.THD_I ** 2))
    checks.append(identity("B Q1 THD-adjusted diagnostic", frame.Q1,
                           fundamental_approximation * np.sin(np.deg2rad(frame.phi_deg)), .1,
                           "Approximate S1 from total RMS and THD; assumes negligible DC and compatible harmonic bands", diagnostic=True))
    pd.DataFrame(checks).to_csv(ROOT / "docs/feature_assignment_verification.csv", index=False)
    tests = analytic_tests()
    pd.DataFrame(tests).to_csv(ROOT / "docs/feature_assignment_analytic_tests.csv", index=False)
    useful = ["v_rms", "i_rms", "P_real_W", "S_apparent_VA", "Q_nonactive_var", "pf", "phase_deg",
              "cos_phi", "sin_phi", "i_thd", "i_spec_entropy"]
    analysis = {"datasets": {"timestamped": {"raw_rows": len(raw), "raw_columns": len(raw.columns),
                 "recordings": int(raw.id.nunique()), "features": len(FEATURE_NAMES), "fitted_features": len(transformed_names),
                 "missing_summary_values": int(np.isnan(a).sum()), "recomputed_finite_values": int(np.isfinite(a).sum()),
                 "max_summary_absolute_error": float(np.nanmax(differences)), "raw_sha256": sha(raw_path),
                 "metadata_sha256": sha(meta_path), "sample_window": raw.iloc[0][useful].to_dict(),
                 "sample_id": int(recomputed.id.iloc[0]), "sample_summary": recomputed.iloc[0].to_dict(),
                 "sample_model_input": model_inputs.iloc[0].to_dict(), "transformed_names": transformed_names},
                 "workbook": {"rows": len(frame), "columns": 27, "electrical_columns": 22,
                 "distinct_electrical_inputs": len(INPUTS), "added_count": 7, "fitted_features": features.shape[1],
                 "source_sha256": audit["source_sha256"], "sample_id": frame.sample_id.iloc[0],
                 "sample_features": features.iloc[0].to_dict(), "added_checks": workbook_checks,
                 "feature_names": selected["model_features"]}}, "identity_checks": checks,
                 "analytic_tests": tests, "analytic_tests_passed": sum(t["passed"] for t in tests),
                 "summary_recomputation_verified": True, "missing_indicators_verified": True,
                 "training_medians_verified": True, "external_dataset_used": False,
                 "source_waveforms_available": False, "raw_extractor_available": False}
    q1_total = frame.S * np.sin(np.deg2rad(frame.phi_deg))
    q1_adjusted = fundamental_approximation * np.sin(np.deg2rad(frame.phi_deg))
    example_index = (frame.Q1 - q1_total).abs().idxmax()
    analysis["q1_discrepancy_example"] = {
        "sample_id": frame.loc[example_index, "sample_id"],
        "supplied_Q1": float(frame.loc[example_index, "Q1"]),
        "total_rms_prediction": float(q1_total.loc[example_index]),
        "thd_adjusted_prediction": float(q1_adjusted.loc[example_index]),
    }
    dump(ROOT / "docs/feature_assignment_analysis.json", analysis)
    print("Feature recomputation, algebraic checks and analytic tests finished.", flush=True)
    return analysis


def macro(actual, predicted, labels):
    return float(np.mean([2 * np.sum((actual == label) & (predicted == label)) /
                         max(1, np.sum(actual == label) + np.sum(predicted == label)) for label in labels]))


def scorer(actual, predicted, label_sets):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim == 1:
        return macro(actual, predicted, label_sets[0])
    return float(np.mean([macro(actual[:, i], predicted[:, i], labels) for i, labels in enumerate(label_sets)]))


def ranking(model_name, repeats=5):
    if model_name == "timestamped":
        frame = pd.read_csv(TIM / "data/processed/recordings.csv").merge(
            pd.read_csv(TIM / "data/processed/splits.csv")[["id", "partition", "cv_fold"]],
            on="id", validate="one_to_one")
        frame = frame.loc[frame.partition.eq("development")].reset_index(drop=True)
        bundle = joblib.load(TIM / "runs/timestamped/model.joblib")
        columns, labels, y = list(FEATURE_NAMES), [["R", "I", "RC", "RLC"]], frame.load.to_numpy()
        splits = [(np.flatnonzero(frame.cv_fold.ne(fold)), np.flatnonzero(frame.cv_fold.eq(fold))) for fold in range(4)]
        all_names = bundle["pipeline"].named_steps["impute"].get_feature_names_out(FEATURE_NAMES).tolist()
        root = TIM
    else:
        frame, manifest, splits, _ = load_dataset(SIM / "data/workbook/source.xlsx")
        # Fixed production folds have development-only indices. No holdout row is scored here.
        assert all(manifest.iloc[tr].partition.eq("development").all() and manifest.iloc[va].partition.eq("development").all()
                   for tr, va in splits)
        bundle = joblib.load(SIM / "runs/final-20261127/model.joblib")
        columns, labels, y = INPUTS, [["CC", "CP", "CZ"], ["R", "L", "C", "RL", "RC", "LC", "RLC"]], frame[TARGETS].to_numpy()
        all_names = bundle["selection"]["model_features"]
        root = SIM
    effects, group_effects, fold_baselines, coverage = defaultdict(list), defaultdict(list), [], CounterLike()
    with threadpool_limits(limits=4):
        for fold, (train, valid) in enumerate(splits):
            model = clone(bundle["pipeline"])
            model.fit(frame.iloc[train][columns], y[train])
            if model_name == "timestamped":
                matrix = model.named_steps["impute"].transform(frame.iloc[valid][columns])
                names = model.named_steps["impute"].get_feature_names_out(FEATURE_NAMES).tolist()
            else:
                matrix = model[:-1].transform(frame.iloc[valid][columns])
                names = model.named_steps["features"].get_feature_names_out().tolist()
            estimator = model.named_steps["classifier"]
            if model_name == "timestamped":
                estimator.set_params(n_jobs=1)
            actual = y[valid]
            baseline = scorer(actual, estimator.predict(matrix), labels)
            fold_baselines.append({"fold": fold, "train_rows": len(train), "validation_rows": len(valid), "baseline_macro_f1": baseline})
            permutations = [np.random.default_rng(2026 + 100 * fold + repeat).permutation(len(valid)) for repeat in range(repeats)]
            print(f"{model_name} ranking fold {fold + 1}/4: baseline F1={baseline:.4f}, {len(names)} fitted columns", flush=True)
            for index, name in enumerate(names):
                coverage[name] += 1
                original = matrix[:, index].copy()
                for permutation in permutations:
                    matrix[:, index] = original[permutation]
                    effects[name].append(baseline - scorer(actual, estimator.predict(matrix), labels))
                matrix[:, index] = original
                if (index + 1) % 60 == 0:
                    print(f"  {model_name}: {index + 1}/{len(names)} columns checked", flush=True)
            for name in set(all_names) - set(names):
                effects[name].extend([0.] * repeats)
            if model_name == "timestamped":
                for measurement in MEASUREMENTS:
                    indices = [i for i, name in enumerate(names) if name.removeprefix("missingindicator_").split("__")[0] == measurement]
                    original = matrix[:, indices].copy()
                    for permutation in permutations:
                        matrix[:, indices] = original[permutation]
                        group_effects[measurement].append(baseline - scorer(actual, estimator.predict(matrix), labels))
                    matrix[:, indices] = original
    rows = [{"feature": name, "mean_macro_f1_drop": float(np.mean(effects[name])),
             "sd_macro_f1_drop": float(np.std(effects[name], ddof=1)), "evaluations": len(effects[name]),
             "folds_present": coverage[name]} for name in all_names]
    result = pd.DataFrame(rows).sort_values(["mean_macro_f1_drop", "feature"], ascending=[False, True]).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    result.to_csv(root / "outputs/assignment_feature_ranking.csv", index=False)
    groups = pd.DataFrame([{"measurement": name, "mean_macro_f1_drop": float(np.mean(values)),
                            "sd_macro_f1_drop": float(np.std(values, ddof=1)), "evaluations": len(values)}
                           for name, values in group_effects.items()])
    if len(groups):
        groups = groups.sort_values(["mean_macro_f1_drop", "measurement"], ascending=[False, True]).reset_index(drop=True)
        groups.insert(0, "rank", np.arange(1, len(groups) + 1))
        groups.to_csv(root / "outputs/assignment_measurement_group_ranking.csv", index=False)
    pd.DataFrame(fold_baselines).to_csv(root / "outputs/assignment_ranking_folds.csv", index=False)
    evidence = {"metric": "macro-F1" if model_name == "timestamped" else "mean of behaviour and circuit macro-F1",
                "data": "development validation only", "folds": 4, "repeats_per_fold": repeats,
                "seed_rule": "2026 + 100*fold + repeat", "test_rows_scored": 0,
                "individual_feature_count": len(result), "group_count": len(groups),
                "fold_baselines": fold_baselines, "top_features": result.head(10).to_dict(orient="records"),
                "notes": "Conditional model dependence, not causal importance. Correlated features can mask one another. SD spans folds and permutations; not a confidence interval. Negative effects are retained."}
    dump(root / "outputs/assignment_ranking_protocol.json", evidence)
    print(f"{model_name}: complete ranking saved for {len(result)} model inputs.", flush=True)


class CounterLike(defaultdict):
    def __init__(self):
        super().__init__(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--rank", choices=["timestamped", "workbook", "both"])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.compute:
        compute()
    if args.rank:
        for name in (["timestamped", "workbook"] if args.rank == "both" else [args.rank]):
            ranking(name, args.repeats)


if __name__ == "__main__":
    main()
