"""Row-local, label-free voltage-response features shared by training and inference."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import INPUTS


def numeric_inputs(frame):
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError("Inputs must be a DataFrame with unique column names")
    missing = sorted(set(INPUTS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required measurement columns: {missing}")
    data = frame.loc[:, INPUTS].apply(pd.to_numeric, errors="raise").astype(float)
    if data.empty or np.isinf(data.to_numpy()).any() or data.isna().all(axis=1).any():
        raise ValueError("Empty, infinite, or entirely missing measurement rows")
    positive = [c for c in INPUTS if c not in ("Q1", "phi_deg", "PF", "THD_V", "THD_I")]
    if (data[positive] <= 0).any().any():
        raise ValueError("This model requires positive RMS, power, and impedance measurements")
    if ((data[["PF", "THD_V", "THD_I"]] < 0).any().any() or (data.PF > 1.0001).any()):
        raise ValueError("Invalid power factor or distortion measurement")
    return data


def make_features(frame, engineered=True):
    data = numeric_inputs(frame)
    if not engineered:
        return data
    result = data.copy()
    voltage = data[["V_L0", "V_L1", "Vrms", "V_L3"]].to_numpy()
    x = np.log(voltage)
    centered = x - x.mean(axis=1, keepdims=True)
    denominator = np.sum(centered ** 2, axis=1)
    if np.any(np.isfinite(denominator) & (denominator < 1e-10)):
        raise ValueError("Voltage sweep must contain distinct voltage levels")
    for name, normal, prefix in (("current", "Irms", "I"), ("power", "P", "P")):
        values = data[[f"{prefix}_L0", f"{prefix}_L1", normal, f"{prefix}_L3"]].to_numpy()
        y = np.log(values)
        slope = np.sum(centered * y, axis=1) / denominator
        residual = y - y.mean(axis=1, keepdims=True) - slope[:, None] * centered
        result[f"{name}_voltage_exponent"] = slope
        result[f"{name}_log_fit_error"] = np.sqrt(np.mean(residual ** 2, axis=1))
        for level in (0, 1, 3):
            result[f"{name}_relative_L{level}"] = data[f"{prefix}_L{level}"] / data[normal]
    # A floor only protects a zero voltage-distortion denominator.
    result["harmonic_ratio"] = data.THD_I / np.maximum(data.THD_V, 1e-6)
    result["sin_phase"] = np.sin(np.deg2rad(data.phi_deg))
    result["cos_phase"] = np.cos(np.deg2rad(data.phi_deg))
    return result


class ElectricalFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, engineered=True):
        self.engineered = engineered

    def fit(self, X, y=None):
        features = make_features(X, self.engineered)
        self.feature_names_in_ = np.asarray(INPUTS, dtype=object)
        self.n_features_in_ = len(INPUTS)
        self.output_names_ = features.columns.to_numpy()
        return self

    def transform(self, X):
        return make_features(X, self.engineered).to_numpy()

    def get_feature_names_out(self, input_features=None):
        return self.output_names_


class SelectedElectricalFeatures(TransformerMixin, BaseEstimator):
    """Select a declared subset for controlled development-only feature studies."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        features = make_features(X)
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("Feature subset must be nonempty and unique")
        if set(self.columns) - set(features):
            raise ValueError("Feature subset contains an unknown or non-electrical column")
        self.feature_names_in_ = np.asarray(INPUTS, dtype=object)
        self.n_features_in_ = len(INPUTS)
        self.output_names_ = np.asarray(self.columns, dtype=object)
        return self

    def transform(self, X):
        return make_features(X).loc[:, self.columns].to_numpy()

    def get_feature_names_out(self, input_features=None):
        return self.output_names_
