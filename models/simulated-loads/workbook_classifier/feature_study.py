"""Feature groups and fixed classifier used by the final model's development study."""

from sklearn.base import clone

from .data import INPUTS
from .experiment import candidates
from .features import SelectedElectricalFeatures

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
