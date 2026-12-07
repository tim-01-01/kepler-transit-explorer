import json

import joblib
import numpy as np

from src.data.preprocessing import N_MEASUREMENTS
from src.model import (
    COMPARISON_CONFIGURATIONS,
    COMPARISON_MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)


def load_comparison(path=COMPARISON_MODEL_PATH):
    """Load and validate the comparison bundle created by local training."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError("Expected a version 1 comparison artifact.")
    if bundle.get("measurement_count") != N_MEASUREMENTS:
        raise ValueError(
            f"Comparison models must expect {N_MEASUREMENTS} measurements."
        )

    configurations = bundle.get("configurations")
    if configurations != COMPARISON_CONFIGURATIONS:
        raise ValueError(
            "Comparison artifact does not match the five model configurations."
        )

    models = bundle.get("models")
    report = bundle.get("validation")
    report_models = report.get("configurations") if isinstance(report, dict) else None
    if (
        not isinstance(models, dict)
        or not isinstance(report_models, dict)
        or models.keys() != configurations.keys()
        or report_models.keys() != configurations.keys()
    ):
        raise ValueError(
            "Comparison model and validation IDs must match the configurations."
        )

    winner = report.get("winner")
    if not isinstance(winner, str) or winner not in models:
        raise ValueError("Comparison validation winner must identify a saved model.")

    threshold = report.get("default_threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Comparison threshold must be a number between 0 and 1.")

    for name, model in models.items():
        if not callable(getattr(model, "predict_proba", None)) or not np.array_equal(
            getattr(model, "classes_", None), [False, True]
        ):
            raise ValueError(
                f"Comparison model {name} must predict both trained classes."
            )

    try:
        json.dumps(comparison_metadata(bundle), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Comparison metadata must be valid JSON.") from error

    return bundle


def comparison_metadata(bundle):
    return {
        "measurement_count": bundle["measurement_count"],
        "configurations": bundle["configurations"],
        "validation": bundle["validation"],
    }


def predict_comparison(bundle, flux):
    report = bundle["validation"]
    threshold = report["default_threshold"]
    curve = [flux]
    predictions = []
    for name in bundle["configurations"]:
        score = float(bundle["models"][name].predict_proba(curve)[0, 1])
        if not 0 <= score <= 1:
            raise ValueError(f"Comparison model {name} returned an invalid score.")
        predictions.append(
            {
                "configuration": name,
                "score": score,
                "label": POSITIVE_LABEL if score >= threshold else NEGATIVE_LABEL,
            }
        )

    return {
        "winner": report["winner"],
        "threshold": threshold,
        "predictions": predictions,
    }
