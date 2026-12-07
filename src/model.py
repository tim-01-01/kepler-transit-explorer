from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data.preprocessing import extract_curve_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "baseline.joblib"
COMPARISON_MODEL_PATH = PROJECT_ROOT / "models" / "comparison.joblib"
THRESHOLD = 0.5
POSITIVE_LABEL = 2
NEGATIVE_LABEL = 1
RANDOM_STATE = 42

MODEL_CONFIGURATIONS = {
    "logistic_normalized": ("logistic", False),
    "logistic_detrended": ("logistic", True),
    "forest_normalized": ("random_forest", False),
    "forest_detrended": ("random_forest", True),
}
COMPARISON_CONFIGURATIONS = {
    name: {"classifier": classifier, "detrend": detrend, "periodic": False}
    for name, (classifier, detrend) in MODEL_CONFIGURATIONS.items()
}
COMPARISON_CONFIGURATIONS["logistic_periodic"] = {
    "classifier": "logistic",
    "detrend": False,
    "periodic": True,
}


def make_model(detrend, *, classifier="logistic", periodic=False):
    if classifier == "logistic":
        estimator = LogisticRegression(class_weight="balanced", max_iter=1000)
    elif classifier == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    elif classifier == "gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=3,
            min_samples_leaf=20,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    feature_options = {"detrend": detrend}
    if periodic:
        feature_options["periodic"] = True
    return make_pipeline(
        FunctionTransformer(extract_curve_features, kw_args=feature_options),
        StandardScaler(),
        estimator,
    )
