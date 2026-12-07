from math import isnan

from sklearn.metrics import precision_recall_curve

from src.compare import THRESHOLDS, average_precision_by_fold, threshold_metrics
from src.model import POSITIVE_LABEL, RANDOM_STATE, THRESHOLD


def build_validation_report(validation, *, configurations):
    """Summarize out-of-fold predictions for the model comparison interface."""
    names = tuple(configurations)
    if not names:
        raise ValueError("Provide at least one model configuration.")

    n_splits = int(validation["fold"].nunique())
    if n_splits < 2:
        raise ValueError(
            "At least two validation folds are needed to report AP spread."
        )

    fold_metrics = average_precision_by_fold(validation, configurations=names)
    operating_points = threshold_metrics(validation, configurations=names)
    positive = validation["label"].eq(POSITIVE_LABEL)

    results = {}
    for name in names:
        fold_ap = fold_metrics.loc[
            fold_metrics["configuration"].eq(name), "average_precision"
        ]
        precision, recall, _ = precision_recall_curve(
            positive, validation[name], drop_intermediate=True
        )
        thresholds = (
            operating_points.loc[operating_points["configuration"].eq(name)]
            .drop(columns="configuration")
            .to_dict(orient="records")
        )
        for point in thresholds:
            if isnan(point["precision"]):
                point["precision"] = None

        results[name] = {
            "average_precision_mean": float(fold_ap.mean()),
            "average_precision_std": float(fold_ap.std(ddof=1)),
            "average_precision_by_fold": fold_ap.tolist(),
            "precision_recall": {
                "recall": recall.tolist(),
                "precision": precision.tolist(),
            },
            "threshold_metrics": thresholds,
        }

    return {
        "dataset": "exoTrain.csv",
        "sample_count": len(validation),
        "positive_count": int(positive.sum()),
        "positive_label": POSITIVE_LABEL,
        "n_splits": n_splits,
        "random_state": RANDOM_STATE,
        "default_threshold": THRESHOLD,
        "thresholds": list(THRESHOLDS),
        "winner": max(
            results, key=lambda name: results[name]["average_precision_mean"]
        ),
        "configurations": results,
    }
