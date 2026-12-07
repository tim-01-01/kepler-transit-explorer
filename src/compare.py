import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.model import (
    MODEL_CONFIGURATIONS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RANDOM_STATE,
    THRESHOLD,
    make_model,
)

N_SPLITS = 5
THRESHOLDS = (0.10, 0.25, THRESHOLD)


def cross_validated_scores(curves, target, *, models=None):
    if models is None:
        models = {
            name: make_model(detrend, classifier=classifier)
            for name, (classifier, detrend) in MODEL_CONFIGURATIONS.items()
        }
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    fold_ids = np.empty(len(target), dtype=int)
    scores = {name: np.empty(len(target)) for name in models}

    for fold, (fit_idx, valid_idx) in enumerate(
        splitter.split(curves, target), start=1
    ):
        fold_ids[valid_idx] = fold
        fit_curves, valid_curves = curves[fit_idx], curves[valid_idx]
        for name, estimator in models.items():
            model = clone(estimator)
            model.fit(fit_curves, target[fit_idx])
            scores[name][valid_idx] = model.predict_proba(valid_curves)[:, 1]

    return pd.DataFrame(
        {
            "row_index": np.arange(len(target)),
            "fold": fold_ids,
            "label": np.where(target, POSITIVE_LABEL, NEGATIVE_LABEL),
            **scores,
        }
    )


def average_precision_by_fold(validation, *, configurations=MODEL_CONFIGURATIONS):
    rows = []
    for fold, data in validation.groupby("fold", sort=True):
        positive = data["label"].eq(POSITIVE_LABEL)
        for name in configurations:
            rows.append(
                {
                    "configuration": name,
                    "fold": fold,
                    "average_precision": average_precision_score(positive, data[name]),
                }
            )
    return pd.DataFrame(rows)


def threshold_metrics(validation, *, configurations=MODEL_CONFIGURATIONS):
    positive = validation["label"].eq(POSITIVE_LABEL)
    positive_count = int(positive.sum())
    rows = []
    for name in configurations:
        for threshold in THRESHOLDS:
            flagged = validation[name].ge(threshold)
            flagged_count = int(flagged.sum())
            found = int((positive & flagged).sum())
            rows.append(
                {
                    "configuration": name,
                    "threshold": threshold,
                    "precision": found / flagged_count if flagged_count else np.nan,
                    "recall": found / positive_count,
                    "true_positives": found,
                    "false_positives": flagged_count - found,
                    "false_negatives": positive_count - found,
                }
            )
    return pd.DataFrame(rows)
