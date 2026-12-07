import json
from uuid import uuid4

import joblib
from threadpoolctl import threadpool_limits

from src.compare import cross_validated_scores
from src.comparison_validation import build_validation_report
from src.data.preprocessing import N_MEASUREMENTS
from src.model import (
    COMPARISON_CONFIGURATIONS,
    COMPARISON_MODEL_PATH,
    PROJECT_ROOT,
    make_model,
)
from src.train import load_training_data

RESULTS_DIR = PROJECT_ROOT / "results" / "final_comparison"


def save_comparison(bundle, validation_scores):
    run_id = uuid4().hex
    COMPARISON_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    staging = RESULTS_DIR / f".{run_id}"
    staging.mkdir(parents=True)
    report_dir = RESULTS_DIR / run_id
    model_file = COMPARISON_MODEL_PATH.with_name(f".comparison-{run_id}.joblib")
    report_file = staging / "validation.json"
    scores_file = staging / "validation_scores.csv"
    try:
        report = json.dumps(
            bundle["validation"], ensure_ascii=False, indent=2, allow_nan=False
        )
        report_file.write_text(report + "\n", encoding="utf-8")
        validation_scores.to_csv(scores_file, index=False)
        joblib.dump({**bundle, "validation_run": run_id}, model_file, compress=3)

        # Publish the bundle only after its paired validation files are complete.
        staging.rename(report_dir)
        model_file.replace(COMPARISON_MODEL_PATH)
    finally:
        model_file.unlink(missing_ok=True)
        if staging.is_dir():
            report_file.unlink(missing_ok=True)
            scores_file.unlink(missing_ok=True)
            staging.rmdir()
    return report_dir


def main():
    curves, target = load_training_data()
    models = {
        name: make_model(**options)
        for name, options in COMPARISON_CONFIGURATIONS.items()
    }

    print(
        f"Validating {len(models)} configurations on {len(target)} curves...",
        flush=True,
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        scores = cross_validated_scores(curves, target, models=models)
        report = build_validation_report(scores, configurations=models)

        for name, model in models.items():
            print(f"Fitting {name} on all training curves...", flush=True)
            model.fit(curves, target)

    bundle = {
        "format_version": 1,
        "measurement_count": N_MEASUREMENTS,
        "configurations": COMPARISON_CONFIGURATIONS,
        "models": models,
        "validation": report,
    }
    report_dir = save_comparison(bundle, scores)

    winner = report["winner"]
    winning_ap = report["configurations"][winner]["average_precision_mean"]
    print(f"Validation leader: {winner} (mean AP {winning_ap:.4f}).")
    print(f"Saved model bundle to {COMPARISON_MODEL_PATH}")
    print(f"Saved validation report and scores to {report_dir}")


if __name__ == "__main__":
    main()
