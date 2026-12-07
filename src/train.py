from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.data.preprocessing import N_MEASUREMENTS
from src.model import (
    MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    PROJECT_ROOT,
    make_model,
)

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "exoTrain.csv"
FLUX_COLUMNS = [f"FLUX.{number}" for number in range(1, N_MEASUREMENTS + 1)]


def load_labeled_curves(path):
    data = pd.read_csv(path)
    if data.columns.tolist() != ["LABEL", *FLUX_COLUMNS]:
        raise ValueError("Expected LABEL followed by FLUX.1 through FLUX.3197.")
    if set(data["LABEL"].unique()) != {NEGATIVE_LABEL, POSITIVE_LABEL}:
        raise ValueError("Expected labels 1 and 2.")

    curves = data[FLUX_COLUMNS].to_numpy(dtype=np.float64)
    target = data["LABEL"].eq(POSITIVE_LABEL).to_numpy()
    return curves, target


def load_training_data(path=TRAIN_PATH):
    return load_labeled_curves(path)


def main():
    curves, target = load_training_data()
    model = make_model(detrend=False)
    model.fit(curves, target)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as directory:
        temporary_path = Path(directory) / MODEL_PATH.name
        joblib.dump(model, temporary_path)
        temporary_path.replace(MODEL_PATH)

    print(f"Saved {MODEL_PATH} after training on {len(target)} curves.")


if __name__ == "__main__":
    main()
