
"""DVC stage `baseline`: tune the backoff CTR on tune_day, save it to models/baseline, report NCE on eval_day."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.common.io import read_stats_day
from src.common.params import load_params, publisher_column
from src.evaluate.nce import evaluate, load_scored_day, score
from src.features.build import build_features
from src.train.model import MODELS_ROOT, save_model, write_train_info

MODEL_DIR = MODELS_ROOT / "baseline"
METRICS_PATH = Path("metrics/p1.json")


class BaselineModel(mlflow.pyfunc.PythonModel):
    """Backoff CTR: publisher, then device model, then global CTR."""

    def __init__(self, k: int):
        self.k = k

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        """Returns one click probability per row using the configured backoff."""

        publisher_imps = model_input["publisher_imps"].to_numpy(dtype=np.float64)
        publisher_ctr = model_input["publisher_ctr"].to_numpy(dtype=np.float64)

        device_imps = model_input["device_model_imps"].to_numpy(dtype=np.float64)
        device_ctr = model_input["device_model_ctr"].to_numpy(dtype=np.float64)

        global_ctr = model_input["global_ctr"].to_numpy(dtype=np.float64)

        use_publisher = publisher_imps >= self.k
        use_device = device_imps >= self.k

        predictions = np.where(
            use_publisher,
            publisher_ctr,
            np.where(use_device, device_ctr, global_ctr),
        )

        return predictions.astype(np.float64)


def tune(params: dict) -> tuple[BaselineModel, dict]:
    """Finds the alpha and k with the lowest NCE on the tuning day."""

    tune_day = params["baseline"]["tune_day"]

    # Read only the tuning day. The evaluation day must not influence tuning.
    raw, y = load_scored_day(tune_day)
    stats = read_stats_day(tune_day)

    publisher_col = publisher_column(params)

    best_nce = float("inf")
    best_model = None
    best_feature_params = None

    for alpha in params["baseline"]["alpha_grid"]:

        feature_params = {
            "publisher_col": publisher_col,
            "alpha": alpha,
        }

        features = build_features(
            raw=raw,
            stats=stats,
            params=feature_params,
        )

        for k in params["baseline"]["k_grid"]:

            model = BaselineModel(k=int(k))

            current_nce = score(
                python_model=model,
                features=features,
                y=y,
            )

            if current_nce < best_nce:
                best_nce = current_nce
                best_model = model
                best_feature_params = feature_params.copy()

    if best_model is None:
        raise ValueError("No baseline parameter combinations were evaluated")

    print(
        f"Best baseline: k={best_model.k}, "
        f"alpha={best_feature_params['alpha']}, "
        f"tune NCE={best_nce:.6f}"
    )

    return best_model, best_feature_params


def main() -> None:
    """Tunes, saves and scores the baseline, and writes metrics/p1.json."""

    params = load_params()
    model, feature_params = tune(params)

    save_model(
        model_dir=MODEL_DIR,
        python_model=model,
        feature_params=feature_params,
    )

    metrics = {
        "nce_tune_day": evaluate(
            model_dir=MODEL_DIR,
            day=params["baseline"]["tune_day"],
        ),
        "nce_eval_day": evaluate(
            model_dir=MODEL_DIR,
            day=params["baseline"]["eval_day"],
        ),
    }

    write_train_info(
        model_dir=MODEL_DIR,
        params={"k": model.k, **feature_params},
        metrics=metrics,
    )

    METRICS_PATH.parent.mkdir(exist_ok=True)

    METRICS_PATH.write_text(
        json.dumps(
            {"baseline_nce_day4": metrics["nce_eval_day"]},
            indent=2,
            sort_keys=True,
        ) + "\n"
    )

    print(f"baseline: k={model.k} {feature_params} {metrics}")


if __name__ == "__main__":
    main()
