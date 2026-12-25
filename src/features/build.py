
"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import numpy as np
import pandas as pd


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""

    publisher_col = params.get("publisher_col", "site_id")
    alpha = float(params.get("alpha", 3))

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")

    # Work with copies so that the input DataFrames remain unchanged.
    stats = stats.copy()

    # Find the global historical CTR.
    global_rows = stats[
        (stats["key_type"] == "global") &
        (stats["key"] == "all")
    ]

    if global_rows.empty:
        raise ValueError("Statistics table has no global CTR row")

    global_imps = float(global_rows.iloc[0]["imps"])
    global_clicks = float(global_rows.iloc[0]["clicks"])

    if global_imps <= 0:
        raise ValueError("Global impression count must be positive")

    global_ctr = global_clicks / global_imps

    def safe_keys(series):
        """Convert valid categorical values to strings; missing values become None."""
        return series.map(
            lambda value: None if pd.isna(value) else str(value)
        )

    def get_statistics(key_type):
        """Build a lookup from category key to (impressions, clicks)."""
        selected = stats[stats["key_type"] == key_type]

        return {
            str(row["key"]): (
                float(row["imps"]),
                float(row["clicks"]),
            )
            for _, row in selected.iterrows()
        }

    def add_group_features(keys, lookup, prefix):
        """Add impression counts and globally smoothed CTR for a category."""

        values = [
            lookup.get(key, (0.0, 0.0)) if key is not None
            else (0.0, 0.0)
            for key in keys
        ]

        imps = np.array([value[0] for value in values], dtype=np.float64)
        clicks = np.array([value[1] for value in values], dtype=np.float64)

        smoothed_ctr = (
            clicks + alpha * global_ctr
        ) / (
            imps + alpha
        )

        features[f"{prefix}_imps"] = imps
        features[f"{prefix}_ctr"] = smoothed_ctr

    features = pd.DataFrame(index=raw.index)

    # Global historical information.
    features["global_imps"] = global_imps
    features["global_ctr"] = global_ctr

    # Publisher features.
    if publisher_col in raw.columns:
        publisher_keys = safe_keys(raw[publisher_col])
    else:
        publisher_keys = pd.Series(None, index=raw.index)

    add_group_features(
        publisher_keys,
        get_statistics("publisher"),
        "publisher",
    )

    # Device-model features.
    if "device_model" in raw.columns:
        device_keys = safe_keys(raw["device_model"])
    else:
        device_keys = pd.Series(None, index=raw.index)

    add_group_features(
        device_keys,
        get_statistics("device_model"),
        "device_model",
    )

    # Hour-of-day features.
    if "hour" in raw.columns:
        numeric_hour = pd.to_numeric(raw["hour"], errors="coerce")
        hour_of_day = numeric_hour % 100

        valid_hour = (
            numeric_hour.notna()
            & (numeric_hour == np.floor(numeric_hour))
            & hour_of_day.between(0, 23)
        )

        hour_keys = hour_of_day.where(valid_hour).map(
            lambda value: str(int(value)) if pd.notna(value) else None
        )
    else:
        hour_keys = pd.Series(None, index=raw.index)

    add_group_features(
        hour_keys,
        get_statistics("hour_of_day"),
        "hour_of_day",
    )

    # Guarantee finite numerical output, including malformed or missing input fields.
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(global_ctr)

    return features.reset_index(drop=True)
