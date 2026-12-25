"""DVC stage `stats`: the CTR-stats table, stats/day=YYYYMMDD/part.parquet, for each day in params.stats.days."""

import datetime
import shutil
import sys
from pathlib import Path

import polars as pl

from src.common.io import CLEAN_ROOT, STATS_ROOT, read_clean_day, write_stats
from src.common.params import load_params, publisher_column


def compute_stats(clean_root: Path, day: int, key_types: list[str], publisher_col: str) -> pl.DataFrame:
    """The stats used for scoring `day`: one row per (key_type, key), counted over every clean day before `day`."""

    files = sorted(clean_root.glob("day=*/part.parquet"))

    if not files:
        raise ValueError(f"{clean_root}: no clean data available")

    # Read all historical data strictly before the scoring day.
    historical = (
        pl.scan_parquet(
            [str(path) for path in files],
            hive_partitioning=False,
        )
        .filter(pl.col("day") < day)
    )

    available_columns = set(historical.collect_schema().names())

    required_columns = {"day", "click", "device_model", "hour_of_day", publisher_col}
    missing = required_columns - available_columns

    if missing:
        raise ValueError(f"Clean data is missing required columns: {sorted(missing)}")

    results = []

    for key_type in key_types:

        # Global statistics have exactly one key: "all".
        if key_type == "global":
            stats = historical.select(
                pl.len().cast(pl.Int64).alias("imps"),
                pl.col("click").sum().cast(pl.Int64).alias("clicks"),
            ).collect()

            stats = stats.with_columns(
                pl.lit("all").alias("key")
            )

        else:
            # The parameter name "publisher" refers to the configured publisher column.
            column = publisher_col if key_type == "publisher" else key_type

            if column not in available_columns:
                raise ValueError(
                    f"Unknown stats key type {key_type!r}: "
                    f"column {column!r} does not exist"
                )

            stats = (
                historical
                .group_by(column)
                .agg(
                    pl.len().cast(pl.Int64).alias("imps"),
                    pl.col("click").sum().cast(pl.Int64).alias("clicks"),
                )
                .rename({column: "key"})
                .with_columns(
                    pl.col("key").cast(pl.String)
                )
                .collect()
            )

        stats = stats.with_columns(
            pl.lit(day, dtype=pl.Int32).alias("day"),
            pl.lit(key_type, dtype=pl.String).alias("key_type"),
        )

        results.append(
            stats.select(
                "day",
                "key_type",
                "key",
                "imps",
                "clicks",
            )
        )

    if not results:
        raise ValueError("No statistics key types were configured")

    return pl.concat(results)


def days_before(first: int, end: int) -> list[int]:
    """Every calendar day from `first` up to, not including, `end`, all YYYYMMDD."""
    first_date, end_date = (datetime.datetime.strptime(str(day), "%Y%m%d") for day in (first, end))
    dates = [first_date + datetime.timedelta(days=n) for n in range((end_date - first_date).days)]
    return [int(date.strftime("%Y%m%d")) for date in dates]


def build_stats(clean_root: Path, stats_root: Path, params: dict) -> None:
    """Writes the stats for every day in params.stats.days, replacing stats_root."""
    stats_days = params["stats"]["days"]
    # Each stats day counts every day before it, so the clean days must start before the first stats day and have no
    # gap up to the last one; otherwise the counts come out short.
    clean_days = sorted(int(path.name.removeprefix("day=")) for path in clean_root.glob("day=*"))
    if len(clean_days) == 0 or clean_days[0] >= stats_days[0]:
        sys.exit(f"{clean_root}: no clean day before {stats_days[0]}, the first day in params.stats.days")
    missing = sorted(set(days_before(first=clean_days[0], end=max(stats_days))) - set(clean_days))
    if len(missing) > 0:
        sys.exit(f"{clean_root}: clean days {missing} are missing; is every day of the drop in RAW_DIR?")
    first_day = stats_days[0]
    publisher_col = publisher_column(params)
    # A drop of the other slice has one placeholder value in the publisher column: `slice` is wrong in params.yaml.
    if read_clean_day(day=first_day, root=clean_root, columns=[publisher_col])[publisher_col].nunique() == 1:
        sys.exit(f"{publisher_col} has one value on {first_day}: is `slice` in params.yaml site, as Phase 1 asks?")
    shutil.rmtree(stats_root, ignore_errors=True)
    for day in stats_days:
        stats = compute_stats(
            clean_root=clean_root,
            day=day,
            key_types=params["stats"]["key_types"],
            publisher_col=publisher_col,
        )
        write_stats(day=day, stats=stats, root=stats_root)
        print(f"stats for {day}: {stats.height} keys")


if __name__ == "__main__":
    build_stats(clean_root=CLEAN_ROOT, stats_root=STATS_ROOT, params=load_params())
