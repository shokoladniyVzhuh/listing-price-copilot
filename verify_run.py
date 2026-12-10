"""Verify that a pricing artifact agrees with its held-out predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    with (path / "quantile_boosting.cbm").open("rb") as model:
        require(hashlib.file_digest(model, "sha256").hexdigest() == manifest["model_sha256"], "Model hash mismatch.")
    splits = metrics["splits"]
    require(splits == manifest["splits"], "Metric and manifest split dates differ.")
    require(
        all(splits[before]["through"] < splits[after]["from"]
            for before, after in zip(("train", "validation", "calibration"), ("validation", "calibration", "test"))),
        "Date splits overlap.",
    )
    with (path / "test_predictions.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == splits["test"]["rows"], "Incorrect test row count.")
    dates = [row["day"][:10] for row in rows]
    require(min(dates) == splits["test"]["from"] and max(dates) == splits["test"]["through"], "Incorrect test dates.")
    threshold = metrics["rare_model_train_count_below"]
    rare = [row for row in rows if int(row["train_model_count"]) < threshold]
    recent = [
        row for row in rows
        if int(row["day"][:4]) - int(row["year"]) <= metrics["recent_max_age_years"]
    ]
    cohorts = {
        "all": rows,
        "rare_model": rare,
        "common_model": [row for row in rows if int(row["train_model_count"]) >= threshold],
        "unseen_model": [row for row in rows if row["train_model_count"] == "0"],
        "recent_model_year": recent,
        "recent_rare_model": [row for row in recent if int(row["train_model_count"]) < threshold],
    }
    cent_rounding = 0.005001
    for cohort, subset in cohorts.items():
        if not subset:
            continue
        for method, report in metrics["test_metrics"][cohort].items():
            values = [
                (float(row["price"]), *(float(row[f"{method}_p{q}"]) for q in (10, 50, 90)))
                for row in subset
            ]
            label = f"{cohort}/{method}"
            require(len(values) == report["rows"], f"Wrong row count for {label}.")
            require(all(low <= mid <= high for _, low, mid, high in values), f"Invalid interval for {label}.")
            mae = mean(abs(actual - mid) for actual, _, mid, _ in values)
            width = mean(high - low for _, low, _, high in values)
            coverage_low = mean(low + cent_rounding <= actual <= high - cent_rounding for actual, low, _, high in values)
            coverage_high = mean(low - cent_rounding <= actual <= high + cent_rounding for actual, low, _, high in values)
            require(abs(mae - report["mae_usd"]) <= cent_rounding, f"Wrong MAE for {label}.")
            require(abs(width - report["mean_width_usd"]) <= 2 * cent_rounding, f"Wrong width for {label}.")
            require(coverage_low <= report["coverage"] <= coverage_high, f"Wrong coverage for {label}.")
    print(f"Verified the model checksum, date splits and metrics for {len(rows):,} test listings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    verify(parser.parse_args().results)
