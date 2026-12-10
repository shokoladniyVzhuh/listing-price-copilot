"""Compare comparable-car medians and quantile boosting on later listings."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor, Pool

from vehicle_features import (
    CAT_FEATURES, FEATURES, TRIM_FEATURES, UNKNOWN, add_trim_features, cohort_key,
)


SOURCE = "austinreese/craigslist-carstrucks-data"
QUANTILES = [0.1, 0.5, 0.9]
PRICE_BOUNDS = (1_000, 100_000)
MIN_GROUP = 30
RARE_MODEL_THRESHOLD = 20
MIN_CALIBRATION_GROUP = 200
GROUPS = (
    ("manufacturer", "model", "year", "mileage_bin", "state"),
    ("manufacturer", "model", "year", "mileage_bin"),
    ("manufacturer", "model", "year"),
    ("manufacturer", "model", "age_band"),
    ("manufacturer", "model"),
    ("manufacturer", "age_band", "mileage_bin"),
    ("type", "age_band", "mileage_bin"),
)
INPUT_COLUMNS = CAT_FEATURES + ["price", "year", "odometer", "posting_date", "VIN", "description"]


def load_listings(path):
    listings = pd.read_csv(path, usecols=INPUT_COLUMNS, dtype=str)
    audit = {"raw_rows": len(listings)}
    for column in ("price", "year", "odometer"):
        numeric = pd.to_numeric(listings[column], errors="coerce")
        audit[f"invalid_{column}_rows"] = int((listings[column].notna() & numeric.isna()).sum())
        listings[column] = numeric
    for column in CAT_FEATURES:
        listings[column] = (
            listings[column].fillna("").astype(str).str.strip().str.lower()
            .str.replace(r"\s+", " ", regex=True).replace("", UNKNOWN)
        )
    listings["day"] = pd.to_datetime(
        listings["posting_date"], format="mixed", errors="coerce", utc=True
    ).dt.normalize()
    age = listings["day"].dt.year - listings["year"]
    eligible = (
        listings["day"].notna()
        & listings["price"].between(*PRICE_BOUNDS)
        & listings["year"].ge(1990)
        & age.ge(-1)
        & listings["odometer"].between(0, 300_000)
        & listings["manufacturer"].ne(UNKNOWN)
        & listings["model"].ne(UNKNOWN)
    )
    listings = listings.loc[eligible].sort_values("day", kind="stable").copy()
    audit["eligible_before_deduplication"] = len(listings)

    vin = listings["VIN"].fillna("").str.strip().str.upper()
    valid_vin = vin.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}") & ~vin.str.fullmatch(r"(.)\1{16}")
    vin_duplicate = valid_vin & vin.where(valid_vin).duplicated()
    audit["duplicate_vin_rows"] = int(vin_duplicate.sum())
    listings = listings.loc[~vin_duplicate].copy()

    description = (
        listings["description"].fillna("").str.casefold()
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )
    signature = listings[["manufacturer", "model", "year", "odometer"]].assign(description=description)
    repost = description.str.len().ge(32) & signature.duplicated()
    audit["duplicate_listing_rows"] = int(repost.sum())
    listings = listings.loc[~repost].drop(columns=["VIN", "description", "posting_date"]).copy()
    listings["year"] = listings["year"].astype(int)
    listings["age"] = (listings["day"].dt.year - listings["year"]).clip(lower=0).astype(int)
    listings["age_band"] = listings["age"] // 5
    listings["mileage_bin"] = (listings["odometer"] // 25_000).astype(int)
    audit["retained_rows"] = len(listings)
    return listings, audit


def temporal_split(listings):
    days = listings["day"].drop_duplicates().sort_values().tolist()
    if len(days) < 20:
        raise ValueError("Expected at least twenty distinct listing days")
    validation_start, calibration_start, test_start = (
        days[len(days) * fraction // 100] for fraction in (70, 80, 85)
    )
    return {
        "train": listings.loc[listings["day"] < validation_start].reset_index(drop=True),
        "validation": listings.loc[
            (listings["day"] >= validation_start) & (listings["day"] < calibration_start)
        ].reset_index(drop=True),
        "calibration": listings.loc[
            (listings["day"] >= calibration_start) & (listings["day"] < test_start)
        ].reset_index(drop=True),
        "test": listings.loc[listings["day"] >= test_start].reset_index(drop=True),
    }


def comparable_prices(train, test):
    estimates = np.full((len(test), 3), np.nan)
    selected_group = np.full(len(test), "global", dtype=object)
    for keys in GROUPS:
        grouped = train.groupby(list(keys), observed=True)["price"]
        supported = grouped.size().loc[lambda n: n >= MIN_GROUP].index
        summary = grouped.quantile(QUANTILES).unstack().reindex(supported)
        matches = summary.reindex(pd.MultiIndex.from_frame(test[list(keys)])).to_numpy()
        take = np.isnan(estimates[:, 1]) & np.isfinite(matches[:, 1])
        estimates[take] = matches[take]
        selected_group[take] = "+".join(keys)
    empty = np.isnan(estimates[:, 1])
    estimates[empty] = train["price"].quantile(QUANTILES).to_numpy()
    return estimates, selected_group


def fit_boosted_prices(train, validation, features):
    model = CatBoostRegressor(
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
        iterations=400,
        depth=7,
        learning_rate=0.08,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=50,
    )
    categorical = [column for column in features if column not in ("age", "odometer")]
    training = Pool(train[features], np.log1p(train["price"]), cat_features=categorical)
    tuning = Pool(validation[features], np.log1p(validation["price"]), cat_features=categorical)
    model.fit(training, eval_set=tuning, early_stopping_rounds=40, use_best_model=True)
    return model


def measure(actual, estimate):
    covered = (estimate[:, 0] <= actual) & (actual <= estimate[:, 2])
    return {
        "rows": len(actual),
        "mae_usd": float(np.abs(actual - estimate[:, 1]).mean()),
        "coverage": float(covered.mean()),
        "mean_width_usd": float((estimate[:, 2] - estimate[:, 0]).mean()),
    }


def predict(model, table):
    features = model.feature_names_
    return np.sort(np.expm1(model.predict(table[features])), axis=1)


def model_frequency(table, counts):
    return counts.reindex(
        pd.MultiIndex.from_frame(table[["manufacturer", "model"]]), fill_value=0
    ).to_numpy()


def calibration_groups(table, train_counts):
    return np.array([
        cohort_key(age, count, RARE_MODEL_THRESHOLD)
        for age, count in zip(table["age"], train_counts)
    ])


def fit_calibration(actual, estimates, groups):
    scores = np.stack((estimates[:, 0] - actual, actual - estimates[:, 2]), axis=1)
    buckets = {"global": np.ones(len(groups), dtype=bool)}
    for group in np.unique(groups):
        if (groups == group).sum() >= MIN_CALIBRATION_GROUP:
            buckets[str(group)] = groups == group
    offsets = {}
    for group, mask in buckets.items():
        group_scores = scores[mask]
        size = len(group_scores)
        rank = min(size - 1, int(np.ceil((size + 1) * 0.9)) - 1)
        bounds = np.maximum(0, np.sort(group_scores, axis=0)[rank])
        offsets[group] = {"rows": size, "lower": float(bounds[0]), "upper": float(bounds[1])}
    return offsets


def calibrate(estimates, groups, offsets):
    adjusted = estimates.copy()
    for group in np.unique(groups):
        offset = offsets.get(group, offsets["global"])
        adjusted[groups == group, 0] -= offset["lower"]
        adjusted[groups == group, 2] += offset["upper"]
    return adjusted


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(data_path, output):
    listings, audit = load_listings(data_path)
    listings = add_trim_features(listings)
    splits = temporal_split(listings)
    train, validation, calibration, test = splits.values()
    split_summary = {
        name: {"rows": len(table), "from": str(table["day"].min().date()),
               "through": str(table["day"].max().date())}
        for name, table in splits.items()
    }
    print(json.dumps({"audit": audit, "splits": split_summary}, indent=2), flush=True)

    baseline, comparable_group = comparable_prices(train, test)
    counts = train.groupby(["manufacturer", "model"], observed=True).size()
    train_counts = model_frequency(test, counts)
    validation_recent = validation.loc[validation["age"].le(3)]
    selection = validation_recent if len(validation_recent) >= 100 else validation
    variants = {"structured": FEATURES, "with_trim": TRIM_FEATURES}
    models, validation_scores, estimates = {}, {}, {"comparable_median": baseline}
    for name, features in variants.items():
        print(f"Training {name}", flush=True)
        models[name] = fit_boosted_prices(train, validation, features)
        selection_estimate = predict(models[name], selection)
        residuals = selection["price"].to_numpy()[:, None] - selection_estimate
        quantiles = np.array(QUANTILES)
        validation_scores[name] = float(
            np.maximum(residuals * quantiles, residuals * (quantiles - 1)).mean()
        )
        estimates[name] = predict(models[name], test)

    selected = min(validation_scores, key=validation_scores.get)
    model = models[selected]
    offsets = fit_calibration(
        calibration["price"].to_numpy(),
        predict(model, calibration),
        calibration_groups(calibration, model_frequency(calibration, counts)),
    )
    estimates["calibrated"] = calibrate(
        estimates[selected], calibration_groups(test, train_counts), offsets
    )
    cohorts = {
        "all": np.ones(len(test), dtype=bool),
        "rare_model": train_counts < RARE_MODEL_THRESHOLD,
        "common_model": train_counts >= RARE_MODEL_THRESHOLD,
        "unseen_model": train_counts == 0,
        "recent_model_year": test["age"].to_numpy() <= 3,
        "recent_rare_model": (test["age"].to_numpy() <= 3) & (train_counts < RARE_MODEL_THRESHOLD),
    }
    actual = test["price"].to_numpy()
    metrics = {
        "data": SOURCE,
        "target": "historical listing asking price, USD",
        "price_bounds_usd": list(PRICE_BOUNDS),
        "maximum_odometer_miles": 300_000,
        "oldest_model_year": 1990,
        "quantiles": QUANTILES,
        "rare_model_train_count_below": RARE_MODEL_THRESHOLD,
        "recent_max_age_years": 3,
        "minimum_comparable_group_size": MIN_GROUP,
        "trees": {name: candidate.tree_count_ for name, candidate in models.items()},
        "model_selection": {
            "cohort": "recent_model_year" if selection is validation_recent else "all",
            "rows": len(selection),
            "validation_pinball_loss_usd": validation_scores,
            "selected": selected,
        },
        "calibration_offsets_usd": offsets,
        "identified_trim": {
            name: int(table["trim"].ne(UNKNOWN).sum()) for name, table in splits.items()
        },
        "audit": audit,
        "splits": split_summary,
        "test_metrics": {
            name: {
                method: measure(actual[mask], predictions[mask])
                for method, predictions in estimates.items()
            }
            for name, mask in cohorts.items() if mask.any()
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    model_path = output / "quantile_boosting.cbm"
    model.save_model(str(model_path))
    manifest = {
        "format_version": 1,
        "dataset": SOURCE,
        "dataset_sha256": sha256_file(data_path),
        "model_sha256": sha256_file(model_path),
        "features": model.feature_names_,
        "selected_variant": selected,
        "calibration_offsets_usd": offsets,
        "rare_model_threshold": RARE_MODEL_THRESHOLD,
        "observed_through": split_summary["train"]["through"],
        "splits": split_summary,
        "python": platform.python_version(),
        "catboost": catboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "model_counts.json").write_text(
        json.dumps({f"{make}|{name}": count for (make, name), count in counts.items()}),
        encoding="utf-8",
    )
    predictions = test[["day", "manufacturer", "model", "year", "state", "odometer", "price"]].copy()
    predictions["train_model_count"] = train_counts
    predictions["comparable_group"] = comparable_group
    for name, prices in estimates.items():
        predictions[[f"{name}_{quantile}" for quantile in ("p10", "p50", "p90")]] = np.round(prices, 2)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    print("FINAL_METRICS", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)
