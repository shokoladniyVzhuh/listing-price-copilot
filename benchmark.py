"""Compare comparable-car medians and quantile boosting on later listings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool


SOURCE = "austinreese/craigslist-carstrucks-data"
QUANTILES = [0.1, 0.5, 0.9]
PRICE_BOUNDS = (1_000, 100_000)
MIN_GROUP = 30
RARE_MODEL_THRESHOLD = 20
UNKNOWN = "(unknown)"
CAT_FEATURES = [
    "manufacturer", "model", "state", "condition", "type", "fuel",
    "transmission", "drive", "title_status", "cylinders",
]
FEATURES = CAT_FEATURES + ["age", "odometer"]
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
    if len(days) < 10:
        raise ValueError("Expected at least ten distinct listing days")
    validation_start, test_start = days[len(days) * 70 // 100], days[len(days) * 85 // 100]
    return {
        "train": listings.loc[listings["day"] < validation_start].reset_index(drop=True),
        "validation": listings.loc[
            (listings["day"] >= validation_start) & (listings["day"] < test_start)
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


def fit_boosted_prices(train, validation):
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
    training = Pool(train[FEATURES], np.log1p(train["price"]), cat_features=CAT_FEATURES)
    tuning = Pool(validation[FEATURES], np.log1p(validation["price"]), cat_features=CAT_FEATURES)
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


def run(data_path, output):
    listings, audit = load_listings(data_path)
    splits = temporal_split(listings)
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    split_summary = {
        name: {"rows": len(table), "from": str(table["day"].min().date()),
               "through": str(table["day"].max().date())}
        for name, table in splits.items()
    }
    print(json.dumps({"audit": audit, "splits": split_summary}, indent=2), flush=True)

    baseline, comparable_group = comparable_prices(train, test)
    model = fit_boosted_prices(train, validation)
    raw_boosted = np.expm1(model.predict(test[FEATURES]))
    crossed = np.any(np.diff(raw_boosted, axis=1) < 0, axis=1)
    boosted = np.sort(raw_boosted, axis=1)

    model_keys = ["manufacturer", "model"]
    counts = train.groupby(model_keys, observed=True).size()
    train_counts = counts.reindex(pd.MultiIndex.from_frame(test[model_keys]), fill_value=0).to_numpy()
    cohorts = {
        "all": np.ones(len(test), dtype=bool),
        "rare_model": train_counts < RARE_MODEL_THRESHOLD,
        "common_model": train_counts >= RARE_MODEL_THRESHOLD,
        "unseen_model": train_counts == 0,
        "recent_model_year": test["age"].to_numpy() <= 3,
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
        "trees": model.tree_count_,
        "boosted_intervals_reordered": int(crossed.sum()),
        "audit": audit,
        "splits": split_summary,
        "test_metrics": {
            name: {"comparable_median": measure(actual[mask], baseline[mask]),
                   "quantile_boosting": measure(actual[mask], boosted[mask])}
            for name, mask in cohorts.items() if mask.any()
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    model.save_model(str(output / "quantile_boosting.cbm"))
    predictions = test[["day", "manufacturer", "model", "year", "state", "odometer", "price"]].copy()
    predictions["train_model_count"] = train_counts
    predictions["comparable_group"] = comparable_group
    for name, estimates in (("baseline", baseline), ("boosted", boosted)):
        predictions[[f"{name}_{quantile}" for quantile in ("p10", "p50", "p90")]] = np.round(estimates, 2)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    print("FINAL_METRICS", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)
