"""Load a versioned pricing model and score a confirmed listing."""

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from vehicle_features import CAT_FEATURES, UNKNOWN, cohort_key, normalize


class PricingModel:
    def __init__(self, path):
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.counts = json.loads((path / "model_counts.json").read_text(encoding="utf-8"))
        model_path = path / "quantile_boosting.cbm"
        with model_path.open("rb") as source:
            fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        if fingerprint != self.manifest["model_sha256"]:
            raise ValueError("The model file does not match the manifest's checksum.")
        self.model = CatBoostRegressor()
        self.model.load_model(str(model_path))
        if self.manifest["features"] != self.model.feature_names_:
            raise ValueError("The model does not match the manifest's feature list.")

    def estimate(self, fields):
        make, model, trim = (normalize(fields[key]) for key in ("manufacturer", "model", "trim"))
        if make == UNKNOWN or model == UNKNOWN:
            raise ValueError("Enter the make and model.")
        try:
            year, mileage = int(fields["year"]), int(fields["odometer"])
        except ValueError as error:
            raise ValueError("Enter the model year and odometer reading as whole numbers.") from error
        current_year = date.today().year
        if not 1990 <= year <= current_year + 1 or not 0 <= mileage <= 300_000:
            raise ValueError(f"Use model years 1990–{current_year + 1} and mileage up to 300,000 miles.")
        state = normalize(fields["state"])
        name = f"{model} {trim}" if trim != UNKNOWN else model
        age = max(0, current_year - year)
        inputs = {field: normalize(fields.get(field)) for field in CAT_FEATURES}
        inputs.update(
            manufacturer=make, model=name, age=age, odometer=mileage, state=state,
            base_model=model, trim=trim,
        )
        frame = pd.DataFrame([inputs], columns=self.model.feature_names_)
        lower, median, upper = sorted(np.expm1(self.model.predict(frame)[0]))
        count = self.counts.get(f"{make}|{name}", 0)
        cohort = cohort_key(age, count, self.manifest["rare_model_threshold"])
        offsets = self.manifest["calibration_offsets_usd"]
        offset = offsets.get(cohort, offsets["global"])
        return {
            "range_usd": [round(max(0, lower - offset["lower"])), round(upper + offset["upper"])],
            "price_usd": round(median),
            "model_version": self.manifest["model_sha256"],
            "training_cutoff": self.manifest["observed_through"],
            "matching_training_rows": count,
        }
