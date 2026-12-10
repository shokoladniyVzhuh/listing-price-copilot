"""Shared vehicle features for training and listing drafts."""

import re


UNKNOWN = "(unknown)"
CAT_FEATURES = [
    "manufacturer", "model", "state", "condition", "type", "fuel",
    "transmission", "drive", "title_status", "cylinders",
]
FEATURES = CAT_FEATURES + ["age", "odometer"]
TRIM_FEATURES = FEATURES + ["base_model", "trim"]
TRIM_SUFFIX = re.compile(
    r"(?<=\S)\s+(grand touring|rubicon|king ranch|high country|platinum|"
    r"limited|touring|sport touring|premium plus|xse|xle|sxt|ltz|xl|"
    r"xlt|sr5|sel|se|le|ex-l|ex|lx|ls|lt|sl|sv|sr|slt|s|trd off road)$"
)


def normalize(value):
    return " ".join(str(value).lower().split()) if value else UNKNOWN


def split_trim(model):
    match = TRIM_SUFFIX.search(model)
    if match is None:
        return model, UNKNOWN
    return model[:match.start()], match[1]


def add_trim_features(listings):
    parts = listings["model"].map(split_trim)
    return listings.assign(
        base_model=parts.map(lambda pair: pair[0]),
        trim=parts.map(lambda pair: pair[1]),
    )


def cohort_key(age, model_count, rare_threshold):
    return ("recent" if age <= 3 else "older") + (
        "_rare" if model_count < rare_threshold else "_common"
    )
