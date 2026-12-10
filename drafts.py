"""Extract draft fields and store their provenance locally."""

import json
import re
import sqlite3
from contextlib import closing

from vehicle_features import UNKNOWN, normalize, split_trim


YEAR = re.compile(r"\b(?:19[9]\d|20[0-3]\d)\b")
MILEAGE = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k)?\s*(?:miles?|mi)\b", re.I)
FIELD_NAMES = ("manufacturer", "model", "trim", "year", "odometer", "state", "price")
DETAILS = ("condition", "type", "fuel", "transmission", "drive", "title_status", "cylinders")


def extract_fields(description, model_counts):
    """Return supported facts with the exact source snippet for each value."""
    catalog = {}
    for key in model_counts:
        make, model = key.split("|", 1)
        catalog.setdefault(make, set()).add(model)
    if not catalog:
        return {}
    make_pattern = "|".join(re.escape(make) for make in sorted(catalog, key=len, reverse=True))
    make_match = re.search(rf"\b(?:{make_pattern})\b", description, re.I)
    result = {}

    def add(field, value, match):
        result[field] = {"value": str(value), "source": "extracted", "evidence": match[0]}

    if make_match:
        make = normalize(make_match[0])
        add("manufacturer", make, make_match)
        models = sorted(catalog[make], key=lambda model: (-len(model), model))
        after_make = description[make_match.end():]
        for model in models:
            model_pattern = r"\s+".join(map(re.escape, model.split()))
            match = re.match(rf"\s+({model_pattern})(?![\w-])", after_make, re.I)
            if match:
                base, trim = split_trim(model)
                result["model"] = {"value": base, "source": "extracted", "evidence": match[1]}
                if trim != UNKNOWN:
                    trim_pattern = r"\s+".join(map(re.escape, trim.split()))
                    evidence = re.search(rf"{trim_pattern}$", match[1], re.I)
                    result["trim"] = {"value": trim, "source": "extracted", "evidence": evidence[0]}
                break

    mileage = MILEAGE.search(description)
    if mileage:
        miles = float(mileage[1].replace(",", "")) * (1000 if mileage[2] else 1)
        if miles.is_integer() and 0 <= miles <= 300_000:
            add("odometer", int(miles), mileage)

    years = [
        match for match in YEAR.finditer(description)
        if mileage is None or not mileage.start() <= match.start() < mileage.end()
    ]
    if len(years) == 1:
        add("year", years[0][0], years[0])
    return result


def read_drafts(path):
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as connection, connection:
        return connection.execute(
            "SELECT id, updated_at, payload FROM drafts ORDER BY updated_at DESC, id DESC"
        ).fetchall()


def save_draft(path, draft_id, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS drafts (
                id INTEGER PRIMARY KEY,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                payload TEXT NOT NULL
            )"""
        )
        serialized = json.dumps(payload, ensure_ascii=False)
        if draft_id is None:
            cursor = connection.execute("INSERT INTO drafts(payload) VALUES (?)", (serialized,))
            return cursor.lastrowid
        cursor = connection.execute(
            "UPDATE drafts SET payload = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (serialized, draft_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("This draft no longer exists.")
        return draft_id
