"""Local draft editor for Listing Price Copilot."""

import json
import os
from pathlib import Path

import streamlit as st

from drafts import DETAILS, FIELD_NAMES, extract_fields, read_drafts, save_draft
from pricing import PricingModel


ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("COPILOT_ARTIFACTS", ROOT / "results"))
DRAFT_DB = Path(os.environ.get("COPILOT_DRAFT_DB", ROOT / "data" / "drafts.sqlite3"))
LABELS = {
    "manufacturer": "Make", "model": "Model", "trim": "Trim", "year": "Model year",
    "odometer": "Odometer (miles)", "state": "US state code", "price": "Asking price (USD)",
    "condition": "Condition", "type": "Body type", "fuel": "Fuel",
    "transmission": "Transmission", "drive": "Drive", "title_status": "Title status",
    "cylinders": "Cylinders",
}
SOURCES = {"manual": "Entered manually", "extracted": "Extracted from text", "model": "Suggested by model"}


@st.cache_resource
def load_model(path, model_stamp, manifest_stamp, counts_stamp):
    return PricingModel(path)


def new_draft():
    st.session_state.update(
        draft_id=None, description="", provenance={}, estimate=None,
        **dict.fromkeys((*FIELD_NAMES, *DETAILS), ""),
    )


def open_draft(draft_id, data):
    new_draft()
    st.session_state.update(
        draft_id=draft_id,
        description=data["description"],
        provenance=data["fields"],
        **{field: row["value"] for field, row in data["fields"].items()},
    )


def provenance_for(field):
    value = st.session_state[field].strip()
    saved = st.session_state.provenance.get(field)
    if saved and saved["value"] == value:
        return saved
    return {"value": value, "source": "manual"} if value else None


def field_changed(field):
    st.session_state.provenance.pop(field, None)


def fill_from_text(model_counts):
    suggestions = extract_fields(st.session_state.description, model_counts)
    for field in ("manufacturer", "model", "trim", "year", "odometer"):
        existing = provenance_for(field)
        if existing and existing["source"] == "manual":
            continue
        suggestion = suggestions.get(field)
        if suggestion:
            st.session_state[field] = suggestion["value"]
            st.session_state.provenance[field] = suggestion
        elif existing and existing["source"] == "extracted":
            st.session_state[field] = ""
            st.session_state.provenance.pop(field)


def written_fields():
    return {field: record for field in (*FIELD_NAMES, *DETAILS) if (record := provenance_for(field))}


def pricing_inputs():
    return {field: st.session_state[field].strip() for field in (*FIELD_NAMES[:-1], *DETAILS)}


def use_price(estimate):
    value = str(estimate["price_usd"])
    st.session_state.price = value
    st.session_state.provenance["price"] = {
        "value": value, "source": "model",
        "model_version": estimate["model_version"], "range_usd": estimate["range_usd"],
        "estimated_for": pricing_inputs(),
    }


def show_field(field):
    st.text_input(LABELS[field], key=field, on_change=field_changed, args=(field,))
    record = provenance_for(field)
    if record:
        status = SOURCES[record["source"]]
        if record.get("evidence"):
            status += f' · “{record["evidence"]}”'
        st.caption(status)


def main():
    st.set_page_config(page_title="Listing Price Copilot", page_icon="🚘", layout="centered")
    st.title("Listing Price Copilot")
    if "draft_id" not in st.session_state:
        new_draft()
    if saved_draft := st.session_state.pop("saved_draft", None):
        st.success(f"Saved draft #{saved_draft}.")
    stamps = [ARTIFACTS / name for name in ("quantile_boosting.cbm", "manifest.json", "model_counts.json")]
    model = None
    if all(path.is_file() for path in stamps):
        try:
            model = load_model(ARTIFACTS, *(path.stat().st_mtime_ns for path in stamps))
        except (ValueError, KeyError) as error:
            st.error(str(error))
    else:
        st.info("Put the benchmark model, manifest, and model counts in the results directory to enable suggestions.")

    with st.sidebar:
        st.button("New draft", on_click=new_draft)
        for draft_id, updated, payload in read_drafts(DRAFT_DB):
            data = json.loads(payload)
            fields = data["fields"]
            label = " ".join(fields[key]["value"] for key in ("manufacturer", "model", "year") if key in fields)
            st.button(
                f"#{draft_id} {label or 'Untitled draft'}", key=f"open-{draft_id}",
                help=updated, on_click=open_draft, args=(draft_id, data),
            )

    if st.session_state.draft_id:
        st.caption(f"Draft #{st.session_state.draft_id}")
    st.text_area("Vehicle description", key="description", placeholder="Toyota Camry SE 2022, 42k miles")
    st.button("Extract fields", disabled=model is None, on_click=fill_from_text, args=(model.counts if model else {},))

    columns = st.columns(2)
    for index, field in enumerate(FIELD_NAMES[:-1]):
        with columns[index % 2]:
            show_field(field)
    with st.expander("Additional vehicle details"):
        columns = st.columns(2)
        for index, field in enumerate(DETAILS):
            with columns[index % 2]:
                show_field(field)

    inputs = pricing_inputs()
    if st.button("Estimate asking price", disabled=model is None):
        st.session_state.estimate = None
        try:
            st.session_state.estimate = {"inputs": inputs, **model.estimate(inputs)}
        except ValueError as error:
            st.error(str(error))

    estimate = st.session_state.estimate
    if estimate and estimate["inputs"] == inputs:
        lower, upper = estimate["range_usd"]
        st.metric("Suggested asking price", f"${estimate['price_usd']:,}")
        st.caption(
            f"${lower:,}–${upper:,} estimated range · "
            f"{estimate['matching_training_rows']:,} matching training listings · "
            f"model {estimate['model_version'][:10]} · "
            f"training data through {estimate['training_cutoff']}"
        )
        st.button("Use suggested price", on_click=use_price, args=(estimate,))

    show_field("price")
    price = provenance_for("price")
    if price and price["source"] == "model" and price["estimated_for"] != inputs:
        st.warning("Vehicle details changed after this price was suggested. Estimate again before saving this price.")

    if st.button("Save draft", type="primary"):
        if price and price["source"] == "model" and price["estimated_for"] != inputs:
            st.error("Refresh the model price or enter your own asking price.")
        elif st.session_state.description.strip() or written_fields():
            st.session_state.draft_id = save_draft(
                DRAFT_DB, st.session_state.draft_id,
                {"description": st.session_state.description.strip(), "fields": written_fields()},
            )
            st.session_state.saved_draft = st.session_state.draft_id
            st.rerun()
        else:
            st.error("Add a description or a vehicle field first.")


if __name__ == "__main__":
    main()
