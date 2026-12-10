# Listing Price Copilot

Listing Price Copilot turns a short vehicle description into an editable draft and suggests an asking price with an estimated range. The pricing model uses historical US Craigslist listings and is evaluated on listings posted after training.

## Demo

**Extract vehicle details.** Paste `Toyota Camry SE 2022, 42k miles` and select **Extract fields**. The editor shows the words behind each extracted value. You can edit any field or leave optional details blank.

![Vehicle draft showing extracted make, model, trim, year, and mileage with source snippets](docs/draft-extraction.png)

**Estimate and save.** Add a state code such as `ca`, select **Estimate asking price**, and accept or edit the suggestion before saving. Reopen the draft from the sidebar to see which fields came from the text, which you entered, and which price came from the model.

![Reopened Toyota Camry draft showing the suggested price, range, and field provenance](docs/saved-price-estimate.png)

## Run the UI locally

1. Clone the repository and install dependencies with Python 3.11 or newer. A virtual environment is recommended.

   ```bash
   git clone https://github.com/shokoladniyVzhuh/listing-price-copilot.git
   cd listing-price-copilot
   python -m pip install -r requirements.txt
   ```

2. Download `vehicles.csv` from [Craigslist Cars and Trucks Data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data), put it in `data/`, and train the model.

   ```bash
   python benchmark.py --data data/vehicles.csv
   python verify_run.py
   ```

   To train on Kaggle instead, import [the included notebook](used_car_price_kaggle.ipynb), attach the dataset, and run it on CPU. Download `quantile_boosting.cbm`, `manifest.json`, and `model_counts.json` from your notebook's **Output** tab and place them in the local `results/` directory.

3. Start the editor and open [localhost:8501](http://127.0.0.1:8501).

   ```bash
   python -m streamlit run app.py --server.address 127.0.0.1
   ```

Drafts are saved locally in `data/drafts.sqlite3`. An accepted price retains its interval, model version, and input fields. If the vehicle details change, the editor asks you to refresh the estimate or enter your own price.

## Benchmark results

On **24,749 listings posted October 29–November 3, 2026**, the final model reduced MAE from **$5,024 to $2,820** compared with the median of comparable cars. Its calibrated intervals covered **81.4%** of observed prices at an average width of **$8,873**, compared with **74.5%** and **$14,748** for the baseline.

| Test cohort | Listings | MAE, baseline → final | Coverage, raw → calibrated | Width, raw → calibrated |
|---|---:|---:|---:|---:|
| All listings | 24,749 | $5,024 → $2,820 | 78.3% → 81.4% | $8,510 → $8,873 |
| Rare models | 8,000 | $5,763 → $3,502 | 77.7% → 79.5% | $10,439 → $10,699 |
| Vehicles up to 3 years old | 1,862 | $11,543 → $6,197 | 74.9% → 77.4% | $18,110 → $18,898 |
| Recent and rare models | 740 | $12,595 → $7,434 | 73.9% → 74.9% | $22,041 → $22,309 |

The raw and calibrated intervals use the same CatBoost model and median. Adding trim features reduced MAE from **$2,841 to $2,820** overall and from **$6,319 to $6,197** for vehicles up to three years old. Calibration improved coverage but widened intervals. Coverage for recent rare models stayed below the 80% target. That cohort had too few calibration examples for its own offsets and used pooled offsets.

## How the evaluation works

- **Data.** The target is the advertised asking price in USD. Listings have a known make and model, a model year from 1990 through the year after posting, a price of $1,000–$100,000, and a recorded odometer reading up to 300,000 miles. The earliest eligible listing is kept when a valid VIN or matching listing text and vehicle fields identify a repeat.
- **Time split.** Training used September 30–October 23, validation used October 24–27, and calibration used October 28. The test period came afterward. The six-day test and one-day calibration window limit what this benchmark shows about other periods and markets.
- **Models.** The baseline looks up p10, p50, and p90 prices in the most specific comparable group with at least 30 training listings. CatBoost learns those quantiles on the log-price scale. Validation selects between CatBoost with and without trim features. Calibration adjusts the lower and upper bounds separately for groups with at least 200 calibration listings.
- **Cohorts and metrics.** Rare models have fewer than 20 training listings for their normalized make and model. The same vehicle can be in both the recent and rare cohorts. MAE measures the error of the median estimate in dollars. Coverage measures how often the advertised price falls within the interval. Width is the average distance between its endpoints.

## Project files

| Path | Purpose |
|---|---|
| [`benchmark.py`](benchmark.py) and [`vehicle_features.py`](vehicle_features.py) | Data validation, comparable prices, model training, calibration, and evaluation |
| [`verify_run.py`](verify_run.py) | Checks the model checksum and recomputes test metrics from saved predictions |
| [`app.py`](app.py), [`drafts.py`](drafts.py), and [`pricing.py`](pricing.py) | Streamlit editor, field extraction, SQLite drafts, and model inference |
| [`export_kaggle.py`](export_kaggle.py) | Regenerates the standalone Kaggle notebook from the training code |

Each run writes metrics, per-listing predictions, and a manifest with the split dates, model and dataset checksums, and library versions to `results/`.
