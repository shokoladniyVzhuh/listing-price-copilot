# Used-car price intervals

Estimate the asking price of a used car and show a price interval based on historical Craigslist listings. The benchmark compares a median of comparable cars with CatBoost trained to predict three price quantiles.

## Reproduce the benchmark

- On Kaggle, import `used_car_price_kaggle.ipynb`, attach [Craigslist Cars and Trucks Data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data), and run the notebook on CPU.
- Locally, download `vehicles.csv` from the same dataset and run the following commands in this directory.

```bash
python -m pip install "pandas>=2.0" numpy catboost
python benchmark.py --data /path/to/vehicles.csv
```

Outputs are written to `results/`. The directory contains the metrics, per-listing test predictions, and the CatBoost model. Run `python export_kaggle.py` after changing the benchmark to refresh the notebook.

## Evaluation

The target is the historical asking price in US dollars. The evaluated listings have an identifiable make and model, a model year from 1990 through the year after posting, an asking price of $1,000–$100,000, and a recorded odometer reading of up to 300,000 miles. The benchmark keeps the earliest eligible record when a valid VIN or the listing text plus vehicle fields identify a repeat.

The train, validation, and test sets occupy consecutive, non-overlapping date ranges. The split uses approximately 70%, 15%, and 15% of unique posting days. CatBoost uses the middle period for early stopping. Comparable price quantiles and model frequencies use only the training period.

The baseline takes the 10th, 50th, and 90th empirical price percentiles from the most specific comparable group with at least 30 training examples. It backs off from make, model, model year, mileage band, and state toward broader groups. CatBoost predicts the same quantiles on the log-price scale from listing attributes. Both systems use the median as their point estimate.

MAE measures point error in dollars. Coverage is the share of observed prices inside the p10–p90 interval, whose nominal coverage is 80%. Mean width measures the average distance between the endpoints. Rare models have fewer than 20 training listings for their normalized make and model string. Recent model years have a vehicle age of three years or less at posting time. The cohorts can overlap.

## Results

[Kaggle run v3](https://www.kaggle.com/code/nikitaselezenev/used-car-price-intervals) trained on 108,974 listings from Sep 30–Oct 23, 2026, validated on 22,666 listings from Oct 24–28, and tested on 24,749 listings from Oct 29–Nov 3. CatBoost finished with 400 trees. Each metric cell shows comparable-car baseline / quantile boosting.

| Test cohort | Listings | MAE | Coverage | Mean interval width |
|---|---:|---:|---:|---:|
| All listings | 24,749 | $5,024 / $2,841 | 74.5% / 78.3% | $14,748 / $8,545 |
| Rare models | 8,000 | $5,763 / $3,537 | 76.0% / 77.8% | $16,664 / $10,424 |
| Common models | 16,749 | $4,672 / $2,509 | 73.8% / 78.6% | $13,833 / $7,647 |
| Unseen models | 2,401 | $6,581 / $4,317 | 76.1% / 78.5% | $18,220 / $12,854 |
| Vehicles up to 3 years old | 1,862 | $11,543 / $6,319 | 67.1% / 75.0% | $25,486 / $18,125 |

CatBoost reduced overall MAE by 43.4% and mean interval width by 42.1%. Its largest coverage shortfall was among vehicles up to three years old. The test spans six days, and all results apply to the filtered US listings in this snapshot.

## Proposed follow-up

Reserve a chronological calibration period after model selection, then compare raw and calibrated intervals on an untouched later period. Report coverage and width for newer vehicles, rare models, and their overlap. Rolling backtests across more snapshots would show whether the results hold across changing market conditions.

Use a single train-and-evaluate command and record the input dataset version, split dates, model version, and metrics next to the model artifact. A draft-listing UI could let sellers paste a description, review fields extracted with a reference to the original text, and request a price interval from confirmed fields. Saved drafts would retain each field's source, including manual entry, extracted text, and a model suggestion.
