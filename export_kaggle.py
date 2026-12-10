"""Export an importable notebook that runs the pricing benchmark on Kaggle."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def code_cell(name, source):
    return {
        "id": name, "cell_type": "code", "execution_count": None,
        "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True),
    }


intro = (
    "# Used-car asking price intervals\n\n"
    "Compare comparable-car medians and CatBoost quantiles on later Craigslist listings. "
    "Attach the Kaggle dataset `austinreese/craigslist-carstrucks-data`. "
    "The benchmark reports dollar MAE, central 80% interval coverage and mean width."
)
prepare = """import importlib.util
import subprocess
import sys
from pathlib import Path

if importlib.util.find_spec("catboost") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "catboost"], check=True)
paths = sorted(Path("/kaggle/input").rglob("vehicles.csv"))
if len(paths) != 1:
    raise RuntimeError(f"Attach the Craigslist dataset with exactly one vehicles.csv file. Found {len(paths)}.")
Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)
print(paths[0])
"""
run = """subprocess.run([
    sys.executable, "-u", "/kaggle/temp/car_price_benchmark.py",
    "--data", str(paths[0]), "--output", "/kaggle/working/results",
], check=True)
"""
notebook = {
    "cells": [
        {"id": "intro", "cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
        code_cell("prepare", prepare),
        code_cell("features", "%%writefile /kaggle/temp/vehicle_features.py\n"
                  + (ROOT / "vehicle_features.py").read_text(encoding="utf-8")),
        code_cell("benchmark", "%%writefile /kaggle/temp/car_price_benchmark.py\n"
                  + (ROOT / "benchmark.py").read_text(encoding="utf-8")),
        code_cell("run", run),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
(ROOT / "used_car_price_kaggle.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
