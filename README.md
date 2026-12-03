# Hotel Booking Cancellation Prediction

COM4569 Data Mining term project (2026–2027 Fall). We predict whether a hotel booking will be canceled, compare four classifiers (Naive Bayes, Decision Tree, Logistic Regression, Random Forest), and measure the effect of feature selection. The notebooks explain each step and decision in their markdown cells.

## Data

- **Source:** Hotel Booking Demand dataset (António, de Almeida & Nunes, *Data in Brief*, 2019), distributed on Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **File:** `data/raw/hotel_bookings.csv`, 119,390 rows × 32 columns. **Never edit this file.** All cleaning happens in code.
- **SHA-256:** `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06` (check that your copy is identical)

## Setup (once)

Requires Python 3.12 or newer.

With [uv](https://docs.astral.sh/uv/):
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Or with plain pip:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Register the environment as a Jupyter kernel:
```bash
.venv/bin/python -m ipykernel install --user --name datamining-project --display-name "Python (datamining-project)"
```

## Running

Open the notebooks in order and choose the **Python (datamining-project)** kernel:

```bash
.venv/bin/jupyter lab notebooks/
```

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Exploratory data analysis |
| `02_cleaning.ipynb` | Cleaning, leakage removal, feature engineering |
| `03_feature_selection.ipynb` | Information Gain, Chi-square, permutation importance |
| `04_modeling.ipynb` | Train and tune the four classifiers |
| `05_experiments.ipynb` | Leakage, duplicates and time-split experiments |

All randomness uses `random_state = 42`, so re-running gives identical numbers.

**Orange demo:** run `.venv/bin/python src/export_orange.py` to write the Orange data files to `data/processed/orange/`, then open `orange/demo.ows` in Orange and select the two `.tab` files in its File widgets. Tested with Orange 3.41.

## Folder layout

| Folder | Contents |
|---|---|
| `data/raw/` | Original dataset (read-only) |
| `data/processed/` | Cleaned data and Orange exports (not in the repository: created by `02_cleaning.ipynb` and `src/export_orange.py`) |
| `notebooks/` | Analysis, with explanations in markdown cells |
| `src/` | Shared Python code used by all notebooks: `prep.py` (cleaning, features, preprocessing), `models.py` (the tuned models), `plot_style.py` (figure style), `export_orange.py` (writes the Orange data files) |
| `figures/` | Plots used in the report |
| `results/` | Metric tables (CSV); `results/archive_27_features/` keeps the first run with 27 features (before two date features were dropped) |
| `orange/` | Orange demo: the saved workflow (`demo.ows`) and `expected_numbers.py` / `.txt` (the numbers Orange should show) |
