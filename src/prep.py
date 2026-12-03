"""Shared data preparation for the hotel booking cancellation project.

Every notebook imports from this module, so cleaning, feature engineering and
encoding are identical everywhere: in the main models, in the experiments, and
in the data exported for the Orange demo.

The module separates two kinds of steps (the key idea of Phase 2):

* STATELESS steps (`clean`, `add_features`) look at one row at a time and learn
  nothing from the dataset as a whole. A row gets the same result whether it
  ends up in the training set or the test set, so these steps are safe to run
  before the split.

* STATEFUL steps (rare-category grouping, scaling, binning) learn something
  from the data: frequencies, means, bin edges. They must be FITTED ON THE
  TRAINING DATA ONLY and then applied unchanged to the test data. They live
  inside scikit-learn pipelines, which enforces this automatically, including
  inside every cross-validation fold.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------- paths & constants
PROJECT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT / "data" / "raw" / "hotel_bookings.csv"
PROCESSED_DIR = PROJECT / "data" / "processed"
SELECTED_FEATURES_PATH = PROJECT / "results" / "selected_features.json"   # written by notebook 03

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "is_canceled"
RARE_MIN_COUNT = 100   # a category needs at least 100 training bookings to keep its own label

# ----------------------------------------------------------------------------- feature lists
# Known at the moment of booking -> the features of the main model.
CATEGORICAL_FEATURES = [
    "hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]
NUMERIC_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "total_of_special_requests",
    # constructed in clean() / add_features()
    "total_nights", "total_guests", "has_kids", "has_company",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# The outcome itself; kept in the clean data only for the leakage demonstration.
DIRECT_LEAKS = ["reservation_status"]
# Probably recorded at or after check-in: excluded from the main model, tested in Experiment A.
LEAK_SUSPECTS = ["assigned_room_type", "booking_changes", "required_car_parking_spaces", "country"]
# Time trend: not a feature; used for the time-based split in Experiment C.
TIME_COLUMN = "arrival_date_year"

# Why each original column is not a feature of the main model.
EXCLUDED = {
    "reservation_status": "Direct leak: it is the outcome itself",
    "reservation_status_date": "Direct leak: set when the outcome happens (removed in cleaning)",
    "assigned_room_type": "Leak suspect: rooms are assigned at check-in",
    "booking_changes": "Leak suspect: changes accumulate until check-in or cancellation",
    "required_car_parking_spaces": "Leak suspect: 0% cancellations whenever it is above 0",
    "country": "Leak suspect: real country recorded at check-in for agency bookings",
    "arrival_date_year": "Time trend: would not carry over to future years",
    "arrival_date_week_number": "Exact arrival date: lets models memorize specific weeks; hurt next-year prediction (Phase 5)",
    "arrival_date_day_of_month": "Exact arrival date: no booking-time rationale (IG 0.0002 bits, ranked last in Phase 3)",
    "company": "Replaced by the has_company flag (94% missing)",
}

ALL_CATEGORICAL = CATEGORICAL_FEATURES + ["assigned_room_type", "country", "reservation_status"]
CATEGORY_DTYPES = {c: "str" for c in ALL_CATEGORICAL}


# ----------------------------------------------------------------------------- stateless steps
def load_raw(path=RAW_PATH) -> pd.DataFrame:
    """Read the original CSV. pandas turns the text tokens NULL and NA into NaN."""
    return pd.read_csv(path)


def clean(raw: pd.DataFrame, drop_duplicates: bool = True, keep_status_date: bool = False):
    """Apply the cleaning rules decided in EDA (all stateless).

    Returns (clean_df, log): log is a table of how many rows each step removed.
    drop_duplicates=False exists only for Experiment B (the duplicates demonstration).
    keep_status_date=True exists only for Experiment A (the reservation_status_date leak). The rows
    are the same either way: duplicates are found before the date is dropped.
    """
    df = raw.copy()
    log = [{"step": "Raw data", "rows before": len(df), "removed": 0, "rows after": len(df)}]

    def keep(step, mask):
        nonlocal df
        before = len(df)
        df = df[mask]
        log.append({"step": step, "rows before": before, "removed": before - len(df), "rows after": len(df)})

    # 1. Rows that are wrong or uninformative
    if drop_duplicates:
        keep("Remove exact duplicate rows", ~df.duplicated())
    keep("Remove bookings with zero guests",
         (df["adults"] + df["children"].fillna(0) + df["babies"]) > 0)
    keep("Remove impossible prices (adr < 0 or adr > 5,000)", df["adr"].between(0, 5000))
    keep("Remove 'Undefined' market segment or distribution channel",
         df["market_segment"].ne("Undefined") & df["distribution_channel"].ne("Undefined"))

    # 2. Missing values: each fix follows from what "missing" means (EDA Section 3)
    df = df.copy()
    df["children"] = df["children"].fillna(0).astype(int)        # 4 rows; almost certainly 0
    df["meal"] = df["meal"].replace("Undefined", "SC")             # same meaning: no meal package
    df["agent"] = df["agent"].map(                                  # an ID is a label, not a number;
        lambda a: "No agent" if pd.isna(a) else str(int(a)))        # ("None" would be re-read as missing)
    df["country"] = df["country"].fillna("Unknown")
    df["has_company"] = df["company"].notna().astype(int)          # 94% missing -> yes/no flag
    df = df.drop(columns=["company"] if keep_status_date else ["company", "reservation_status_date"])

    # 3. New features
    df = add_features(df)
    return df.reset_index(drop=True), pd.DataFrame(log)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature construction: combine existing columns into ones that may be easier to learn from."""
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_kids"] = ((df["children"] + df["babies"]) > 0).astype(int)
    return df


# ----------------------------------------------------------------------------- split & storage
def split_train_test(df: pd.DataFrame, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified random split: both parts keep the same share of cancellations."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=random_state)


def save_split(train: pd.DataFrame, test: pd.DataFrame, folder=PROCESSED_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)


def load_split(folder=PROCESSED_DIR):
    """Read the saved split. Category columns stay text, so agent '9' remains a label."""
    options = dict(dtype=CATEGORY_DTYPES, keep_default_na=False)
    return pd.read_csv(folder / "train.csv", **options), pd.read_csv(folder / "test.csv", **options)


def load_selected_features(path=SELECTED_FEATURES_PATH) -> list:
    """The feature subset chosen in Phase 3 (notebooks/03_feature_selection.ipynb)."""
    with open(path) as fh:
        return json.load(fh)["features"]


def X_y(df: pd.DataFrame, features=FEATURES):
    """Split a table into the feature matrix X and the target vector y."""
    return df[list(features)], df[TARGET]


def feature_types(features):
    """Separate a feature list into categorical and numeric features."""
    categorical = [f for f in features if f in ALL_CATEGORICAL]
    numeric = [f for f in features if f not in ALL_CATEGORICAL]
    return categorical, numeric


# ----------------------------------------------------------------------------- stateful steps
def _onehot_encoder() -> OneHotEncoder:
    """One 0/1 column per category; rare (< RARE_MIN_COUNT) and unseen categories share one column."""
    return OneHotEncoder(min_frequency=RARE_MIN_COUNT, handle_unknown="infrequent_if_exist", sparse_output=False)


def make_onehot_preprocessor(features=FEATURES, scale: bool = True) -> ColumnTransformer:
    """Preprocessing for Logistic Regression, Decision Tree and Random Forest.

    - Categories -> one-hot columns (one 0/1 column per category). Categories with fewer
      than RARE_MIN_COUNT training bookings, and categories never seen in training, share
      one "infrequent" column.
    - Numbers -> standardized (mean 0, standard deviation 1, computed on training data).
      Logistic Regression needs this. Trees don't (a split "x <= t" works the same on any
      scale), so for trees we pass scale=False and get rules in days and euros. The tree is
      practically the same: same structure, only floating-point rounding at a threshold
      can move a handful of bookings (about 0.1%) to the other side.
    """
    categorical, numeric = feature_types(features)
    return ColumnTransformer(
        [
            ("categorical", _onehot_encoder(), categorical),
            ("numeric", StandardScaler() if scale else "passthrough", numeric),
        ],
        verbose_feature_names_out=False,
    )


def make_binned_onehot_preprocessor(features=FEATURES, n_bins: int = 10) -> ColumnTransformer:
    """Preprocessing option for Logistic Regression: numbers -> equal-frequency bins -> one-hot columns.

    A linear model can only draw one S-curve per numeric feature. Giving every bin its own
    0/1 column (and therefore its own weight) lets it follow any shape, for example a cancel
    rate that climbs steeply for short lead times and then levels off.
    """
    categorical, numeric = feature_types(features)
    return ColumnTransformer(
        [
            ("categorical", _onehot_encoder(), categorical),
            ("numeric", make_pipeline(QuantileBinner(n_bins=n_bins),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), numeric),
        ],
        verbose_feature_names_out=False,
    )


def make_discrete_preprocessor(features=FEATURES, n_bins: int = 10) -> ColumnTransformer:
    """Preprocessing for (categorical) Naive Bayes: every feature becomes a small set of integer codes.

    - Categories -> integer codes; rare and unseen categories share code 0 ("Other").
    - Numbers -> equal-frequency bins learned from the training data.
    """
    categorical, numeric = feature_types(features)
    return ColumnTransformer(
        [
            ("categorical", CategoryCoder(min_count=RARE_MIN_COUNT), categorical),
            ("numeric", QuantileBinner(n_bins=n_bins), numeric),
        ],
        verbose_feature_names_out=False,
    )


class CategoryCoder(BaseEstimator, TransformerMixin):
    """Turn each category into an integer code (for Naive Bayes).

    Frequent categories (at least `min_count` training bookings) get codes 1, 2, 3, ...
    Rare categories, and categories never seen during training, share code 0 ("Other").
    Because code 0 always exists, a new agent in the test set can never break the model.
    """

    def __init__(self, min_count: int = RARE_MIN_COUNT):
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.codes_ = {}
        for col in X.columns:
            counts = X[col].value_counts()
            frequent = sorted(counts[counts >= self.min_count].index, key=str)
            self.codes_[col] = {category: code for code, category in enumerate(frequent, start=1)}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([
            X[col].map(self.codes_[col]).fillna(0).to_numpy(dtype=int) for col in self.feature_names_in_
        ])

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.copy()


class QuantileBinner(BaseEstimator, TransformerMixin):
    """Equal-frequency binning (for Naive Bayes).

    Bin edges are the 10%, 20%, ..., 90% quantiles of the TRAINING data, so each bin
    holds about the same number of bookings. When many bookings share one value
    (97% have 0 days on the waiting list), several edges coincide and the bins merge.
    A zero-heavy feature then becomes simply "0" vs "more than 0".
    Bin i holds values in (edge[i-1], edge[i]]; values above the last edge go to the top bin.
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        probabilities = np.arange(1, self.n_bins) / self.n_bins
        self.edges_ = {}
        for col in X.columns:
            values = X[col].to_numpy(dtype=float)
            edges = np.unique(np.quantile(values, probabilities, method="inverted_cdf"))
            self.edges_[col] = edges[edges < values.max()]   # an edge at the maximum would leave the top bin empty
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([
            np.searchsorted(self.edges_[col], X[col].to_numpy(dtype=float), side="left")
            for col in self.feature_names_in_
        ])

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.copy()
