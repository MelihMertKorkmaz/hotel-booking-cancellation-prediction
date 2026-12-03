"""The four tuned models from Phase 4 (notebooks/04_modeling.ipynb), rebuilt from results/best_params.json.

Phase 5 (experiments) and later steps use these, so every experiment trains exactly the same
"recipes" that won the grid search, only on different data.
"""
import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import prep

BEST_PARAMS_PATH = prep.PROJECT / "results" / "best_params.json"
THRESHOLDS_PATH = prep.PROJECT / "results" / "thresholds.csv"
MODEL_NAMES = ["Naive Bayes", "Decision Tree", "Logistic Regression", "Random Forest"]


def load_best_params(feature_set: str = "all 25") -> dict:
    """Tuned settings per model, e.g. {'Random Forest': {'max_features': 0.2, 'min_samples_leaf': 3}, ...}."""
    with open(BEST_PARAMS_PATH) as fh:
        return json.load(fh)[feature_set]


def load_thresholds(feature_set: str = "all 25") -> dict:
    """F1-optimal decision thresholds chosen in Phase 4 (out-of-fold, training set)."""
    t = pd.read_csv(THRESHOLDS_PATH)
    t = t[t["features"] == feature_set]
    return dict(zip(t["model"], t["best threshold"]))


def make_model(name: str, features, params: dict, n_jobs: int = 4) -> Pipeline:
    """Preprocessing + classifier with the tuned settings, for any list of features."""
    rs = prep.RANDOM_STATE
    if name == "Naive Bayes":
        return Pipeline([("pre", prep.make_discrete_preprocessor(features, n_bins=params["n_bins"])),
                         ("model", CategoricalNB(alpha=params["alpha"]))])
    if name == "Decision Tree":
        return Pipeline([("pre", prep.make_onehot_preprocessor(features, scale=False)),
                         ("model", DecisionTreeClassifier(criterion=params["criterion"], max_depth=params["max_depth"],
                                                          min_samples_leaf=params["min_samples_leaf"], random_state=rs))])
    if name == "Logistic Regression":
        pre = (prep.make_binned_onehot_preprocessor(features) if params["numbers"] == "binned"
               else prep.make_onehot_preprocessor(features))
        return Pipeline([("pre", pre), ("model", LogisticRegression(C=params["C"], max_iter=5000))])
    if name == "Random Forest":
        return Pipeline([("pre", prep.make_onehot_preprocessor(features, scale=False)),
                         ("model", RandomForestClassifier(n_estimators=200, max_features=params["max_features"],
                                                          min_samples_leaf=params["min_samples_leaf"],
                                                          n_jobs=n_jobs, random_state=rs))])
    raise ValueError(f"unknown model: {name}")
