"""Expected numbers for the Orange demo, computed with Orange's own engine (no GUI).

Run with Orange's bundled Python from the project folder (after src/export_orange.py):
    /Applications/Orange.app/Contents/MacOS/python -I orange/expected_numbers.py

The learners copy the widget settings of orange/demo.ows exactly, including how the GUI combines
a connected Preprocess widget with each learner's own steps:
  - Tree and Random Forest widgets use Orange's "Fitter" learners, which keep their default steps
    after a connected preprocessor (use_default_preprocessors = True);
  - Naive Bayes and Logistic Regression widgets use plain learners, where a connected preprocessor
    replaces the default steps.
Output: orange/expected_numbers.txt
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import Orange
from Orange.classification import LogisticRegressionLearner, NaiveBayesLearner, ThresholdLearner
from Orange.data import Domain, Table
from Orange.evaluation import AUC, CA, F1, Precision, Recall, TestOnTestData
from Orange.modelling import RandomForestLearner, TreeLearner
from Orange.preprocess import Continuize, Discretize, Impute
from Orange.preprocess.discretize import EqualFreq
from Orange.preprocess.score import InfoGain

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "processed" / "orange"
OUT = PROJECT / "orange" / "expected_numbers.txt"
LEAK_SUSPECTS = ["assigned_room_type", "country", "booking_changes", "required_car_parking_spaces"]


# ---- the Preprocess widgets, as the GUI builds them
def bins(n):        # "Discretize Continuous Variables": Equal frequency discretization, n intervals
    return Discretize(method=EqualFreq(n=n), remove_const=False)


def one_hot():      # "Continuize Discrete Variables": One feature per value
    return Continuize(multinomial_treatment=Continuize.Indicators)


def fitter(learner):
    learner.use_default_preprocessors = True   # what the Tree / Random Forest widgets do
    return learner


# ---- learner widgets
def naive_bayes(n_bins=5):
    return NaiveBayesLearner(preprocessors=[bins(n_bins)]) if n_bins else NaiveBayesLearner()


def tree(min_leaf=100, max_depth=15):
    return fitter(TreeLearner(preprocessors=[one_hot()], min_samples_leaf=min_leaf, max_depth=max_depth,
                              min_samples_split=5, binarize=True, sufficient_majority=0.95))


def logistic_regression(binned=True):
    # max_iter and random_state copy what the Logistic Regression widget passes (owlogisticregression.py);
    # the library default max_iter=100 stops the solver early and shifts F1/recall in the third decimal.
    pre = [bins(10), one_hot(), Impute()] if binned else None
    return LogisticRegressionLearner(penalty="l2", C=1, max_iter=10000, random_state=0, preprocessors=pre)


def random_forest(n_trees=200, max_features=50, min_split=10):   # the widget allows at most 50 attributes
    return fitter(RandomForestLearner(n_estimators=n_trees, max_features=max_features,
                                      min_samples_split=min_split, random_state=0))


def our_settings():
    return {"Naive Bayes": naive_bayes(), "Tree": tree(), "Logistic Regression": logistic_regression(),
            "Random Forest": random_forest()}


# ---- what Select Columns / Rank do to the training data
def move_to_features(table, names):
    d = table.domain
    return table.transform(Domain(list(d.attributes) + [d[n] for n in names], d.class_var,
                                  [m for m in d.metas if m.name not in names]))


def keep_features(table, names):
    d = table.domain
    return table.transform(Domain([d[n] for n in names], d.class_var, d.metas))


lines = []


def say(text=""):
    print(text)
    lines.append(text)


def report(title, train, test, models):
    start = time.time()
    res = TestOnTestData()(train, test, list(models.values()))
    assert not any(res.failed), res.failed
    scores = [AUC(res), CA(res), F1(res, target=1), Precision(res, target=1), Recall(res, target=1)]
    say(f"\n{title}  [{len(train):,} train / {len(test):,} test rows, {time.time() - start:.0f} s]")
    say(f"  {'model':40s} {'AUC':>6s} {'CA':>6s} {'F1':>6s} {'Prec':>6s} {'Recall':>6s}")
    for i, name in enumerate(models):
        say(f"  {name:40s} " + " ".join(f"{s[i]:6.3f}" for s in scores))


train, test = Table(str(DATA / "hotel_train.tab")), Table(str(DATA / "hotel_test.tab"))
say("Orange demo: expected Test and Score values (target class 1 = canceled; F1/Prec/Recall for class 1)")
say(f"Orange {Orange.version.version}, Python {sys.version.split()[0]}")

report("Part 1. Main comparison: our settings, 25 features, test on test data", train, test, our_settings())

report("Part 2. What tuning bought: Orange defaults vs. our settings", train, test, {
    "Naive Bayes, default (4 bins)": naive_bayes(None),
    "Naive Bayes, ours (5 bins)": naive_bayes(5),
    "Tree, default stopping (min 2 per leaf)": tree(2, 100),
    "Tree, ours (min 100 per leaf, depth 15)": tree(100, 15),
    "Logistic Regression, default (no bins)": logistic_regression(binned=False),
    "Logistic Regression, ours (10 bins)": logistic_regression(binned=True),
    "Random Forest, default (10 trees)": fitter(RandomForestLearner(n_estimators=10, min_samples_split=5,
                                                                    random_state=0)),
    "Random Forest, ours (200 trees, 50 attr.)": random_forest(),
})

scores = InfoGain()(train)
top10 = [a.name for _, a in sorted(zip(scores, train.domain.attributes), key=lambda t: -t[0])[:10]]
say(f"\nRank, Info. gain, best 10: {top10}")
report("Part 3. Feature selection: Rank (Info. gain, best 10)", keep_features(train, top10), test, our_settings())

report("Part 4a. Leakage: + reservation_status", move_to_features(train, ["reservation_status"]), test, our_settings())
report("Part 4b. Leakage: + the four suspects", move_to_features(train, LEAK_SUSPECTS), test, our_settings())

full = Table(str(DATA / "hotel_bookings_orange.tab"))
year = np.asarray(full.get_column("arrival_date_year"), dtype=float)
report("Part 5. Next year: train 2015-16, test 2017", full[year <= 2016], full[year == 2017], our_settings())

report("Part 6. Calibrated Learner: no calibration, optimize F1", train, test,
       {f"{name} + F1 threshold": ThresholdLearner(learner, ThresholdLearner.OptimizeF1)
        for name, learner in our_settings().items()})

OUT.write_text("\n".join(lines) + "\n")
print(f"\nSaved {OUT.relative_to(PROJECT)}")
