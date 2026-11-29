"""Tests for the threshold and counting functions of src/screening/evaluate.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from screening import evaluate as ev


# --- baseline_score -------------------------------------------

def test_baseline_is_the_name_score():
    df = pd.DataFrame({"n_sim_sort": [0.9, 0.4, 1.0], "y": [1, 0, 1]})
    s = ev.baseline_score(df)
    assert isinstance(s, np.ndarray)
    assert list(s) == [0.9, 0.4, 1.0]


# --- threshold_for_recall -------------------------------------

def test_threshold_example_from_docstring():
    assert ev.threshold_for_recall([1, 0, 1, 1], [.9, .8, .8, .1], 0.5) == 0.8


def test_threshold_full_recall_is_lowest_positive_score():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [.9, .8, .7, .3, .6, .4, .2, .1]
    assert ev.threshold_for_recall(y, s, 1.0) == 0.3


def test_threshold_reaches_at_least_the_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = rng.random(2000) + y * 0.3
    for r in (0.95, 0.99, 0.995):
        t = ev.threshold_for_recall(y, s, r)
        found = ((s >= t) & (y == 1)).sum() / (y == 1).sum()
        assert found >= r
        # and it is the highest such threshold: the next score above t misses the target
        higher = np.sort(s[s > t])
        if len(higher):
            assert ((s >= higher[0]) & (y == 1)).sum() / (y == 1).sum() < r


def test_threshold_accepts_pandas():
    y = pd.Series([1, 0, 1, 1])
    s = pd.Series([.9, .8, .8, .1])
    assert ev.threshold_for_recall(y, s, 0.5) == 0.8


# --- evaluate_at_threshold -------------------------------------

def test_evaluate_counts():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [.9, .8, .7, .3, .6, .4, .2, .1]
    r = ev.evaluate_at_threshold(y, s, 0.3)
    assert r["alerts"] == 6
    assert r["false_alarms"] == 2
    assert r["fa_rate"] == pytest.approx(0.5)
    assert r["recall_reached"] == pytest.approx(1.0)


def test_evaluate_ties_are_alarms():
    r = ev.evaluate_at_threshold([1, 0], [0.5, 0.5], 0.5)
    assert r["alerts"] == 2 and r["false_alarms"] == 1


def test_evaluate_on_new_data_can_miss_the_recall():
    # threshold from one set, applied to another: recall is whatever it is
    r = ev.evaluate_at_threshold([1, 1, 0], [0.9, 0.2, 0.1], 0.5)
    assert r["recall_reached"] == pytest.approx(0.5)
    assert r["false_alarms"] == 0
