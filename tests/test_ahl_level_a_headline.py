"""The headline-leg instrument of A1 must be level A's instrument with one leg changed.

Synthetic prices only. The point of the first test is that the reading on
F = (126, 10), made on 2026-11-28, is comparable with the one made on F' = (63, 5):
given (63, 5), this file's panel is level A's own panel, cell for cell.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from regime_lab.config import ROOT

SCRIPTS = ROOT / "scripts"


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def headline():
    return _load("run_ahl_level_a_headline")


@pytest.fixture(scope="module")
def level_a():
    return _load("run_ahl_level_a")


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n, k = 700, 8
    steps = rng.normal(0.0003, 0.012, size=(n, k))
    index = pd.bdate_range("2016-01-01", periods=n)
    return pd.DataFrame(100.0 * np.exp(np.cumsum(steps, axis=0)), index=index,
                        columns=[f"I{i}" for i in range(k)])


def test_given_the_sensitivity_leg_it_is_level_a(headline, level_a, prices):
    assert level_a.FAST == (63, 5)
    ours = headline.panel_pieces(prices, (63, 5))
    theirs = level_a.panel_pieces(prices)
    for a, b in zip(ours, theirs, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_the_headline_leg_is_the_one_the_lock_names(headline):
    assert headline.HEADLINE == (126, 10)
    assert headline.SLOW == (252, 21)
    assert headline.CRITERION_POINTS == 4.5


def test_disagreement_is_a_share_and_zero_against_itself(headline, prices):
    dates = prices.index[300:]
    assert headline.disagreement(prices, headline.SLOW, dates) == 0.0
    share = headline.disagreement(prices, headline.HEADLINE, dates)
    assert 0.0 < share < 1.0


def test_decision_table(headline):
    decide = headline.decide
    assert decide(float("nan"), 2.0).startswith("NOT FINITE")
    assert decide(1.0, float("inf")).startswith("NOT FINITE")
    assert decide(-0.1, 2.0).startswith("WRONG SIGN")
    assert decide(0.0, 2.0).startswith("WRONG SIGN")
    assert "UNDERPOWERED" in decide(1.9, 2.0)
    assert decide(2.1, 2.0).startswith("ABOVE THE THRESHOLD")


def test_the_reading_needs_a_written_order(headline):
    assert headline.order_text(["x", "--read"]) is None
    assert headline.order_text(["x", "--read", "--order"]) is None
    assert headline.order_text(["x", "--read", "--order", "  "]) is None
    order = "G., 29/11: lis A1"
    assert headline.order_text(["x", "--read", "--order", order]) == order
