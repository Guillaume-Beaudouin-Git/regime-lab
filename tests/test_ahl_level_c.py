"""The level-C instrument must hold what its docstring says it holds.

Synthetic prices only: nothing here reads `data/` or writes to the trial register. What
is tested is what a reading would silently depend on — leg R is causal and demeaned, the
device carries exactly the base's gross, a state that never consolidates gives back the
base to the last bit, the array path charges what the committed path charges, and the
decision table never returns a verdict on a reading that is not finite and never returns
a pass below its threshold.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from regime_lab.config import ROOT
from regime_lab.extensions.vehicle import cost_bps, unscaled_weights, vol_targeted_book

SCRIPTS = ROOT / "scripts"


@pytest.fixture(scope="module")
def level_c():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("run_ahl_level_c", SCRIPTS / "run_ahl_level_c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n, k = 900, 12
    steps = rng.normal(0.0002, 0.01, size=(n, k)) * rng.uniform(0.5, 2.0, size=k)
    index = pd.bdate_range("2015-01-01", periods=n)
    columns = ["^A", "^B", "C=F", "D=F", "E=X", "F=X", "NOK=X", "AGG", "TLT", "IEF", "^G", "H=F"]
    frame = pd.DataFrame(100.0 * np.exp(np.cumsum(steps, axis=0)), index=index, columns=columns)
    frame.iloc[:300, 3] = np.nan   # one instrument that starts late
    return frame


def test_reversal_signal_is_demeaned_and_causal(level_c, prices):
    universe = prices.notna() & prices.shift(5).notna()
    signal = level_c.reversal_signal(prices, universe)
    live = signal.dropna(how="all")
    assert np.allclose(live.sum(axis=1), 0.0, atol=1e-12)

    cut = 600
    shocked = prices.copy()
    shocked.iloc[cut:] *= 1.5
    again = level_c.reversal_signal(shocked, universe)
    pd.testing.assert_frame_equal(signal.iloc[:cut], again.iloc[:cut])


def test_base_exposure_is_the_committed_one(level_c, prices):
    pd.testing.assert_frame_equal(level_c.base_exposure(prices), unscaled_weights(prices))


def test_leg_r_carries_exactly_the_base_gross_and_is_lagged(level_c, prices):
    base = level_c.base_exposure(prices)
    held = level_c.reversal_exposure(prices)
    gross_base, gross_held = base.abs().sum(axis=1), held.abs().sum(axis=1)
    both = gross_held > 0
    assert both.sum() > 400
    assert np.allclose(gross_held[both], gross_base[both], rtol=1e-12, atol=1e-12)
    # only instruments the base holds
    assert not ((held != 0) & (base == 0)).to_numpy().any()

    # the exposure held on session t uses nothing dated t or later
    cut = 700
    shocked = prices.copy()
    shocked.iloc[cut:] *= 0.7
    again = level_c.reversal_exposure(shocked)
    pd.testing.assert_frame_equal(held.iloc[: cut + 1], again.iloc[: cut + 1])


def test_a_state_that_never_consolidates_is_the_base(level_c, prices):
    trend = level_c.base_exposure(prices).to_numpy()
    reversal = level_c.reversal_exposure(prices).to_numpy()
    always_trend = np.ones(len(prices))
    assert np.array_equal(level_c.switched_weights(always_trend, trend, reversal), trend)
    never = np.zeros(len(prices))
    assert np.array_equal(level_c.switched_weights(never, trend, reversal), reversal)
    mixed = (np.arange(len(prices)) % 2).astype(float)
    arm = level_c.switched_weights(mixed, trend, reversal)
    assert np.array_equal(arm[mixed == 1.0], trend[mixed == 1.0])
    assert np.array_equal(arm[mixed == 0.0], reversal[mixed == 0.0])


def test_exposure_neutrality_holds_by_construction(level_c, prices):
    built = vol_targeted_book(prices)
    multiplier = built["multiplier"]
    trend = level_c.base_exposure(prices).mul(multiplier, axis=0).to_numpy()[400:]
    reversal = level_c.reversal_exposure(prices).mul(multiplier, axis=0).to_numpy()[400:]
    state = (np.arange(len(trend)) // 30 % 2).astype(float)
    gaps = level_c.exposure_gaps(level_c.switched_weights(state, trend, reversal), trend)
    assert max(gaps.values()) < 1e-9


def test_array_path_charges_what_the_committed_path_charges(level_c, prices):
    from run_m3_evaluation import net_excess

    built = vol_targeted_book(prices)
    weights, returns = built["weights"], prices.pct_change()
    rate = pd.Series(0.03 / 252, index=prices.index)
    committed = net_excess(built["returns"], weights, rate, column="headline")
    bps = (cost_bps(prices.columns, column="headline") / 10_000.0).to_numpy()
    cash = np.array([c in level_c.FUNDED_ON_CASH for c in prices.columns])
    w = weights.to_numpy()
    fast = level_c.net_returns(w[1:], w[0], returns.to_numpy()[1:], bps, cash, rate.to_numpy()[1:])
    assert np.allclose(fast, committed.to_numpy()[1:], atol=1e-14)


def test_cost_drag_is_turnover_times_basis_points(level_c):
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    bps = np.array([1e-4, 2e-4])
    previous = np.array([1.0, 0.0])
    assert level_c.annual_turnover(weights, previous) == pytest.approx(4.0 / 4 * 252)
    assert level_c.annual_drag(weights, previous, bps) == pytest.approx(6e-4 / 4 * 252)


def test_pre_reading_kills(level_c):
    clean = {"mean": 0.0, "median": 0.0, "p95": 0.0}
    assert level_c.pre_reading_kills(clean, 0.0, 0.01, 1.02) == []
    assert any("KX" in k for k in level_c.pre_reading_kills(clean, 0.0, 0.01, 0.5))
    assert any("COST" in k for k in level_c.pre_reading_kills(clean, 0.0, 0.0331, 1.0))
    assert any("KZ" in k for k in level_c.pre_reading_kills(clean, 0.06, 0.01, 1.0))
    broken = {"mean": 0.03, "median": 0.0, "p95": 0.0}
    assert level_c.pre_reading_kills(broken, 0.0, 0.01, 1.0)[0].startswith("P-E")


def test_decision_table(level_c):
    decide = level_c.decide
    assert decide(float("nan"), 0.5, 0.1, 0.99, 0.0).startswith("NOT FINITE")
    assert decide(0.2, float("nan"), 0.1, 0.99, 0.0).startswith("NOT FINITE")
    assert "UNDERPOWERED" in decide(0.30, 0.5, 0.2, 0.99, 0.0)
    assert "UNDERPOWERED" in decide(-0.30, 0.5, -0.4, 0.01, 0.0)
    assert "LOSES" in decide(-0.60, 0.5, -0.7, 0.0, 0.0)
    assert "UNDECIDED" in decide(0.60, 0.5, -0.1, 0.99, 0.0)
    assert "NOT DISTINGUISHED" in decide(0.60, 0.5, 0.4, 0.90, 0.0)
    assert "REFUSED BY KY" in decide(0.60, 0.5, 0.4, 0.99, 0.7)
    assert decide(0.60, 0.5, 0.4, 0.99, 0.1).startswith("C1 SURVIVES")
    # nothing below the threshold is ever a pass
    for gap in np.linspace(-0.49, 0.49, 15):
        assert "SURVIVES" not in decide(float(gap), 0.5, float(gap), 1.0, -1.0)


def test_volatility_state_is_lagged_and_binary(level_c, prices):
    state = level_c.volatility_state(prices)
    live = state.dropna()
    assert set(live.unique()) <= {0.0, 1.0}
    cut = 850
    shocked = prices.copy()
    shocked.iloc[cut:] *= 1.3
    again = level_c.volatility_state(shocked)
    pd.testing.assert_series_equal(state.iloc[: cut + 1], again.iloc[: cut + 1])
