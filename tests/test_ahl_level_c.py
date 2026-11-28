"""The level-C instrument must hold what its docstring says it holds.

Synthetic prices only: nothing here reads `data/` or writes to the trial register. What
is tested is what a reading would silently depend on. Leg R is causal and demeaned. The
device carries exactly the base's gross. A state that never consolidates gives back the
base's weights and its net returns to the last bit. The array path charges what the
committed path charges. `build()` puts state A on the right sessions. A plain run prints
no statistic of C1 and logs the gate once. A reading is logged before it is shown, is
refused a second time, and is neither shown nor logged when a value is not finite. And
the decision table never returns a pass below its threshold, nor on an arm whose verdict
was fixed before the reading.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from regime_lab.analysis import trials as real_trials
from regime_lab.config import ROOT
from regime_lab.extensions.vehicle import cost_bps, unscaled_weights, vol_targeted_book

SCRIPTS = ROOT / "scripts"


def _load():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("run_ahl_level_c", SCRIPTS / "run_ahl_level_c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def level_c():
    return _load()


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


# ---------------------------------------------------------------------------
# the legs
# ---------------------------------------------------------------------------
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
    held, ratio, multiple = level_c.reversal_pieces(prices)
    gross_base, gross_held = base.abs().sum(axis=1), held.abs().sum(axis=1)
    both = gross_held > 0
    assert both.sum() > 400
    assert np.allclose(gross_held[both], gross_base[both], rtol=1e-12, atol=1e-12)
    assert not ((held != 0) & (base == 0)).to_numpy().any()   # only what the base holds
    # the diagnostics of the rescaling: a positive ratio, and a largest position that is
    # what the exposure actually holds, in multiples of 0.10 / sigma
    assert (ratio.dropna() > 0).all()
    scale = level_c.risk_scale(prices).shift(1)
    assert np.allclose((held.abs() / scale).max(axis=1)[both], multiple[both], rtol=1e-12)

    # the exposure held on session t uses nothing dated t or later
    cut = 700
    shocked = prices.copy()
    shocked.iloc[cut:] *= 0.7
    again, ratio_again, _ = level_c.reversal_pieces(shocked)
    pd.testing.assert_frame_equal(held.iloc[: cut + 1], again.iloc[: cut + 1])
    pd.testing.assert_series_equal(ratio.iloc[: cut + 1], ratio_again.iloc[: cut + 1])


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


def test_volatility_state_is_lagged_binary_and_has_two_directions(level_c, prices):
    high = level_c.volatility_state(prices, reversal_when_high=True)
    low = level_c.volatility_state(prices, reversal_when_high=False)
    assert set(high.dropna().unique()) <= {0.0, 1.0}
    assert not high.dropna().equals(low.dropna())
    cut = 850
    shocked = prices.copy()
    shocked.iloc[cut:] *= 1.3
    again = level_c.volatility_state(shocked, reversal_when_high=True)
    pd.testing.assert_series_equal(high.iloc[: cut + 1], again.iloc[: cut + 1])


# ---------------------------------------------------------------------------
# the rules
# ---------------------------------------------------------------------------
def test_construction_defects_are_not_verdicts(level_c):
    clean = {"mean": 0.0, "median": 0.0, "p95": 0.0}
    assert level_c.construction_defects(clean, 0.0) == []
    assert level_c.construction_defects({**clean, "p95": 0.02}, 0.0)[0].startswith("P-E")
    assert level_c.construction_defects({**clean, "mean": float("nan")}, 0.0)[0].startswith("P-E")
    assert level_c.construction_defects(clean, 0.06)[0].startswith("KZ")


def test_what_is_settled_before_the_reading(level_c):
    settled = level_c.settled_in_advance
    assert settled(0.01, 0.10, 1.02) == []
    assert settled(0.01, 0.10, 0.5) == ["VOID BY KX (§12)"]
    assert settled(0.01, 0.10, 1.06) == ["VOID BY KX (§12)"]
    # the cost line needs BOTH units
    assert settled(0.0331, 0.331, 1.0) == ["DEAD ON COST (§6)"]
    assert settled(0.0400, 0.300, 1.0) == []
    assert settled(0.0300, 0.400, 1.0) == []
    assert settled(0.05, 0.5, 0.5) == ["DEAD ON COST (§6)", "VOID BY KX (§12)"]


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
    for gap in np.linspace(-0.49, 0.49, 15):   # nothing below the threshold is a pass
        assert "SURVIVES" not in decide(float(gap), 0.5, float(gap), 1.0, -1.0)


def test_a_reading_cannot_lift_a_verdict_fixed_before_it(level_c):
    survivor = level_c.decide(0.60, 0.5, 0.4, 0.99, 0.1)
    assert level_c.final_verdict([], survivor).startswith("C1 SURVIVES")
    fixed = level_c.final_verdict(["VOID BY KX (§12)"], survivor)
    assert fixed.startswith("VOID BY KX") and "Never a pass" in fixed and "falls" in fixed
    under = level_c.decide(0.1, 0.5, 0.1, 0.5, 0.0)
    assert level_c.final_verdict([], under).endswith("Level C falls")
    assert level_c.final_verdict(["DEAD ON COST (§6)"], "NOT FINITE — no verdict").startswith(
        "NOT FINITE")


# ---------------------------------------------------------------------------
# the whole run, on a synthetic panel, with the register held in memory
# ---------------------------------------------------------------------------
@pytest.fixture()
def run(tmp_path):
    module = _load()
    rng = np.random.default_rng(11)
    n, k = 2300, module.INSTRUMENTS
    named = ["^A", "^B", "^C", "C=F", "D=F", "G=F", "E=X", "F=X", "NOK=X", "AGG", "TLT", "IEF",
             "^G", "H=F", "J=X", "K=X", "^L", "M=F", "LQD", "SHY"]
    columns = named + [f"Z{i}=F" for i in range(k - len(named))]
    factor = rng.normal(0, 0.004, size=(n, 1))
    noise = rng.normal(0.0, 0.01, size=(n + 1, k))
    reverting = noise[1:] - 0.35 * noise[:-1]          # so that the gate opens
    steps = (0.0002 + reverting + factor) * rng.uniform(0.3, 2.0, size=k)
    index = pd.bdate_range("2003-07-17", periods=n)
    panel = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=index, columns=columns)
    for name in (module.PANEL, module.SENSITIVITY_PANEL):
        panel.to_parquet(tmp_path / f"{name}.parquet")

    module.CACHE = tmp_path
    module.GATE_START = index[1500]
    module.cash_rate_daily = lambda idx: pd.Series(0.02 / 252, index=idx)
    module.DRAWS, module.ROTATIONS = 40, 30

    rows: list[dict] = []
    module.trials = types.SimpleNamespace(
        config_hash=real_trials.config_hash,
        read=lambda: pd.DataFrame(rows),
        log=lambda family, config, metrics: rows.append({
            "family": family, "config": json.dumps(config, sort_keys=True),
            **{f"m_{key}": value for key, value in metrics.items()},
        }),
        summary=lambda: {"n_distinct": len(rows)},
    )

    def call(*argv: str) -> str:
        sys.argv = ["run_ahl_level_c.py", *argv]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            module.main()
        return out.getvalue()

    return types.SimpleNamespace(module=module, call=call, rows=rows, panel=panel)


def test_build_puts_the_state_on_its_own_sessions(run):
    module, panel = run.module, run.panel
    pieces = module.build()
    state, _, _ = module.build_state(panel.loc[module.SAMPLE_START:])
    assert len(state) < len(panel)                      # the state's own index is shorter
    expected = state.reindex(pieces["dates"]).to_numpy(float)
    assert np.array_equal(pieces["state"], expected)
    assert not np.isnan(pieces["state"]).any()
    for control in pieces["controls"].values():
        assert len(control) == len(pieces["dates"])
    # an arm that never consolidates is the base, net returns included
    never = np.ones(len(pieces["dates"]))
    assert np.array_equal(module.arm_net(pieces, never, "headline"),
                          module.base_net(pieces, "headline"))


def test_a_plain_run_reads_nothing_and_logs_the_gate_once(run):
    module = run.module
    module.read = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("read called"))
    text = run.call()
    assert "THE INSTRUMENT OF C1" in text and "C1 NOT READ" in text
    for forbidden in ("gap, net headline", "THE TRIAL", "alpha", "five folds", "centred at"):
        assert forbidden not in text
    assert [row["m_verdict"] for row in run.rows] == ["PASSES TO THE LETTER"]
    assert '"test": "C0"' in run.rows[0]["config"]
    run.call()
    assert len(run.rows) == 1                           # the gate is logged once


def test_a_reading_is_logged_once_and_refused_twice(run):
    text = run.call("--read")
    assert "C0 passes" in text
    assert "THE TRIAL" in text and "gap, net headline" in text
    c1 = [row for row in run.rows if '"test": "C1"' in row["config"]]
    assert len(c1) == 1
    settled = c1[0]["m_settled_before_reading"]
    if settled != "nothing":                            # a settled arm is never a pass
        assert "Never a pass" in c1[0]["m_verdict"]
    again = run.call("--read")
    assert "A second reading is refused" in again and "gap, net headline" not in again
    assert len([row for row in run.rows if '"test": "C1"' in row["config"]]) == 1


def test_a_reading_that_is_not_finite_is_neither_shown_nor_logged(run):
    run.module.decide = lambda *args, **kwargs: "NOT FINITE — no verdict"
    text = run.call("--read")
    assert "C0 passes" in text
    assert "IS NOT FINITE" in text
    assert "gap, net headline" not in text
    assert not [row for row in run.rows if '"test": "C1"' in row["config"]]
