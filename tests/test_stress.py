import numpy as np
import pytest

from portfolio_risk.data import generate_market
from portfolio_risk.report import scenario_from_spec
from portfolio_risk.stress import (
    DEFAULT_SCENARIOS,
    Scenario,
    apply_scenario,
    estimate_betas,
    reverse_stress,
    run_scenarios,
    worst_windows,
)

TICKERS = ["AAPL", "NVDA", "TLT"]
WEIGHTS = np.array([0.5, 0.3, 0.2])
BETAS = np.array([1.05, 1.65, -0.28])


def test_scenario_shock_uses_beta_then_override():
    scenario = Scenario("s", -0.10, {"NVDA": -0.40})
    assert scenario.shock_for("AAPL", 1.05) == pytest.approx(-0.105)
    assert scenario.shock_for("NVDA", 1.65) == pytest.approx(-0.40)


def test_apply_scenario_sums_position_contributions():
    scenario = Scenario("selloff", -0.20, {"TLT": 0.06})
    result = apply_scenario(scenario, TICKERS, WEIGHTS, BETAS, value=1_000_000)
    expected = 0.5 * (1.05 * -0.20) + 0.3 * (1.65 * -0.20) + 0.2 * 0.06
    assert result["portfolio_return"] == pytest.approx(expected)
    assert result["pnl"] == pytest.approx(expected * 1_000_000)
    assert sum(result["contributions"].values()) == pytest.approx(expected)
    assert result["asset_shocks"]["TLT"] == pytest.approx(0.06)


def test_apply_scenario_is_linear_in_the_market_shock():
    small = apply_scenario(Scenario("a", -0.05), TICKERS, WEIGHTS, BETAS)
    big = apply_scenario(Scenario("b", -0.10), TICKERS, WEIGHTS, BETAS)
    assert big["portfolio_return"] == pytest.approx(2 * small["portfolio_return"])


def test_apply_scenario_validates_lengths():
    with pytest.raises(ValueError):
        apply_scenario(Scenario("a", -0.1), TICKERS, np.array([1.0]), BETAS)


def test_zero_shock_is_a_no_op():
    result = apply_scenario(Scenario("flat", 0.0), TICKERS, WEIGHTS, BETAS)
    assert result["portfolio_return"] == pytest.approx(0.0)


def test_run_scenarios_sorts_worst_first():
    results = run_scenarios(DEFAULT_SCENARIOS, TICKERS, WEIGHTS, BETAS)
    returns = [r["portfolio_return"] for r in results]
    assert returns == sorted(returns)
    assert len(results) == len(DEFAULT_SCENARIOS)


def test_default_scenarios_are_well_formed():
    names = [s.name for s in DEFAULT_SCENARIOS]
    assert len(names) == len(set(names))
    assert any(s.market_shock > 0 for s in DEFAULT_SCENARIOS)  # a rally case exists
    assert all(s.description for s in DEFAULT_SCENARIOS)


def test_estimate_betas_recovers_a_planted_relationship():
    rng = np.random.default_rng(0)
    market = rng.normal(0, 0.01, 20_000)
    noise = rng.normal(0, 0.002, (20_000, 2))
    assets = np.column_stack([1.5 * market, -0.5 * market]) + noise
    betas = estimate_betas(assets, market)
    assert betas[0] == pytest.approx(1.5, abs=0.05)
    assert betas[1] == pytest.approx(-0.5, abs=0.05)


def test_estimate_betas_defaults_to_an_equal_weighted_proxy():
    rets = generate_market(["NVDA", "PG"], days=2000, seed=13).simple_returns()
    betas = estimate_betas(rets)
    assert betas[0] > betas[1]  # NVDA is the higher-beta name


def test_estimate_betas_validates_length():
    rets = generate_market(["AAPL", "PG"], days=100, seed=1).simple_returns()
    with pytest.raises(ValueError):
        estimate_betas(rets, np.zeros(5))


def test_estimate_betas_handles_a_constant_market():
    rets = generate_market(["AAPL"], days=100, seed=1).simple_returns()
    assert np.allclose(estimate_betas(rets, np.zeros(rets.shape[0])), 0.0)


def test_worst_windows_finds_the_planted_crash():
    series = np.full(100, 0.001)
    series[40:45] = -0.05
    assets = series.reshape(-1, 1)
    windows = worst_windows(assets, np.array([1.0]), window=5, top=1)
    assert windows[0]["start_index"] == 40
    assert windows[0]["end_index"] == 44
    assert windows[0]["return"] == pytest.approx((0.95**5) - 1)


def test_worst_windows_are_ordered_and_labelled_with_dates():
    hist = generate_market(["AAPL", "TLT"], days=500, seed=31)
    rets = hist.simple_returns()
    windows = worst_windows(rets, np.array([0.6, 0.4]), window=10, top=3, dates=hist.dates)
    assert len(windows) == 3
    assert [w["return"] for w in windows] == sorted(w["return"] for w in windows)
    for window in windows:
        assert window["start_date"] < window["end_date"]
        assert window["start_date"] in hist.dates


def test_worst_windows_validates_arguments():
    rets = generate_market(["AAPL"], days=20, seed=1).simple_returns()
    with pytest.raises(ValueError):
        worst_windows(rets, np.array([1.0]), window=0)
    with pytest.raises(ValueError):
        worst_windows(rets, np.array([1.0]), window=500)


def test_reverse_stress_inverts_the_scenario_mapping():
    shock, feasible = reverse_stress(TICKERS, WEIGHTS, BETAS, 0.10)
    assert feasible
    replay = apply_scenario(Scenario("x", shock), TICKERS, WEIGHTS, BETAS)
    assert replay["portfolio_return"] == pytest.approx(-0.10)


def test_reverse_stress_flags_a_beta_neutral_book():
    shock, feasible = reverse_stress(["A", "B"], np.array([0.5, -0.5]), np.array([1.0, 1.0]), 0.10)
    assert not feasible
    assert shock == 0.0


def test_reverse_stress_rejects_a_nonpositive_target():
    with pytest.raises(ValueError):
        reverse_stress(TICKERS, WEIGHTS, BETAS, 0.0)


def test_scenario_from_spec_parses_overrides():
    scenario = scenario_from_spec("Crash:-0.25:NVDA=-0.5,TLT=0.03")
    assert scenario.name == "Crash"
    assert scenario.market_shock == pytest.approx(-0.25)
    assert scenario.overrides == {"NVDA": -0.5, "TLT": 0.03}


def test_scenario_from_spec_without_overrides():
    scenario = scenario_from_spec("Rally:0.10")
    assert scenario.overrides == {}


def test_scenario_from_spec_rejects_bad_input():
    for bad in ("justaname", "Crash:-0.2:NVDA", "Crash:notanumber"):
        with pytest.raises(ValueError):
            scenario_from_spec(bad)
