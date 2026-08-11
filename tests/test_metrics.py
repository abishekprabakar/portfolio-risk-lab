import math
from statistics import NormalDist

import numpy as np
import pytest

from portfolio_risk.data import generate_market
from portfolio_risk.metrics import (
    TRADING_DAYS,
    annualized_return,
    annualized_volatility,
    beta_to_benchmark,
    component_var,
    cornish_fisher_var,
    correlation_matrix,
    covariance_matrix,
    diversification_ratio,
    excess_kurtosis,
    historical_var,
    max_drawdown,
    monte_carlo_var,
    parametric_var,
    portfolio_returns,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    summarize,
)


@pytest.fixture(scope="module")
def sample():
    hist = generate_market(["AAPL", "MSFT", "TLT", "GLD"], days=2500, seed=99)
    return hist.simple_returns()


WEIGHTS = np.array([0.4, 0.3, 0.2, 0.1])


# --- basic algebra ---------------------------------------------------------


def test_portfolio_returns_is_a_weighted_sum():
    r = np.array([[0.01, -0.02], [0.03, 0.04]])
    w = np.array([0.5, 0.5])
    assert np.allclose(portfolio_returns(r, w), [-0.005, 0.035])


def test_portfolio_returns_validates_shape():
    with pytest.raises(ValueError):
        portfolio_returns(np.array([[0.01, 0.02]]), np.array([1.0]))
    with pytest.raises(ValueError):
        portfolio_returns(np.array([0.01, 0.02]), np.array([1.0]))


def test_single_asset_portfolio_matches_the_asset(sample):
    w = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(portfolio_returns(sample, w), sample[:, 0])


def test_correlation_matrix_properties(sample):
    corr = correlation_matrix(sample)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T)
    assert corr.min() >= -1.0 and corr.max() <= 1.0


def test_covariance_annualization(sample):
    daily = covariance_matrix(sample)
    annual = covariance_matrix(sample, annualize=True)
    assert np.allclose(annual, daily * TRADING_DAYS)


def test_annualized_return_matches_compounding():
    r = np.full(TRADING_DAYS, 0.001)
    expected = (1.001**TRADING_DAYS) - 1
    assert annualized_return(r) == pytest.approx(expected)


def test_annualized_volatility_scales_with_sqrt_time():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 10_000)
    assert annualized_volatility(r) == pytest.approx(0.01 * math.sqrt(TRADING_DAYS), rel=0.05)


def test_sharpe_and_sortino_signs():
    r = np.full(500, 0.0005)
    assert sharpe_ratio(r) > 0
    assert sortino_ratio(r) == float("inf")  # no down days
    assert sharpe_ratio(np.zeros(500)) == 0.0


def test_sharpe_subtracts_the_risk_free_rate():
    r = generate_market(["SPY"], days=1000, seed=4).simple_returns()[:, 0]
    assert sharpe_ratio(r, risk_free=0.05) < sharpe_ratio(r, risk_free=0.0)


def test_max_drawdown_on_a_known_path():
    # +10%, -50%, +10%: peak at index 0, trough at index 1.
    r = np.array([0.10, -0.50, 0.10])
    depth, peak, trough = max_drawdown(r)
    assert depth == pytest.approx(0.50)
    assert (peak, trough) == (0, 1)


def test_max_drawdown_is_zero_for_monotonic_growth():
    depth, _, _ = max_drawdown(np.full(50, 0.01))
    assert depth == pytest.approx(0.0)


def test_beta_of_a_series_against_itself_is_one(sample):
    series = portfolio_returns(sample, WEIGHTS)
    assert beta_to_benchmark(series, series) == pytest.approx(1.0)
    assert beta_to_benchmark(series, 2.0 * series) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        beta_to_benchmark(series, series[:-1])


def test_skew_and_kurtosis_of_a_normal_sample():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, 200_000)
    assert abs(skewness(r)) < 0.05
    assert abs(excess_kurtosis(r)) < 0.1


def test_skew_and_kurtosis_of_a_constant_series():
    r = np.full(100, 0.01)
    assert skewness(r) == 0.0
    assert excess_kurtosis(r) == 0.0


# --- VaR estimators --------------------------------------------------------


def test_parametric_var_matches_the_closed_form():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0, 0.02, 100_000)
    var, cvar = parametric_var(r, 0.95)
    z = NormalDist().inv_cdf(0.05)
    assert var == pytest.approx(-(r.mean() + r.std(ddof=1) * z), rel=1e-9)
    assert cvar > var


def test_parametric_var_on_normal_data_matches_historical():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.012, 200_000)
    hv, _ = historical_var(r, 0.95)
    pv, _ = parametric_var(r, 0.95)
    assert hv == pytest.approx(pv, rel=0.03)


def test_var_increases_with_confidence(sample):
    series = portfolio_returns(sample, WEIGHTS)
    v95, _ = historical_var(series, 0.95)
    v99, _ = historical_var(series, 0.99)
    assert v99 > v95
    p95, _ = parametric_var(series, 0.95)
    p99, _ = parametric_var(series, 0.99)
    assert p99 > p95


def test_cvar_is_never_below_var(sample):
    series = portfolio_returns(sample, WEIGHTS)
    for confidence in (0.90, 0.95, 0.99):
        for estimator in (historical_var, parametric_var, cornish_fisher_var):
            var, cvar = estimator(series, confidence)
            assert cvar >= var - 1e-12, estimator.__name__


def test_var_grows_with_horizon(sample):
    series = portfolio_returns(sample, WEIGHTS)
    one, _ = historical_var(series, 0.95, horizon=1)
    ten, _ = historical_var(series, 0.95, horizon=10)
    assert ten > one
    # And roughly follows the square-root-of-time rule.
    assert 1.5 < ten / one < 6.0


def test_confidence_bounds_are_enforced(sample):
    series = portfolio_returns(sample, WEIGHTS)
    for bad in (0.4, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            historical_var(series, bad)
    with pytest.raises(ValueError):
        historical_var(series, 0.95, horizon=0)
    with pytest.raises(ValueError):
        historical_var(np.array([0.01, 0.02]), 0.95, horizon=10)


def test_cornish_fisher_reduces_to_gaussian_for_normal_data():
    rng = np.random.default_rng(6)
    r = rng.normal(0.0, 0.01, 300_000)
    cf, _ = cornish_fisher_var(r, 0.95)
    pv, _ = parametric_var(r, 0.95)
    assert cf == pytest.approx(pv, rel=0.02)


def test_cornish_fisher_exceeds_gaussian_for_a_left_tailed_sample():
    rng = np.random.default_rng(7)
    r = np.concatenate([rng.normal(0.001, 0.008, 9500), rng.normal(-0.05, 0.02, 500)])
    assert skewness(r) < -0.5
    cf, _ = cornish_fisher_var(r, 0.95)
    pv, _ = parametric_var(r, 0.95)
    assert cf > pv


def test_monte_carlo_var_is_reproducible(sample):
    a = monte_carlo_var(sample, WEIGHTS, 0.95, paths=20_000, seed=3)
    b = monte_carlo_var(sample, WEIGHTS, 0.95, paths=20_000, seed=3)
    assert a == b


def test_monte_carlo_gaussian_mode_matches_parametric(sample):
    series = portfolio_returns(sample, WEIGHTS)
    mc, _ = monte_carlo_var(sample, WEIGHTS, 0.95, paths=200_000, seed=8, tail_df=None)
    pv, _ = parametric_var(series, 0.95)
    assert mc == pytest.approx(pv, rel=0.05)


def test_monte_carlo_t_has_a_heavier_tail_than_gaussian(sample):
    gauss = monte_carlo_var(sample, WEIGHTS, 0.99, paths=200_000, seed=8, tail_df=None)
    fat = monte_carlo_var(sample, WEIGHTS, 0.99, paths=200_000, seed=8, tail_df=4.0)
    assert fat[0] > gauss[0]
    assert fat[1] > gauss[1]


def test_monte_carlo_validates_arguments(sample):
    with pytest.raises(ValueError):
        monte_carlo_var(sample, WEIGHTS, 0.95, paths=10)
    with pytest.raises(ValueError):
        monte_carlo_var(sample, np.array([1.0]), 0.95, paths=20_000)
    with pytest.raises(ValueError):
        monte_carlo_var(sample, WEIGHTS, 0.95, paths=20_000, tail_df=1.0)


def test_monte_carlo_handles_a_singular_covariance():
    base = generate_market(["AAPL"], days=500, seed=12).simple_returns()
    duplicated = np.hstack([base, base])  # perfectly collinear columns
    var, cvar = monte_carlo_var(duplicated, np.array([0.5, 0.5]), 0.95, paths=20_000)
    assert var > 0 and cvar >= var


# --- attribution -----------------------------------------------------------


def test_component_var_sums_to_portfolio_var(sample):
    parts = component_var(sample, WEIGHTS, 0.95)
    series = portfolio_returns(sample, WEIGHTS)
    z = -NormalDist().inv_cdf(0.05)
    portfolio_var = z * series.std(ddof=1)
    assert parts["component"].sum() == pytest.approx(portfolio_var, rel=1e-9)
    assert parts["percent"].sum() == pytest.approx(1.0)


def test_component_var_is_all_in_one_name_for_a_single_position(sample):
    w = np.array([1.0, 0.0, 0.0, 0.0])
    parts = component_var(sample, w, 0.95)
    assert parts["percent"][0] == pytest.approx(1.0)
    assert np.allclose(parts["component"][1:], 0.0)


def test_short_position_carries_negative_risk_share(sample):
    # Shorting MSFT against a long AAPL book hedges risk, so MSFT's Euler
    # contribution to VaR must be negative.
    w = np.array([0.8, -0.2, 0.0, 0.0])
    parts = component_var(sample, w, 0.95)
    assert parts["component"][1] < 0
    assert parts["component"].sum() > 0  # the book is still net risky


def test_negative_beta_asset_lowers_portfolio_volatility(sample):
    # TLT (index 2) has a negative market beta in the generator.
    equities = np.array([0.5, 0.5, 0.0, 0.0])
    hedged = np.array([0.4, 0.4, 0.2, 0.0])
    assert annualized_volatility(portfolio_returns(sample, hedged)) < annualized_volatility(
        portfolio_returns(sample, equities)
    )


def test_component_var_validates_weights(sample):
    with pytest.raises(ValueError):
        component_var(sample, np.array([1.0]), 0.95)


def test_diversification_ratio_is_one_for_a_single_asset(sample):
    assert diversification_ratio(sample, np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert diversification_ratio(sample, WEIGHTS) > 1.0


# --- summary ---------------------------------------------------------------


def test_summarize_produces_a_consistent_report(sample):
    summary = summarize(
        sample, ["AAPL", "MSFT", "TLT", "GLD"], WEIGHTS, value=1_000_000, paths=20_000
    )
    assert summary.observations == sample.shape[0]
    assert summary.hist_var > 0
    assert summary.hist_cvar >= summary.hist_var
    assert summary.money(summary.hist_var) == pytest.approx(summary.hist_var * 1_000_000)
    assert summary.worst_offender() in summary.tickers
    assert summary.correlation.shape == (4, 4)

    blob = summary.as_dict()
    assert set(blob["var"]) == {"historical", "parametric", "cornish_fisher", "monte_carlo"}
    assert blob["contribution"]["AAPL"]["percent"] == pytest.approx(
        float(summary.component["percent"][0])
    )


def test_summarize_computes_benchmark_beta():
    hist = generate_market(["AAPL", "SPY"], days=1500, seed=21)
    rets = hist.simple_returns()
    summary = summarize(
        rets[:, :1], ["AAPL"], np.array([1.0]), benchmark=rets[:, 1], paths=10_000
    )
    assert summary.benchmark_beta == pytest.approx(1.05, abs=0.25)


def test_summarize_without_benchmark_leaves_beta_none(sample):
    summary = summarize(sample, ["A", "B", "C", "D"], WEIGHTS, paths=10_000)
    assert summary.benchmark_beta is None
