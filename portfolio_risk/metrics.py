"""Return statistics, VaR / CVaR estimators and risk attribution.

Sign convention: **VaR and CVaR are reported as positive loss fractions.** A
1-day 95% VaR of ``0.0182`` means "on the worst 5% of days we expect to lose at
least 1.82% of the book".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Optional, Tuple

import numpy as np

TRADING_DAYS = 252
_NORMAL = NormalDist()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _check_confidence(confidence: float) -> float:
    if not 0.5 <= confidence < 1.0:
        raise ValueError(f"confidence must lie in [0.5, 1.0), got {confidence}")
    return 1.0 - confidence


def _as_2d(returns: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 2:
        raise ValueError("asset returns must be a 2-D (periods x assets) array")
    if arr.shape[0] < 2:
        raise ValueError("need at least two return observations")
    return arr


def portfolio_returns(asset_returns: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Daily-rebalanced portfolio returns, ``R_p = R @ w``."""
    arr = _as_2d(asset_returns)
    w = np.asarray(weights, dtype=float)
    if w.shape != (arr.shape[1],):
        raise ValueError(f"expected {arr.shape[1]} weights, got {w.shape}")
    return arr @ w


def covariance_matrix(asset_returns: np.ndarray, annualize: bool = False) -> np.ndarray:
    cov = np.cov(_as_2d(asset_returns), rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    return cov * TRADING_DAYS if annualize else cov


def correlation_matrix(asset_returns: np.ndarray) -> np.ndarray:
    cov = covariance_matrix(asset_returns)
    sd = np.sqrt(np.diag(cov))
    denom = np.outer(sd, sd)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def annualized_return(returns: np.ndarray) -> float:
    """Geometric (compound) annual growth rate implied by the sample."""
    r = np.asarray(returns, dtype=float)
    growth = np.prod(1.0 + r)
    if growth <= 0:
        return -1.0
    return float(growth ** (TRADING_DAYS / len(r)) - 1.0)


def annualized_volatility(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    return float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio; ``risk_free`` is an annual rate."""
    vol = annualized_volatility(returns)
    if vol == 0.0:
        return 0.0
    return (annualized_return(returns) - risk_free) / vol


def sortino_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    downside = r[r < 0.0]
    if downside.size == 0:
        return float("inf")
    dd = float(np.sqrt(np.mean(downside**2)) * math.sqrt(TRADING_DAYS))
    if dd == 0.0:
        return 0.0
    return (annualized_return(r) - risk_free) / dd


def max_drawdown(returns: np.ndarray) -> Tuple[float, int, int]:
    """Return ``(depth, peak_index, trough_index)``; depth is positive."""
    r = np.asarray(returns, dtype=float)
    equity = np.cumprod(1.0 + r)
    running_peak = np.maximum.accumulate(equity)
    drawdowns = equity / running_peak - 1.0
    trough = int(np.argmin(drawdowns))
    peak = int(np.argmax(equity[: trough + 1]))
    return float(-drawdowns[trough]), peak, trough


def beta_to_benchmark(returns: np.ndarray, benchmark: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark, dtype=float)
    if r.shape != b.shape:
        raise ValueError("portfolio and benchmark series must be the same length")
    var_b = b.var(ddof=1)
    if var_b == 0.0:
        return 0.0
    return float(np.cov(r, b, ddof=1)[0, 1] / var_b)


def _is_degenerate(r: np.ndarray, sd: float) -> bool:
    """True when the series is (numerically) constant.

    ``np.std`` of a constant array is not always exactly zero, and dividing by
    a 1e-18 standard deviation turns rounding noise into a bogus moment.
    """
    return sd <= 1e-12 * (abs(float(r.mean())) + 1.0)


def skewness(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    sd = float(r.std(ddof=0))
    if _is_degenerate(r, sd):
        return 0.0
    return float(np.mean(((r - r.mean()) / sd) ** 3))


def excess_kurtosis(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    sd = float(r.std(ddof=0))
    if _is_degenerate(r, sd):
        return 0.0
    return float(np.mean(((r - r.mean()) / sd) ** 4) - 3.0)


# --------------------------------------------------------------------------
# VaR / CVaR estimators
# --------------------------------------------------------------------------


def historical_var(
    returns: np.ndarray, confidence: float = 0.95, horizon: int = 1
) -> Tuple[float, float]:
    """Empirical VaR and CVaR from the realised return distribution.

    Uses overlapping ``horizon``-day compounded returns so multi-day figures
    keep the autocorrelation and fat tails of the sample instead of assuming
    the square-root-of-time rule.
    """
    tail = _check_confidence(confidence)
    r = _horizon_returns(returns, horizon)
    var = -float(np.quantile(r, tail, method="linear"))
    losses = r[r <= -var]
    cvar = -float(losses.mean()) if losses.size else var
    return var, max(cvar, var)


def _horizon_returns(returns: np.ndarray, horizon: int) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("expected a 1-D series of portfolio returns")
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    if horizon == 1:
        return r
    if r.size < horizon + 1:
        raise ValueError(f"need more than {horizon} observations for a {horizon}-day horizon")
    growth = np.cumprod(1.0 + r)
    return growth[horizon:] / growth[:-horizon] - 1.0


def parametric_var(
    returns: np.ndarray, confidence: float = 0.95, horizon: int = 1
) -> Tuple[float, float]:
    """Gaussian (variance-covariance) VaR and CVaR, scaled by sqrt(horizon)."""
    tail = _check_confidence(confidence)
    r = np.asarray(returns, dtype=float)
    mu = float(r.mean()) * horizon
    sigma = float(r.std(ddof=1)) * math.sqrt(horizon)
    z = _NORMAL.inv_cdf(tail)
    var = -(mu + sigma * z)
    cvar = -(mu - sigma * _NORMAL.pdf(z) / tail)
    return var, cvar


def cornish_fisher_var(
    returns: np.ndarray, confidence: float = 0.95, horizon: int = 1
) -> Tuple[float, float]:
    """Modified VaR: a Gaussian quantile corrected for skew and excess kurtosis.

    Cheap to compute and far closer to the empirical tail than plain Gaussian
    VaR when returns are negatively skewed and leptokurtic.
    """
    tail = _check_confidence(confidence)
    r = _horizon_returns(returns, horizon)
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    s = skewness(r)
    k = excess_kurtosis(r)
    z = _NORMAL.inv_cdf(tail)
    z_cf = (
        z
        + (z**2 - 1.0) * s / 6.0
        + (z**3 - 3.0 * z) * k / 24.0
        - (2.0 * z**3 - 5.0 * z) * (s**2) / 36.0
    )
    var = -(mu + sigma * z_cf)
    # Empirical shortfall beyond the modified quantile.
    losses = r[r <= -var]
    cvar = -float(losses.mean()) if losses.size else var
    return var, max(cvar, var)


def monte_carlo_var(
    asset_returns: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    paths: int = 50_000,
    seed: int = 7,
    tail_df: Optional[float] = 5.0,
) -> Tuple[float, float]:
    """Monte-Carlo VaR / CVaR from the sample mean and covariance.

    ``tail_df=None`` draws Gaussian innovations; a finite ``tail_df`` draws
    (variance-matched) Student-t innovations, which is the realistic choice for
    daily equity returns.
    """
    tail = _check_confidence(confidence)
    arr = _as_2d(asset_returns)
    w = np.asarray(weights, dtype=float)
    if w.shape != (arr.shape[1],):
        raise ValueError(f"expected {arr.shape[1]} weights, got {w.shape}")
    if paths < 1000:
        raise ValueError("use at least 1000 paths for a stable tail estimate")

    mu = arr.mean(axis=0)
    cov = covariance_matrix(arr)
    chol = _safe_cholesky(cov)

    rng = np.random.default_rng(seed)
    n = arr.shape[1]
    equity = np.ones(paths)
    for _ in range(horizon):
        if tail_df is None:
            z = rng.standard_normal((paths, n))
        else:
            if tail_df <= 2:
                raise ValueError("tail_df must exceed 2")
            z = rng.standard_t(tail_df, size=(paths, n)) * math.sqrt(
                (tail_df - 2.0) / tail_df
            )
        step = mu + z @ chol.T
        equity *= 1.0 + step @ w
    total = equity - 1.0

    var = -float(np.quantile(total, tail, method="linear"))
    losses = total[total <= -var]
    cvar = -float(losses.mean()) if losses.size else var
    return var, max(cvar, var)


def _safe_cholesky(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor, nudging the diagonal if the sample matrix is singular."""
    scale = float(np.mean(np.diag(cov))) or 1.0
    for power in range(-12, 0):
        try:
            return np.linalg.cholesky(cov + np.eye(len(cov)) * scale * 10.0**power)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("covariance matrix is not positive definite")


# --------------------------------------------------------------------------
# risk attribution
# --------------------------------------------------------------------------


def component_var(
    asset_returns: np.ndarray, weights: np.ndarray, confidence: float = 0.95
) -> Dict[str, np.ndarray]:
    """Euler decomposition of Gaussian VaR into per-asset contributions.

    Returns ``marginal`` (dVaR / dw_i), ``component`` (w_i * marginal, which
    sums exactly to the portfolio VaR) and ``percent`` of total risk.
    """
    tail = _check_confidence(confidence)
    arr = _as_2d(asset_returns)
    w = np.asarray(weights, dtype=float)
    if w.shape != (arr.shape[1],):
        raise ValueError(f"expected {arr.shape[1]} weights, got {w.shape}")

    cov = covariance_matrix(arr)
    sigma_p = math.sqrt(float(w @ cov @ w))
    z = -_NORMAL.inv_cdf(tail)  # positive multiplier
    if sigma_p == 0.0:
        zeros = np.zeros_like(w)
        return {"marginal": zeros, "component": zeros, "percent": zeros}

    marginal = z * (cov @ w) / sigma_p
    component = w * marginal
    total = component.sum()
    percent = component / total if total != 0 else np.zeros_like(component)
    return {"marginal": marginal, "component": component, "percent": percent}


def diversification_ratio(asset_returns: np.ndarray, weights: np.ndarray) -> float:
    """Weighted average asset vol divided by portfolio vol (1.0 = no benefit)."""
    arr = _as_2d(asset_returns)
    w = np.asarray(weights, dtype=float)
    cov = covariance_matrix(arr)
    sigma_p = math.sqrt(float(w @ cov @ w))
    if sigma_p == 0.0:
        return 1.0
    weighted = float(np.abs(w) @ np.sqrt(np.diag(cov)))
    return weighted / sigma_p


# --------------------------------------------------------------------------
# summary object
# --------------------------------------------------------------------------


@dataclass
class RiskSummary:
    """Everything the report needs, computed once."""

    tickers: List[str]
    weights: np.ndarray
    value: float
    confidence: float
    horizon: int
    observations: int
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    skew: float
    kurtosis: float
    max_drawdown: float
    drawdown_peak: int
    drawdown_trough: int
    diversification: float
    hist_var: float
    hist_cvar: float
    param_var: float
    param_cvar: float
    cf_var: float
    cf_cvar: float
    mc_var: float
    mc_cvar: float
    component: Dict[str, np.ndarray]
    correlation: np.ndarray
    portfolio_series: np.ndarray
    benchmark_beta: Optional[float] = None

    def money(self, fraction: float) -> float:
        return fraction * self.value

    def worst_offender(self) -> str:
        return self.tickers[int(np.argmax(self.component["component"]))]

    def as_dict(self) -> Dict[str, object]:
        return {
            "portfolio": {t: float(w) for t, w in zip(self.tickers, self.weights)},
            "value": self.value,
            "confidence": self.confidence,
            "horizon_days": self.horizon,
            "observations": self.observations,
            "performance": {
                "annualized_return": self.ann_return,
                "annualized_volatility": self.ann_vol,
                "sharpe": self.sharpe,
                "sortino": self.sortino,
                "skew": self.skew,
                "excess_kurtosis": self.kurtosis,
                "max_drawdown": self.max_drawdown,
                "diversification_ratio": self.diversification,
                "benchmark_beta": self.benchmark_beta,
            },
            "var": {
                "historical": {"var": self.hist_var, "cvar": self.hist_cvar},
                "parametric": {"var": self.param_var, "cvar": self.param_cvar},
                "cornish_fisher": {"var": self.cf_var, "cvar": self.cf_cvar},
                "monte_carlo": {"var": self.mc_var, "cvar": self.mc_cvar},
            },
            "contribution": {
                t: {
                    "marginal": float(self.component["marginal"][i]),
                    "component": float(self.component["component"][i]),
                    "percent": float(self.component["percent"][i]),
                }
                for i, t in enumerate(self.tickers)
            },
        }


def summarize(
    asset_returns: np.ndarray,
    tickers: List[str],
    weights: np.ndarray,
    value: float = 1_000_000.0,
    confidence: float = 0.95,
    horizon: int = 1,
    paths: int = 50_000,
    seed: int = 7,
    benchmark: Optional[np.ndarray] = None,
) -> RiskSummary:
    """Compute the full risk picture for one portfolio."""
    arr = _as_2d(asset_returns)
    w = np.asarray(weights, dtype=float)
    series = portfolio_returns(arr, w)

    hist = historical_var(series, confidence, horizon)
    param = parametric_var(series, confidence, horizon)
    cf = cornish_fisher_var(series, confidence, horizon)
    mc = monte_carlo_var(arr, w, confidence, horizon, paths=paths, seed=seed)
    depth, peak, trough = max_drawdown(series)

    return RiskSummary(
        tickers=list(tickers),
        weights=w,
        value=value,
        confidence=confidence,
        horizon=horizon,
        observations=len(series),
        ann_return=annualized_return(series),
        ann_vol=annualized_volatility(series),
        sharpe=sharpe_ratio(series),
        sortino=sortino_ratio(series),
        skew=skewness(series),
        kurtosis=excess_kurtosis(series),
        max_drawdown=depth,
        drawdown_peak=peak,
        drawdown_trough=trough,
        diversification=diversification_ratio(arr, w),
        hist_var=hist[0],
        hist_cvar=hist[1],
        param_var=param[0],
        param_cvar=param[1],
        cf_var=cf[0],
        cf_cvar=cf[1],
        mc_var=mc[0],
        mc_cvar=mc[1],
        component=component_var(arr, w, confidence),
        correlation=correlation_matrix(arr),
        portfolio_series=series,
        benchmark_beta=(
            beta_to_benchmark(series, benchmark) if benchmark is not None else None
        ),
    )
