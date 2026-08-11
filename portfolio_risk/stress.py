"""Scenario stress testing.

Two complementary approaches:

* ``apply_scenario`` - a *forward-looking* shock. Each asset is repriced through
  its estimated beta to the market factor plus any per-ticker override, so a
  "market down 20%" scenario correctly hurts a high-beta book more than a
  defensive one.
* ``worst_windows`` - a *backward-looking* replay. Finds the worst realised
  N-day stretches in the sample, which needs no assumptions at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .metrics import _as_2d, portfolio_returns


@dataclass(frozen=True)
class Scenario:
    """A named shock to the market factor plus optional per-ticker overrides.

    ``market_shock`` and the override values are total returns over the whole
    scenario (not annualised): ``-0.20`` means "down 20%".
    """

    name: str
    market_shock: float
    overrides: Mapping[str, float] = field(default_factory=dict)
    description: str = ""

    def shock_for(self, ticker: str, beta: float) -> float:
        if ticker in self.overrides:
            return float(self.overrides[ticker])
        return beta * self.market_shock


#: Shocks loosely calibrated to well-known historical episodes. They are
#: illustrative stress inputs, not forecasts.
DEFAULT_SCENARIOS: List[Scenario] = [
    Scenario(
        name="Equity selloff",
        market_shock=-0.20,
        overrides={"TLT": 0.06, "GLD": 0.04},
        description="Broad risk-off: equities -20%, duration and gold bid",
    ),
    Scenario(
        name="Rate shock",
        market_shock=-0.08,
        overrides={"TLT": -0.14, "GLD": -0.05, "JPM": -0.02},
        description="Yields spike; stocks and bonds fall together",
    ),
    Scenario(
        name="Growth unwind",
        market_shock=-0.12,
        overrides={"NVDA": -0.35, "AAPL": -0.18, "MSFT": -0.16, "XOM": 0.03},
        description="Multiple compression concentrated in high-growth names",
    ),
    Scenario(
        name="Melt-up",
        market_shock=0.15,
        overrides={"TLT": -0.04, "GLD": -0.03},
        description="Risk-on rally; the pain scenario for a short book",
    ),
    Scenario(
        name="Stagflation",
        market_shock=-0.10,
        overrides={"XOM": 0.12, "GLD": 0.10, "TLT": -0.09, "PG": -0.02},
        description="Weak growth, sticky inflation, commodities lead",
    ),
]


def estimate_betas(
    asset_returns: np.ndarray, market_returns: Optional[np.ndarray] = None
) -> np.ndarray:
    """OLS beta of each asset to the market factor.

    When no market series is supplied, an equal-weighted average of the assets
    themselves is used as the factor proxy.
    """
    arr = _as_2d(asset_returns)
    market = (
        arr.mean(axis=1) if market_returns is None else np.asarray(market_returns, float)
    )
    if market.shape[0] != arr.shape[0]:
        raise ValueError("market series length does not match the return matrix")
    centered_m = market - market.mean()
    denom = float(centered_m @ centered_m)
    if denom == 0.0:
        return np.zeros(arr.shape[1])
    centered_a = arr - arr.mean(axis=0)
    return (centered_a.T @ centered_m) / denom


def apply_scenario(
    scenario: Scenario,
    tickers: Sequence[str],
    weights: np.ndarray,
    betas: np.ndarray,
    value: float = 1_000_000.0,
) -> Dict[str, object]:
    """Reprice the book under one scenario.

    Returns the portfolio return, the P&L in currency, and each position's
    contribution.
    """
    w = np.asarray(weights, dtype=float)
    b = np.asarray(betas, dtype=float)
    if not (len(tickers) == w.size == b.size):
        raise ValueError("tickers, weights and betas must be the same length")

    shocks = np.array([scenario.shock_for(t, float(bi)) for t, bi in zip(tickers, b)])
    contributions = w * shocks
    total = float(contributions.sum())
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "portfolio_return": total,
        "pnl": total * value,
        "asset_shocks": {t: float(s) for t, s in zip(tickers, shocks)},
        "contributions": {t: float(c) for t, c in zip(tickers, contributions)},
    }


def run_scenarios(
    scenarios: Sequence[Scenario],
    tickers: Sequence[str],
    weights: np.ndarray,
    betas: np.ndarray,
    value: float = 1_000_000.0,
) -> List[Dict[str, object]]:
    """Run every scenario, worst outcome first."""
    results = [apply_scenario(s, tickers, weights, betas, value) for s in scenarios]
    return sorted(results, key=lambda r: r["portfolio_return"])


def worst_windows(
    asset_returns: np.ndarray,
    weights: np.ndarray,
    window: int = 10,
    top: int = 3,
    dates: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    """The ``top`` worst realised ``window``-day stretches in the sample."""
    arr = _as_2d(asset_returns)
    series = portfolio_returns(arr, np.asarray(weights, dtype=float))
    if window < 1:
        raise ValueError("window must be at least 1 day")
    if series.size < window:
        raise ValueError(f"need at least {window} observations for a {window}-day window")

    growth = np.cumprod(1.0 + series)
    padded = np.concatenate(([1.0], growth))
    rolling = padded[window:] / padded[:-window] - 1.0

    order = np.argsort(rolling)[: max(top, 0)]
    out: List[Dict[str, object]] = []
    for start in order:
        start = int(start)
        end = start + window - 1
        entry: Dict[str, object] = {
            "start_index": start,
            "end_index": end,
            "return": float(rolling[start]),
        }
        if dates is not None:
            # ``dates`` indexes prices (T+1); returns start at dates[1].
            offset = 1 if len(dates) == series.size + 1 else 0
            entry["start_date"] = dates[start + offset]
            entry["end_date"] = dates[min(end + offset, len(dates) - 1)]
        out.append(entry)
    return out


def reverse_stress(
    tickers: Sequence[str],
    weights: np.ndarray,
    betas: np.ndarray,
    target_loss: float,
) -> Tuple[float, bool]:
    """The market move that would produce ``target_loss`` (a positive fraction).

    Returns ``(market_shock, feasible)``. Under the pure beta mapping the book's
    P&L is linear in the market factor, so this inverts exactly. ``feasible`` is
    False for a book with zero net beta, which no market move alone can hurt.
    """
    if target_loss <= 0:
        raise ValueError("target_loss must be a positive fraction, e.g. 0.10")
    w = np.asarray(weights, dtype=float)
    b = np.asarray(betas, dtype=float)
    if not (len(tickers) == w.size == b.size):
        raise ValueError("tickers, weights and betas must be the same length")
    net_beta = float(w @ b)
    if abs(net_beta) < 1e-9:
        return 0.0, False
    return -target_loss / net_beta, True
