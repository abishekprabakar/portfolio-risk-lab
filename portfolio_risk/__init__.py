"""portfolio-risk-lab: a portfolio Value-at-Risk and stress-testing engine.

The package is organised in four layers:

``data``     price history (synthetic market generator, CSV / Stooq loaders)
``metrics``  return statistics, VaR / CVaR estimators, risk attribution
``stress``   deterministic scenario shocks and historical worst-window replay
``report``   plain-text rendering of a full risk report
"""

from .data import (
    Portfolio,
    PriceHistory,
    generate_market,
    load_csv,
    parse_stooq_csv,
)
from .metrics import (
    RiskSummary,
    component_var,
    cornish_fisher_var,
    correlation_matrix,
    covariance_matrix,
    historical_var,
    max_drawdown,
    monte_carlo_var,
    parametric_var,
    portfolio_returns,
    summarize,
)
from .stress import Scenario, DEFAULT_SCENARIOS, apply_scenario, worst_windows

__version__ = "0.1.0"

__all__ = [
    "Portfolio",
    "PriceHistory",
    "generate_market",
    "load_csv",
    "parse_stooq_csv",
    "RiskSummary",
    "component_var",
    "cornish_fisher_var",
    "correlation_matrix",
    "covariance_matrix",
    "historical_var",
    "max_drawdown",
    "monte_carlo_var",
    "parametric_var",
    "portfolio_returns",
    "summarize",
    "Scenario",
    "DEFAULT_SCENARIOS",
    "apply_scenario",
    "worst_windows",
    "__version__",
]
