"""Plain-text rendering of a risk report (no dependencies beyond numpy)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .metrics import RiskSummary
from .stress import Scenario

WIDTH = 78


def _rule(char: str = "-") -> str:
    return char * WIDTH


def _header(title: str) -> str:
    return f"\n{title}\n{_rule()}"


def _pct(x: float, places: int = 2) -> str:
    return f"{x * 100:.{places}f}%"


def _money(x: float) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.0f}"


def render_positions(summary: RiskSummary) -> str:
    lines = [_header("POSITIONS")]
    lines.append(f"{'Ticker':<8}{'Weight':>10}{'Notional':>16}{'Risk share':>14}{'Marginal VaR':>16}")
    order = np.argsort(-summary.component["component"])
    for i in order:
        lines.append(
            f"{summary.tickers[i]:<8}"
            f"{_pct(summary.weights[i], 1):>10}"
            f"{_money(summary.weights[i] * summary.value):>16}"
            f"{_pct(summary.component['percent'][i], 1):>14}"
            f"{_pct(summary.component['marginal'][i], 2):>16}"
        )
    gross = float(np.abs(summary.weights).sum())
    net = float(summary.weights.sum())
    lines.append(_rule("."))
    lines.append(
        f"{'TOTAL':<8}{_pct(net, 1):>10}{_money(net * summary.value):>16}"
        f"{'100.0%':>14}{'':>16}"
    )
    lines.append(f"gross exposure {_pct(gross, 1)}   net exposure {_pct(net, 1)}")
    return "\n".join(lines)


def render_performance(summary: RiskSummary) -> str:
    lines = [_header("RETURN & RISK PROFILE")]
    rows = [
        ("Observations", f"{summary.observations} days"),
        ("Annualised return", _pct(summary.ann_return)),
        ("Annualised volatility", _pct(summary.ann_vol)),
        ("Sharpe ratio", f"{summary.sharpe:.2f}"),
        ("Sortino ratio", f"{summary.sortino:.2f}"),
        ("Skewness", f"{summary.skew:+.2f}"),
        ("Excess kurtosis", f"{summary.kurtosis:+.2f}"),
        ("Max drawdown", _pct(summary.max_drawdown)),
        ("Diversification ratio", f"{summary.diversification:.2f}"),
    ]
    if summary.benchmark_beta is not None:
        rows.append(("Beta to benchmark", f"{summary.benchmark_beta:.2f}"))
    for label, value in rows:
        lines.append(f"{label:<26}{value:>16}")
    return "\n".join(lines)


def render_var(summary: RiskSummary) -> str:
    conf = _pct(summary.confidence, 0)
    lines = [_header(f"VALUE AT RISK  ({conf} confidence, {summary.horizon}-day horizon)")]
    lines.append(f"{'Method':<20}{'VaR':>10}{'VaR ($)':>14}{'CVaR':>10}{'CVaR ($)':>14}")
    methods = [
        ("Historical", summary.hist_var, summary.hist_cvar),
        ("Parametric (normal)", summary.param_var, summary.param_cvar),
        ("Cornish-Fisher", summary.cf_var, summary.cf_cvar),
        ("Monte Carlo (t)", summary.mc_var, summary.mc_cvar),
    ]
    for label, var, cvar in methods:
        lines.append(
            f"{label:<20}{_pct(var):>10}{_money(summary.money(var)):>14}"
            f"{_pct(cvar):>10}{_money(summary.money(cvar)):>14}"
        )
    gap = summary.hist_var - summary.param_var
    verdict = (
        "understates" if gap > 0 else "overstates" if gap < 0 else "matches"
    )
    lines.append(_rule("."))
    lines.append(
        f"The normal model {verdict} the realised tail by "
        f"{_money(abs(summary.money(gap)))} ({_pct(abs(gap))} of the book)."
    )
    lines.append(
        f"Largest single contributor to VaR: {summary.worst_offender()} "
        f"({_pct(float(np.max(summary.component['percent'])), 1)} of total risk)."
    )
    return "\n".join(lines)


def render_correlation(summary: RiskSummary) -> str:
    lines = [_header("CORRELATION MATRIX (daily returns)")]
    header = " " * 8 + "".join(f"{t:>8}" for t in summary.tickers)
    lines.append(header)
    for i, ticker in enumerate(summary.tickers):
        row = "".join(f"{summary.correlation[i, j]:>8.2f}" for j in range(len(summary.tickers)))
        lines.append(f"{ticker:<8}{row}")
    return "\n".join(lines)


def render_scenarios(results: Sequence[Dict[str, object]], value: float) -> str:
    lines = [_header("SCENARIO STRESS TESTS")]
    lines.append(f"{'Scenario':<20}{'Return':>10}{'P&L':>16}   {'Description'}")
    for res in results:
        lines.append(
            f"{str(res['scenario']):<20}"
            f"{_pct(float(res['portfolio_return'])):>10}"
            f"{_money(float(res['pnl'])):>16}   "
            f"{res['description']}"
        )
    worst = results[0]
    contributions = dict(worst["contributions"])  # type: ignore[arg-type]
    driver = min(contributions, key=lambda k: contributions[k])
    lines.append(_rule("."))
    lines.append(
        f"Worst case '{worst['scenario']}' costs {_money(abs(float(worst['pnl'])))}; "
        f"biggest loser is {driver} ({_pct(contributions[driver])} of the book)."
    )
    return "\n".join(lines)


def render_worst_windows(windows: Sequence[Dict[str, object]], window: int, value: float) -> str:
    lines = [_header(f"WORST REALISED {window}-DAY WINDOWS")]
    lines.append(f"{'Rank':<6}{'Start':>14}{'End':>14}{'Return':>12}{'P&L':>16}")
    for rank, win in enumerate(windows, start=1):
        start = str(win.get("start_date", win["start_index"]))
        end = str(win.get("end_date", win["end_index"]))
        ret = float(win["return"])
        lines.append(f"{rank:<6}{start:>14}{end:>14}{_pct(ret):>12}{_money(ret * value):>16}")
    return "\n".join(lines)


def render_reverse_stress(shock: float, feasible: bool, target: float) -> str:
    lines = [_header("REVERSE STRESS TEST")]
    if not feasible:
        lines.append(
            f"The book has ~zero net beta, so no broad market move alone produces a "
            f"{_pct(target)} loss. Single-name or correlation shocks would be needed."
        )
    else:
        lines.append(
            f"A {_pct(target)} loss requires a market move of {_pct(shock)} "
            f"(under the estimated beta mapping)."
        )
    return "\n".join(lines)


def render_report(
    summary: RiskSummary,
    scenarios: Sequence[Dict[str, object]],
    windows: Sequence[Dict[str, object]],
    window: int,
    reverse: Sequence[object],
    target_loss: float,
    title: str = "portfolio",
) -> str:
    blocks: List[str] = [
        _rule("="),
        f"PORTFOLIO RISK REPORT - {title}",
        f"Book value {_money(summary.value)}",
        _rule("="),
        render_positions(summary),
        render_performance(summary),
        render_var(summary),
        render_correlation(summary),
        render_scenarios(scenarios, summary.value),
        render_worst_windows(windows, window, summary.value),
        render_reverse_stress(float(reverse[0]), bool(reverse[1]), target_loss),
        "",
    ]
    return "\n".join(blocks)


def scenario_from_spec(spec: str) -> Scenario:
    """Parse ``"Name:-0.15:NVDA=-0.30,TLT=0.05"`` into a :class:`Scenario`."""
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"bad scenario spec {spec!r}; expected 'Name:market_shock[:overrides]'")
    name, shock = parts[0].strip(), float(parts[1])
    overrides: Dict[str, float] = {}
    if len(parts) > 2 and parts[2].strip():
        for item in parts[2].split(","):
            ticker, _, val = item.partition("=")
            if not val:
                raise ValueError(f"bad override {item!r}; expected TICKER=shock")
            overrides[ticker.strip().upper()] = float(val)
    return Scenario(name=name, market_shock=shock, overrides=overrides, description="custom")
