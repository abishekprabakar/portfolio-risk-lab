"""Command-line interface: ``python -m portfolio_risk ...``"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

import numpy as np

from .data import ASSET_PROFILES, Portfolio, PriceHistory, generate_market, load_csv
from .metrics import summarize
from .report import render_report, scenario_from_spec
from .stress import DEFAULT_SCENARIOS, Scenario, estimate_betas, reverse_stress, run_scenarios, worst_windows

DEFAULT_WEIGHTS = {
    "AAPL": 0.22,
    "MSFT": 0.20,
    "NVDA": 0.14,
    "JPM": 0.12,
    "XOM": 0.08,
    "PG": 0.10,
    "TLT": 0.09,
    "GLD": 0.05,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portfolio-risk-lab",
        description=(
            "Value-at-Risk, risk attribution and scenario stress testing for a "
            "portfolio, using simulated or user-supplied price history."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m portfolio_risk\n"
            "  python -m portfolio_risk --weights NVDA=0.5,TLT=0.5 --confidence 0.99\n"
            "  python -m portfolio_risk --portfolio examples/portfolio.json --json\n"
            "  python -m portfolio_risk --prices closes.csv --horizon 10\n"
        ),
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--weights",
        help="inline book, e.g. 'AAPL=0.6,TLT=0.4' (shorts allowed: 'XOM=-0.2')",
    )
    source.add_argument("--portfolio", help="path to a JSON portfolio file")
    parser.add_argument("--prices", help="wide CSV of closing prices (date,TICKER,...)")
    parser.add_argument("--value", type=float, default=1_000_000.0, help="book value (default 1e6)")
    parser.add_argument(
        "--confidence", type=float, default=0.95, help="VaR confidence, 0.5-0.999 (default 0.95)"
    )
    parser.add_argument("--horizon", type=int, default=1, help="VaR horizon in days (default 1)")
    parser.add_argument("--days", type=int, default=1260, help="days of simulated history")
    parser.add_argument("--seed", type=int, default=20260811, help="simulation seed")
    parser.add_argument("--paths", type=int, default=50_000, help="Monte-Carlo paths")
    parser.add_argument("--window", type=int, default=10, help="worst-window length in days")
    parser.add_argument(
        "--target-loss",
        type=float,
        default=0.10,
        help="reverse stress target loss as a fraction (default 0.10)",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        metavar="SPEC",
        help="extra scenario 'Name:-0.15:NVDA=-0.30' (repeatable)",
    )
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="benchmark ticker for beta (default SPY; use 'none' to skip)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--normalize", action="store_true", help="rescale weights to sum to 1")
    return parser


def parse_weights(spec: str) -> dict:
    weights = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        ticker, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"bad weight {item!r}; expected TICKER=weight")
        weights[ticker.strip().upper()] = float(value)
    if not weights:
        raise ValueError("no weights parsed")
    return weights


def resolve_portfolio(args: argparse.Namespace) -> Portfolio:
    if args.portfolio:
        book = Portfolio.from_json(args.portfolio)
        book = Portfolio(book.tickers, book.weights, args.value if args.value != 1_000_000.0 else book.value, book.name)
    elif args.weights:
        book = Portfolio.from_mapping(parse_weights(args.weights), value=args.value, name="custom")
    else:
        book = Portfolio.from_mapping(DEFAULT_WEIGHTS, value=args.value, name="balanced-growth")
    return book.normalized() if args.normalize else book


def resolve_history(args: argparse.Namespace, tickers: List[str], benchmark: Optional[str]) -> PriceHistory:
    universe = list(tickers) + ([benchmark] if benchmark and benchmark not in tickers else [])
    if args.prices:
        history = load_csv(args.prices)
        return history.select([t for t in universe if t in history.tickers])
    return generate_market(universe, days=args.days, seed=args.seed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        book = resolve_portfolio(args)
        benchmark = None if args.benchmark.lower() == "none" else args.benchmark.upper()
        history = resolve_history(args, book.tickers, benchmark)
        asset_history = history.select(book.tickers)
        returns = asset_history.simple_returns()

        bench_series = None
        if benchmark and benchmark in history.tickers:
            bench_series = history.select([benchmark]).simple_returns()[:, 0]

        summary = summarize(
            returns,
            book.tickers,
            book.weights,
            value=book.value,
            confidence=args.confidence,
            horizon=args.horizon,
            paths=args.paths,
            seed=args.seed % (2**32 - 1),
            benchmark=bench_series,
        )

        betas = estimate_betas(returns, bench_series)
        scenarios: List[Scenario] = list(DEFAULT_SCENARIOS) + [
            scenario_from_spec(s) for s in args.scenario
        ]
        results = run_scenarios(scenarios, book.tickers, book.weights, betas, book.value)
        windows = worst_windows(
            returns, book.weights, window=args.window, top=3, dates=asset_history.dates
        )
        reverse = reverse_stress(book.tickers, book.weights, betas, args.target_loss)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = summary.as_dict()
        payload["betas"] = {t: float(b) for t, b in zip(book.tickers, betas)}
        payload["scenarios"] = results
        payload["worst_windows"] = windows
        payload["reverse_stress"] = {
            "target_loss": args.target_loss,
            "market_shock": reverse[0],
            "feasible": reverse[1],
        }
        print(json.dumps(payload, indent=2, default=float))
        return 0

    print(
        render_report(
            summary,
            results,
            windows,
            args.window,
            reverse,
            args.target_loss,
            title=book.name,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
