"""Price data: portfolio definition, loaders, and a synthetic market generator.

No paid or key-gated data sources are used. Three inputs are supported:

* ``generate_market`` - a seeded one-factor market simulator with fat-tailed
  innovations and volatility clustering. Deterministic for a given seed, so
  every number in the README is reproducible.
* ``load_csv`` - a wide CSV of ``date,TICKER,TICKER,...`` closing prices.
* ``parse_stooq_csv`` - parses the free, no-key Stooq daily CSV export
  (``https://stooq.com/q/d/l/?s=aapl.us&i=d``) for one symbol.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class Portfolio:
    """A long/short book expressed as portfolio weights."""

    tickers: List[str]
    weights: np.ndarray
    value: float = 1_000_000.0
    name: str = "portfolio"

    def __post_init__(self) -> None:
        if len(self.tickers) == 0:
            raise ValueError("portfolio must hold at least one position")
        if len(self.tickers) != len(self.weights):
            raise ValueError(
                f"{len(self.tickers)} tickers but {len(self.weights)} weights"
            )
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("duplicate tickers in portfolio")
        if self.value <= 0:
            raise ValueError("portfolio value must be positive")
        if not np.all(np.isfinite(self.weights)):
            raise ValueError("weights must be finite")

    @property
    def gross_exposure(self) -> float:
        return float(np.abs(self.weights).sum())

    @property
    def net_exposure(self) -> float:
        return float(self.weights.sum())

    def normalized(self) -> "Portfolio":
        """Rescale so weights sum to 1.0 (net exposure)."""
        total = self.weights.sum()
        if math.isclose(total, 0.0, abs_tol=1e-12):
            raise ValueError("cannot normalize a market-neutral weight vector")
        return Portfolio(
            tickers=list(self.tickers),
            weights=self.weights / total,
            value=self.value,
            name=self.name,
        )

    @classmethod
    def from_mapping(
        cls, weights: Mapping[str, float], value: float = 1_000_000.0, name: str = "portfolio"
    ) -> "Portfolio":
        tickers = list(weights)
        return cls(
            tickers=tickers,
            weights=np.array([float(weights[t]) for t in tickers], dtype=float),
            value=value,
            name=name,
        )

    @classmethod
    def from_json(cls, path: str) -> "Portfolio":
        with open(path, "r", encoding="utf-8") as handle:
            blob = json.load(handle)
        return cls.from_mapping(
            blob["weights"],
            value=float(blob.get("value", 1_000_000.0)),
            name=str(blob.get("name", "portfolio")),
        )

    def to_mapping(self) -> Dict[str, float]:
        return {t: float(w) for t, w in zip(self.tickers, self.weights)}


@dataclass(frozen=True)
class PriceHistory:
    """A rectangular block of closing prices: ``dates`` x ``tickers``."""

    dates: List[str]
    tickers: List[str]
    prices: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        if self.prices.ndim != 2:
            raise ValueError("prices must be a 2-D array")
        if self.prices.shape != (len(self.dates), len(self.tickers)):
            raise ValueError(
                f"prices shape {self.prices.shape} does not match "
                f"{len(self.dates)} dates x {len(self.tickers)} tickers"
            )
        if self.prices.shape[0] < 2:
            raise ValueError("need at least two observations to compute a return")
        if np.any(self.prices <= 0):
            raise ValueError("closing prices must be strictly positive")

    def simple_returns(self) -> np.ndarray:
        """Period-over-period simple returns, shape ``(T-1, N)``."""
        return self.prices[1:] / self.prices[:-1] - 1.0

    def log_returns(self) -> np.ndarray:
        return np.diff(np.log(self.prices), axis=0)

    def select(self, tickers: Sequence[str]) -> "PriceHistory":
        """Return a new history restricted (and reordered) to ``tickers``."""
        missing = [t for t in tickers if t not in self.tickers]
        if missing:
            raise KeyError(f"no price history for {', '.join(missing)}")
        idx = [self.tickers.index(t) for t in tickers]
        return PriceHistory(list(self.dates), list(tickers), self.prices[:, idx])


# --------------------------------------------------------------------------
# synthetic market
# --------------------------------------------------------------------------

#: Plausible annualised drift, idiosyncratic vol and market beta per ticker.
#: Used only by the simulator - nothing here is a quote or a forecast.
ASSET_PROFILES: Dict[str, Dict[str, float]] = {
    "AAPL": {"drift": 0.11, "idio_vol": 0.18, "beta": 1.05},
    "MSFT": {"drift": 0.12, "idio_vol": 0.16, "beta": 0.98},
    "NVDA": {"drift": 0.20, "idio_vol": 0.38, "beta": 1.65},
    "JPM": {"drift": 0.08, "idio_vol": 0.17, "beta": 1.12},
    "XOM": {"drift": 0.06, "idio_vol": 0.21, "beta": 0.72},
    "PG": {"drift": 0.05, "idio_vol": 0.11, "beta": 0.52},
    "KO": {"drift": 0.05, "idio_vol": 0.10, "beta": 0.48},
    "TLT": {"drift": 0.02, "idio_vol": 0.13, "beta": -0.28},
    "GLD": {"drift": 0.04, "idio_vol": 0.14, "beta": -0.05},
    "SPY": {"drift": 0.08, "idio_vol": 0.02, "beta": 1.00},
}

DEFAULT_MARKET_VOL = 0.16
DEFAULT_TAIL_DF = 4.5
#: Strength of the leverage effect (negative skew) in the market factor.
LEVERAGE_SKEW = 0.12


def generate_market(
    tickers: Iterable[str],
    days: int = 1260,
    seed: int = 20260811,
    market_vol: float = DEFAULT_MARKET_VOL,
    tail_df: float = DEFAULT_TAIL_DF,
    start_price: float = 100.0,
) -> PriceHistory:
    """Simulate correlated daily closes from a one-factor model.

    Each asset follows ``r_i = beta_i * r_mkt + idio_i``. The market factor uses
    Student-t innovations scaled to unit variance plus a GARCH-style volatility
    state, which reproduces the fat tails and vol clustering that make naive
    Gaussian VaR understate risk - the whole point of the comparison this
    package prints.
    """
    tickers = list(tickers)
    if not tickers:
        raise ValueError("need at least one ticker")
    if days < 2:
        raise ValueError("need at least two days of history")
    if tail_df <= 2:
        raise ValueError("tail_df must exceed 2 for a finite variance")

    rng = np.random.default_rng(seed)
    unknown = [t for t in tickers if t not in ASSET_PROFILES]
    profiles = []
    for t in tickers:
        if t in ASSET_PROFILES:
            profiles.append(ASSET_PROFILES[t])
        else:
            # Deterministic pseudo-profile so unknown tickers stay reproducible.
            h = abs(hash((t, "profile"))) % 1000 / 1000.0
            profiles.append(
                {"drift": 0.02 + 0.12 * h, "idio_vol": 0.12 + 0.25 * h, "beta": 0.4 + 1.2 * h}
            )
    del unknown

    betas = np.array([p["beta"] for p in profiles])
    idio_vol = np.array([p["idio_vol"] for p in profiles]) / math.sqrt(TRADING_DAYS)
    drift = np.array([p["drift"] for p in profiles]) / TRADING_DAYS

    t_scale = math.sqrt((tail_df - 2.0) / tail_df)
    daily_mkt_vol = market_vol / math.sqrt(TRADING_DAYS)

    # Volatility clustering: an AR(1) process on log-variance.
    shocks = rng.standard_normal(days)
    log_var = np.zeros(days)
    for i in range(1, days):
        log_var[i] = 0.94 * log_var[i - 1] + 0.16 * shocks[i]
    vol_state = np.exp(0.5 * (log_var - log_var.var() / 2.0))

    raw = rng.standard_t(tail_df, size=days) * t_scale
    # Leverage effect: equity index returns are negatively skewed, so subtract a
    # centred quadratic term. This leaves the mean at zero and the variance
    # almost unchanged while pulling the left tail out.
    raw = raw - LEVERAGE_SKEW * (raw**2 - raw.var())
    raw /= raw.std()
    mkt = raw * daily_mkt_vol * vol_state
    idio = rng.standard_t(tail_df + 3.0, size=(days, len(tickers)))
    idio *= math.sqrt((tail_df + 3.0 - 2.0) / (tail_df + 3.0)) * idio_vol

    returns = drift + mkt[:, None] * betas[None, :] + idio
    returns = np.clip(returns, -0.60, 0.60)

    prices = np.empty((days + 1, len(tickers)))
    prices[0] = start_price
    prices[1:] = start_price * np.cumprod(1.0 + returns, axis=0)

    dates = _business_days(days + 1)
    return PriceHistory(dates, tickers, prices)


def _business_days(n: int, start_year: int = 2021) -> List[str]:
    """``n`` consecutive weekday date strings, oldest first."""
    day = np.datetime64(f"{start_year}-01-04")  # a Monday
    out: List[str] = []
    while len(out) < n:
        # 1970-01-01 (day 0 of the epoch) was a Thursday, i.e. index 3.
        weekday = (int(day.astype("datetime64[D]").astype(int)) + 3) % 7  # 0 = Monday
        if weekday < 5:
            out.append(str(day))
        day = day + np.timedelta64(1, "D")
    return out


# --------------------------------------------------------------------------
# file loaders
# --------------------------------------------------------------------------


def load_csv(path: str) -> PriceHistory:
    """Load a wide price CSV: header ``date,AAPL,MSFT,...``, oldest row first."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return _read_wide_csv(handle.read())


def _read_wide_csv(text: str) -> PriceHistory:
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if len(rows) < 3:
        raise ValueError("CSV needs a header and at least two price rows")
    header = [c.strip() for c in rows[0]]
    tickers = [c.upper() for c in header[1:]]
    if not tickers:
        raise ValueError("CSV has no ticker columns")

    dates: List[str] = []
    values: List[List[float]] = []
    for row in rows[1:]:
        if len(row) != len(header):
            raise ValueError(f"row {row[0]!r} has {len(row)} fields, expected {len(header)}")
        dates.append(row[0].strip())
        values.append([float(cell) for cell in row[1:]])

    prices = np.array(values, dtype=float)
    if dates != sorted(dates):
        order = np.argsort(np.array(dates))
        dates = [dates[i] for i in order]
        prices = prices[order]
    return PriceHistory(dates, tickers, prices)


def parse_stooq_csv(text: str, ticker: str) -> PriceHistory:
    """Parse Stooq's free daily export (``Date,Open,High,Low,Close,Volume``).

    Stooq requires no API key and no account. Fetch with, for example::

        curl -o aapl.csv "https://stooq.com/q/d/l/?s=aapl.us&i=d"
    """
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("empty Stooq response")
    fields = {name.strip().lower(): name for name in reader.fieldnames}
    if "date" not in fields or "close" not in fields:
        raise ValueError(f"unexpected Stooq columns: {reader.fieldnames}")

    dates: List[str] = []
    closes: List[float] = []
    for row in reader:
        raw_close = (row[fields["close"]] or "").strip()
        raw_date = (row[fields["date"]] or "").strip()
        if not raw_close or not raw_date or raw_close.upper() == "N/A":
            continue
        dates.append(raw_date)
        closes.append(float(raw_close))

    if len(dates) < 2:
        raise ValueError("Stooq response contained fewer than two usable closes")
    prices = np.array(closes, dtype=float).reshape(-1, 1)
    if dates != sorted(dates):
        order = np.argsort(np.array(dates))
        dates = [dates[i] for i in order]
        prices = prices[order]
    return PriceHistory(dates, [ticker.upper()], prices)


def align(histories: Sequence[PriceHistory]) -> PriceHistory:
    """Inner-join several single- or multi-name histories on their dates."""
    if not histories:
        raise ValueError("nothing to align")
    common = set(histories[0].dates)
    for hist in histories[1:]:
        common &= set(hist.dates)
    dates = sorted(common)
    if len(dates) < 2:
        raise ValueError("histories overlap on fewer than two dates")

    columns: List[np.ndarray] = []
    tickers: List[str] = []
    for hist in histories:
        index = {d: i for i, d in enumerate(hist.dates)}
        rows = [index[d] for d in dates]
        columns.append(hist.prices[rows])
        tickers.extend(hist.tickers)
    return PriceHistory(dates, tickers, np.hstack(columns))
