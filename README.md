# portfolio-risk-lab

A portfolio **Value-at-Risk and stress-testing engine** in pure Python + NumPy.

Most VaR calculators stop at one number from one model. This one computes the
same tail four different ways and shows you where they disagree — which is the
part that actually matters, because the Gaussian model that most spreadsheets
use quietly understates the tail exactly when you need it not to.

It also answers the questions a risk report should answer: *which position is
actually driving my risk?* (Euler VaR decomposition), *what happens in a
selloff?* (beta-mapped scenarios), *what was the worst stretch I actually
lived through?* (historical replay), and *how bad a market would it take to
lose 10%?* (reverse stress test).

No paid or key-gated data. Runs offline out of the box.

---

## What it computes

**Four VaR estimators**, each with its matching Conditional VaR (expected
shortfall):

| Method | How it works | When it's right |
|---|---|---|
| Historical | Empirical quantile of realised returns; overlapping windows for multi-day horizons | Makes no distributional assumption, but can't see beyond the worst day in the sample |
| Parametric | Gaussian variance-covariance, `μ + σz` | Fast and analytic; systematically too optimistic in the far tail |
| Cornish–Fisher | Gaussian quantile corrected for skew and excess kurtosis | Cheap fix that tracks the empirical tail closely |
| Monte Carlo | 50k paths from the sample covariance with Student-t innovations | Handles multi-day compounding and fat tails together |

**Risk attribution** — an Euler decomposition of Gaussian VaR into marginal VaR
(`∂VaR/∂wᵢ`) and component VaR (`wᵢ · marginal`), which sums *exactly* to
portfolio VaR. Hedges and shorts correctly show up with negative risk shares.

**Stress testing** — forward-looking scenarios that reprice every position
through its estimated beta plus per-ticker overrides, so a high-beta book gets
hurt more than a defensive one by the same market shock. Plus a backward-looking
worst-N-day-window replay that assumes nothing at all, and a reverse stress test
that inverts the beta mapping to find the market move implying a target loss.

**Performance stats** — annualised return and vol, Sharpe, Sortino, skew,
excess kurtosis, max drawdown, diversification ratio, benchmark beta, and the
full correlation matrix.

---

## Install and run

Requires Python 3.9+ and NumPy. No other runtime dependency.

```bash
git clone https://github.com/buildandromeda/portfolio-risk-lab.git
cd portfolio-risk-lab
pip install numpy
python -m portfolio_risk
```

Common invocations:

```bash
# 99% one-day VaR on the default balanced book
python -m portfolio_risk --confidence 0.99

# a concentrated two-name book, 10-day horizon
python -m portfolio_risk --weights NVDA=0.7,TLT=0.3 --horizon 10

# a long/short book from a file, as JSON for downstream tooling
python -m portfolio_risk --portfolio examples/portfolio.json --json

# your own price history, plus a custom scenario
python -m portfolio_risk --prices closes.csv --weights AAPL=0.6,XOM=-0.2,TLT=0.6 \
    --scenario "Chip cycle bust:-0.12:NVDA=-0.45"
```

Every flag: `python -m portfolio_risk --help`.

---

## Where the prices come from

Three options, none of which need an API key:

1. **Simulated (default).** A seeded one-factor market model: each asset follows
   `rᵢ = βᵢ·r_market + idiosyncratic`, where the market factor has Student-t
   innovations, GARCH-style volatility clustering, and a leverage effect that
   produces the negative skew real equity indices show. Fully deterministic for
   a given `--seed`, so every number below reproduces exactly.

2. **Your own CSV** via `--prices`: a wide file of closing prices,
   `date,AAPL,MSFT,...`, one row per day.

3. **Stooq**, which is free and requires no key or account. `parse_stooq_csv`
   reads their daily export directly:

   ```bash
   curl -o aapl.csv "https://stooq.com/q/d/l/?s=aapl.us&i=d"
   ```
   ```python
   from portfolio_risk import parse_stooq_csv
   from portfolio_risk.data import align

   history = align([
       parse_stooq_csv(open("aapl.csv").read(), "AAPL"),
       parse_stooq_csv(open("tlt.csv").read(), "TLT"),
   ])
   ```

The simulated numbers are illustrative, not forecasts, and the scenario shocks
are stress inputs rather than predictions.

---

## Sample output

`python -m portfolio_risk --confidence 0.99`

```
==============================================================================
PORTFOLIO RISK REPORT - balanced-growth
Book value $1,000,000
==============================================================================

POSITIONS
------------------------------------------------------------------------------
Ticker      Weight        Notional    Risk share    Marginal VaR
NVDA         14.0%        $140,000         30.5%           5.04%
AAPL         22.0%        $220,000         26.5%           2.78%
MSFT         20.0%        $200,000         21.1%           2.44%
JPM          12.0%        $120,000         12.7%           2.44%
XOM           8.0%         $80,000          6.1%           1.78%
PG           10.0%        $100,000          5.1%           1.18%
GLD           5.0%         $50,000         -0.3%          -0.15%
TLT           9.0%         $90,000         -1.6%          -0.41%
..............................................................................
TOTAL       100.0%      $1,000,000        100.0%
gross exposure 100.0%   net exposure 100.0%

RETURN & RISK PROFILE
------------------------------------------------------------------------------
Observations                     1260 days
Annualised return                   20.16%
Annualised volatility               15.80%
Sharpe ratio                          1.28
Sortino ratio                         1.17
Skewness                             -0.69
Excess kurtosis                      +2.02
Max drawdown                        17.14%
Diversification ratio                 1.54
Beta to benchmark                     0.88

VALUE AT RISK  (99% confidence, 1-day horizon)
------------------------------------------------------------------------------
Method                     VaR       VaR ($)      CVaR      CVaR ($)
Historical               2.76%       $27,562     3.49%       $34,927
Parametric (normal)      2.24%       $22,370     2.57%       $25,742
Cornish-Fisher           3.03%       $30,331     3.67%       $36,652
Monte Carlo (t)          2.41%       $24,135     3.07%       $30,746
..............................................................................
The normal model understates the realised tail by $5,191 (0.52% of the book).
Largest single contributor to VaR: NVDA (30.5% of total risk).
```

Two things worth reading off that block. NVDA is 14% of the book but **30.5% of
the risk** — the position sizing and the risk budget are not the same thing.
And the Gaussian model puts 99% VaR at $22,370 while the realised distribution
says $27,562: a **23% understatement** of the tail, entirely because the normal
distribution has no room for the −0.69 skew and +2.02 excess kurtosis printed
three lines above. At 95% confidence the same book shows a gap of $1,549 —
a 10% understatement rather than 23%. The models agree in the middle and
diverge in the tail, which is the entire argument for computing more than one.

The rest of the report:

```
SCENARIO STRESS TESTS
------------------------------------------------------------------------------
Scenario                Return             P&L   Description
Equity selloff         -17.40%       -$173,995   Broad risk-off: equities -20%, duration and gold bid
Growth unwind          -13.66%       -$136,557   Multiple compression concentrated in high-growth names
Rate shock              -7.98%        -$79,790   Yields spike; stocks and bonds fall together
Stagflation             -7.52%        -$75,157   Weak growth, sticky inflation, commodities lead
Melt-up                 13.09%        $130,946   Risk-on rally; the pain scenario for a short book
..............................................................................
Worst case 'Equity selloff' costs $173,995; biggest loser is AAPL (-4.79% of the book).

WORST REALISED 10-DAY WINDOWS
------------------------------------------------------------------------------
Rank           Start           End      Return             P&L
1         2021-08-20    2021-09-02      -9.24%        -$92,422
2         2021-08-23    2021-09-03      -9.21%        -$92,099
3         2023-09-20    2023-10-03      -8.69%        -$86,943

REVERSE STRESS TEST
------------------------------------------------------------------------------
A 10.00% loss requires a market move of -11.39% (under the estimated beta mapping).
```

Note the sanity check the report gives you for free: the worst 10-day stretch
the book actually lived through (−9.24%) is far worse than any single-day VaR
number, and the reverse stress test says a −11.4% market is enough to cost 10%
of the book. If your risk limit is a 1-day 99% VaR, you are not measuring the
thing that would actually hurt you.

---

## Use as a library

```python
import numpy as np
from portfolio_risk import generate_market, summarize, historical_var
from portfolio_risk.stress import DEFAULT_SCENARIOS, estimate_betas, run_scenarios

tickers = ["AAPL", "NVDA", "TLT"]
weights = np.array([0.5, 0.3, 0.2])

returns = generate_market(tickers, days=1260, seed=42).simple_returns()
summary = summarize(returns, tickers, weights, value=5_000_000, confidence=0.99)

print(f"99% 1-day VaR: ${summary.money(summary.hist_var):,.0f}")
print(f"Riskiest name: {summary.worst_offender()}")

betas = estimate_betas(returns)
for result in run_scenarios(DEFAULT_SCENARIOS, tickers, weights, betas, 5_000_000):
    print(f"{result['scenario']:<18} {result['pnl']:>14,.0f}")
```

`summary.as_dict()` gives the whole report as plain JSON-serialisable data.

---

## Sign conventions

**VaR and CVaR are reported as positive loss fractions.** A 1-day 95% VaR of
`0.0182` means "on the worst 5% of days we expect to lose *at least* 1.82% of
the book". CVaR is the average loss conditional on breaching VaR, so it is
never smaller than VaR.

Scenario shocks are total returns over the scenario: `-0.20` is "down 20%".
Weights are fractions of book value and may be negative for shorts; the
portfolio is assumed daily-rebalanced back to target weights.

---

## Tests

```bash
pip install pytest numpy
python -m pytest -q
```

88 tests, ~0.3s. They check the maths rather than just the plumbing:

- Parametric VaR reproduces the closed-form `−(μ + σz)`, and converges to the
  historical estimate on genuinely normal data (within 3%).
- Cornish–Fisher collapses to the Gaussian result on normal data and exceeds it
  on a deliberately left-skewed mixture.
- Monte Carlo in Gaussian mode agrees with parametric VaR within 5%; in
  Student-t mode it produces a strictly heavier 99% tail.
- Component VaR sums to portfolio VaR to 1e-9, and a short position against a
  correlated long shows a negative risk contribution.
- Reverse stress round-trips: feeding its output market shock back through
  `apply_scenario` reproduces the target loss exactly.
- The worst-window search recovers a deliberately planted crash at the right
  indices, and `estimate_betas` recovers planted betas of 1.5 and −0.5.
- The simulator is deterministic per seed, produces excess kurtosis above 1.0,
  and emits weekday-only dates.
- Every VaR function rejects confidences outside `[0.5, 1)` and horizons longer
  than the sample; the CLI exits 2 with a message rather than a traceback.

---

## Layout

```
portfolio_risk/
  data.py      Portfolio and PriceHistory types, market simulator, CSV/Stooq loaders
  metrics.py   return statistics, the four VaR estimators, Euler risk attribution
  stress.py    scenario definitions, beta estimation, worst-window and reverse stress
  report.py    plain-text report rendering, scenario spec parsing
  cli.py       argument handling and wiring
tests/         88 tests across data, metrics, stress and CLI
examples/      a sample long/short portfolio file
```

## Caveats

Component VaR uses the Gaussian Euler decomposition, so it inherits the normal
model's optimism about the tail even when the headline VaR does not — treat it
as a ranking of contributors, not a dollar guarantee. Scenario shocks use a
static beta mapping, which ignores the well-documented tendency of correlations
to converge toward 1 in a real crisis; the historical worst-window replay is
there partly as a counterweight to that. And nothing here is investment advice.

## License

MIT — see [LICENSE](LICENSE).
