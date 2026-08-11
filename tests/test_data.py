import json
import math

import numpy as np
import pytest

from portfolio_risk.data import (
    Portfolio,
    PriceHistory,
    align,
    generate_market,
    load_csv,
    parse_stooq_csv,
)


def test_portfolio_from_mapping_and_exposures():
    book = Portfolio.from_mapping({"AAPL": 0.7, "XOM": -0.2, "TLT": 0.5})
    assert book.tickers == ["AAPL", "XOM", "TLT"]
    assert book.net_exposure == pytest.approx(1.0)
    assert book.gross_exposure == pytest.approx(1.4)


def test_portfolio_rejects_bad_input():
    with pytest.raises(ValueError):
        Portfolio(["AAPL"], np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        Portfolio(["AAPL", "AAPL"], np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        Portfolio([], np.array([]))
    with pytest.raises(ValueError):
        Portfolio(["AAPL"], np.array([1.0]), value=-5.0)


def test_normalize_scales_to_unit_net_exposure():
    book = Portfolio.from_mapping({"AAPL": 2.0, "TLT": 2.0}).normalized()
    assert book.weights.sum() == pytest.approx(1.0)
    # Market-neutral books cannot be normalised.
    with pytest.raises(ValueError):
        Portfolio.from_mapping({"AAPL": 1.0, "TLT": -1.0}).normalized()


def test_portfolio_json_roundtrip(tmp_path):
    path = tmp_path / "book.json"
    path.write_text(json.dumps({"name": "b", "value": 500.0, "weights": {"AAPL": 1.0}}))
    book = Portfolio.from_json(str(path))
    assert book.value == 500.0
    assert book.to_mapping() == {"AAPL": 1.0}


def test_generate_market_is_deterministic_and_well_formed():
    a = generate_market(["AAPL", "TLT"], days=300, seed=42)
    b = generate_market(["AAPL", "TLT"], days=300, seed=42)
    assert np.allclose(a.prices, b.prices)
    assert a.prices.shape == (301, 2)
    assert len(a.dates) == 301
    assert np.all(a.prices > 0)
    # Different seeds give different paths.
    c = generate_market(["AAPL", "TLT"], days=300, seed=43)
    assert not np.allclose(a.prices, c.prices)


def test_generate_market_dates_are_weekdays_and_sorted():
    hist = generate_market(["AAPL"], days=40, seed=1)
    assert hist.dates == sorted(hist.dates)
    for date in hist.dates:
        # Epoch day 0 (1970-01-01) was a Thursday, so Saturday/Sunday are the
        # epoch-day remainders 2 and 3.
        assert np.datetime64(date).astype("datetime64[D]").astype(int) % 7 not in (2, 3)


def test_generate_market_respects_beta_ordering():
    hist = generate_market(["NVDA", "PG"], days=4000, seed=11)
    rets = hist.simple_returns()
    # NVDA is specified as much higher beta and idiosyncratic vol than PG.
    assert rets[:, 0].std() > rets[:, 1].std()


def test_generate_market_produces_fat_tails():
    hist = generate_market(["SPY"], days=5000, seed=3)
    r = hist.simple_returns()[:, 0]
    z = (r - r.mean()) / r.std()
    assert np.mean(z**4) - 3.0 > 1.0  # excess kurtosis well above normal


def test_generate_market_validates_arguments():
    with pytest.raises(ValueError):
        generate_market([], days=10)
    with pytest.raises(ValueError):
        generate_market(["AAPL"], days=1)
    with pytest.raises(ValueError):
        generate_market(["AAPL"], days=10, tail_df=1.5)


def test_unknown_tickers_get_stable_profiles():
    a = generate_market(["ZZZZ"], days=50, seed=5)
    b = generate_market(["ZZZZ"], days=50, seed=5)
    assert np.allclose(a.prices, b.prices)


def test_simple_and_log_returns_agree_for_small_moves():
    hist = generate_market(["PG"], days=200, seed=9)
    simple = hist.simple_returns()
    log = hist.log_returns()
    assert np.allclose(np.log1p(simple), log)


def test_price_history_validation():
    with pytest.raises(ValueError):
        PriceHistory(["a", "b"], ["X"], np.array([[1.0]]))
    with pytest.raises(ValueError):
        PriceHistory(["a"], ["X"], np.array([[1.0]]))
    with pytest.raises(ValueError):
        PriceHistory(["a", "b"], ["X"], np.array([[1.0], [-2.0]]))


def test_select_reorders_and_reports_missing():
    hist = generate_market(["AAPL", "TLT", "GLD"], days=50, seed=2)
    picked = hist.select(["GLD", "AAPL"])
    assert picked.tickers == ["GLD", "AAPL"]
    assert np.allclose(picked.prices[:, 0], hist.prices[:, 2])
    with pytest.raises(KeyError):
        hist.select(["NOPE"])


def test_load_csv_sorts_and_parses(tmp_path):
    path = tmp_path / "closes.csv"
    path.write_text("date,aapl,tlt\n2024-01-03,102,99\n2024-01-02,100,98\n2024-01-04,101,97\n")
    hist = load_csv(str(path))
    assert hist.tickers == ["AAPL", "TLT"]
    assert hist.dates == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert hist.prices[0, 0] == 100.0
    assert hist.prices[-1, 1] == 97.0


def test_load_csv_rejects_ragged_rows(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,aapl\n2024-01-02,100\n2024-01-03,101,999\n")
    with pytest.raises(ValueError):
        load_csv(str(path))


STOOQ_SAMPLE = """Date,Open,High,Low,Close,Volume
2024-01-02,187.15,188.44,183.89,185.64,82488700
2024-01-03,184.22,185.88,183.43,184.25,58414500
2024-01-04,182.15,183.09,180.88,181.91,71983600
2024-01-05,181.99,182.76,180.17,181.18,62303300
"""


def test_parse_stooq_csv():
    hist = parse_stooq_csv(STOOQ_SAMPLE, "aapl")
    assert hist.tickers == ["AAPL"]
    assert hist.dates[0] == "2024-01-02"
    assert hist.prices[0, 0] == pytest.approx(185.64)
    assert hist.prices.shape == (4, 1)
    rets = hist.simple_returns()
    assert rets[0, 0] == pytest.approx(184.25 / 185.64 - 1)


def test_parse_stooq_skips_blank_rows():
    text = STOOQ_SAMPLE + "2024-01-08,,,,,\n"
    hist = parse_stooq_csv(text, "AAPL")
    assert hist.prices.shape == (4, 1)


def test_parse_stooq_rejects_garbage():
    with pytest.raises(ValueError):
        parse_stooq_csv("Symbol,Nope\nAAPL,1\n", "AAPL")
    with pytest.raises(ValueError):
        parse_stooq_csv("Date,Close\n2024-01-02,100\n", "AAPL")


def test_align_inner_joins_on_dates():
    a = parse_stooq_csv(STOOQ_SAMPLE, "AAPL")
    b_text = """Date,Close
2024-01-03,99.0
2024-01-04,98.5
2024-01-05,97.0
2024-01-06,96.0
"""
    b = parse_stooq_csv(b_text, "TLT")
    joined = align([a, b])
    assert joined.tickers == ["AAPL", "TLT"]
    assert joined.dates == ["2024-01-03", "2024-01-04", "2024-01-05"]
    assert joined.prices.shape == (3, 2)
    assert joined.prices[0, 1] == pytest.approx(99.0)


def test_align_requires_overlap():
    a = parse_stooq_csv(STOOQ_SAMPLE, "AAPL")
    b = parse_stooq_csv("Date,Close\n2030-01-02,1\n2030-01-03,2\n", "TLT")
    with pytest.raises(ValueError):
        align([a, b])
    with pytest.raises(ValueError):
        align([])


def test_prices_compound_from_returns_consistently():
    hist = generate_market(["AAPL"], days=100, seed=17)
    r = hist.simple_returns()[:, 0]
    assert hist.prices[-1, 0] == pytest.approx(hist.prices[0, 0] * math.prod(1 + r), rel=1e-9)
