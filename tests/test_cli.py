import json

import pytest

from portfolio_risk.cli import build_parser, main, parse_weights


def test_parse_weights_handles_shorts_and_spaces():
    assert parse_weights(" AAPL=0.6 , xom=-0.2 ") == {"AAPL": 0.6, "XOM": -0.2}


def test_parse_weights_rejects_bad_input():
    for bad in ("AAPL", "", "AAPL=abc"):
        with pytest.raises(ValueError):
            parse_weights(bad)


def test_default_run_prints_every_section(capsys):
    assert main(["--days", "400", "--paths", "5000"]) == 0
    out = capsys.readouterr().out
    for heading in (
        "PORTFOLIO RISK REPORT",
        "POSITIONS",
        "RETURN & RISK PROFILE",
        "VALUE AT RISK",
        "CORRELATION MATRIX",
        "SCENARIO STRESS TESTS",
        "WORST REALISED",
        "REVERSE STRESS TEST",
    ):
        assert heading in out


def test_json_output_is_parseable_and_complete(capsys):
    assert main(["--days", "400", "--paths", "5000", "--json"]) == 0
    blob = json.loads(capsys.readouterr().out)
    assert set(blob) >= {
        "portfolio",
        "value",
        "var",
        "contribution",
        "betas",
        "scenarios",
        "worst_windows",
        "reverse_stress",
    }
    assert blob["var"]["historical"]["cvar"] >= blob["var"]["historical"]["var"]
    assert len(blob["scenarios"]) == 5
    assert len(blob["worst_windows"]) == 3


def test_inline_weights_and_custom_scenario(capsys):
    code = main(
        [
            "--weights",
            "NVDA=0.6,TLT=0.4",
            "--days",
            "400",
            "--paths",
            "5000",
            "--scenario",
            "Meltdown:-0.30:NVDA=-0.55",
            "--json",
        ]
    )
    assert code == 0
    blob = json.loads(capsys.readouterr().out)
    assert set(blob["portfolio"]) == {"NVDA", "TLT"}
    assert any(s["scenario"] == "Meltdown" for s in blob["scenarios"])
    meltdown = next(s for s in blob["scenarios"] if s["scenario"] == "Meltdown")
    assert meltdown["asset_shocks"]["NVDA"] == pytest.approx(-0.55)


def test_portfolio_file_is_loaded(tmp_path, capsys):
    path = tmp_path / "book.json"
    path.write_text(json.dumps({"name": "test", "value": 250_000, "weights": {"AAPL": 1.0}}))
    assert main(["--portfolio", str(path), "--days", "400", "--paths", "5000", "--json"]) == 0
    blob = json.loads(capsys.readouterr().out)
    assert blob["value"] == 250_000
    assert blob["portfolio"] == {"AAPL": 1.0}


def test_prices_csv_is_used(tmp_path, capsys):
    rows = ["date,AAPL,TLT"]
    price_a, price_b = 100.0, 50.0
    for i in range(120):
        price_a *= 1.001 if i % 3 else 0.985
        price_b *= 1.0005 if i % 4 else 0.995
        rows.append(f"2024-{1 + i // 30:02d}-{1 + i % 30:02d},{price_a:.4f},{price_b:.4f}")
    path = tmp_path / "closes.csv"
    path.write_text("\n".join(rows) + "\n")

    code = main(
        [
            "--prices",
            str(path),
            "--weights",
            "AAPL=0.5,TLT=0.5",
            "--benchmark",
            "none",
            "--paths",
            "5000",
            "--json",
        ]
    )
    assert code == 0
    blob = json.loads(capsys.readouterr().out)
    assert blob["observations"] == 119
    assert blob["performance"]["benchmark_beta"] is None


def test_normalize_flag_rescales_weights(capsys):
    assert main(["--weights", "AAPL=2,TLT=2", "--normalize", "--days", "400", "--paths", "5000", "--json"]) == 0
    blob = json.loads(capsys.readouterr().out)
    assert sum(blob["portfolio"].values()) == pytest.approx(1.0)


def test_confidence_and_horizon_flow_through(capsys):
    assert main(["--confidence", "0.99", "--horizon", "10", "--days", "600", "--paths", "5000", "--json"]) == 0
    blob = json.loads(capsys.readouterr().out)
    assert blob["confidence"] == 0.99
    assert blob["horizon_days"] == 10


def test_bad_arguments_exit_with_code_two(capsys):
    assert main(["--weights", "AAPL", "--days", "400"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["--confidence", "1.5", "--days", "400", "--paths", "5000"]) == 2
    assert main(["--prices", "/nonexistent/file.csv"]) == 2


def test_weights_and_portfolio_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--weights", "AAPL=1", "--portfolio", "x.json"])
