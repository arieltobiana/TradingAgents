"""Offline unit tests for tradingagents.facts_snapshot."""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from tradingagents import facts_snapshot
from tradingagents.dataflows.vendors.yahoo import facts as yahoo_facts


def _fact(fid: str, label: str, value, unit: str = "level", source: str = "mock", currency: str = "USD") -> dict:
    return {
        "id": fid,
        "label": label,
        "value": value,
        "unit": unit,
        "source": source,
        "currency": currency,
    }


def _full_mock_sheet(*, sec_filings: str | None = None, include_fy_revisions: bool = True) -> dict:
    facts = [
        _fact("F1", "Latest close", 185.50, "price", "daily bars", "USD"),
        _fact("F2", "Latest bar date", "2026-12-30", "date", "daily bars"),
        _fact("F3", "ATR(14), average daily range", 4.25, "price", "daily bars", "USD"),
        _fact("F4", "ATR(14) as % of close", 2.29, "pct", "daily bars"),
        _fact("F5", "Price 1 ATR below close (long stop / short downside target)", 181.25, "price"),
        _fact("F6", "Price 1.5 ATR below close (long stop / short downside target)", 179.13, "price"),
        _fact("F7", "Price 2 ATR below close (long stop / short downside target)", 177.00, "price"),
        _fact("F8", "Price 1 ATR above close (short stop / upside resistance)", 189.75, "price"),
        _fact("F9", "Price 1.5 ATR above close (short stop / upside resistance)", 191.88, "price"),
        _fact("F10", "Price 2 ATR above close (short stop / upside resistance)", 194.00, "price"),
        _fact("F11", "Max POSITION NOTIONAL (% NAV) so 1.0 ATR stop-out loss = 1% NAV", 43.67, "pct"),
        _fact("F12", "Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV", 29.11, "pct"),
        _fact("F13", "Max POSITION NOTIONAL (% NAV) so 2.0 ATR gap loss = 1% NAV", 21.83, "pct"),
        _fact("F14", "Revenue, latest quarter (2026-09-30)", 12_400_000_000.0, "money", currency="USD"),
        _fact("F15", "Revenue growth year over year (percent)", 28.4, "pct"),
        _fact("F16", "Net income growth year over year (percent)", 41.2, "pct"),
        _fact("F17", "Gross margin, latest quarter", 63.5, "pct"),
        _fact(
            "F18",
            "Free cash flow, latest quarter (vendor's definition of capital spending; may differ from the filing)",
            2_150_000_000.0,
            "money",
            currency="USD",
        ),
        _fact(
            "F19",
            "Net cash / (net debt), latest quarter (cash minus total debt)",
            8_900_000_000.0,
            "money",
            currency="USD",
        ),
        _fact("F20", "Share count change year over year", 1.8, "pct"),
        _fact("F21", "Market cap", 250_000_000_000.0, "money", currency="USD"),
        _fact("F22", "Forward P/E (next FY)", 24.5, "x"),
        _fact("F23", "PEG ratio", 1.35, "x"),
        _fact("F24", "Enterprise value / revenue (TTM)", 7.8, "x"),
        _fact("F25", "Short interest (% of float)", 3.4, "pct"),
        _fact("F26", "Beta", 1.22, "level"),
        _fact("F27", "Analyst mean target vs latest close", 18.6, "pct"),
        _fact("F28", "EPS revisions (current quarter, last 30 days)", "4 up / 1 down", "text"),
        _fact("F30", "Next earnings report", "2027-01-28 (after close)", "date"),
        _fact("F31", "30-day implied volatility (IV30)", 34.2, "pct"),
        _fact("F32", "IV rank over 180 saved sessions in the last year", 42.5, "pct"),
    ]
    if include_fy_revisions:
        facts.append(_fact("F29", "EPS revisions (current fiscal year, last 30 days)", "9 up / 2 down", "text"))
    if sec_filings is not None:
        facts.append(_fact("F33", "Recent SEC filings, last 90 days (newest first)", sec_filings, "text"))
    return {"facts": facts, "gaps": ["insider transactions"]}


@pytest.mark.unit
def test_filter_facts_strips_all_stop_and_sizing_labels_and_keeps_descriptive_atr():
    sheet = _full_mock_sheet()
    original_count = len(sheet["facts"])

    kept, stripped = facts_snapshot.filter_facts(sheet["facts"])

    assert len(sheet["facts"]) == original_count  # input not mutated
    assert len(stripped) == 9
    assert stripped == [
        "Price 1 ATR below close (long stop / short downside target)",
        "Price 1.5 ATR below close (long stop / short downside target)",
        "Price 2 ATR below close (long stop / short downside target)",
        "Price 1 ATR above close (short stop / upside resistance)",
        "Price 1.5 ATR above close (short stop / upside resistance)",
        "Price 2 ATR above close (short stop / upside resistance)",
        "Max POSITION NOTIONAL (% NAV) so 1.0 ATR stop-out loss = 1% NAV",
        "Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV",
        "Max POSITION NOTIONAL (% NAV) so 2.0 ATR gap loss = 1% NAV",
    ]
    kept_labels = {f["label"] for f in kept}
    assert "ATR(14), average daily range" in kept_labels
    assert "ATR(14) as % of close" in kept_labels
    for bad in ("ATR below close", "ATR above close", "Max POSITION NOTIONAL"):
        assert not any(bad in lbl for lbl in kept_labels)


@pytest.mark.unit
def test_extract_summary_full_fields_and_revision_precedence():
    filings = (
        "2026-12-11 PRE 14A (Proxy Statements); "
        "2026-11-17 8-K (Corporate Changes; exhibits: EX-1.1, EX-5.1)"
    )
    kept, _ = facts_snapshot.filter_facts(_full_mock_sheet(sec_filings=filings)["facts"])

    summary = facts_snapshot.extract_summary(kept)

    assert summary["latest_close"] == pytest.approx(185.50)
    assert summary["latest_bar_date"] == "2026-12-30"
    assert summary["revenue_yoy_pct"] == pytest.approx(28.4)
    assert summary["net_income_yoy_pct"] == pytest.approx(41.2)
    assert summary["gross_margin_pct"] == pytest.approx(63.5)
    assert summary["fcf"] == pytest.approx(2_150_000_000.0)
    assert summary["net_cash"] == pytest.approx(8_900_000_000.0)
    assert summary["yoy_dilution_pct"] == pytest.approx(1.8)
    assert summary["forward_pe"] == pytest.approx(24.5)
    assert summary["peg"] == pytest.approx(1.35)
    assert summary["ev_to_revenue"] == pytest.approx(7.8)
    # Prefers current fiscal year (9 up / 2 down) over current quarter (4 up / 1 down)
    assert summary["eps_revisions_up_30d"] == 9
    assert summary["eps_revisions_down_30d"] == 2
    assert summary["next_earnings_date"] == "2027-01-28"
    assert summary["has_recent_dilution_filing"] is False
    assert summary["recent_sec_filings"] == [
        "2026-12-11 PRE 14A (Proxy Statements)",
        "2026-11-17 8-K (Corporate Changes; exhibits: EX-1.1, EX-5.1)",
    ]
    assert summary["iv_rank"] == pytest.approx(42.5)
    assert summary["beta"] == pytest.approx(1.22)
    assert summary["analyst_upside_pct"] == pytest.approx(18.6)
    assert summary["market_cap"] == pytest.approx(250_000_000_000.0)
    assert summary["short_interest_pct"] == pytest.approx(3.4)
    assert summary["iv30"] == pytest.approx(34.2)
    assert summary["quote_currency"] == "USD"
    assert summary["financial_currency"] == "USD"

    # Falls back to current quarter EPS revisions when fiscal year row is absent.
    kept_q, _ = facts_snapshot.filter_facts(_full_mock_sheet(include_fy_revisions=False)["facts"])
    summary_q = facts_snapshot.extract_summary(kept_q)
    assert summary_q["eps_revisions_up_30d"] == 4
    assert summary_q["eps_revisions_down_30d"] == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("sec_text", "expected_flag"),
    [
        ("2026-12-01 S-3 (Shelf Registration); 2026-11-10 10-Q (Quarterly Report)", True),
        ("2026-12-01 S-3ASR (Automatic Shelf Registration)", True),
        ("2026-12-01 S-3/A (Shelf Amendment)", True),
        ("2026-12-01 424B5 (Prospectus Supplement; exhibits: EX-1.1); 2026-11-15 8-K (Results)", True),
        ("2026-12-01 424B3 (Prospectus)", True),
        ("2026-12-01 10-Q (Quarterly Report); 2026-11-15 8-K (Results); 2026-11-01 S-8 (Stock Plan)", False),
    ],
)
def test_extract_summary_dilution_filing_flag(sec_text, expected_flag):
    facts = [_fact("F1", "Recent SEC filings, last 90 days (newest first)", sec_text, "text")]
    summary = facts_snapshot.extract_summary(facts)
    assert summary["has_recent_dilution_filing"] is expected_flag
    assert isinstance(summary["recent_sec_filings"], list) and len(summary["recent_sec_filings"]) >= 1


@pytest.mark.unit
def test_extract_summary_missing_fields_stay_none_and_real_zeros_are_preserved():
    empty_summary = facts_snapshot.extract_summary([])
    assert empty_summary
    assert all(value is None for value in empty_summary.values())

    zero_and_neg_facts = [
        _fact("F1", "Revenue growth year over year (percent)", 0.0, "pct"),
        _fact("F2", "Free cash flow, latest quarter (vendor's definition)", 0.0, "money"),
        _fact("F3", "Net cash / (net debt), latest quarter (cash minus total debt)", -500_000_000.0, "money"),
        _fact("F4", "Share count change year over year", -3.2, "pct"),
        _fact("F5", "EPS revisions (current quarter, last 30 days)", "0 up / 0 down", "text"),
        _fact("F6", "Next scheduled earnings date", "2027-02-04", "date"),
        _fact("F7", "IV rank over 90 saved sessions in the last year", 0.0, "pct"),
        _fact("F8", "Analyst mean target vs latest close", -12.5, "pct"),
    ]
    summary = facts_snapshot.extract_summary(zero_and_neg_facts)

    assert summary["revenue_yoy_pct"] == 0.0
    assert summary["fcf"] == 0.0
    assert summary["net_cash"] == -500_000_000.0
    assert summary["yoy_dilution_pct"] == -3.2
    assert summary["eps_revisions_up_30d"] == 0
    assert summary["eps_revisions_down_30d"] == 0
    assert summary["next_earnings_date"] == "2027-02-04"
    assert summary["iv_rank"] == 0.0
    assert summary["analyst_upside_pct"] == -12.5
    # Unsupplied fields stay None.
    assert summary["latest_close"] is None
    assert summary["forward_pe"] is None
    assert summary["has_recent_dilution_filing"] is None
    assert summary["recent_sec_filings"] is None


@pytest.mark.unit
def test_load_symbols_parses_files_comments_normalizes_dedups_and_sorts(tmp_path):
    f1 = tmp_path / "list1.txt"
    f1.write_text(
        "# core US names\n"
        "\n"
        "  msft, aapl  # inline comment\n"
        "09992.HK\n"
        "AAPL  # duplicate\n",
        encoding="utf-8",
    )
    f2 = tmp_path / "list2.txt"
    f2.write_text("600519.SH\n# trailing comment\n   \n", encoding="utf-8")

    symbols = facts_snapshot.load_symbols(["nvda", "msft"], [f1, f2])

    assert symbols == ["600519.SS", "9992.HK", "AAPL", "MSFT", "NVDA"]


@pytest.mark.unit
def test_cli_writes_atomic_snapshots_and_manifest_and_forwards_options(monkeypatch, tmp_path, capsys):
    calls: list[dict] = []

    def fake_build(symbol, trade_date, *, asset_type, option_right, cache_dir):
        calls.append({
            "symbol": symbol,
            "trade_date": trade_date,
            "asset_type": asset_type,
            "option_right": option_right,
            "cache_dir": cache_dir,
        })
        sec = "2026-12-10 424B5 (ATM Offering)" if symbol == "AAPL" else "2026-12-01 10-Q (Quarterly Report)"
        return _full_mock_sheet(sec_filings=sec)

    monkeypatch.setattr(facts_snapshot, "build_fact_sheet", fake_build)
    monkeypatch.setattr(facts_snapshot, "get_current_date", lambda: "2026-12-30")

    watch = tmp_path / "watch.txt"
    watch.write_text("# watchlist\nmsft\naapl # dup\n", encoding="utf-8")
    out_dir = tmp_path / "snapshots"
    cache_dir = tmp_path / "cache"

    rc = facts_snapshot.main([
        "--out", str(out_dir),
        "--file", str(watch),
        "--cache-dir", str(cache_dir),
        "AAPL",
    ])

    assert rc == 0
    assert [c["symbol"] for c in calls] == ["AAPL", "MSFT"]
    for c in calls:
        assert c["trade_date"] == "2026-12-30"
        assert c["asset_type"] == "stock"
        assert c["option_right"] == "call"
        assert c["cache_dir"] == str(cache_dir)

    # Verify per-symbol files and no leftover .tmp files.
    assert not list(out_dir.glob("*.tmp"))
    aapl_doc = json.loads((out_dir / "AAPL.json").read_text(encoding="utf-8"))
    assert aapl_doc["schema_version"] == 1
    assert aapl_doc["symbol"] == "AAPL"
    assert aapl_doc["trade_date"] == "2026-12-30"
    assert datetime.fromisoformat(aapl_doc["fetched_at"]).tzinfo == UTC
    assert aapl_doc["gaps"] == ["insider transactions"]
    assert len(aapl_doc["stripped_labels"]) == 9
    assert not any("ATR below close" in f["label"] for f in aapl_doc["facts"])
    assert not any("ATR above close" in f["label"] for f in aapl_doc["facts"])
    assert not any("Max POSITION NOTIONAL" in f["label"] for f in aapl_doc["facts"])
    assert aapl_doc["summary"]["has_recent_dilution_filing"] is True

    msft_doc = json.loads((out_dir / "MSFT.json").read_text(encoding="utf-8"))
    assert msft_doc["summary"]["has_recent_dilution_filing"] is False

    manifest = json.loads((out_dir / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["trade_date"] == "2026-12-30"
    assert datetime.fromisoformat(manifest["fetched_at"]).tzinfo == UTC
    assert manifest["options_enabled"] is True
    assert manifest["succeeded"] == ["AAPL", "MSFT"]
    assert manifest["failed"] == {}

    captured = capsys.readouterr()
    assert "AAPL:" in captured.out and "MSFT:" in captured.out
    assert captured.err == ""


@pytest.mark.unit
def test_cli_no_options_and_explicit_date(monkeypatch, tmp_path):
    seen: list[tuple[str, str, str | None]] = []

    def fake_build(symbol, trade_date, *, asset_type, option_right, cache_dir):
        seen.append((symbol, trade_date, option_right))
        return {"facts": [_fact("F1", "Latest close", 50.0, "price")], "gaps": []}

    monkeypatch.setattr(facts_snapshot, "build_fact_sheet", fake_build)
    out_dir = tmp_path / "out"

    rc = facts_snapshot.main([
        "--out", str(out_dir),
        "--date", "2026-10-15",
        "--no-options",
        "NVDA",
    ])

    assert rc == 0
    assert seen == [("NVDA", "2026-10-15", None)]
    manifest = json.loads((out_dir / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["options_enabled"] is False
    assert manifest["trade_date"] == "2026-10-15"


@pytest.mark.unit
def test_cli_exit_codes_partial_failure_all_fail_and_no_tickers(monkeypatch, tmp_path, capsys):
    def fake_build(symbol, trade_date, *, asset_type, option_right, cache_dir):
        if symbol.startswith("BAD"):
            raise RuntimeError(f"vendor timeout for {symbol}")
        return {"facts": [_fact("F1", "Latest close", 100.0, "price")], "gaps": []}

    monkeypatch.setattr(facts_snapshot, "build_fact_sheet", fake_build)

    # 1) Partial failure -> exit 0, stderr + manifest record failure, good ticker written.
    partial_out = tmp_path / "partial"
    rc = facts_snapshot.main(["--out", str(partial_out), "--date", "2026-12-30", "GOOD", "BAD1"])
    captured = capsys.readouterr()
    assert rc == 0
    assert (partial_out / "GOOD.json").exists()
    assert not (partial_out / "BAD1.json").exists()
    assert "BAD1: FAILED RuntimeError: vendor timeout for BAD1" in captured.err
    manifest = json.loads((partial_out / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["succeeded"] == ["GOOD"]
    assert manifest["failed"] == {"BAD1": "RuntimeError: vendor timeout for BAD1"}

    # 2) All fail -> exit 1, manifest records empty succeeded and all errors.
    all_fail_out = tmp_path / "all_fail"
    rc = facts_snapshot.main(["--out", str(all_fail_out), "--date", "2026-12-30", "BAD1", "BAD2"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "BAD1: FAILED" in captured.err and "BAD2: FAILED" in captured.err
    manifest = json.loads((all_fail_out / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["succeeded"] == []
    assert set(manifest["failed"]) == {"BAD1", "BAD2"}

    # 3) No tickers supplied -> exit 2, no manifest created.
    empty_out = tmp_path / "empty"
    rc = facts_snapshot.main(["--out", str(empty_out), "--date", "2026-12-30"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "no tickers supplied" in captured.err
    assert not (empty_out / "_manifest.json").exists()

    # 4) Watchlist with only comments/blanks -> exit 2.
    blank_watch = tmp_path / "comments_only.txt"
    blank_watch.write_text("# only comments\n\n   # another\n", encoding="utf-8")
    rc = facts_snapshot.main(["--out", str(empty_out), "--file", str(blank_watch)])
    assert rc == 2

    # 5) Invalid --date -> exit 2.
    rc = facts_snapshot.main(["--out", str(empty_out), "--date", "12/30/2026", "GOOD"])
    assert rc == 2

    # 6) Missing --file -> exit 2.
    rc = facts_snapshot.main(["--out", str(empty_out), "--file", str(tmp_path / "nope.txt")])
    assert rc == 2


@pytest.mark.unit
def test_atomic_write_cleans_up_temp_file_on_replace_failure(monkeypatch, tmp_path):
    target = tmp_path / "AAPL.json"
    target.write_text('{"previous": true}\n', encoding="utf-8")

    def boom(src, dst):
        raise OSError("simulated disk error")

    monkeypatch.setattr(os, "replace", boom)

    with pytest.raises(OSError, match="simulated disk error"):
        facts_snapshot._write_json_atomic(target, {"previous": False})

    # Pre-existing file stays intact and no .tmp files remain.
    assert json.loads(target.read_text(encoding="utf-8")) == {"previous": True}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.unit
def test_path_traversal_ticker_is_rejected_safely(monkeypatch, tmp_path):
    called = False

    def fake_build(*args, **kwargs):
        nonlocal called
        called = True
        return {"facts": [], "gaps": []}

    monkeypatch.setattr(facts_snapshot, "build_fact_sheet", fake_build)
    out_dir = tmp_path / "out"

    rc = facts_snapshot.main(["--out", str(out_dir), "--date", "2026-12-30", "../escape"])

    assert rc == 1
    assert not called
    assert not (tmp_path / "escape.json").exists()
    manifest = json.loads((out_dir / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["succeeded"] == []
    assert "../ESCAPE" in manifest["failed"]


@pytest.mark.unit
def test_end_to_end_alignment_with_real_build_fact_sheet_offline(monkeypatch, tmp_path):
    """Run real yahoo.facts.build_fact_sheet (offline mocked vendor) to verify exact label alignment."""
    quarters = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"])

    def _frame(rows: dict[str, list[float]]) -> pd.DataFrame:
        return pd.DataFrame(rows, index=quarters).T

    class _FakeTicker:
        quarterly_income_stmt = _frame({
            "Total Revenue": [2000e6, 1800e6, 1600e6, 1500e6, 1000e6],
            "Net Income": [400e6, 350e6, 300e6, 250e6, 200e6],
            "Gross Profit": [1200e6, 1080e6, 960e6, 900e6, 600e6],
            "Diluted Average Shares": [105e6, 103e6, 102e6, 101e6, 100e6],
        })
        quarterly_balance_sheet = _frame({
            "Cash And Cash Equivalents": [1500e6, 1400e6, 1300e6, 1200e6, 1100e6],
            "Total Debt": [500e6, 550e6, 600e6, 650e6, 700e6],
        })
        quarterly_cashflow = _frame({
            "Free Cash Flow": [320e6, 280e6, 250e6, 210e6, 180e6],
        })
        income_stmt = pd.DataFrame(columns=pd.to_datetime(["2025-12-31"]))
        insider_transactions = pd.DataFrame()
        info = {
            "currency": "USD",
            "financialCurrency": "USD",
            "marketCap": 50e9,
            "forwardPE": 22.0,
            "pegRatio": 1.1,
            "enterpriseToRevenue": 6.5,
            "beta": 1.15,
            "shortPercentOfFloat": 0.045,
        }
        analyst_price_targets = {"mean": 150.0, "low": 120.0, "high": 180.0}
        eps_revisions = pd.DataFrame(
            {"upLast30days": [3, 7], "downLast30days": [1, 2]},
            index=["0q", "0y"],
        )
        calendar = {"Earnings Date": [date(2027, 1, 25)]}
        sec_filings = [
            {"date": date(2026, 12, 1), "type": "S-3ASR", "title": "Automatic Shelf"},
            {"date": date(2026, 11, 10), "type": "10-Q", "title": "Quarterly Report"},
        ]

    dates = pd.bdate_range(end="2026-12-30", periods=260)
    close = pd.Series([100.0 + i * 0.1 for i in range(260)], dtype=float)
    bars = pd.DataFrame({
        "Date": dates,
        "Open": close,
        "High": close + 2.0,
        "Low": close - 2.0,
        "Close": close,
        "Volume": 1_000_000,
    })

    monkeypatch.setattr(yahoo_facts, "load_ohlcv", lambda *a, **k: bars)
    monkeypatch.setattr(yahoo_facts.yf, "Ticker", lambda sym: _FakeTicker())
    monkeypatch.setattr(yahoo_facts, "get_current_date", lambda: "2026-12-30")

    out_path, payload = facts_snapshot.snapshot_symbol(
        "TEST",
        "2026-12-30",
        out_dir=tmp_path,
        no_options=True,
        cache_dir=str(tmp_path / "cache"),
    )

    assert out_path == tmp_path / "TEST.json"
    assert len(payload["stripped_labels"]) == 9
    assert not any("ATR below close" in f["label"] for f in payload["facts"])
    assert not any("ATR above close" in f["label"] for f in payload["facts"])
    assert not any("Max POSITION NOTIONAL" in f["label"] for f in payload["facts"])

    s = payload["summary"]
    assert s["latest_close"] == pytest.approx(125.9)
    assert s["latest_bar_date"] == "2026-12-30"
    assert s["revenue_yoy_pct"] == pytest.approx(100.0)
    assert s["net_income_yoy_pct"] == pytest.approx(100.0)
    assert s["gross_margin_pct"] == pytest.approx(60.0)
    assert s["fcf"] == pytest.approx(320e6)
    assert s["net_cash"] == pytest.approx(1000e6)
    assert s["yoy_dilution_pct"] == pytest.approx(5.0)
    assert s["forward_pe"] == pytest.approx(22.0)
    assert s["peg"] == pytest.approx(1.1)
    assert s["ev_to_revenue"] == pytest.approx(6.5)
    assert s["eps_revisions_up_30d"] == 7
    assert s["eps_revisions_down_30d"] == 2
    assert s["next_earnings_date"] == "2027-01-25"
    assert s["has_recent_dilution_filing"] is True
    assert len(s["recent_sec_filings"]) == 2
    assert s["iv_rank"] is None
    assert s["beta"] == pytest.approx(1.15)
    assert s["analyst_upside_pct"] == pytest.approx((150.0 / 125.9 - 1) * 100, abs=0.01)
    assert s["market_cap"] == pytest.approx(50e9)
    assert s["short_interest_pct"] == pytest.approx(4.5)
    assert s["quote_currency"] == "USD"
    assert s["financial_currency"] == "USD"
