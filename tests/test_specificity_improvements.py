"""Regression tests for specificity, data-flow, fact-sheet, fact-checker, and reporting fixes."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest import mock

import pandas as pd
import pytest

from tradingagents.agents.facts import (
    FACT_RULES,
    check_decision,
    classify_claims,
    create_fact_checker,
    market_and_calendar_fact_sheet_block,
)
from tradingagents.agents.schemas import (
    PortfolioDecision,
    PortfolioRating,
    ResearchPlan,
    TraderAction,
    TraderProposal,
    render_pm_decision,
    render_research_plan,
    render_trader_proposal,
)
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_edgar
from tradingagents.dataflows.vendors.yahoo import facts as yahoo_facts
from tradingagents.dataflows.vendors.yahoo import market as yahoo_market
from tradingagents.dataflows.vendors.yahoo import news as yahoo_news
from tradingagents.reporting import write_report_tree


@pytest.mark.unit
def test_format_articles_prints_utc_date_and_skips_none():
    articles = [
        {
            "title": "IREN signs contract",
            "publisher": "Reuters",
            "summary": "Details here.",
            "link": "https://example.com/1",
            "pub_date": datetime(2026, 12, 12, 15, 30, tzinfo=UTC),
        },
        {
            "title": "Undated note",
            "publisher": "Wire",
            "summary": "",
            "link": "",
            "pub_date": None,
        },
    ]
    out = yahoo_news._format_articles(articles)

    assert "Published: 2026-12-12" in out
    assert "None" not in out


@pytest.mark.unit
def test_get_news_falls_back_to_search_when_quote_feed_errors(monkeypatch):
    def _boom_ticker(sym):
        class _T:
            def get_news(self, count=20):
                raise RuntimeError("YAHOO! FINANCE IS CURRENTLY DOWN!")

        return _T()

    class _Search:
        quotes = [{"symbol": "IREN"}]
        news = [
            {
                "title": "IREN expands capacity",
                "publisher": "Benzinga",
                "link": "https://example.com/iren",
                "providerPublishTime": int(datetime(2026, 12, 10, 12, 0, tzinfo=UTC).timestamp()),
                "relatedTickers": ["IREN"],
            }
        ]

    monkeypatch.setattr(yahoo_news.yf, "Ticker", _boom_ticker)
    monkeypatch.setattr(yahoo_news.yf, "Search", lambda sym, news_count=20: _Search())
    monkeypatch.setattr(yahoo_news, "yf_retry", lambda fn: _run_or_unavailable(fn))

    out = yahoo_news.get_news_yfinance("IREN", "2026-12-01", "2026-12-13")

    assert "IREN expands capacity" in out
    assert "Published: 2026-12-10" in out


def _run_or_unavailable(fn):
    try:
        return fn()
    except Exception as exc:
        raise VendorUnavailableError(str(exc)) from exc


@pytest.mark.unit
def test_get_global_news_accepts_focused_query(monkeypatch):
    seen_queries = []

    class _Search:
        def __init__(self, query, news_count=10, enable_fuzzy_query=True):
            seen_queries.append(query)
            self.news = [
                {
                    "title": "AI data center power bottleneck",
                    "publisher": "Bloomberg",
                    "link": "https://example.com/dc",
                    "providerPublishTime": int(datetime(2026, 12, 11, 14, 0, tzinfo=UTC).timestamp()),
                }
            ]

    monkeypatch.setattr(yahoo_news.yf, "Search", _Search)
    monkeypatch.setattr(yahoo_news, "yf_retry", lambda fn: fn())

    out = yahoo_news.get_global_news_yfinance("2026-12-13", 7, 5, query="IREN AI data center")

    assert seen_queries == ["IREN AI data center"]
    assert "Published: 2026-12-11" in out
    assert "AI data center power bottleneck" in out


@pytest.mark.unit
def test_market_indicators_omit_weekends_and_textbook_blurbs(monkeypatch):
    monkeypatch.setattr(
        yahoo_market,
        "_get_stock_stats_bulk",
        lambda symbol, indicator, as_of_date: {"2026-12-11": "34.05", "2026-12-10": "38.20"},
    )

    out = yahoo_market.get_stock_stats_indicators_window("IREN", "rsi", "2026-12-13", 5)

    assert "2026-12-11: 34.05" in out
    assert "2026-12-10: 38.20" in out
    assert "Not a trading day" not in out
    assert "Usage:" not in out


@pytest.mark.unit
def test_fact_checker_handles_sizing_proposals_atr_stops_and_past_context():
    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 12.06, "unit": "price", "source": "daily bars through 2026-12-11"},
            {"id": "F7", "label": "Highest close in last 10 sessions", "value": 16.30, "unit": "price", "source": "daily bars through 2026-12-11"},
            {"id": "F21", "label": "Price 1.5 ATR below close (stop reference)", "value": 9.11, "unit": "price", "source": "daily bars through 2026-12-11"},
        ],
        "gaps": [],
    }
    text = (
        "Size at roughly 1-2% of portfolio risk with a hard stop just above $16.30 [F7]. "
        "Keep the stop at $9.11 (1.5x ATR) [F21]. "
        "Execute at disciplined 1-2% portfolio-risk sizing. "
        "Prior call on 2026-08-17 returned -11.3%."
    )
    got = classify_claims(text, sheet, references=["Prior decision outcome: -11.3% raw return."])

    assert got["unsupported"] == [], got
    assert any(x.startswith("1.5x") for x in got["verified"])
    assert any(x.startswith("11.3%") for x in got["report"])
    assert any(x.startswith("1%") for x in got["proposal"])
    assert any(x.startswith("2%") for x in got["proposal"])


@pytest.mark.unit
def test_fact_check_node_updates_final_rating_on_revision():
    sheet = {
        "facts": [
            {"id": "F1", "label": "Revenue growth year over year (percent)", "value": -5.0, "unit": "pct", "source": "statements"},
        ],
        "gaps": [],
    }

    class _Reviser:
        def invoke(self, prompt):
            return type("R", (), {"content": "**Rating**: Hold\n\nRevenue fell -5.0% [F1]."})()

    node = create_fact_checker(_Reviser())
    out = node({
        "fact_sheet": sheet,
        "final_trade_decision": "**Rating**: Buy\n\nRevenue jumped 470%.",
        "final_rating": "Buy",
    })

    assert out["fact_check"]["revised"] is True
    assert out["final_rating"] == "Hold"


@pytest.mark.unit
def test_market_and_calendar_fact_sheet_block_preserves_ids_and_excludes_fundamentals():
    state = {
        "fact_sheet": {
            "facts": [
                {"id": "F1", "label": "Latest close", "value": 12.06, "unit": "price", "source": "daily bars through 2026-12-11"},
                {"id": "F24", "label": "Revenue, latest quarter", "value": 228e6, "unit": "money", "source": "quarterly statements"},
                {"id": "F52", "label": "Next earnings report", "value": "2027-02-04 (after close)", "unit": "date", "source": "vendor earnings calendar"},
            ],
            "gaps": [],
        }
    }
    block = market_and_calendar_fact_sheet_block(state)

    assert "| F1 |" in block
    assert "| F52 |" in block
    assert "F24" not in block


@pytest.mark.unit
def test_schemas_render_optional_evidence_sections_and_preserve_trader_not_provided_count():
    minimal = TraderProposal(action=TraderAction.HOLD, reasoning="Balanced setup.")
    rendered_min = render_trader_proposal(minimal)
    assert rendered_min.lower().count("not provided") == 3
    assert "**Key Evidence**" not in rendered_min

    rich_plan = ResearchPlan(
        recommendation=PortfolioRating.SELL,
        rationale="DSO rose from 9 to 77 days [F38, F40].",
        strategic_actions="Scale out into strength.",
        key_evidence=["[F38] DSO rose to 77 days", "News Report (2026-12-12): peer financing stress"],
        dated_catalysts=["2027-02-04 earnings report [F52]"],
        what_would_change_the_view=["Close above $16.30 [F7] on volume"],
    )
    rendered_plan = render_research_plan(rich_plan)
    assert "**Key Evidence**:" in rendered_plan
    assert "**Dated Catalysts**:" in rendered_plan
    assert "**What Would Change the View**:" in rendered_plan

    pm = PortfolioDecision(
        rating=PortfolioRating.SELL,
        executive_summary="Exit into bounces.",
        investment_thesis="Bearish fundamentals.",
        key_evidence="- [F1] Latest close $12.06",
    )
    assert pm.key_evidence == ["[F1] Latest close $12.06"]
    assert "**Key Evidence**:" in render_pm_decision(pm)


@pytest.mark.unit
def test_reporting_writes_fact_sheet_section_and_cleans_up_when_absent(tmp_path):
    state_with_facts = {
        "trade_date": "2026-12-13",
        "market_report": "Market analysis.",
        "final_trade_decision": "**Rating**: Sell\n\nClose is $12.06 [F1].",
        "fact_sheet": {
            "facts": [{"id": "F1", "label": "Latest close", "value": 12.06, "unit": "price", "source": "daily bars"}],
            "gaps": [],
        },
    }
    md_path = write_report_tree(state_with_facts, "IREN", tmp_path, html=True)

    assert (tmp_path / "6_facts" / "fact_sheet.md").exists()
    md_text = md_path.read_text(encoding="utf-8")
    html_text = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    assert "## VI. Fact Sheet" in md_text and "| F1 | Latest close | $12.06 |" in md_text
    assert "VI. Fact Sheet" in html_text and "Latest close" in html_text
    assert 'id="F1"' in html_text and 'href="#F1"' in html_text

    # Re-writing without fact_sheet removes the stale file.
    write_report_tree({"trade_date": "2026-12-13", "market_report": "Only market."}, "IREN", tmp_path, html=False)
    assert not (tmp_path / "6_facts" / "fact_sheet.md").exists()


@pytest.mark.unit
def test_sec_edgar_includes_expanded_lines_shares_and_derived_fcf(monkeypatch):
    ticker_map = {"0": {"ticker": "IREN", "cik_str": 1234567}}
    facts = {
        "facts": {
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [{"end": "2026-09-30", "start": "2026-07-01", "val": 500_000_000, "filed": "2026-11-05", "form": "10-Q"}]}
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {"USD": [{"end": "2026-09-30", "start": "2026-07-01", "val": 200_000_000, "filed": "2026-11-05", "form": "10-Q"}]}
                },
                "WeightedAverageNumberOfDilutedSharesOutstanding": {
                    "units": {"shares": [{"end": "2026-09-30", "start": "2026-07-01", "val": 406_900_000, "filed": "2026-11-05", "form": "10-Q"}]}
                },
                "Revenues": {
                    "units": {"USD": [{"end": "2026-09-30", "start": "2026-07-01", "val": 228_000_000, "filed": "2026-11-05", "form": "10-Q"}]}
                },
            }
        }
    }
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: ticker_map if "company_tickers" in url else facts)

    cf = sec_edgar.get_cashflow("IREN", "quarterly", "2026-12-01")
    inc = sec_edgar.get_income_statement("IREN", "quarterly", "2026-12-01")

    assert "Free Cash Flow" in cf and ",300" in cf
    assert "Diluted Shares (millions)" in inc and ",407" in inc
    assert "omit standalone Q4" in inc


@pytest.mark.unit
def test_fact_rules_preserve_evidence_hierarchy_and_unverified_not_false():
    assert "UNVERIFIED, not false" in FACT_RULES
    assert "unverified color" in FACT_RULES
    assert "4.72x" in FACT_RULES and "470%" in FACT_RULES


@pytest.mark.unit
def test_fact_checker_rejects_fabricated_2x_and_wrong_cited_proposal_but_allows_invalidation_section():
    sheet = {
        "facts": [
            {"id": "F7", "label": "Highest close in last 10 sessions", "value": 16.30, "unit": "price", "source": "daily bars"},
            {"id": "F21", "label": "Price 1.5 ATR below close (stop reference)", "value": 9.11, "unit": "price", "source": "daily bars"},
            {"id": "F22", "label": "Price 2 ATR below close (stop reference)", "value": 8.13, "unit": "price", "source": "daily bars"},
            {"id": "F27", "label": "Revenue growth year over year (percent)", "value": 25.0, "unit": "pct", "source": "statements"},
        ],
        "gaps": [],
    }
    # 1) Fabricated uncited 2x must NOT verify against "Price 2 ATR below close".
    fab = classify_claims("Revenue doubled (2x) and trades at 1.5x sales.", sheet, [])
    assert [u.split(" ")[0] for u in fab["unsupported"]] == ["2x", "1.5x"]

    # 2) Wrong explicit citation near a proposal word ("target" / "Sell") MUST still be flagged.
    wrong = classify_claims("We recommend a Sell because revenue fell -80% [F27].", sheet, [])
    assert len(wrong["unsupported"]) == 1 and "F27" in wrong["unsupported"][0]

    # 3) Opposite-sign comparison of a fact-sheet number must NOT launder via report_forms.
    opp = classify_claims("Revenue fell 25.0%, slower than peers.", sheet, ["Revenue grew 25.0%."])
    assert len(opp["unsupported"]) == 1

    # 4) What Would Change the View thresholds are proposals, not unsupported claims.
    inv = classify_claims(
        "**Investment Thesis**: Revenue grew +25.0% to $228.0M [F27].\n\n"
        "**What Would Change the View**:\n"
        "- Gross margin expanding above 50%\n"
        "- Breakout above $16.30 [F7] on >1.5x average volume\n",
        sheet,
        [],
    )
    assert inv["unsupported"] == [], inv
    assert any(v.startswith("25%") for v in inv["verified"])
    assert any(p.startswith("50%") for p in inv["proposal"])
    assert any(p.startswith("1.5x") for p in inv["proposal"])


@pytest.mark.unit
def test_coerce_str_list_preserves_negative_numbers_bold_and_parses_json_lists():
    p1 = ResearchPlan(
        recommendation=PortfolioRating.SELL,
        rationale="r",
        strategic_actions="a",
        key_evidence="-5.2% 5-day return [F4]\n**[F1]**: Close $12.06\n- Already bulleted",
        dated_catalysts='["2027-02-04 earnings [F52]", "- Another event"]',
    )
    assert p1.key_evidence == ["-5.2% 5-day return [F4]", "**[F1]**: Close $12.06", "Already bulleted"]
    assert p1.dated_catalysts == ["2027-02-04 earnings [F52]", "Another event"]


@pytest.mark.unit
def test_round2_fact_checker_decimal_prices_slash_ranges_html_hr_and_price_target_guard(tmp_path):
    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 12.06, "unit": "price", "source": "daily bars"},
            {"id": "F12", "label": "50-day simple moving average", "value": 22.70, "unit": "price", "source": "daily bars"},
            {"id": "F13", "label": "Close vs 50-day SMA", "value": -46.9, "unit": "pct", "source": "daily bars"},
            {"id": "F14", "label": "200-day simple moving average", "value": 39.73, "unit": "price", "source": "daily bars"},
            {"id": "F15", "label": "Close vs 200-day SMA", "value": -69.6, "unit": "pct", "source": "daily bars"},
            {"id": "F20", "label": "Price 1 ATR below close (long stop / short downside target)", "value": 10.09, "unit": "price", "source": "daily bars"},
            {"id": "F21", "label": "Price 1.5 ATR below close (long stop / short downside target)", "value": 9.11, "unit": "price", "source": "daily bars"},
            {"id": "F22", "label": "Price 2 ATR below close (long stop / short downside target)", "value": 8.13, "unit": "price", "source": "daily bars"},
            {"id": "F49", "label": "Share count change year over year", "value": 43.8, "unit": "pct", "source": "statements"},
            {"id": "F55", "label": "Past earnings-day moves, pre-report close to first post-report close (newest first)", "value": "2026-05-08 BMO (05-07->05-08): +7.7%", "unit": "text", "source": "daily closes"},
        ],
        "gaps": [],
    }
    text = (
        "Close $12.06 is -46.9% below the 50-day SMA ($22.70) [F12][F13] and "
        "-69.6% below the 200-day SMA ($39.73) [F14][F15]. "
        "Shares were diluted +43.8% to 406.9M [F49]. "
        "Targets $10.09/$9.11/$8.13 (1x/1.5x/2x ATR, [F20-F22]). "
        "Bringing total to ~75% of standard size. "
        "Broadcom remark drove an ~8% single-day drop."
    )
    got = classify_claims(text, sheet, references=["Broadcom triggered an ~8% drop on 2026-12-11."])

    assert got["unsupported"] == [], got
    assert any(v.startswith("69.6%") for v in got["verified"])
    assert any(v.startswith("43.8%") for v in got["verified"])
    assert any(v.startswith("1.5x") for v in got["verified"])
    assert any(p.startswith("75%") for p in got["proposal"])
    # ~8% single-day drop must be classified as report, NEVER falsely verified against +7.7% F55!
    assert any(r.startswith("8%") for r in got["report"])
    assert not any(v.startswith("8%") for v in got["verified"])

    # Inverted Price Target on Sell must be flagged by check_decision.
    bad_decision = "**Rating**: Sell\n\nClose is -69.6% below 200-SMA [F15].\n\n**Price Target**: 49.72"
    rendered_text, res = check_decision(bad_decision, {"fact_sheet": sheet}, llm=None)
    assert any("Price Target 49.72 is ABOVE Latest close" in u for u in res["final"]["unsupported"])

    # Footer renders `<hr>` in HTML, NEVER turning the final paragraph into `<h5>`.
    write_report_tree({"trade_date": "2026-12-13", "final_trade_decision": rendered_text, "fact_sheet": sheet}, "IREN", tmp_path, html=True)
    html = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    assert "<hr />" in html or "<hr>" in html
    assert "<h5><strong>Price Target</strong>" not in html


@pytest.mark.unit
def test_round2_render_pm_decision_hides_option_when_disabled():
    d = PortfolioDecision(
        rating=PortfolioRating.SELL,
        executive_summary="Exit.",
        investment_thesis="Bearish.",
        option_contract="IREN put",
        option_limit_price=13.98,
        option_plan="Buy puts.",
    )
    out = render_pm_decision(d, include_option=False)
    assert "**Option**" not in out and "**Option Plan**" not in out


@pytest.mark.unit
def test_round3_uncited_peer_drop_not_laundered_and_date_mismatch_flagged():
    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 34.99, "unit": "price", "source": "daily bars"},
            {"id": "F57", "label": "Next earnings report", "value": "2027-02-25 (after close)", "unit": "date", "source": "vendor earnings calendar"},
            {"id": "F61", "label": "Relative performance vs SPY, last 5 sessions", "value": -7.723, "unit": "pct", "source": "daily bars vs SPY"},
        ],
        "gaps": [],
    }
    # Credo -8% from News Report must be classified as 'report', NEVER verified against F61 (-7.723%)!
    got = classify_claims(
        "Peer moves (Credo -8%, Coherent -9%, Marvell -6%; News Report, 2026-12-10).",
        sheet,
        references=["Credo -8%, Coherent -9%, Marvell -6% on 2026-12-10."],
    )
    assert got["unsupported"] == []
    assert got["verified"] == [], got
    assert sorted(r.split(" ")[0] for r in got["report"]) == ["6%", "8%", "9%"]

    # Wrong year on cited date fact [F57] must be flagged by check_decision.
    bad_date = "**Rating**: Underweight\n\nNext earnings on 2026-02-25 [F57].\n\n**Price Target**: 29.92\n\n**Time Horizon**: 30 days\n\n**View**: down over 30 trading days"
    _, res = check_decision(bad_date, {"fact_sheet": sheet}, llm=None)
    assert any("2026-02-25" in u and "F57" in u for u in res["final"]["unsupported"])

    # Revision dropping **Price Target** or **Time Horizon** is rejected.
    class _DroppingReviser:
        def invoke(self, prompt):
            return type("R", (), {"content": "**Rating**: Underweight\n\nNext earnings on 2027-02-25 [F57].\n\n**View**: down over 30 trading days"})()

    _, res2 = check_decision(bad_date, {"fact_sheet": sheet}, llm=_DroppingReviser())
    assert res2["revised"] is False


@pytest.mark.unit
def test_round4_notional_loss_inversion_price_bleed_and_derating_footer(monkeypatch):
    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 34.99, "unit": "price", "source": "daily bars"},
            {"id": "F27", "label": "Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV", "value": 4.6, "unit": "pct", "source": "daily bars"},
        ],
        "gaps": [],
    }
    # 1) Semantic inversion: citing a Max POSITION NOTIONAL row as "stop-out loss" must be flagged!
    inv = classify_claims(
        "Retain 1/3 sized so the retained tranche's stop-out loss is <=4.6% NAV [F27].",
        sheet,
        [],
    )
    assert len(inv["unsupported"]) == 1 and "semantic inversion" in inv["unsupported"][0]

    # 2) Valid notional usage of F27 still verifies cleanly!
    ok = classify_claims(
        "Cap retained position notional at <=4.6% NAV [F27] so stop-out loss stays <=1% NAV.",
        sheet,
        [],
    )
    assert ok["unsupported"] == []
    assert any(v.startswith("4.6%") for v in ok["verified"])

    # 3) Percentage followed by "$34.99 close [F1]" must NOT steal [F1] and trigger false revision!
    bleed = classify_claims(
        "The $550M ATM priced at $45.16 is now 22-38% underwater versus the $34.99 close [F1].",
        sheet,
        references=["ATM is 22-38% underwater."],
    )
    assert bleed["unsupported"] == [], bleed
    assert sorted(r.split(" ")[0] for r in bleed["report"]) == ["22%", "38%"]

    # 4) Footer sanitizer preserves "de-rating" and "operating" verbatim while neutralizing standalone "rating:".
    dec = "**Rating**: Underweight\n\nSector AI-optics de-rating (Credo -8%). Operating cash flow weak."
    out, _ = check_decision(dec, {"fact_sheet": sheet, "news_report": "AI-optics de-rating Credo -8%."}, llm=None)
    footer = out[len(dec):]
    assert "de-rating" in footer and "de-grade" not in footer

    # 5) Non-USD quote currency backfills onto price facts in build_fact_sheet.
    dates = pd.bdate_range(end="2026-12-11", periods=30)
    close = pd.Series(range(30), dtype=float) + 2500.0
    bars = pd.DataFrame({"Date": dates, "Open": close, "High": close + 10, "Low": close - 10, "Close": close, "Volume": 1_000_000})

    class _TokyoTicker:
        info = {"currency": "JPY", "financialCurrency": "JPY"}
        quarterly_income_stmt = pd.DataFrame()
        quarterly_balance_sheet = pd.DataFrame()
        quarterly_cashflow = pd.DataFrame()
        income_stmt = pd.DataFrame()
        insider_transactions = pd.DataFrame()
        calendar = {}

    monkeypatch.setattr(yahoo_facts, "load_ohlcv", lambda *a, **k: bars)
    monkeypatch.setattr(yahoo_facts.yf, "Ticker", lambda s: _TokyoTicker())
    monkeypatch.setattr(yahoo_facts, "get_current_date", lambda: "2026-12-13")
    jp_sheet = yahoo_facts.build_fact_sheet("7203.T", "2026-12-13")
    f1 = next(f for f in jp_sheet["facts"] if f["label"] == "Latest close")
    assert f1["currency"] == "JPY"
    assert yahoo_facts.Fact(**f1).display().startswith("JPY ")


@pytest.mark.unit
def test_round5_fact_checker_proposals_no_citation_steal_atr_buffer_and_sec_filings(monkeypatch, tmp_path):
    from datetime import date as _date

    from tradingagents.agents.schemas import TraderAction, TraderProposal, render_trader_proposal
    from tradingagents.report_html import _link_fact_refs

    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 34.99, "unit": "price", "source": "daily bars"},
            {"id": "F7", "label": "10-session high", "value": 43.80, "unit": "price", "source": "daily bars"},
            {"id": "F19", "label": "ATR(14), average daily range", "value": 5.07, "unit": "price", "source": "daily bars"},
            {"id": "F22", "label": "Price 1.5 ATR below close (long stop / short downside target)", "value": 27.39, "unit": "price", "source": "daily bars"},
            {"id": "F26", "label": "Price 2 ATR above close (short stop / upside resistance)", "value": 45.13, "unit": "price", "source": "daily bars"},
            {"id": "F28", "label": "Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV", "value": 4.6, "unit": "pct", "source": "daily bars"},
            {"id": "F61", "label": "Next earnings report", "value": "2027-02-25 (after close)", "unit": "date", "source": "vendor earnings calendar"},
            {"id": "F62", "label": "Average absolute earnings-day move, last 4 reports", "value": 11.1, "unit": "pct", "source": "daily closes"},
            {"id": "F63", "label": "Largest absolute earnings-day move, last 4 reports", "value": 56.9, "unit": "pct", "source": "daily closes"},
            {"id": "F75", "label": "Short interest (% of float)", "value": 23.0, "unit": "pct", "source": "Yahoo quote overview (live)"},
        ],
        "gaps": [],
    }
    # 1) All 3 Round 4 false positives now classify with ZERO unsupported!
    clean_text = (
        "Cap retained notional at ≤4.6% NAV (1.5x ATR sizing) [F28]. "
        "Short-locate/borrow check mandatory: short interest 23.0% of float [F75] exceeds our 10% HTB-risk threshold. "
        "Take ~75% off at $27.39 [F22]; structured target split (75% at $27.39, 25% trailing toward $24.85). "
        "Exit before the 2027-02-25 (AMC) earnings print [F61] given its average ±11.1% / historical +56.9% move [F62,F63]."
    )
    got = classify_claims(clean_text, sheet, references=[])
    assert got["unsupported"] == [], got
    assert any(v.startswith("4.6%") for v in got["verified"]), got
    assert any(v.startswith("11.1%") for v in got["verified"]), got
    assert any(v.startswith("56.9%") for v in got["verified"]), got
    assert any(v.startswith("23%") for v in got["verified"]), got
    assert any(p.startswith("10%") for p in got["proposal"]), got
    assert sum(1 for p in got["proposal"] if p.startswith("75%")) == 2, got

    # 2) in_invalidation must NOT launder an uncited percentage in Key Evidence!
    launder = (
        "**Key Evidence**:\n- Insider activity 99% selling.\n\n"
        "**What Would Change the View**:\n- Upgrade if buying reverses the 99% selling pattern."
    )
    got_l = classify_claims(launder, sheet, references=[])
    assert any(u.startswith("99%") for u in got_l["unsupported"]), got_l

    # 3) ATR-buffer arithmetic guard catches '$45.13 above $43.80 by >1x ATR' (0.26x actual)
    #    while passing '$45.13 above $39.00 by >1x ATR' (1.21x actual).
    bad_atr = "**Rating**: Underweight\n\nSingle unified stop $45.13 [F26], above the $43.80 swing high [F7] by >1x ATR."
    _, res_bad = check_decision(bad_atr, {"fact_sheet": sheet}, llm=None)
    assert any("ATR buffer mismatch" in u and "0.26x" in u for u in res_bad["final"]["unsupported"]), res_bad

    good_atr = "**Rating**: Underweight\n\nSingle unified stop $45.13 [F26], above the $39.00 entry by >1x ATR."
    _, res_good = check_decision(good_atr, {"fact_sheet": sheet}, llm=None)
    assert not any("ATR buffer mismatch" in u for u in res_good["final"]["unsupported"]), res_good

    # 4) Book value per share, sequential revenue change, and point-in-time Recent SEC filings in yahoo/facts.py.
    dates = pd.bdate_range(end="2026-12-11", periods=30)
    close = pd.Series([34.99] * 30, dtype=float)
    bars = pd.DataFrame({"Date": dates, "Open": close, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1_000_000})
    q_idx = pd.to_datetime(["2026-09-30", "2026-06-30"])

    class _AaoiTicker:
        info = {"currency": "USD", "financialCurrency": "USD", "bookValue": 24.94, "priceToBook": 1.40}
        quarterly_income_stmt = pd.DataFrame({"Total Revenue": [269.2e6, 200.0e6]}, index=q_idx).T
        quarterly_balance_sheet = pd.DataFrame()
        quarterly_cashflow = pd.DataFrame()
        income_stmt = pd.DataFrame()
        insider_transactions = pd.DataFrame()
        calendar = {}
        revenue_estimate = pd.DataFrame({"avg": [399.1e6], "growth": [0.95], "currency": ["USD"]}, index=["0q"])
        sec_filings = [
            {"date": _date(2026, 12, 20), "type": "8-K", "title": "Future Filing"},
            {"date": _date(2026, 12, 11), "type": "PRE 14A", "title": "Proxy Statements"},
            {"date": _date(2026, 11, 17), "type": "8-K", "title": "Corporate Changes", "exhibits": {"EX-1.1": "u", "EX-5.1": "v"}},
        ]

    monkeypatch.setattr(yahoo_facts, "load_ohlcv", lambda *a, **k: bars)
    monkeypatch.setattr(yahoo_facts.yf, "Ticker", lambda s: _AaoiTicker())
    monkeypatch.setattr(yahoo_facts, "get_current_date", lambda: "2026-12-13")
    built = yahoo_facts.build_fact_sheet("AAOI", "2026-12-13")
    by_label = {f["label"]: f for f in built["facts"]}
    assert by_label["Book value per share"]["value"] == pytest.approx(24.94)
    assert by_label["Implied sequential revenue change (current quarter consensus vs latest reported quarter)"]["value"] == pytest.approx(48.25, abs=0.1)
    sec_val = by_label["Recent SEC filings, last 90 days (newest first)"]["value"]
    assert "2026-12-11 PRE 14A" in sec_val and "EX-1.1, EX-5.1" in sec_val
    assert "Future Filing" not in sec_val

    # 5) HTML linker handles annotated brackets; Markdown Fact Sheet omits redundant triple header.
    linked = _link_fact_refs("See [F27 territory] and [F65 basis / technical report].", {"F27", "F65"})
    assert '<a href="#F27">F27</a>' in linked and '<a href="#F65">F65</a>' in linked
    write_report_tree({"trade_date": "2026-12-13", "final_trade_decision": "**Rating**: Hold", "fact_sheet": sheet}, "AAOI", tmp_path, html=False)
    md = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    assert "## VI. Fact Sheet\n\n| ID | Fact | Value |" in md
    assert "### Fact Sheet" not in md

    # 6) TraderProposal.execution_track renders only when set (keeping 'not provided' count == 3).
    bare = render_trader_proposal(TraderProposal(action=TraderAction.HOLD, reasoning="r"))
    assert bare.lower().count("not provided") == 3 and "Execution Track" not in bare
    tracked = render_trader_proposal(TraderProposal(action=TraderAction.SELL, reasoning="r", execution_track="Track B — optional short"))
    assert "**Execution Track**: Track B — optional short" in tracked


@pytest.mark.unit
def test_round6_risk_budget_label_paren_isolation_price_target_contradiction_and_frozen_backfill(monkeypatch):
    from tradingagents.agents.schemas import _coerce_optional_float
    from tradingagents.report_html import _link_fact_refs

    sheet = {
        "facts": [
            {"id": "F1", "label": "Latest close", "value": 34.99, "unit": "price", "source": "daily bars"},
            {"id": "F19", "label": "ATR(14), average daily range", "value": 5.07, "unit": "price", "source": "daily bars"},
            {"id": "F20", "label": "ATR(14) as % of close", "value": 14.5, "unit": "pct", "source": "daily bars"},
            {"id": "F24", "label": "Price 1 ATR above close (short stop / upside resistance)", "value": 40.06, "unit": "price", "source": "daily bars"},
            {"id": "F27", "label": "Max POSITION NOTIONAL (% NAV) so 1.0 ATR stop-out loss = 1% NAV", "value": 6.9, "unit": "pct", "source": "daily bars"},
            {"id": "F29", "label": "Max POSITION NOTIONAL (% NAV) so 2.0 ATR gap loss = 1% NAV", "value": 3.5, "unit": "pct", "source": "daily bars"},
        ],
        "gaps": [],
    }
    # 1) Risk-budget '= 1% NAV' in F29 label verifies cleanly AND parenthesized proposal stops at ')'.
    text = (
        "Size at 6.9% NAV [F27], rejecting the Aggressive 10.3% (≈1.5% NAV loss) "
        "and Conservative 3.5% (≈0.5% NAV, no earnings event) [F19, F20, F24, F27]. "
        "The conservative 3.5% [F29] sizing targets ≈1.0% NAV [F29] under a 2.0-ATR gap assumption."
    )
    got = classify_claims(text, sheet, references=[])
    assert got["unsupported"] == [], got

    # 2) Price Target contradiction between prose ($27.39) and **Price Target**: not provided is flagged.
    contradiction = (
        "**Rating**: Underweight\n\n"
        "**Executive Summary**: Price Target $27.39 (primary, Risk:Reward ≈1.5:1).\n\n"
        "**Price Target**: not provided"
    )
    _, res = check_decision(contradiction, {"fact_sheet": sheet}, llm=None)
    assert any("Price Target contradiction" in u and "27.39" in u for u in res["final"]["unsupported"]), res

    # 3) _coerce_optional_float salvages "$27.39 (primary)" while dropping ranges/hedges.
    assert _coerce_optional_float("$27.39 (primary)") == pytest.approx(27.39)
    assert _coerce_optional_float("150-160") is None
    assert _coerce_optional_float("around 150") is None

    # 4) Frozen Fact backfill in _valuation_and_consensus_facts does not raise FrozenInstanceError.
    s = yahoo_facts._Sheet()
    s.quote_currency = ""
    s.add("Latest close", 100.0, "price", "daily bars")

    class _FakeTicker:
        info = {"currency": "EUR", "bookValue": 50.0}

    monkeypatch.setattr(yahoo_facts.yf, "Ticker", lambda sym: _FakeTicker())
    monkeypatch.setattr(yahoo_facts, "get_current_date", lambda: "2026-12-13")
    yahoo_facts._valuation_and_consensus_facts(s, "SAP.DE", "2026-12-13")
    assert s.facts[0].currency == "EUR"

    # 5) Bare "per F27" links cleanly in HTML.
    assert '<a href="#F27">F27</a>' in _link_fact_refs("(≤6.9% NAV per F27)", {"F27"})


@pytest.mark.unit
def test_round7_atr_base_inline_ratio_peer_isolation_html_headings_and_weekday_calendar(monkeypatch):
    from tradingagents.agents import context as agent_context
    from tradingagents.agents.context import build_instrument_context
    from tradingagents.agents.schemas import _normalize_fact_citations
    from tradingagents.report_html import _link_fact_refs, _markdown, _render_agent_text

    sheet = {
        "facts": [
            {"id": "F19", "label": "ATR(14), average daily range", "value": 5.07, "unit": "price", "source": "daily bars"},
            {"id": "F21", "label": "Price 1 ATR below close (long stop / short downside target)", "value": 29.92, "unit": "price", "source": "daily bars"},
            {"id": "F26", "label": "Price 2 ATR above close (short stop / upside resistance)", "value": 45.13, "unit": "price", "source": "daily bars"},
            {"id": "F56", "label": "Share count change year over year", "value": 32.1, "unit": "pct", "source": "statements"},
            {"id": "F72", "label": "Book value per share", "value": 24.94, "unit": "price", "source": "Yahoo quote overview (live)"},
            {"id": "F76", "label": "Price / book", "value": 1.40, "unit": "x", "source": "Yahoo quote overview (live)"},
            {"id": "F79", "label": "Analyst price target (mean)", "value": 109.0, "unit": "price", "source": "Yahoo analyst consensus (live)"},
            {"id": "F80", "label": "Analyst mean target vs latest close", "value": 211.5, "unit": "pct", "source": "Yahoo analyst consensus (live)"},
        ],
        "gaps": [],
    }
    text = (
        "Buffer over entry = $45.13 - $40.06 = $5.07 = 1.0x ATR [F19, F26]. "
        "Price target $29.92 sits at roughly 1.2x book value per share ($29.92 / $24.94). "
        "Book value per share is $24.94 against a $34.99 close (1.40x P/B) [F72, F76], "
        "versus the stale $109.00 mean analyst target (+211.5%) [F79, F80]. "
        "Coherent is up 32% in 2026 (News Report, 2026-12-12). "
        "Conservative countered that an 8.03% stop sits inside ATR."
    )
    got = classify_claims(
        text,
        sheet,
        references=["Coherent is up 32% in 2026 and Credo fell 8%."],
    )
    assert got["unsupported"] == [], got
    assert any(v.startswith("1x") for v in got["verified"]), got
    assert any(v.startswith("1.2x") for v in got["verified"]), got
    assert any(v.startswith("1.4x") for v in got["verified"]), got
    assert any(v.startswith("211.5%") for v in got["verified"]), got
    # Coherent +32% must go to 'report' (never laundered against F56 +32.1% dilution!)
    assert any(r.startswith("32%") for r in got["report"]), got
    assert not any(v.startswith("32%") for v in got["verified"]), got
    # "an 8.03% stop" must go to 'proposal' (never colliding with Credo 8% news!)
    assert any(p.startswith("8.03%") for p in got["proposal"]), got
    assert not any(r.startswith("8.03%") for r in got["report"]), got

    # Debate markdown heading prefix normalization & parenthesized/range HTML linking.
    rendered_html = _render_agent_text(_markdown(), "Bull Analyst: # Bull Case\n\nBody text.")
    assert "<h4>Bull Case</h4>" in rendered_html and "<p>Bull Analyst: #" not in rendered_html
    linked = _link_fact_refs("See (1.0x ATR, F24), (F21), and per F27-F29.", {"F21", "F24", "F27", "F29"})
    for fid in ("F21", "F24", "F27", "F29"):
        assert f'<a href="#{fid}">{fid}</a>' in linked, linked

    # Citation canonicalizer in schemas.py.
    assert _normalize_fact_citations("Stop $29.92 (F21), add $40.06 (1.0x ATR, F24).") == "Stop $29.92 [F21], add $40.06 (1.0x ATR) [F24]."

    # Weekday calendar anchor prevents Saturday order expiries (live runs only).
    monkeypatch.setattr(agent_context, "is_historical", lambda d: False)
    ctx = build_instrument_context("AAOI", "stock", {"company_name": "Applied Optoelectronics"}, trade_date="2026-12-13")
    assert "2026-12-13 (Sunday)" in ctx and "2026-12-14 (Monday)" in ctx and "2026-12-18 (Friday)" in ctx


@pytest.mark.unit
def test_round8_execution_track_no_json_blob_close_vs_ema10_and_stop_distance_proposal(monkeypatch):
    from tradingagents.agents.schemas import TraderAction, TraderProposal, render_trader_proposal

    # 1) Raw JSON dict or JSON string in execution_track is dropped instead of dumped into markdown.
    p_json = TraderProposal(action=TraderAction.SELL, reasoning="r", execution_track='{"track_A": "blob"}')
    assert p_json.execution_track is None
    assert "Execution Track" not in render_trader_proposal(p_json)
    p_dict = TraderProposal(action=TraderAction.SELL, reasoning="r", execution_track={"track_A": "blob"})
    assert p_dict.execution_track is None

    # 2) Close vs 10-day EMA fact is emitted by yahoo/facts.py.
    dates = pd.bdate_range(end="2026-12-11", periods=30)
    close = pd.Series([40.0] * 29 + [34.99], dtype=float)
    bars = pd.DataFrame({"Date": dates, "Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1_000_000})
    s = yahoo_facts._Sheet()
    monkeypatch.setattr(yahoo_facts, "load_ohlcv", lambda *a, **k: bars)
    yahoo_facts._price_facts(s, "AAOI", "2026-12-11", "stock")
    by_label = {f.label: f for f in s.facts}
    assert "Close vs 10-day EMA" in by_label and by_label["Close vs 10-day EMA"].value < 0

    # 3) Stop-distance calculation '13.4%' and '1%/13.4%' classify as proposal (never 'report' or 'unsupported').
    sheet = {"facts": [{"id": "F1", "label": "Latest close", "value": 34.99, "unit": "price", "source": "daily bars"}], "gaps": []}
    got = classify_claims(
        "For Track B, stop distance = ($42.87-$37.80)/$37.80 = 13.4%, so at 1% risk the uncapped notional is 1%/13.4% ≈ 7.46% NAV.",
        sheet,
        references=["Unrelated 13.4% report number."],
    )
    assert got["unsupported"] == [] and got["report"] == [], got
    assert sum(1 for p in got["proposal"] if p.startswith("13.4%")) == 2, got


@pytest.mark.unit
def test_round9_explicit_sign_precedence_inline_cited_ratio_borrow_cap_slash_growth_and_weekday_check():
    from tradingagents.agents.schemas import TraderAction, TraderProposal

    sheet = {
        "facts": [
            {"id": "F8", "label": "Change vs 10-session high", "value": -20.1, "unit": "pct", "source": "daily bars"},
            {"id": "F23", "label": "Price 1.5 ATR below close (long stop / short downside target)", "value": 27.39, "unit": "price", "source": "daily bars"},
            {"id": "F29", "label": "Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV", "value": 4.6, "unit": "pct", "source": "daily bars"},
            {"id": "F67", "label": "Largest single-session move outside earnings (±1 trading day), last 60 sessions", "value": "2026-11-23: +17.5%", "unit": "text", "source": "daily bars"},
            {"id": "F73", "label": "Book value per share", "value": 24.94, "unit": "price", "source": "Yahoo quote overview (live)"},
            {"id": "F88", "label": "Implied sequential revenue change (current quarter consensus vs latest reported quarter)", "value": 48.2, "unit": "pct", "source": "Yahoo analyst consensus (live)"},
            {"id": "F90", "label": "Consensus revenue growth (year over year), current quarter", "value": 197.2, "unit": "pct", "source": "Yahoo analyst consensus (live)"},
            {"id": "F92", "label": "Consensus revenue growth (year over year), current fiscal year", "value": 122.1, "unit": "pct", "source": "Yahoo analyst consensus (live)"},
            {"id": "F94", "label": "Consensus revenue growth (year over year), next fiscal year", "value": 135.1, "unit": "pct", "source": "Yahoo analyst consensus (live)"},
        ],
        "gaps": [],
    }
    text = (
        "The -16.6% drop on 2026-11-20 and the +17.5% squeeze on 2026-11-23 [F67]. "
        "The $27.39 price target [F23] equals 1.098x book value per share [F73]. "
        "Require a borrow/locate check first: proceed only if cost is ≤15-20% annualized, else fall back to puts. "
        "Sizing math: giving 1%/21.75% = 4.6% NAV for Track A [F29]. "
        "Consensus revenue growth (+48.2% sequential, +197.2%/+122.1%/+135.1% y/y across the current quarter, current FY, and next FY [F88, F90, F92, F94])."
    )
    got = classify_claims(text, sheet, references=["-16.6% drop on 2026-11-20; ATR 14.5%"])
    assert got["unsupported"] == [], got
    assert any(v.startswith("17.5%") for v in got["verified"]), got
    assert any(v.startswith("1.098x") for v in got["verified"]), got
    for g in ("197.2%", "122.1%", "135.1%"):
        assert any(v.startswith(g) for v in got["verified"]), (g, got)
    # 15-20% annualized borrow cap and 1%/21.75% sizing math must be proposals (NEVER verified against F8 or in report!)
    for p in ("15%", "20%", "1%", "21.75%"):
        assert any(x.startswith(p) for x in got["proposal"]), (p, got)
    assert not any(v.startswith("20%") for v in got["verified"]), got
    assert not any(r.startswith(("15%", "1%")) for r in got["report"]), got

    # Weekday mismatch caught deterministically by check_decision.
    bad_wk = "**Rating**: Underweight\n\nNo new entries after 2027-02-18 (Wednesday)."
    _, res = check_decision(bad_wk, {"fact_sheet": sheet}, llm=None)
    assert any("Weekday mismatch" in u and "Thursday" in u for u in res["final"]["unsupported"]), res

    # Long plain-text execution_track is NOT silently truncated mid-number.
    long_track = "Track A: trim at open; Track B: optional short entry 34.99 with stop 40.06 " + ("x" * 200)
    assert TraderProposal(action=TraderAction.SELL, reasoning="r", execution_track=long_track).execution_track == long_track

    # Barrier slicing preserves [F73] preceding "$109.00 [F80]" so 1.20x P/B verifies cleanly.
    sheet["facts"].append({"id": "F80", "label": "Analyst price target (mean)", "value": 109.0, "unit": "price", "source": "Yahoo analyst consensus (live)"})
    pb_text = "The $29.92 price target equates to 1.20x book value per share [F73] and sits well below the analyst mean target of $109.00 [F80]."
    got_pb = classify_claims(pb_text, sheet, references=[])
    assert got_pb["unsupported"] == [] and any(v.startswith("1.2x") for v in got_pb["verified"]), got_pb









