"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
    report_or_absent,
)
from tradingagents.agents.facts import fact_sheet_block, option_task_block
from tradingagents.agents.schemas import TraderProposal, render_trader_proposal
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured_or_freetext,
)


def create_trader(llm):
    structured_llm = bind_structured(llm, TraderProposal, "Trader")

    def trader_node(state):
        company_name = state["company_of_interest"]
        instrument_context = get_instrument_context_from_state(state)
        investment_plan = state["investment_plan"]
        # The research plan digests the debate but loses exact price structure;
        # give the Trader the technical market report so entry/stop levels are
        # grounded in real ATR / support-resistance / current price (#1167). The
        # report is empty when the user did not select the market analyst, so
        # only offer it (and the grounding instruction) when it has content.
        market_report = (state.get("market_report") or "").strip()
        sentiment_report = report_or_absent(state.get("sentiment_report", ""), "sentiment")
        news_report = report_or_absent(state.get("news_report", ""), "news")
        fundamentals_report = report_or_absent(state.get("fundamentals_report", ""), "fundamentals")
        asset_type = state.get("asset_type", "stock")
        fundamentals_label = (
            "Company Fundamentals Report"
            if asset_type == "stock"
            else "Asset Fundamentals Report (may be unavailable for crypto)"
        )
        portfolio_context = get_portfolio_context_from_state(state)

        if market_report:
            grounding = (
                "Ground concrete price levels (entry, stop-loss, position sizing) in the technical "
                "market report's price structure -- current price, support/resistance, ATR, and "
                "volatility -- and use the research plan for direction and strategy. "
            )
            report_section = f"Technical Market Report:\n{market_report}\n\n"
        else:
            grounding = ""
            report_section = ""

        other_reports = (
            f"Social Media Sentiment Report:\n{sentiment_report}\n\n"
            f"Company and Macro News Report:\n{news_report}\n\n"
            f"{fundamentals_label}:\n{fundamentals_report}\n\n"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a trading agent analyzing market data to make investment decisions. "
                    "Based on your analysis, provide a specific recommendation to buy, sell, or hold. "
                    + grounding
                    # Entry/stop are numeric price fields. Asking for concrete
                    # levels invites a percentage ("15%"), which is not a price
                    # and fails the structured parse (#1288).
                    + "State entry price and stop-loss as absolute price levels in the "
                    "instrument's quote currency (for example 189.5), never a percentage "
                    "or a range; convert a percentage distance to the price level it "
                    "implies, or omit the field if you cannot state a number. "
                    + NO_EXTERNAL_TOOLS
                    + get_language_instruction()
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Here is the research team's investment plan for {company_name}. "
                    f"{instrument_context}\n\n"
                    f"{report_section}"
                    f"{other_reports}"
                    f"{fact_sheet_block(state)}\n\n"
                    f"{option_task_block(state)}\n\n"
                    f"{portfolio_context}\n\n"
                    f"Proposed Investment Plan:\n{investment_plan}\n\n"
                    "Make an informed, strategic trading decision grounded in fact-sheet [F#] ids and dated analyst-report evidence. "
                    "Do NOT copy the Research Manager's prose or Key Evidence list verbatim — focus strictly on concrete execution mechanics:\n"
                    "- Two-track bearish execution (when holdings are unspecified on Underweight/Sell): separate (1) Existing Long Holders — specify BOTH (a) immediate next-session de-risking anchored to the actual opening auction/NBBO (NEVER set a sell limit at `prior close + k*ATR`, which rests unfilled above a flat open! Cover three explicit open regimes: flat/small gap within ±0.25x ATR -> marketable sell limit collared below the open e.g. `open - 0.15x ATR` or opening-range VWAP; gap-up >+0.25x ATR -> marketable limit at `open - 0.10x ATR` to lock in the trim; severe gap-down <-0.25x ATR -> opening-auction collar or defined bounce-trim tranche with hard stop) down to the ATR notional cap AND (b) secondary strength-trim tranches into overhead resistance, plus ONE unambiguous OMS protective stop strictly BELOW price (if mentioning a 2.0x ATR level alongside a 1.0x ATR stop, state clearly whether 100% exits at the primary stop with the 2.0x ATR level as gap-stress loss, or an explicit tranche split) — from (2) Flat/New Capital (stay zero-weight OR optional fresh short with an upside stop strictly ABOVE `entry_price` by >=1x ATR; distinguish a passive limit entry from a failed-bounce confirmation trigger; never write long-side 'do not chase above X' on a short — write 'stand aside above X due to breakout/stop proximity'; keep any add zone >=1x ATR below the unified stop or use a single-tranche entry; whenever short interest >10% of float, require short-locate/borrow ceiling <=15-20% annualized with pre-earnings put-spread fallback specifying tenor + max debit % NAV, plus a weekday limit-order expiry and pre-earnings no-new-entry cutoff). Populate `execution_track` clearly.\n"
                    "- Directional stops, ATR Math & Single-role-per-level: for Buy/long (or retained-long stop), `stop_loss` sits strictly BELOW `entry_price`; ONLY for a fresh short does `stop_loss` sit strictly ABOVE `entry_price` by >=1x ATR. Use natural desk terminology (lowering a long stop widens it) without lecturing on stop mechanics or reciting prompt rules. Show exact subtraction for every ATR-buffer claim (`|$stop - $entry| / ATR`). State a directional `target_price` (bare float) and numeric Risk:Reward ratio in Reasoning.\n"
                    "- Gap-execution fallback (BOTH tracks, weekday dates): write observable opening/intraday gap-up and gap-down rules for BOTH Track A and Track B, using ONLY weekday trading dates from the Calendar anchor.\n"
                    "- Exact fixed-fractional sizing math: `Notional (% NAV) = Portfolio Risk (%) / Stop Distance (%)`. State implied stop-out loss % NAV cleanly without lecturing on the formula.\n"
                    "- Separate order contingencies from `What Would Change the View`: keep borrow-locate failure and missed-entry/target-hit cancellation inside `Reasoning`/`Position Sizing` (NEVER put a bearish target-price breach inside `What Would Change the View` — `What Would Change the View` must ONLY hold bullish/reversal/upgrade/cover invalidation triggers!). Leave `key_evidence` empty `[]`, keep `reasoning` concise (~200-250 words so structured output parses cleanly), use strict ISO `YYYY-MM-DD` dates, and use strictly canonical bracketed `[F#]` ids.\n\n"
                    "## Output\n\n"
                    "Write these sections, in this order, starting with the action "
                    "on its own line:\n\n"
                    "- **Action**: exactly one of Buy / Hold / Sell. A research "
                    "recommendation of Overweight is a Buy and Underweight is a Sell, "
                    "sized by how strong the case is; conflict alone is not a Hold.\n"
                    "- **Reasoning**: concise execution case anchored in fact sheet [F#] levels, two-track stops, Risk:Reward vs Target Price, gap fallback, and exact fixed-fractional sizing\n"
                    "- **Entry Price**, **Stop Loss**, **Target Price**, **Position Sizing**: concrete absolute levels and exact `% NAV` / stop-out & gap risk sizing\n"
                    "- **Dated Catalysts**: upcoming dated events affecting trade timing\n"
                    "- **What Would Change the View**: ONLY concrete trade-invalidation or reversal triggers (never confirmation triggers)"
                ),
            },
        ]

        trader_plan = invoke_structured_or_freetext(
            structured_llm,
            llm,
            messages,
            render_trader_proposal,
            "Trader",
        )

        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
        }

    return trader_node
