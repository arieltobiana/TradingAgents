"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
    report_or_absent,
)
from tradingagents.agents.facts import fact_sheet_block, option_task_block
from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, invoke_structured


def create_portfolio_manager(llm):
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")

    def portfolio_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        market_report = report_or_absent(state.get("market_report", ""), "market")
        sentiment_report = report_or_absent(state.get("sentiment_report", ""), "sentiment")
        news_report = report_or_absent(state.get("news_report", ""), "news")
        fundamentals_report = report_or_absent(state.get("fundamentals_report", ""), "fundamentals")
        asset_type = state.get("asset_type", "stock")
        fundamentals_label = (
            "Company Fundamentals Report"
            if asset_type == "stock"
            else "Asset Fundamentals Report (may be unavailable for crypto)"
        )

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        option_active = bool(state.get("option_question"))
        option_rule = (
            ""
            if option_active
            else "This is an equity-only run (no option question): leave option_contract, option_limit_price, and option_plan null/empty and do NOT write an **Option** section. "
        )

        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate, the four analyst reports, and the fact sheet to deliver the final trading decision.

{instrument_context}

{portfolio_context}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

**Context:**
### Research Manager's Investment Plan
{research_plan}

### Trader's Transaction Proposal
{trader_plan}
{lessons_line}
{fact_sheet_block(state)}

{option_task_block(state)}

**Analyst Reports:**
- Market Research Report: {market_report}
- Social Media Sentiment Report: {sentiment_report}
- Company and Macro News Report: {news_report}
- {fundamentals_label}: {fundamentals_report}

**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the fact sheet (cite strictly canonical bracketed `[F#]` ids — never bare `F12` or prose inside brackets) and the analysts' reports (cite report name and ISO event/data dates, including on report-sourced swing levels like `Market Report, 2026-11-20` and Form 4 sales like `Fundamentals Report, 2026-11-10`). On non-extreme calls (`Underweight` / `Overweight`), preserve BOTH sides' load-bearing fundamental fact-sheet metrics (e.g. revenue trajectory, gross margin, and DSO/working-capital direction alongside OCF/FCF, book value per share / P/B, sequential consensus jump, and forward vs current-FY P/E). Write a fresh, concise final synthesis highlighting what the Risk Debate changed (sizing, stops, timing) rather than cloning Research Manager's Key Evidence, Dated Catalysts, or What Would Change the View bullet-for-bullet. Never emit raw LaTeX (`$...$`) or ALL-CAPS prompt jargon in prose.

Execution & consistency rules:
- {option_rule}
- **Two-track execution on bearish calls (`Underweight` / `Sell`) when holdings are unspecified (mutually exclusive by account)**:
  1. *Track A — Existing Long Holders*: specify TWO distinct actions anchored to the actual opening auction/NBBO (NEVER set a sell limit at `prior close + k*ATR`, which rests unfilled above a flat open!): (a) **Immediate next-session de-risking** covering three open regimes (flat/small gap within ±0.25x ATR -> marketable sell limit collared below the open e.g. `open - 0.15x ATR` or opening-range VWAP; gap-up >+0.25x ATR -> marketable limit at `open - 0.10x ATR` to lock in the trim; severe gap-down <-0.25x ATR -> opening-auction collar or defined bounce-trim tranche with hard stop) down to an **Underweight target weight** strictly below the 1.0% NAV max-risk ceiling (distinguish the max single-position risk ceiling e.g. 6.9% NAV from an Underweight residual target e.g. <=3.5% NAV), AND (b) **Secondary strength-trim tranches** into overhead resistance. State ONE unambiguous OMS protective stop strictly BELOW price (if citing a 2.0x ATR level alongside a 1.0x ATR stop, state clearly whether 100% exits at the primary stop with the 2.0x ATR level as gap-stress loss, or an explicit tranche split). Format `Executive Summary` and `Investment Thesis` into 3-4 short scannable paragraphs (NEVER one unbroken 400-word wall of text), and write cleanly without reciting prompt guardrails.
  2. *Track B — Flat / New Capital*: state explicitly whether to stay zero-weight OR initiate an optional fresh short with observable gap-up / gap-down fallbacks, distinguishing passive limit vs failed-bounce confirmation trigger, keeping any entry/add zone >=1x ATR below the unified stop, and avoiding backwards long-side "do not chase above X" language on shorts (use "stand aside above X — breakout/stop proximity"). Whenever short interest >10% of float and a tactical short is proposed, require: (a) short-locate/borrow check (pass if borrow >15–20% annualized or locate unavailable; note a defined-risk put spread with pre-earnings tenor + max debit % NAV as fallback), and (b) a weekday limit-order expiry from the Calendar anchor + pre-earnings no-new-entry cutoff. Keep execution contingencies (borrow failure, missed bounce / target already hit) here — NEVER in `What Would Change the View`.
  3. *Mutual exclusivity*: state concisely in natural desk prose that Track A and Track B are mutually exclusive by account (never treat a retained long as a hedge against a short).
- **Single-role-per-level, verified ATR math & weekday dates**:
  - NEVER place a short add zone at/above Tranche 1's stop-loss OR at/above a `Cover/Upgrade` trigger. Use ONE unified stop strictly ABOVE the entire add zone, show exact subtraction for ATR-buffer claims (`|$stop - $entry| / ATR`), and use ONLY weekday trading dates from the Calendar anchor for order expiries.
- **Price Target consistency, clean valuation math, Risk:Reward & Earnings-Aligned Horizon**: state YOUR OWN directional target consistent with your rating and view (strictly BELOW Latest close for Sell/Underweight/down; strictly ABOVE Latest close for Buy/Overweight/up). Whenever `Executive Summary` states a numeric Price Target (e.g. `$29.92`), populate `price_target` with that EXACT bare float (`29.92`) — NEVER leave `**Price Target**: not provided`. Ground that target in BOTH technical confluence AND sign-checked valuation math (e.g. `$29.92 / $24.94 = 1.20x` book value per share `[F21, F72]`), print the numeric **Risk:Reward ratio**, and align `Time Horizon` and `View` trading days strictly BEFORE next earnings.
- **Exact fixed-fractional sizing math**: `Notional (% NAV) = Portfolio Risk (%) / Stop Distance (%)`. Keep position notional and stop-out loss distinct naturally; state sizing math once in `Executive Summary` rather than repeating identical sizing derivations across `Investment Thesis` and `Key Evidence`.
- **Source provenance, full fact survival & evidence integrity**: preserve in `Investment Thesis` and `Key Evidence` (when present on the fact sheet): (a) dated insider-activity summary including post-drawdown Form 4 sales (`[F57, F58, F60]`), (b) consensus sequential & annual revenue ramp (`[F88, F89, F91, F93]`) and key valuation multiples (`P/S`, `EV/Rev`, `P/B`, `Book value per share`, `current-FY vs forward P/E`), (c) `OCF vs capex/FCF`, dilution, and post-quarter-end offering filings (`Recent SEC filings`), (d) `beta`, `annualized volatility`, and `Largest single-session move outside earnings` (`[F30, F66, F78]`) when justifying gap-risk sizing, AND (e) sector peer divergence alongside relative performance vs SPY. Keep `Key Evidence` focused on market, fundamental, and positioning evidence (do NOT waste a bullet restating sizing math, and do NOT clone Research Manager's bullets verbatim). Only attribute sources in a thesis/note for claims actually discussed in the thesis body.
- **What Would Change the View**: list ONLY thesis-invalidation, reversal, or rating-change triggers (e.g. short stop breach, medium-term structural 50-SMA reclaim, insider buying, margin/OCF inflection, non-dilutive proxy outcome) — NEVER put bearish confirmation events or downside target-price breaches (like breaching your own short target) here!

The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it (entry/exit + gap fallback, risk-budgeted sizing, directional stop, horizon)
- **Investment Thesis**: fresh synthesis citing `[F#]` ids (including valuation, consensus, and cash-flow context) and dated analyst-report sources, plus what the risk debate changed
- **Key Evidence**: 3-6 cited evidence items (bracketed `[F#]` id or named analyst report + ISO date)
- **Dated Catalysts**: upcoming dated events/triggers and expected impact
- **What Would Change the View**: ONLY concrete invalidation, reversal, or rating-change triggers
- **Price Target**: your own directional target price (consistent with rating/view, or `not provided`)
- **Time Horizon**: recommended holding period
- **View**: where the stock itself goes, exactly "up", "down" or "flat" (a move under a fifth of the stock's own standard deviation over the horizon) "over N trading days", e.g. "up over 20 trading days"; independent of the rating

{NO_EXTERNAL_TOOLS}{get_language_instruction()}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        decision = invoke_structured(structured_llm, prompt, "Portfolio Manager")
        if decision is not None:
            if not option_active:
                decision = decision.model_copy(
                    update={"option_contract": None, "option_limit_price": None, "option_plan": None}
                )
            final_trade_decision = render_pm_decision(decision, include_option=option_active)
            final_rating = decision.rating.value
        else:
            final_trade_decision = llm.invoke(prompt).content
            final_rating = parse_rating(final_trade_decision)

        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
        }

    return portfolio_manager_node
