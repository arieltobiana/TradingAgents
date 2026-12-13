"""Research Manager: turns the bull/bear debate into a structured investment plan for the trader."""

from __future__ import annotations

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    report_or_absent,
)
from tradingagents.agents.facts import fact_sheet_block
from tradingagents.agents.schemas import ResearchPlan, render_research_plan
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured_or_freetext,
)


def create_research_manager(llm):
    structured_llm = bind_structured(llm, ResearchPlan, "Research Manager")

    def research_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        history = state["investment_debate_state"].get("history", "")

        investment_debate_state = state["investment_debate_state"]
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

        prompt = f"""As the Research Manager and debate facilitator, your role is to critically evaluate this round of debate against the fact sheet and the four analyst reports, and deliver a clear, evidence-backed investment plan for the trader.

{instrument_context}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction in the bull thesis; recommend taking or growing the position
- **Overweight**: Constructive view; recommend gradually increasing exposure
- **Hold**: Balanced view; recommend maintaining the current position
- **Underweight**: Cautious view; recommend trimming exposure
- **Sell**: Strong conviction in the bear thesis; recommend exiting or avoiding the position

The debate always contains conflicting arguments; deciding which side is stronger is the job, so conflict alone is not a reason to Hold. Commit to the side with the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not manufacture a direction to appear decisive. Weigh the bull and bear cases on their merits, independent of which side spoke first or last.

---

{fact_sheet_block(state)}

**Analyst Reports:**
- Market Research Report: {market_report}
- Social Media Sentiment Report: {sentiment_report}
- Company and Macro News Report: {news_report}
- {fundamentals_label}: {fundamentals_report}

**Debate History:**
{history}

## Output

Write these sections, in this order, starting with the recommendation on its own line:

- **Recommendation**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Rationale**: which arguments decided it, citing bracketed fact-sheet ids (e.g. [F12]) and dated figures/events from named analyst reports; explicitly preserve key valuation multiples (including book value per share / P/B and implied current-FY vs next-FY P/E), consensus estimates/revisions (including any sequential revenue/EPS jump on the fact sheet), and OCF-vs-capex/FCF context whenever present. Distinguish secondary aggregator commentary from primary SEC filings (`Recent SEC filings` on the fact sheet), and note that relative performance vs SPY isolates broad-market beta while sector peers separate sector de-rating from idiosyncratic weakness.
- **Strategic Actions**: concrete steps for the trader, sized against a standard allocation and calibrated to the fact sheet's ATR/volatility risk-budget row; for bearish calls (`Underweight`/`Sell`), distinguish immediate next-session de-risking down to the ATR notional cap from secondary strength trims for existing longs, vs zero-weight or optional bounce-short for flat capital.
- **Key Evidence**: 3-6 cited evidence items (bracketed `[F#]` id or named analyst report + ISO date)
- **Dated Catalysts**: upcoming dated events/triggers and expected impact
- **What Would Change the View**: ONLY concrete invalidation, reversal, or rating-change triggers (never trend-confirmation or add-to-position triggers)

{NO_EXTERNAL_TOOLS}""" + get_language_instruction()

        investment_plan = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_research_plan,
            "Research Manager",
        )

        new_investment_debate_state = {
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": investment_plan,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": investment_plan,
        }

    return research_manager_node
