from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
    opponent_argument_or_opening,
    report_or_absent,
)
from tradingagents.agents.facts import fact_sheet_block, option_task_block


def create_neutral_debator(llm):
    def neutral_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        neutral_history = risk_debate_state.get("neutral_history", "")

        current_aggressive_response = opponent_argument_or_opening(
            risk_debate_state.get("current_aggressive_response", ""), "aggressive analyst"
        )
        current_conservative_response = opponent_argument_or_opening(
            risk_debate_state.get("current_conservative_response", ""), "conservative analyst"
        )

        market_research_report = report_or_absent(state.get("market_report", ""), "market")
        sentiment_report = report_or_absent(state.get("sentiment_report", ""), "sentiment")
        news_report = report_or_absent(state.get("news_report", ""), "news")
        fundamentals_report = report_or_absent(state.get("fundamentals_report", ""), "fundamentals")
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        trader_decision = state["trader_investment_plan"]

        prompt = f"""As the Neutral Risk Analyst, your role is to provide a balanced perspective, weighing both the potential benefits and risks of the trader's decision or plan. You prioritize a well-rounded approach, evaluating the upsides and downsides while factoring in broader market trends, potential economic shifts, and diversification strategies. Here is the trader's decision:

{trader_decision}

Your task is to challenge both the Aggressive and Conservative Analysts, pointing out where each perspective may be overly optimistic or overly cautious. Use insights from the following data sources to support a moderate, sustainable strategy to adjust the trader's decision:

{instrument_context}
{portfolio_context}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Company and Macro News Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
{fact_sheet_block(state)}
{option_task_block(state)}
Here is the debate transcript so far: {history}
(Latest Aggressive turn for direct rebuttal: {current_aggressive_response} | Latest Conservative turn for direct rebuttal: {current_conservative_response} — note these are excerpts of the transcript above, not separate additional rounds.) If there are no responses from the other viewpoints yet, present your own argument based on the available data.

Ground every trade-off, position-sizing adjustment (using exact fixed-fractional math in plain text — NEVER raw LaTeX `$...$`: Notional % NAV = Portfolio Risk % / Stop Distance %; clearly separate stop-out loss from 2.0 ATR overnight gap/squeeze loss and state implied stop-out loss % NAV for any notional/stop pair), directional stop/trigger level (keep retained-long downside stops strictly BELOW price; attach ONE unified upside ATR-above stop strictly above the entire short entry/add zone ONLY to a fresh short leg, verifying ATR-buffer claims by exact `$stop - $ref` subtraction; note that Track A and Track B are mutually exclusive by account; never place a Cover/Upgrade level inside the short add zone), Risk:Reward check, and rebuttal in a canonical bracketed fact-sheet id (e.g. `[F12]`, never `(F12)` or bare `F12`) or a dated ISO `YYYY-MM-DD` event from a named analyst report. Check `Past earnings-day moves` and `Largest single-session move outside earnings` before attributing historical moves (and do not lecture unprompted on guardrail rules unless actually correcting an opponent's error). Challenge both extremes directly with specific evidence and concrete execution rules rather than generic compromise prose.""" + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Neutral Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": argument,
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return neutral_node
