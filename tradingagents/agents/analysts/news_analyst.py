import os

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.facts import market_and_calendar_fact_sheet_block
from tradingagents.agents.tools import (
    get_global_news,
    get_macro_indicators,
    get_news,
    get_prediction_markets,
)

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_news,
    get_global_news,
    get_macro_indicators,
    get_prediction_markets,
)


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        asset_label = "company" if asset_type == "stock" else "asset"
        instrument_context = get_instrument_context_from_state(state)
        fact_block = market_and_calendar_fact_sheet_block(state)
        fact_section = f"\n\n{fact_block}\n" if fact_block else ""
        fred_guidance = (
            "Use get_macro_indicators(indicator, curr_date, look_back_days) for FRED macro data "
            "(e.g. 'cpi', 'core_pce', 'unemployment', 'fed_funds_rate', '10y_treasury', 'yield_curve') "
            "only where it directly affects this instrument's sector or financing. "
            if os.getenv("FRED_API_KEY")
            else "Note: FRED_API_KEY is not configured in this environment; do not call get_macro_indicators, and include one concise line under a `Data Gaps:` note stating that FRED macro indicators were unavailable (never write meta-chatter like 'skipped per instructions'). "
        )

        system_message = (
            f"You are a news researcher focused first on company- and sector-specific catalysts for the {asset_label} under analysis.\n"
            f"Tools to use:\n"
            f"- Call get_news(start_date, end_date) for recent news about this {asset_label} (prefer a 7-14 day window ending on {current_date}).\n"
            f"- Call get_global_news(curr_date, look_back_days, limit, query) WITH a company-, peer-, or industry-specific query (for example the company's name, sector, or key competitors/customers) so you retrieve sector and peer read-throughs rather than generic market headlines; optionally make at most one broad macro pull only if directly relevant.\n"
            f"- {fred_guidance}\n"
            f"- Optionally call get_prediction_markets(topic, limit) for live probabilities directly tied to this {asset_label}'s sector or macro rate path.\n"
            "Tool discipline: if any tool returns DATA_UNAVAILABLE, NO_DATA_AVAILABLE, or reports that a source is unconfigured or withheld for a historical date, accept that gap once and NEVER retry that tool with different dates or parameters.\n\n"
            "Formatting & accuracy rules: write clean final copy with ZERO conversational preamble, ZERO inline chain-of-thought self-corrections (never write '... wait, use correctly:'), and ZERO meta-chatter mentioning dropped articles or formatting guidance (simply omit clickbait/human-interest listicles silently); beside EVERY quoted headline percentage (e.g. 'dips 80%' or 'down 33%'), anchor it to exact fact-sheet dollar/target levels (`[F1]` latest close, `[F9]` 52-week high, analyst target mean); distinguish secondary aggregator/blog commentary (Simply Wall St., TIKR, 24/7 Wall St., Zacks, MarketBeat) from primary company press releases or SEC filings — NEVER call an aggregator headline 'the company confirmed' unless a primary filing (check the fact sheet's `Recent SEC filings` row!) or dated company press release is cited, and NEVER attribute earlier price drops to a later-dated headline; cite fact-sheet rows strictly in bracketed comma format (`[F57, F58]`, never `(F57)` or `[F57/F58]`); use strict ISO `YYYY-MM-DD` dates everywhere and keep named executives/sources consistent.\n\n"
            "Required report sections (keep it concrete, dated, and specific to this ticker — a reader should never be able to paste this report onto another stock):\n"
            "1. **What Changed (Dated Company Developments & Recent SEC Filings)**: list the specific company news items with their exact `Published: YYYY-MM-DD` dates, sources (explicitly tagging secondary commentary vs primary company release), and concrete numbers/names, AND summarize any material filings from the fact sheet's `Recent SEC filings` row (e.g. PRE 14A, 8-K, S-3, 424B5, 10-Q) with their exact filing dates and `[F#]` citation. If company news was unavailable, state that in one line and move on.\n"
            "2. **Company-Specific Sector, Peer & Macro Impact**: tie any peer, industry, or macro headlines explicitly to this company's business model, margins, or financing — omit generic world-news filler. Keep your sector-wide vs idiosyncratic diagnosis internally consistent across bullets (remember: relative performance vs SPY isolates broad-market beta, whereas sector peers isolate sector de-rating vs company-specific weakness; only compare returns over identical windows).\n"
            "3. **Next Scheduled Catalyst & Date**: state the next earnings report date/timing (cite the fact sheet [F#] id if shown below) and any other upcoming dated events.\n"
            "4. **Summary Table**: append a concise Markdown table of dated catalysts/developments (Date, Source, Event, Implication for Ticker)."
            + fact_section
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " Report what your tools support; another agent decides the trade."
                    " You have access to the following tools: {tool_names}."
                    " Today's date is {current_date}; treat it as 'now' for all analysis and tool-call date ranges. {instrument_context}\n"
                    "{system_message}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in TOOLS]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        result, report = take_turn(prompt, llm, TOOLS, state["messages"])

        return {
            "messages": [result],
            "news_report": report,
        }

    return news_analyst_node
