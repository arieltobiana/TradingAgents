from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.facts import market_and_calendar_fact_sheet_block
from tradingagents.agents.tools import get_indicators, get_stock_data, get_verified_market_snapshot

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_stock_data,
    get_indicators,
    get_verified_market_snapshot,
)


def create_market_analyst(llm):

    def market_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = get_instrument_context_from_state(state)
        fact_block = market_and_calendar_fact_sheet_block(state)
        fact_section = f"\n\n{fact_block}\n" if fact_block else ""

        system_message = (
            "You are a technical market analyst. Produce a ticker-specific technical report grounded in exact dates, prices, volume, volatility, and relative strength — do NOT include textbook definitions of indicators or a generic 'Selected Indicators & Rationale' section.\n\n"
            "Allowed `get_indicators` parameter names (choose up to 6-8 complementary indicators): "
            "`close_10_ema`, `close_50_sma`, `close_200_sma`, `macd`, `macds`, `macdh`, `rsi`, `boll`, `boll_ub`, `boll_lb`, `atr`, `vwma`.\n"
            "Workflow: call `get_stock_data` first, then `get_indicators` for your chosen indicators, and ALWAYS call `get_verified_market_snapshot` before writing the final report. Treat `get_verified_market_snapshot` (and the fact sheet below, if shown, citing strictly in canonical bracketed comma format like `[F12]` or `[F12, F13]` — NEVER `(F12)`, `[F12/F13]`, bare `F27`, or prose/placeholders inside `[F...]` brackets) as the source of truth for exact OHLCV, price levels, returns, benchmark relative performance, and ATR stops. Flag any discrepancy rather than inventing reconciled numbers. Use strict ISO `YYYY-MM-DD` dates everywhere (never month names like 'Sep 1' or yearless '11-05'). Double-check chronology against `Past earnings-day moves` before naming any prior/next earnings report relative to a historical bar, state distance-from-high directionality cleanly ('current close is -X% below the $Y high', never 'the $Y high is -X% below current close'), and copy `Next earnings report` verbatim including its 4-digit year.\n\n"
            "Required report sections:\n"
            "1. **Trend Regime & Relative Strength**: current price vs 10-EMA / 50-SMA / 200-SMA, multi-horizon returns (1d/5d/20d/60d) and relative performance vs benchmark (cite `[F#]` ids if shown below).\n"
            "2. **Concrete Price Structure (Dated Levels)**: specific swing highs/lows, breakout/breakdown dates with volume confirmation, and exact support/resistance levels. Cross-check EVERY major single-day move or volume spike date against the fact sheet's `Past earnings-day moves` row (`[F#]`) and explicitly tag whether that bar occurred on/adjacent to an earnings release or outside earnings (citing `Largest single-session move outside earnings` when shown).\n"
            "3. **Momentum, Volatility & Risk Levels**: RSI/MACD/Bollinger/VWMA readings, ATR(14) as % of price, annualized volatility, explicit 1x/1.5x/2x ATR stop references, and earnings volatility context (always include the MOST RECENT earnings reaction date first from the fact sheet rather than skipping it).\n"
            "4. **Key Levels Table**: append a concise Markdown table of concrete technical levels, dates, and action triggers."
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
            "market_report": report,
        }

    return market_analyst_node
