from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.facts import fact_sheet_block
from tradingagents.agents.tools import (
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
    get_insider_transactions,
)

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_insider_transactions,
)


def create_fundamentals_analyst(llm):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = get_instrument_context_from_state(state)

        system_message = (
            "You are a fundamental equity analyst. Produce a rigorous, dated, company-specific fundamental report focused on what actually drives this company's earnings power, balance-sheet risk, and valuation — avoid generic business descriptions or filler.\n"
            "Tools to use: `get_fundamentals` for quote overview and multiples, `get_income_statement`, `get_balance_sheet`, and `get_cashflow` for filed quarterly and annual financial statements, and `get_insider_transactions` for dated insider buying/selling.\n\n"
            "Required report sections (cite fact-sheet `[F#]` ids and exact period-end dates on every metric):\n"
            "1. **Revenue, Margin & Earnings Trajectory**: quarterly and annual progression, gross/operating margins, net income vs cash flow, and consensus estimates/surprises/revisions (`[F#]`).\n"
            "2. **Balance Sheet, Working Capital & Dilution**: cash vs debt, DSO/receivables vs revenue (`[F#]`), deferred revenue/prepayments, capex vs OCF/FCF, R&D/SBC, share-count dilution (`[F#]`), AND inspect the fact sheet's `Recent SEC filings` row (`[F#]`) including exhibit codes (`EX-1.1` underwriting/sales agreement, `EX-5.1` legal opinion, `S-3`, `424B5`, `PRE 14A`) to flag any post-quarter-end capital-markets or share-authorization filings as active dilution/balance-sheet staleness signals.\n"
            "3. **Valuation, Short Interest & Street Positioning**: Market cap, EV, Trailing P/E, Implied current-FY P/E vs Forward P/E (next FY) — explicitly highlight any large current-FY to next-FY EPS ramp embedded in the forward multiple — plus P/S, EV/Rev, EV/EBITDA, P/B, short interest, analyst targets vs current price, and Street ratings (`[F#]`).\n"
            "4. **Insider Activity & Upcoming Fundamental Catalyst**: dated Form 4 activity (`[F#]`), next earnings date and historical earnings-day reactions (`[F#]`), and the key fundamental thesis risks.\n"
            "5. **Summary Table**: append a concise Markdown table of key fundamental metrics, period dates, values, and `[F#]` citations.\n\n"
            "Before comparing any two figures or quoting a growth rate, use the fact sheet below"
            " instead of computing it from the statements yourself. Write clean institutional prose"
            " without meta-phrases like 'per sourcing rules' or repeating 'not on the fact sheet'.\n\n"
            + fact_sheet_block(state)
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
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
