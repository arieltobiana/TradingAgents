"""Pydantic schemas used by agents that produce structured output.

The framework's primary artifact is still prose: each agent's natural-language
reasoning is what users read in the saved markdown reports and what the
downstream agents read as context.  Structured output is layered onto the
three decision-making agents (Research Manager, Trader, Portfolio Manager)
so that:

- Their outputs follow consistent section headers across runs and providers
- Each provider's native structured-output mode is used (json_schema for
  OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic)
- Schema field descriptions become the model's output instructions, freeing
  the prompt body to focus on context and the rating-scale guidance
- A render helper turns the parsed Pydantic instance back into the same
  markdown shape the rest of the system already consumes, so display,
  memory log, and saved reports keep working unchanged
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# LLMs sometimes write a placeholder string ("None", "N/A", ...) into an optional
# numeric field instead of omitting it. Coerce those to None so the structured
# call validates instead of erroring (#1058). Pydantic still parses real numeric
# strings ("189.5") to float.
_NULLISH_FLOAT = {"", "none", "n/a", "na", "null", "nil", "-", "tbd", "unknown"}


def _coerce_optional_float(value):
    """Normalise an LLM-written optional numeric field before validation.

    Three shapes show up in practice: a placeholder string ("None", "N/A") in
    place of an omitted value (#1058); a percentage where a price was asked for
    ("15%", #1288); and a human-formatted price ("$1,234.50"). A percentage
    cannot be salvaged into an absolute level -- reading "15%" as 15 would put a
    stop at $15 on a $600 stock -- so it is dropped like a placeholder, leaving
    one bad field to null out instead of failing the whole proposal. A formatted
    price is reduced to its number.

    Anything that is not a single number is dropped the same way. A range
    ("150-160") or a hedge ("around 150") would otherwise reach pydantic, fail
    validation, and discard the whole decision, losing every field the model got
    right along with the price.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in _NULLISH_FLOAT or text.endswith("%"):
        return None
    cleaned = text.replace(",", "").lstrip("$€£¥").strip()
    try:
        return float(cleaned)
    except ValueError:
        # Salvage a single leading price followed only by a parenthetical label
        # like "$27.39 (primary)" while still dropping ranges ("150-160") and hedges ("around 150").
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\([^()]*\)", cleaned)
        return float(m.group(1)) if m else None


_PAREN_FACT_ONLY = re.compile(r"\((F\d+(?:\s*(?:,|;|&|/|and|-|\u2013)\s*F?\d+)*)\)")
_PAREN_FACT_TRAILING = re.compile(r"\(([^()\n]+?),\s*(F\d+(?:\s*(?:,|;|&|/|and|-|\u2013)\s*F?\d+)*)\)")


def _normalize_fact_citations(text: str) -> str:
    """Canonicalize stray parenthesized '(F21)' or '(1.0x ATR, F24)' refs into '[F21]' / '(1.0x ATR) [F24]'."""
    if not text:
        return text
    text = _PAREN_FACT_ONLY.sub(r"[\1]", text)
    text = _PAREN_FACT_TRAILING.sub(r"(\1) [\2]", text)
    return text
# that is not a clean direction and day count is dropped rather than guessed at:
# a mis-read view would be scored as a call the model never made.
VIEW_DIRECTIONS = ("up", "down", "flat")
VIEW_MAX_DAYS = 252  # one trading year; further out is not a view anyone can settle
# "flat" is a claim that the move stays inside this band, either way: this many
# of the stock's own standard deviations over the horizon, from the daily
# volatility of the VIEW_VOL_WINDOW sessions up to the analysis date. A fixed
# percentage would be too tight for a volatile name over months and too loose
# for an index over days.
VIEW_FLAT_SD = 0.2
VIEW_VOL_WINDOW = 20


def _coerce_view_direction(value):
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text if text in VIEW_DIRECTIONS else None


def _coerce_view_days(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value.isdigit():
            return None
    try:
        days = float(value)
    except (TypeError, ValueError):
        return None
    if not days.is_integer() or not 1 <= days <= VIEW_MAX_DAYS:
        return None
    return int(days)


_BULLET_PREFIX = re.compile(r"^(?:[-•*]\s+)")


def _clean_bullet_item(text: str) -> str:
    return _BULLET_PREFIX.sub("", text.strip()).strip()


def _coerce_str_list(value) -> list[str]:
    """Coerce None/nullish, a single/JSON string, or a sequence into a clean list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in _NULLISH_FLOAT:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, list):
                value = parsed
            else:
                lines = [_clean_bullet_item(line) for line in stripped.splitlines()]
                return [line for line in lines if line and line.lower() not in _NULLISH_FLOAT]
        else:
            lines = [_clean_bullet_item(line) for line in stripped.splitlines()]
            return [line for line in lines if line and line.lower() not in _NULLISH_FLOAT]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = _clean_bullet_item(str(item))
            if s and s.lower() not in _NULLISH_FLOAT:
                out.append(s)
        return out
    return []


def _render_bullet_section(heading: str, items: list[str]) -> list[str]:
    if not items:
        return []
    return ["", f"**{heading}**:", *[f"- {item}" for item in items]]


def render_view(direction: str | None, days: int | None) -> str:
    """The ``**View**`` line, which the backtest parses back out of the decision log."""
    if direction is None or days is None:
        return "**View**: not provided"
    return f"**View**: {direction} over {days} trading day{'s' if days != 1 else ''}"


# ---------------------------------------------------------------------------
# Shared rating types
# ---------------------------------------------------------------------------


class PortfolioRating(StrEnum):
    """5-tier rating used by the Research Manager and Portfolio Manager."""

    BUY = "Buy"
    OVERWEIGHT = "Overweight"
    HOLD = "Hold"
    UNDERWEIGHT = "Underweight"
    SELL = "Sell"


class TraderAction(StrEnum):
    """3-tier transaction direction used by the Trader.

    The Trader's job is to translate the Research Manager's investment plan
    into a concrete transaction proposal: should the desk execute a Buy, a
    Sell, or sit on Hold this round.  Position sizing and the nuanced
    Overweight / Underweight calls happen later at the Portfolio Manager.
    """

    BUY = "Buy"
    HOLD = "Hold"
    SELL = "Sell"


# ---------------------------------------------------------------------------
# Research Manager
# ---------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    """Structured investment plan produced by the Research Manager.

    Hand-off to the Trader: the recommendation pins the directional view,
    the rationale captures which side of the bull/bear debate carried the
    argument, and the strategic actions translate that into concrete
    instructions the trader can execute against.
    """

    recommendation: PortfolioRating = Field(
        description=(
            "The investment recommendation. Exactly one of Buy / Overweight / "
            "Hold / Underweight / Sell. Conflicting arguments alone are not a "
            "reason to Hold: commit to the stronger side, sized by how "
            "decisively it wins. Choose Hold only when the evidence is still "
            "balanced after weighing, or too thin to support a call."
        ),
    )
    rationale: str = Field(
        description=(
            "Evidence-first synthesis of the deciding arguments from the bull/bear "
            "debate and all four analyst reports. Cite bracketed fact-sheet ids (e.g. [F12]) "
            "or dated figures/events from named analyst reports for every major point. "
            "Include an explicit valuation & cash-flow anchor citing available multiples "
            "(Forward P/E, Implied current-FY P/E, EV/Rev, P/B) and OCF vs capex/FCF "
            "whenever present on the fact sheet."
        ),
    )
    strategic_actions: str = Field(
        description=(
            "Concrete steps for the trader to implement the recommendation, "
            "including sizing guidance relative to a standard allocation, entry/exit "
            "trigger levels, and execution discipline. The research team does not "
            "see the caller's holdings; the trader and portfolio manager apply the "
            "actual position."
        ),
    )
    key_evidence: list[str] = Field(
        default_factory=list,
        description=(
            "3-6 concrete evidence items driving the recommendation; each cites a "
            "fact-sheet id (e.g. [F12]) or a dated number/event from a named analyst report."
        ),
    )
    dated_catalysts: list[str] = Field(
        default_factory=list,
        description=(
            "Upcoming dated catalysts or scheduled triggers (e.g. next earnings date, "
            "sector/company event) with expected direction or risk."
        ),
    )
    what_would_change_the_view: list[str] = Field(
        default_factory=list,
        description=(
            "ONLY invalidation, reversal, or rating-change triggers (concrete price "
            "levels, fundamental thresholds, or dated outcomes that would make you "
            "FLIP, UPGRADE, or DOWNGRADE this call). NEVER include trend-confirmation "
            "or add-to-position triggers."
        ),
    )

    @field_validator("key_evidence", "dated_catalysts", "what_would_change_the_view", mode="before")
    @classmethod
    def _coerce_lists(cls, v):
        return _coerce_str_list(v)


def render_research_plan(plan: ResearchPlan) -> str:
    """Render a ResearchPlan to markdown for storage and the trader's prompt context."""
    parts = [
        f"**Recommendation**: {plan.recommendation.value}",
        "",
        f"**Rationale**: {plan.rationale}",
        "",
        f"**Strategic Actions**: {plan.strategic_actions}",
    ]
    parts.extend(_render_bullet_section("Key Evidence", plan.key_evidence))
    parts.extend(_render_bullet_section("Dated Catalysts", plan.dated_catalysts))
    parts.extend(_render_bullet_section("What Would Change the View", plan.what_would_change_the_view))
    return _normalize_fact_citations("\n".join(parts))


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


class TraderProposal(BaseModel):
    """Structured transaction proposal produced by the Trader.

    The trader reads the Research Manager's investment plan and the analyst
    reports, then turns them into a concrete transaction: what action to
    take, the reasoning that justifies it, and the practical levels for
    entry, stop-loss, and sizing.
    """

    action: TraderAction = Field(
        description="The transaction direction. Exactly one of Buy / Hold / Sell.",
    )
    reasoning: str = Field(
        description=(
            "Concise, execution-focused case for this transaction anchored in the fact "
            "sheet ([F#] ids), price structure, ATR/volatility, and upcoming catalysts. "
            "Do NOT copy the Research Manager's rationale verbatim. Separate bearish "
            "execution cleanly into two tracks when holdings are unspecified: "
            "(1) Existing-long holders (trim levels + protective stop for any RETAINED "
            "long strictly BELOW price using ATR-below rows; ATR-above levels are upside "
            "pause-trim triggers, never retained-long stops); (2) Flat/new-capital accounts "
            "(stay zero-weight OR optional fresh short with upside stop strictly ABOVE entry "
            "by >=1x ATR). State implied Risk:Reward ratio against target_price, gap-execution "
            "fallback, and fixed-fractional sizing math (Notional % NAV = Portfolio Risk % / Stop %)."
        ),
    )
    execution_track: str | None = Field(
        default=None,
        description=(
            "Optional short ONE-LINE plain-text label (<=15 words, NEVER a JSON object or dict) "
            "naming which track entry_price/stop_loss/target_price belong to, e.g. "
            "'Track B — optional tactical short only; Track A retained-long stop is $29.92'."
        ),
    )
    entry_price: float | None = Field(
        default=None,
        description=(
            "Entry/execution price as an absolute number in the instrument's quote "
            "currency (e.g. 189.5), never a percentage or a range. Populate whenever an "
            "immediate market tranche or concrete limit entry is prescribed."
        ),
    )
    stop_loss: float | None = Field(
        default=None,
        description=(
            "Protective stop-loss as an absolute price in the instrument's quote "
            "currency (e.g. 172.0), never a percentage. For Buy/long OR a retained-long "
            "stop on an Underweight trim, stop_loss sits strictly BELOW entry_price (and moving "
            "a long stop lower WIDENS risk, never 'tightens' it); ONLY for a fresh short does "
            "stop_loss sit strictly ABOVE entry_price (by >=1x ATR measured from entry_price). "
            "Never place an upside stop on a retained long."
        ),
    )
    target_price: float | None = Field(
        default=None,
        description=(
            "Optional directional target price in the instrument's quote currency "
            "(strictly below entry for Sell/Underweight, strictly above for Buy/Overweight) "
            "so Risk:Reward (|entry - target| / |stop - entry|) can be stress-tested."
        ),
    )
    position_sizing: str | None = Field(
        default=None,
        description=(
            "Risk-budgeted position size using exact fixed-fractional math: "
            "'X% NAV (~Y% stop-out loss at Z% stop; ~W% loss on a 2x ATR gap)'. "
            "CRITICAL: the fact sheet's 1.0/1.5/2.0 ATR sizing rows (e.g. 6.9%, 4.6%, 3.5%) "
            "are MAX POSITION NOTIONAL % NAV for a 1.0% NAV loss — NEVER write "
            "'stop-out loss <= 4.6% NAV' (write 'position notional <= 4.6% NAV so stop-out loss <= 1.0% NAV')."
        ),
    )
    key_evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Always leave empty [] — the Research Manager and Portfolio Manager own Key Evidence; "
            "the Trader focuses strictly on execution levels, sizing, and timing."
        ),
    )
    dated_catalysts: list[str] = Field(
        default_factory=list,
        description="Upcoming dated events (e.g. earnings date, macro/sector catalyst) that affect trade timing.",
    )
    what_would_change_the_view: list[str] = Field(
        default_factory=list,
        description=(
            "ONLY trade-invalidation or reversal triggers with directional labels "
            "(e.g. 'Upgrade/Cover if...'). NEVER include confirmation triggers, and NEVER "
            "cite a price beyond stop_loss as occurring 'before the stop is hit'."
        ),
    )

    @field_validator("execution_track", mode="before")
    @classmethod
    def _clean_execution_track(cls, v):
        if v is None:
            return None
        if isinstance(v, dict):
            return None
        text = str(v).strip()
        if not text or text.lower() in _NULLISH_FLOAT:
            return None
        # Never dump a minified JSON object into markdown if a model mis-fills this field.
        if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
            return None
        return text

    @field_validator("entry_price", "stop_loss", "target_price", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)

    @field_validator("key_evidence", "dated_catalysts", "what_would_change_the_view", mode="before")
    @classmethod
    def _coerce_lists(cls, v):
        return _coerce_str_list(v)


def render_trader_proposal(proposal: TraderProposal) -> str:
    """Render a TraderProposal to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line is
    preserved for backward compatibility with the analyst stop-signal text
    and any external code that greps for it.
    """
    parts = [
        f"**Action**: {proposal.action.value}",
        "",
        f"**Reasoning**: {proposal.reasoning}",
    ]
    if proposal.execution_track:
        parts.extend(["", f"**Execution Track**: {proposal.execution_track}"])
    # Named even when absent, so a reader can tell a level the trader chose not
    # to give from one the schema never asked for.
    for label, value in (("Entry Price", proposal.entry_price),
                         ("Stop Loss", proposal.stop_loss),
                         ("Position Sizing", proposal.position_sizing)):
        parts.extend(["", f"**{label}**: {value if value is not None and value != '' else 'not provided'}"])
    if proposal.target_price is not None:
        parts.extend(["", f"**Target Price**: {proposal.target_price}"])
    parts.extend(_render_bullet_section("Key Evidence", proposal.key_evidence))
    parts.extend(_render_bullet_section("Dated Catalysts", proposal.dated_catalysts))
    parts.extend(_render_bullet_section("What Would Change the View", proposal.what_would_change_the_view))
    parts.extend([
        "",
        f"FINAL TRANSACTION PROPOSAL: **{proposal.action.value.upper()}**",
    ])
    return _normalize_fact_citations("\n".join(parts))


# ---------------------------------------------------------------------------
# Portfolio Manager
# ---------------------------------------------------------------------------


class PortfolioDecision(BaseModel):
    """Structured output produced by the Portfolio Manager.

    The model fills every field as part of its primary LLM call; no separate
    extraction pass is required. Field descriptions double as the model's
    output instructions, so the prompt body only needs to convey context and
    the rating-scale guidance.
    """

    rating: PortfolioRating = Field(
        description=(
            "The final position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell, picked based on the analysts' debate. "
            "Conflicting arguments alone are not a reason to Hold: commit to the "
            "stronger side, sized by how decisively it wins. Choose Hold only "
            "when the evidence is still balanced after weighing, or too thin to "
            "support a call."
        ),
    )
    executive_summary: str = Field(
        description=(
            "A concise, scannable action plan formatted in 3-4 short paragraphs (separated by "
            "blank lines: Track A, Track B, Sizing & Target — NEVER one giant wall-of-text "
            "paragraph; no raw LaTeX or ALL-CAPS prompt jargon) covering: (1) mutually exclusive "
            "two-track bearish execution — Track A (Existing Longs): NBBO-collared open de-risking "
            "down to an Underweight target weight (strictly below the 1.0% NAV max-risk ceiling) "
            "+ secondary strength trims + ONE unambiguous OMS downside stop; Track B (Flat/New "
            "Capital): zero-weight default OR optional failed-bounce tactical short with locate/"
            "borrow ceiling, put-spread fallback (tenor + max debit), weekday limit expiry, and "
            "one unified upside stop; (2) observable gap fallbacks for both tracks; (3) exact "
            "fixed-fractional sizing; (4) directional Price Target, Risk:Reward, and pre-earnings horizon."
        ),
    )
    investment_thesis: str = Field(
        description=(
            "Fresh, scannable final synthesis formatted in 3-4 short paragraphs (separated by "
            "blank lines: Technicals & Sector Peers, Fundamentals & Cash Flow, Valuation & Target, "
            "Risk Debate & Provenance — NEVER one unbroken wall-of-text paragraph) anchored in "
            "canonical bracketed [F#] ids. Preserve BOTH sides' fundamentals, sector peer "
            "divergence (e.g. outperforming vs lagging peers from News Report), post-drawdown "
            "insider sales, consensus revenue/EPS ramp, beta/vol/non-earnings gap move, primary "
            "SEC filings vs secondary press vs [Unverified retail chatter], and what the Risk Debate changed."
        ),
    )
    key_evidence: list[str] = Field(
        default_factory=list,
        description=(
            "3-6 concrete evidence items driving the final decision (including valuation/consensus "
            "and cash-flow context when present); each cites a bracketed fact-sheet id (e.g. [F12]) "
            "or a dated number/event from a named analyst report."
        ),
    )
    dated_catalysts: list[str] = Field(
        default_factory=list,
        description=(
            "Upcoming dated catalysts or decision checkpoints (e.g. next earnings date, "
            "company/sector events) with concrete ISO dates and expected impact."
        ),
    )
    what_would_change_the_view: list[str] = Field(
        default_factory=list,
        description=(
            "ONLY invalidation, reversal, or rating-change triggers (concrete price "
            "levels, fundamental thresholds, or dated outcomes that would make you FLIP "
            "or UPGRADE/DOWNGRADE this rating). NEVER include confirmation or add-to-position triggers."
        ),
    )
    price_target: float | None = Field(
        default=None,
        description=(
            "YOUR OWN directional target price as a bare float in the instrument's quote currency "
            "over time_horizon (e.g. 27.39 — never a string with notes): MUST be strictly BELOW "
            "Latest close for Sell/Underweight/down calls and strictly ABOVE Latest close for "
            "Buy/Overweight/up calls. Whenever executive_summary states a numeric Price Target, "
            "you MUST set price_target to that exact same float (never leave it None!). NEVER copy "
            "Wall Street's analyst consensus target when your thesis disagrees with Street consensus."
        ),
    )
    time_horizon: str | None = Field(
        default=None,
        description="Optional recommended holding period, e.g. '3-6 months'.",
    )
    view_direction: Literal["up", "down", "flat"] | None = Field(
        default=None,
        description=(
            "Where you expect the stock's own price to go over view_horizon_days "
            "trading days from the analysis date: up, down, or flat (a move smaller "
            f"than {VIEW_FLAT_SD} of the stock's own standard deviation over that horizon, "
            f"from its last {VIEW_VOL_WINDOW} sessions' volatility, either way). This is a forecast "
            "about the stock, independent of "
            "the rating's portfolio framing: a Hold or an Underweight can still "
            "expect up. It is scored against the realized price at that horizon."
        ),
    )
    view_horizon_days: int | None = Field(
        default=None,
        description=(
            "The horizon of view_direction as a whole number of trading days, from "
            f"1 to {VIEW_MAX_DAYS} (about 21 per month), e.g. 20."
        ),
    )
    option_contract: str | None = Field(
        default=None,
        description=(
            "Only when the run asks which option to buy: the chosen candidate's OCC "
            "symbol exactly as the fact sheet lists it (e.g. IREN261120C00049000), or "
            "'none' when no contract should be bought. Leave empty otherwise."
        ),
    )
    option_limit_price: float | None = Field(
        default=None,
        description="Only with an option_contract: the most to pay per share, at or below the ask.",
    )
    option_plan: str | None = Field(
        default=None,
        description=(
            "Only with an option_contract: size (as a share of what you would put in the "
            "stock), the exit plan (profit target on the option, a time stop before "
            "expiry, what to do before earnings) and why this strike and expiry beat "
            "the other candidates."
        ),
    )

    @field_validator("price_target", "option_limit_price", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)

    @field_validator("view_direction", mode="before")
    @classmethod
    def _junk_direction_to_none(cls, v):
        return _coerce_view_direction(v)

    @field_validator("view_horizon_days", mode="before")
    @classmethod
    def _junk_days_to_none(cls, v):
        return _coerce_view_days(v)

    @field_validator("key_evidence", "dated_catalysts", "what_would_change_the_view", mode="before")
    @classmethod
    def _coerce_lists(cls, v):
        return _coerce_str_list(v)


def render_pm_decision(decision: PortfolioDecision, *, include_option: bool = True) -> str:
    """Render a PortfolioDecision back to the markdown shape the rest of the system expects.

    Memory log, CLI display, and saved report files all read this markdown,
    so the rendered output preserves the exact section headers (``**Rating**``,
    ``**Executive Summary**``, ``**Investment Thesis**``) that downstream
    parsers and the report writers already handle.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Executive Summary**: {decision.executive_summary}",
        "",
        f"**Investment Thesis**: {decision.investment_thesis}",
    ]
    parts.extend(_render_bullet_section("Key Evidence", decision.key_evidence))
    parts.extend(_render_bullet_section("Dated Catalysts", decision.dated_catalysts))
    parts.extend(_render_bullet_section("What Would Change the View", decision.what_would_change_the_view))
    # Named even when absent: a missing line reads as a field nobody asked for,
    # so a reader cannot tell "no target" from "target not reported".
    target = decision.price_target if decision.price_target is not None else "not provided"
    parts.extend(["", f"**Price Target**: {target}"])
    parts.extend(["", f"**Time Horizon**: {decision.time_horizon or 'not provided'}"])
    parts.extend(["", render_view(decision.view_direction, decision.view_horizon_days)])
    if include_option and decision.option_contract:
        limit = decision.option_limit_price
        parts.extend(["", f"**Option**: {decision.option_contract}"
                      + (f" (limit {limit:.2f} per share)" if limit is not None else "")])
        if decision.option_plan:
            parts.extend(["", f"**Option Plan**: {decision.option_plan}"])
    return _normalize_fact_citations("\n".join(parts))


# ---------------------------------------------------------------------------
# Sentiment Analyst
# ---------------------------------------------------------------------------


class SentimentBand(StrEnum):
    """Discrete sentiment direction produced by the Sentiment Analyst.

    Six tiers keep the signal granular enough to be actionable while remaining
    small enough for every provider to map reliably from its JSON output.
    """

    BULLISH = "Bullish"
    MILDLY_BULLISH = "Mildly Bullish"
    NEUTRAL = "Neutral"
    MIXED = "Mixed"
    MILDLY_BEARISH = "Mildly Bearish"
    BEARISH = "Bearish"


class SentimentReport(BaseModel):
    """Structured sentiment report produced by the Sentiment Analyst.

    Replaces the previous free-form prose output so downstream consumers
    (dashboards, audit logs, PDF renderers, other agents) can read
    ``overall_band`` and ``overall_score`` without maintaining fragile regex
    fallbacks that drift with every model release. ``narrative`` preserves the
    rich source-by-source analysis; ``render_sentiment_report`` prepends a
    deterministic header so the saved report stays human-readable.
    """

    overall_band: SentimentBand = Field(
        description=(
            "Overall sentiment direction. Exactly one of: "
            "Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. "
            "Use Mixed when sources point in clearly different directions. "
            "Use Neutral only when all sources are genuinely silent or non-committal."
        ),
    )
    overall_score: float = Field(
        ge=0.0,
        le=10.0,
        description=(
            "Numeric sentiment intensity on a 0–10 scale. "
            "0 = maximally bearish, 5 = neutral, 10 = maximally bullish. "
            "Guideline for consistency with overall_band: "
            "Bullish ~6.5–10, Mildly Bullish ~5.5–6.4, Neutral/Mixed ~4.5–5.5, "
            "Mildly Bearish ~3.5–4.4, Bearish ~0–3.4. "
            "Only the 0–10 bounds are enforced."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "Confidence in the assessment based on data quality and sample size. "
            "Use 'low' when one or more sources returned a placeholder or fewer "
            "than 5 data points; 'medium' when data is present but sparse; "
            "'high' when all three sources returned substantive data."
        ),
    )
    narrative: str = Field(
        description=(
            "Full sentiment report covering, in order: "
            "(1) source-by-source breakdown centered on StockTwits/Reddit retail positioning, "
            "message counts, ratios, notable dated posts, and verified fact-sheet positioning "
            "benchmarks (cite bracketed [F#] ids) — limit institutional Yahoo headline tone "
            "commentary to <=3 sentences without recapping individual articles; "
            "(2) cross-source divergences and alignments; "
            "(3) dominant narrative themes; "
            "(4) dated catalysts and risks — strictly separate confirmed fact-sheet/press "
            "catalysts from '[Unverified StockTwits/Reddit claim]' items (never present retail "
            "chatter about SEC filings or ATMs as confirmed corporate filings); "
            "(5) a markdown table summarising key sentiment signals, direction, source, date, "
            "and supporting evidence (using bracketed [F#] ids)."
        ),
    )


def render_sentiment_report(report: SentimentReport) -> str:
    """Render a SentimentReport to the markdown shape the rest of the system expects.

    The structured header (band + score + confidence) is prepended to the
    narrative so the saved report is both human-readable and machine-parseable
    without regex.
    """
    return "\n".join([
        f"**Overall Sentiment:** **{report.overall_band.value}** "
        f"(Score: {report.overall_score:.1f}/10)",
        f"**Confidence:** {report.confidence.capitalize()}",
        "",
        report.narrative,
    ])
