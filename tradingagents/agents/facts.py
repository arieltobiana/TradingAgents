"""The fact sheet in the agents' prompts, and the check on the final decision.

Two halves of one rule — the model reads and writes, code computes:

* :func:`fact_sheet_block` puts the code-computed facts (see
  ``dataflows/vendors/yahoo/facts.py``) in front of every agent that argues or
  decides, with the instruction to cite them rather than derive their own
  growth rates and comparisons.
* :func:`create_fact_checker` runs after the Portfolio Manager. It extracts
  every percentage and multiple the decision states and sorts each into one of
  four classes: *verified* (it cites a fact id and agrees with it, or matches a
  fact's value and direction), *from a report* (it appears only in an analyst
  report, which is itself model-written, so it is sourced but not checked),
  *proposal* (a trim fraction, a size, an ATR multiple for a stop) and
  *unsupported* (anything else, including a comparison that cites no fact).
  Unsupported numbers get one revision pass; whatever remains is listed under
  the decision, so an unverified number is never presented as a checked one.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from datetime import date as _date
from typing import Any

from tradingagents.agents.context import get_language_instruction
from tradingagents.agents.rating import is_review, parse_rating

logger = logging.getLogger(__name__)

FACT_RULES = (
    "Rules for numbers and evidence:\n"
    "1. For any growth rate, ratio, comparison between two figures, valuation multiple, consensus "
    "estimate, or price level present on the fact sheet, use the fact sheet value and cite its id, e.g. [F12].\n"
    "2. Do not compute a growth rate or compare two growth rates yourself. If the fact sheet "
    "does not have it, say it is not available.\n"
    "3. A percentage change and a multiple are different things: +371.6% growth is 4.72x the "
    "base, not 471.6% or 470%. Copy whichever form the fact sheet states.\n"
    "4. Evidence hierarchy:\n"
    "   - If a report or argument conflicts with the fact sheet, the fact sheet is right; say so.\n"
    "   - Primary analyst reports (Fundamentals, Market, News) sourced from SEC filings, exchanges, or "
    "financial press (and not contradicting the fact sheet) ARE legitimate evidence — cite them by report "
    "name and ISO date (e.g. 'News Report, 2026-12-12') rather than dismissing them as 'unverified color'. "
    "Distinguish secondary press/aggregator blogs (e.g. Simply Wall St., TIKR, 24/7 Wall St., Zacks, MarketBeat) "
    "from primary company press releases or SEC filings — never call an aggregator headline 'the company confirmed' "
    "unless a dated primary filing or press release is cited, and never attribute an earlier price drop to a "
    "later-dated headline.\n"
    "   - Social Media Sentiment retail posts (StockTwits/Reddit) about SEC filings, ATM offerings, or "
    "share authorizations that are NOT corroborated by SEC EDGAR, the fact sheet's `Recent SEC filings` row, "
    "or financial press MUST be labeled '[Unverified retail chatter]' and NEVER promoted to confirmed filings "
    "or load-bearing invalidation triggers (if a filing date/form appears in `Recent SEC filings` on the fact "
    "sheet, confirm ONLY the filing date, form type, and listed exhibits by `[F#]` — NEVER confirm a retail-alleged "
    "purpose such as 'to raise authorized shares' or unfiled dollar/share terms unless corroborated by a primary "
    "filing or press release; tag those as '[Unverified retail detail]').\n"
    "   - A claim covered by neither the fact sheet nor a sourced analyst report is UNVERIFIED, not false: "
    "say it is unverified and weigh it by how plausible it is. Do not treat its absence from the sheet as "
    "evidence against it.\n"
    "5. When a sentence compares two figures (faster, slower, outpaced, more than), cite the "
    "fact that states the comparison (or the named analyst report if the metric is not on the fact sheet). "
    "Never compare returns across mismatched time horizons (e.g. a 60-session drawdown against a peer's "
    "single-day move); only compare returns over identical windows.\n"
    "6. Format fact-sheet citations strictly in brackets with commas, e.g. [F12] or [F12, F13] "
    "(never bare F12/F13 or parentheses like (F12)). Copy ISO YYYY-MM-DD dates — including the exact "
    "4-digit year (e.g. 2027-02-25, never defaulting Q1 dates to the prior year) — verbatim from the fact sheet."
)


def _display(fact: Mapping[str, Any]) -> str:
    # Rendering lives with the Fact dataclass; import lazily so this module does
    # not pull the data layer into agents that never render a sheet.
    from tradingagents.dataflows.vendors.yahoo.facts import Fact
    return Fact(**fact).display()


def render_fact_sheet(sheet: Mapping[str, Any] | None) -> str:
    """Markdown table of the facts, or an explicit notice that there are none."""
    facts = list((sheet or {}).get("facts") or [])
    if not facts:
        return ("FACT SHEET: not available in this run. Treat every growth rate and comparison "
                "in the reports as unverified.")
    lines = ["FACT SHEET (computed in code from the raw data; authoritative)", "",
             "| ID | Fact | Value |", "|---|---|---:|"]
    for f in facts:
        lines.append(f"| {f['id']} | {f['label']} | {_display(f)} |")
    sources = sorted({f["source"] for f in facts})
    lines += ["", "Sources: " + "; ".join(sources) + "."]
    gaps = (sheet or {}).get("gaps") or []
    if gaps:
        lines.append("Not computed (data unavailable, not zero): " + ", ".join(gaps) + ".")
    return "\n".join(lines)


def option_task_block(state: Mapping[str, Any]) -> str:
    """The option question for the agents that decide, or '' when the run has none."""
    side = state.get("option_question")
    if not side:
        return ""
    return f"""THE QUESTION FOR THIS RUN: which {side} to buy on this stock, if any.
Answer with ONE contract from the fact sheet's "Candidate" rows (cite its F id and write its OCC symbol exactly as listed), or say plainly that no {side} should be bought. Weigh, from the fact sheet:
- the expiry against the next earnings report ("spans earnings"), and the priced move against the stock's past earnings-day moves;
- the breakeven move against the 1-standard-deviation move (a ratio above 1x needs more than a typical move just to break even);
- time decay: theta as a % of the premium per day, against how long the thesis needs;
- liquidity: the spread and open interest;
- whether options are cheap or dear: IV30 against realized volatility, and IV rank when it is available;
- any row marked SOURCES DISAGREE.
For earnings, compare the "earnings-day move implied by options" with the stock's past earnings-day moves; the per-expiry straddle figures price the WHOLE period, not the report.
A {side} is a bet on direction AND timing. If the stock view does not point that way within the contract's life, "none" is the right answer. State the limit price (at or below the ask), the size as a share of what you would put in the stock, the exit plan (a profit target on the option, a time stop before expiry, what to do before earnings), and why this strike and expiry beat the other candidates. The most you can lose is the premium paid.
Put the answer on its own line, exactly: "**Option**: <OCC symbol> (limit <price> per share)" or "**Option**: none"."""


def fact_sheet_block(state: Mapping[str, Any]) -> str:
    """The fact sheet plus the rules for using it, for insertion into a prompt."""
    return render_fact_sheet(state.get("fact_sheet")) + "\n\n" + FACT_RULES


def market_and_calendar_fact_sheet_block(state: Mapping[str, Any]) -> str:
    """Scoped price, benchmark, and earnings/calendar rows of the fact sheet, preserving original F# IDs."""
    sheet = state.get("fact_sheet") or {}
    facts = list(sheet.get("facts") or [])
    if not facts:
        return ""
    scoped = [
        f for f in facts
        if (
            str(f.get("source", "")).startswith("daily bars")
            or "calendar" in str(f.get("source", "")).lower()
            or "earnings" in str(f.get("label", "")).lower()
            or "earnings" in str(f.get("source", "")).lower()
            or "analyst price target" in str(f.get("label", "")).lower()
            or "analyst mean target" in str(f.get("label", "")).lower()
            or "recent sec filings" in str(f.get("label", "")).lower()
        )
    ]
    if not scoped:
        return ""
    lines = [
        "FACT SHEET — PRICE, BENCHMARK & EARNINGS EVENTS (authoritative; cite by [F#] id)",
        "",
        "| ID | Fact | Value |",
        "|---|---|---:|",
    ]
    for f in scoped:
        lines.append(f"| {f['id']} | {f['label']} | {_display(f)} |")
    lines += [
        "",
        "Citation & date rule: cite rows strictly as [F12] or [F12, F13] (never (F12) or [F12/F13]), "
        "and copy ISO dates including the exact 4-digit year verbatim (never default next-year Q1 dates to the current year).",
    ]
    return "\n".join(lines)


def positioning_fact_sheet_block(state: Mapping[str, Any]) -> str:
    """Scoped positioning, Street consensus, short interest, and catalyst rows for Sentiment Analyst."""
    sheet = state.get("fact_sheet") or {}
    facts = list(sheet.get("facts") or [])
    if not facts:
        return ""
    keywords = (
        "latest close",
        "latest bar date",
        "short interest",
        "beta",
        "analyst price target",
        "analyst mean target",
        "wall street analyst",
        "eps revisions",
        "consensus revenue growth",
        "implied sequential revenue",
        "next earnings",
        "next scheduled earnings",
        "relative performance vs",
        "recent sec filings",
    )
    scoped = [f for f in facts if any(k in str(f.get("label", "")).lower() for k in keywords)]
    if not scoped:
        return ""
    lines = [
        "FACT SHEET — POSITIONING, CONSENSUS & CATALYST BENCHMARKS (authoritative; cite by [F#] id)",
        "",
        "| ID | Fact | Value |",
        "|---|---|---:|",
    ]
    for f in scoped:
        lines.append(f"| {f['id']} | {f['label']} | {_display(f)} |")
    lines += [
        "",
        "Citation rule: cite rows strictly in brackets as [F12] or [F12, F13] (including inside summary tables).",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ checking

# A number: thousands separators, or a decimal comma (one or two digits, as
# written in most non-English locales), or a decimal point.
_NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+,\d{1,2}(?![\d,])|\d+(?:\.\d+)?)"
_UNIT = r"(?:%|\s?per\s?cent\b|\s?percent\b|x\b|×|\s?times\b|-?fold\b)"
_CLAIM = re.compile(
    rf"(?<![\w.,])(?P<a>{_NUM})"
    rf"(?:\s*(?:%|percent)?\s*(?:-\s*to\s*-|-|–|—|to)\s*(?P<b>{_NUM}))?"
    rf"\s*(?P<unit>{_UNIT})",
    re.IGNORECASE,
)
# "[F12]", "[F14, F15]", "[F12/F13]", "[F27 and F28]", "[F20-F22]".
_CITE = re.compile(r"\[(F\d+(?:\s*(?:,|;|&|/|and|-|\u2013)\s*F?\d+)*)\]")
_CITE_RANGE = re.compile(r"F?(\d+)\s*(?:-|\u2013)\s*F?(\d+)")
_CITE_WINDOW = 120


def _cited_ids(text: str) -> list[int]:
    ids: list[int] = []
    for group in _CITE.findall(text):
        pos = 0
        for rm in _CITE_RANGE.finditer(group):
            for n in re.findall(r"\d+", group[pos:rm.start()]):
                ids.append(int(n))
            lo, hi = int(rm.group(1)), int(rm.group(2))
            if lo <= hi and hi - lo <= 20:
                ids.extend(range(lo, hi + 1))
            else:
                ids.extend([lo, hi])
            pos = rm.end()
        for n in re.findall(r"\d+", group[pos:]):
            ids.append(int(n))
    return ids


_CLAUSE_BREAK = re.compile(r"(?:\.(?=\s|$)|[;:,\n()—])")
_CLAUSE_BREAK_KEEP_OPEN_PAREN = re.compile(r"(?:\.(?=\s|$)|[;:,\n)—])")
_PROPOSAL = re.compile(
    r"\b(trim|sell|reduce|cut|size|sizing|sized|allocat\w*|position|stake|weight|exposure|stop|"
    r"(?<!analyst\s)(?<!consensus\s)(?<!street\s)target|add|buy|scale|risk no more|portfolio[- ]risk|standard size|"
    r"step(?:ping|ped)?\s+(?:down|to|the\s+residual)|residual|"
    r"take(?:\s+~?\d+(?:\.\d+)?%?)?\s+off|take[- ]profit|cover|exit|book\s+(?:gains?|profits?|partial)|lock\s+in|"
    r"split|tranche|trail(?:ing)?|remaining|"
    r"htb(?:-risk)?|hard[- ]to[- ]borrow|borrow|locate|threshold|carry\s+ceiling|"
    r"(?:notional|risk)\s+(?:cap|ceiling))\b",
    re.IGNORECASE,
)
_PROPOSAL_AFTER = re.compile(
    r"^\s*(?:(?:/\s*\d+(?:\.\d+)?x\s*)*(?:-\s*)?ATR\b|"
    r"of\s+(?:a\s+|the\s+)?(?:standard\s+|full\s+)?(?:portfolio|position|allocation|exposure|stake|book|risk|size|NAV)\b|"
    r"portfolio[- ]risk|position[- ]?siz\w*|\bNAV\b|\brisk\b|"
    r"stop(?:\s+loss)?\b|buffer\b|trailing\s+stop\b|annualized\b|"
    r"/\s*\d+(?:\.\d+)?%\s*=|"
    r"off\s+at\b|trailing\b|remaining\b|(?:htb(?:-risk)?|borrow|locate|risk)\s+threshold\b|\bthreshold\b|annualized\s+borrow\b|"
    r"\(\s*(?:≈|~|roughly|implied\s+stop[- ]?out\s+loss\s*(?:≈|~)?)?\s*\d+(?:\.\d+)?%\s*NAV\b)",
    re.IGNORECASE,
)
_REPORT_ATTR_IN_SENTENCE = re.compile(
    r"\b(?:News|Fundamentals|Market|Sentiment|Social\s+Media\s+Sentiment)\s+(?:Research\s+)?Report\b",
    re.IGNORECASE,
)
_INLINE_DIV = re.compile(
    r"\$(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*/\s*\$(?P<den>\d+(?:,\d{3})*(?:\.\d+)?)"
)
_DOLLAR_NUM = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
_STOP_DIST_BEFORE = re.compile(
    r"(?:\bstop\s+distance\b[^.\n]{0,45}=\s*|\b(?:0\.5|1(?:\.0)?|1\.5|2(?:\.0)?)\s*%\s*/\s*)$",
    re.IGNORECASE,
)
_CITE_BARRIER = re.compile(r"(?:\.(?=\s|$)|[;:\n—])")
_PROPOSAL_PRICE_BARRIER = re.compile(r"(?:\$\d|\b\d+\.\d+\b|\b20\d{2}-\d{2}-\d{2}\b)")
_ATR_AFTER = re.compile(r"^\s*(?:/\s*\d+(?:\.\d+)?x\s*)*(?:-\s*)?ATR\b", re.IGNORECASE)
_ATR_LABEL = re.compile(r"\b(\d+(?:\.\d+)?)\s+ATR\b", re.IGNORECASE)
_RISK_BUDGET_LABEL = re.compile(r"=\s*(\d+(?:\.\d+)?)\s*%\s*NAV\b", re.IGNORECASE)
_BULLET_PREFIX_CITE = re.compile(r"^\s*[-*•]\s*(?:\*\*)?\[?(F\d+(?:\s*(?:,|;|&|/|and|-|\u2013)\s*F?\d+)*)\]?(?=\s*(?:--|:|—|\*\*|\s))")
_SECTION_HEADING = re.compile(r"^\s*(?:#{1,4}\s*)?\*\*([^*]+)\*\*\s*:?")
_PRICE_TARGET_LINE = re.compile(r"^\*\*Price Target\*\*:\s*([^\n]+)", re.MULTILINE)
_NOTIONAL_LOSS_INVERSION = re.compile(
    r"\b(?:stop[- ]?out\s+loss|max(?:imum)?\s+loss|portfolio\s+loss)\s*(?:is|of|at|capped\s+at)?\s*(?:<=|≤|<|under|below|roughly|~)?\s*$",
    re.IGNORECASE,
)
_PRECEDING_CITE_BREAK = re.compile(
    r"\]\s+(?:and|while|vs\.?|versus|so|where|which|that|exceed\w*|above|below|over|under)\b[^\[\]]*$",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"\b(outpac\w*|outgr[eo]w\w*|faster than|slower than|more than|less than|exceed\w*|ahead of)\b",
    re.IGNORECASE)
_DOWN = re.compile(r"\b(fell|fall\w*|down|declin\w*|drop\w*|lower|decreas\w*|shr[ai]nk\w*|"
                   r"contract\w*|lost|loss|pullback|pulled back|retrac\w*|below|off)\b", re.IGNORECASE)
_UP = re.compile(r"\b(grew|grow\w*|up|rose|rise|rising|increas\w*|surg\w*|gain\w*|jump\w*|"
                 r"above|rall\w*|climb\w*)\b", re.IGNORECASE)
_SIGNED_LABEL = ("change", "growth", " vs ")


def _to_float(raw: str) -> float:
    raw = raw.replace("−", "-")
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", raw):
        return float(raw.replace(",", "."))
    return float(raw.replace(",", ""))


def _decimals(raw: str) -> int:
    if re.fullmatch(r"[-+\u2212]?\d+,\d{1,2}", raw):
        return len(raw.split(",")[1])
    return len(raw.split(".")[1]) if "." in raw else 0


def _section_at(text: str, pos: int) -> str:
    """Return the most recent rendered markdown heading above ``pos`` (lowercased)."""
    section = ""
    for line in text[:pos].splitlines():
        m = _SECTION_HEADING.match(line)
        if m:
            section = m.group(1).strip().lower()
    return section


def _claims(text: str) -> list[dict]:
    """Each % or multiple number in ``text``, with the context the checker needs."""
    out = []
    text = text or ""
    matches = list(_CLAIM.finditer(text))
    consumed_cite_spans: set[tuple[int, int]] = set()
    for i, m in enumerate(matches):
        unit = "pct" if re.search(r"%|cent", m.group("unit"), re.IGNORECASE) else "x"
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        line_end = len(text) if line_end == -1 else line_end
        line = text[line_start:line_end]
        before = text[line_start:m.start()]
        clause = _CLAUSE_BREAK.split(before)[-1][-60:]
        clause_paren = _CLAUSE_BREAK_KEEP_OPEN_PAREN.split(before)[-1][-75:]
        sentence_end = min((idx for idx in (text.find(". ", m.end()), line_end) if idx != -1), default=line_end)
        after = text[m.end():min(sentence_end, m.end() + 80)]
        in_invalidation = "what would change" in _section_at(text, m.start())
        is_atr = bool(_ATR_AFTER.match(after))
        explicit_proposal = (
            bool(_PROPOSAL.search(clause_paren))
            or bool(_PROPOSAL_AFTER.match(after))
            or bool(_STOP_DIST_BEFORE.search(before[-65:]))
        )
        is_proposal = explicit_proposal or in_invalidation
        # A citation belongs to this number only if it comes before the next
        # number or a clause boundary. For non-ATR proposal numbers (like
        # "1-2% of portfolio risk with a stop above $16.30 [F7]"), also stop
        # before an intervening $price/decimal so the stop's [F7] does not
        # bind onto the sizing %.
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        # For slash-grouped lists ("1x/1.5x/2x ATR [F20-F22]" or "+197.2%/+122.1%/+135.1% y/y [F89-F94]"),
        # advance past sibling "/<num>" claims so all share the trailing citation.
        j = i + 1
        while j < len(matches) and re.fullmatch(r"\s*/\s*", text[matches[j - 1].end():matches[j].start()]):
            j += 1
        if j > i + 1:
            next_start = matches[j].start() if j < len(matches) else len(text)
        win_end = min(sentence_end, next_start, m.end() + _CITE_WINDOW)
        # Never chop a trailing "[F88, F89, ..., F94]" bracket mid-way through.
        raw_window = text[m.end():win_end]
        open_b = raw_window.rfind("[")
        if open_b != -1 and "]" not in raw_window[open_b:]:
            close_b = text.find("]", win_end, min(sentence_end, win_end + 60))
            if close_b != -1:
                raw_window = text[m.end():close_b + 1]
        barrier = _CITE_BARRIER.search(raw_window)
        cite_window = raw_window[:barrier.start()] if barrier else raw_window
        if is_proposal and not is_atr:
            # If this proposal sits inside an unclosed parenthetical like
            # "(≈0.5% NAV, no earnings event) [F19, F20, F24, F27]", stop at ')'
            # so it never steals a bullet-trailing citation list.
            if "(" in clause_paren and ")" in cite_window:
                cite_window = cite_window[:cite_window.find(")")]
            pbar = _PROPOSAL_PRICE_BARRIER.search(cite_window)
            if pbar:
                cite_window = cite_window[:pbar.start()]
        sentence = text[max(line_start, text.rfind(". ", 0, m.start()) + 1):sentence_end]
        cites = _cited_ids(cite_window)
        for cm in _CITE.finditer(cite_window):
            consumed_cite_spans.add((m.end() + cm.start(), m.end() + cm.end()))
        snip_lo = max(line_start, m.start() - 80)
        snip_hi = min(line_end, m.end() + 40)
        # Snap clipped boundaries to whole words so footer quotes never chop mid-word.
        if snip_lo > line_start and not text[snip_lo - 1].isspace():
            nxt_sp = text.find(" ", snip_lo, m.start())
            if nxt_sp != -1:
                snip_lo = nxt_sp + 1
        if snip_hi < line_end and not text[snip_hi].isspace():
            prv_sp = text.rfind(" ", m.end(), snip_hi)
            if prv_sp != -1:
                snip_hi = prv_sp
        core_snip = " ".join(text[snip_lo:snip_hi].split())
        snippet = ("…" if snip_lo > line_start else "") + core_snip + ("…" if snip_hi < line_end else "")
        prev_end = matches[i - 1].end() if i > 0 and matches[i - 1].end() > line_start else line_start
        local_before = text[max(prev_end, m.start() - len(clause)):m.start()]
        after_dir = after[:15]
        for raw in filter(None, (m.group("a"), m.group("b"))):
            value = _to_float(raw)
            # Explicit numeric signs (+ / -) ALWAYS take precedence over lexical cues so
            # "...the -16.6% drop and the +17.5% squeeze" never flips +17.5% to negative.
            if value < 0:
                direction = -1
            elif raw.startswith("+"):
                direction = 1
            elif _DOWN.search(local_before) or _DOWN.search(after_dir):
                direction = -1
            elif _UP.search(local_before) or _UP.search(after_dir):
                direction = 1
            else:
                direction = 0
            out.append({
                "value": abs(value), "unit": unit, "decimals": _decimals(raw), "snippet": snippet,
                "direction": direction, "cites": cites, "soft_cites": [],
                "proposal": is_proposal,
                "explicit_proposal": explicit_proposal,
                "in_invalidation": in_invalidation,
                "atr_stop": is_atr,
                "comparison": bool(_COMPARISON.search(sentence)),
                "clause": clause,
                "sentence": sentence,
                "cite_window": cite_window,
                "_line": line,
                "_before": before,
                "_line_start": line_start,
                "_end": m.end(),
                "_start": m.start(),
            })
    # Pass 2 (BEFORE backward clause fallback): share trailing multi-ID citations across tightly paired figures
    # on the same clause/line (e.g. "average ±11.1% / historical +56.9% move [F62,F63]") AND pass soft citations
    # from parenthesized ATR qualifiers onto immediately preceding % NAV sizing caps ("<=4.6% NAV (1.5x ATR sizing) [F28]").
    for idx in range(len(out) - 2, -1, -1):
        cur, nxt = out[idx], out[idx + 1]
        if cur["cites"] or cur["_line_start"] != nxt["_line_start"] or not nxt["cites"]:
            continue
        gap = text[cur["_end"]:nxt["_start"]]
        if len(gap) > 45:
            continue
        if not cur["proposal"] and not nxt["proposal"] and len(nxt["cites"]) >= 2 and not _CITE_BARRIER.search(gap):
            cur["cites"] = nxt["cites"]
        elif len(nxt["cites"]) >= 2 and not _CITE_BARRIER.search(gap):
            cur["soft_cites"] = nxt["cites"]
        elif cur["unit"] == "pct" and nxt.get("atr_stop") and "(" in gap and not _CITE_BARRIER.search(gap):
            cur["soft_cites"] = nxt["cites"]
    # Pass 3: inherit an unconsumed preceding clause citation or bullet-prefix citation for non-proposal claims.
    for c in out:
        if c["cites"] or c["proposal"]:
            continue
        before = c["_before"]
        clause = c["clause"]
        clause_start = c["_start"] - len(clause)
        unconsumed_ids: list[int] = []
        for cm in _CITE.finditer(clause):
            span = (clause_start + cm.start(), clause_start + cm.end())
            if span not in consumed_cite_spans:
                unconsumed_ids.extend(_cited_ids(cm.group(0)))
        if (
            unconsumed_ids
            and not re.search(r"(?:\$\d[\d,.]*|\b\d[\d,.]*%?)\)?\s*\[F\d+", before[-90:])
            and not _PRECEDING_CITE_BREAK.search(before[-60:])
        ):
            c["cites"] = unconsumed_ids
        if not c["cites"]:
            prefix_m = _BULLET_PREFIX_CITE.match(c["_line"])
            if prefix_m:
                c["cites"] = _cited_ids(f"[{prefix_m.group(1)}]")
    return out


def _fact_forms(fact: Mapping[str, Any]) -> list[tuple[str, float, int]]:
    """(unit, value, sign) forms a fact may legitimately be quoted in."""
    v, unit = fact.get("value"), fact.get("unit")
    if isinstance(v, str):
        return [(c["unit"], c["value"], c["direction"]) for c in _claims(v)]
    if unit not in ("pct", "x"):
        return []
    signed = unit == "pct" and any(w in fact.get("label", "").lower() for w in _SIGNED_LABEL)
    sign = (1 if v > 0 else -1 if v < 0 else 0) if signed else 0
    return [(unit, abs(float(v)), sign)]


def _matches_atr_stop_fact(claim: dict, fact: Mapping[str, Any]) -> bool:
    if not claim.get("atr_stop") or claim["unit"] != "x":
        return False
    label = str(fact.get("label", ""))
    # Base ATR(14) row verifies "1x ATR" / "1.0x ATR" (e.g. "$45.13 - $40.06 = $5.07 = 1.0x ATR [F19, F26]").
    if label.lower().startswith("atr(") and _close(claim["value"], claim["decimals"], 1.0):
        return True
    m = _ATR_LABEL.search(label)
    return bool(m) and _close(claim["value"], claim["decimals"], float(m.group(1)))


def _matches_inline_ratio(claim: dict, facts: Mapping[int, Mapping[str, Any]], cited_ids: Iterable[int] = ()) -> bool:
    """Verify inline derived multiples like '1.2x ($29.92 / $24.94)' or '1.098x book value per share [F73]'."""
    if claim["unit"] != "x":
        return False
    sentence = claim.get("sentence") or ""
    price_vals = [
        float(f["value"])
        for f in facts.values()
        if f.get("unit") in ("price", "money") and isinstance(f.get("value"), (int, float)) and float(f["value"]) > 0
    ]
    if not price_vals:
        return False
    for dm in _INLINE_DIV.finditer(sentence):
        num = float(dm.group("num").replace(",", ""))
        den = float(dm.group("den").replace(",", ""))
        if den > 0 and _close(claim["value"], claim["decimals"], num / den) and any(_close(den, 2, pv) for pv in price_vals):
            return True
    # Also verify prose multiples citing a price fact (e.g. "$27.39 ... equals 1.098x book value per share [F73]"
    # or "$29.92 ... equates to 1.20x book value per share [F73]" where F73 = $24.94).
    lookup_ids = list(cited_ids) or _cited_ids(sentence)
    cited_prices = [
        float(facts[i]["value"])
        for i in lookup_ids
        if i in facts and facts[i].get("unit") in ("price", "money")
        and isinstance(facts[i].get("value"), (int, float)) and float(facts[i]["value"]) > 0
    ]
    if cited_prices:
        sentence_dollars = [float(d.replace(",", "")) for d in _DOLLAR_NUM.findall(sentence)]
        for num in sentence_dollars:
            for den in cited_prices:
                if den > 0 and _close(claim["value"], claim["decimals"], num / den):
                    return True
    return False


def _matches_risk_budget_fact(claim: dict, fact: Mapping[str, Any]) -> bool:
    """Match the '= 1% NAV' risk budget embedded in Max POSITION NOTIONAL labels (F27-F29)."""
    if claim["unit"] != "pct":
        return False
    label = str(fact.get("label", ""))
    if "notional" not in label.lower():
        return False
    m = _RISK_BUDGET_LABEL.search(label)
    return bool(m) and _close(claim["value"], claim["decimals"], float(m.group(1)))


def _close(value: float, decimals: int, candidate: float, *, strict: bool = False) -> bool:
    # Half a unit in the last digit shown, or 1.5% relative: "6.6%" matches
    # 6.57, "4.7x" matches 4.72, "470%" matches nothing near 371.6.
    # For uncited integer claims against the global fact pool (strict=True),
    # avoid the wide ±0.5 rounding band so an unrelated peer move like "-8%"
    # does not accidentally verify against an unrelated "-7.7%" fact.
    if strict and decimals == 0:
        return abs(value - candidate) <= max(0.1, 0.015 * abs(candidate))
    return abs(value - candidate) <= max(0.5 * 10 ** (-decimals), 0.015 * abs(candidate))


def _agrees(claim: dict, forms: list[tuple[str, float, int]], *, strict: bool = False) -> bool:
    for unit, value, sign in forms:
        if unit != claim["unit"] or not _close(claim["value"], claim["decimals"], value, strict=strict):
            continue
        if sign and claim["direction"] and sign != claim["direction"]:
            continue
        return True
    return False


def classify_claims(text: str, sheet: Mapping[str, Any] | None,
                    references: Iterable[str]) -> dict[str, list[str]]:
    """Sort every % / multiple in ``text`` into verified, report, proposal, unsupported."""
    facts = {int(f["id"][1:]): f for f in (sheet or {}).get("facts") or []}
    # Exclude multi-event text facts (past earnings moves, EPS surprise lists) from
    # the uncited global pool so unrelated news figures (e.g. "~8% drop") cannot
    # accidentally match a historical earnings move (+7.7%) without citing [F#].
    all_forms = [
        form
        for f in facts.values()
        if f.get("unit") != "text"
        for form in _fact_forms(f)
    ]
    all_forms_unsigned = [(u, v, 0) for u, v, _ in all_forms]
    report_forms = [(c["unit"], c["value"], 0) for t in references for c in _claims(t)]
    out: dict[str, list[str]] = {"verified": [], "report": [], "proposal": [], "unsupported": []}
    seen = set()
    claims = _claims(text)
    # A proposal is often referred back to later ("below the 60-70% band"),
    # where the clause no longer carries the action word. Restrict global
    # propagation to explicit proposal keywords (never bare in_invalidation),
    # so a factual baseline restated under "What Would Change the View" cannot
    # launder itself in Key Evidence.
    proposed = {(c["value"], c["unit"]) for c in claims if c["explicit_proposal"] and not c["cites"]}
    for c in claims:
        label = f"{c['value']:g}{'%' if c['unit'] == 'pct' else 'x'}"
        cites = c["cites"]
        # If a percentage/multiple scanned across an intervening $price or ISO date and
        # grabbed ONLY price/money/date facts (e.g. "22-38% underwater vs $34.99 close [F1]"),
        # keep only citations BEFORE the barrier (dropping trailing citations like "$109.00 [F80]"
        # while preserving "[F73]" in "1.20x book value per share [F73] ... $109.00 [F80]").
        if (
            cites
            and not c.get("atr_stop")
            and all(i in facts and facts[i].get("unit") in ("price", "money", "date") for i in cites)
        ):
            pbar = _PROPOSAL_PRICE_BARRIER.search(c.get("cite_window", ""))
            if pbar:
                cites = _cited_ids(c["cite_window"][:pbar.start()])
        if not cites and c.get("soft_cites"):
            soft_matched = [
                facts[i] for i in c["soft_cites"]
                if i in facts and _agrees(c, _fact_forms(facts[i]))
            ]
            if soft_matched:
                cites = c["soft_cites"]
        if cites:
            matched_facts = [
                facts[i] for i in cites
                if i in facts and (
                    _agrees(c, _fact_forms(facts[i]))
                    or _matches_atr_stop_fact(c, facts[i])
                    or _matches_risk_budget_fact(c, facts[i])
                )
            ]
            if matched_facts:
                # Guard against 4.6x sizing inversion: citing a "Max POSITION NOTIONAL" row as "stop-out loss"
                # (only when the cited number is the notional % itself, e.g. 4.6% or 6.9%, NOT the 1% NAV loss budget).
                is_budget_only = all(_matches_risk_budget_fact(c, f) and not _agrees(c, _fact_forms(f)) for f in matched_facts)
                if (
                    not is_budget_only
                    and any("notional" in str(f.get("label", "")).lower() for f in matched_facts)
                    and _NOTIONAL_LOSS_INVERSION.search(c.get("clause", ""))
                ):
                    cited = ", ".join(f"F{i}" for i in cites)
                    kind = "unsupported"
                    label = f"{label} (semantic inversion: [{cited}] is max POSITION NOTIONAL % NAV for 1% loss, not stop-out loss)"
                else:
                    kind = "verified"
            elif _matches_inline_ratio(c, facts, cites):
                kind = "verified"
            else:
                cited = ", ".join(f"F{i}" for i in cites)
                kind, label = "unsupported", f"{label} (does not match the cited [{cited}])"
        elif _matches_inline_ratio(c, facts):
            kind = "verified"
        elif c["proposal"] or (c["value"], c["unit"]) in proposed:
            kind = "proposal"
        elif c["comparison"] and (not _agrees(c, report_forms) or _agrees(c, all_forms_unsigned, strict=True)):
            kind, label = "unsupported", f"{label} (a comparison that cites no fact)"
        elif _REPORT_ATTR_IN_SENTENCE.search(c.get("sentence", "")) and _agrees(c, report_forms):
            # Sentence explicitly attributes an uncited figure to an analyst report (e.g. peer return
            # "Coherent +32% (News Report, 2026-12-12)"): never silently launder via unrelated fact-sheet collisions.
            kind = "report"
        elif _agrees(c, all_forms, strict=True):
            kind = "verified"
        elif _agrees(c, all_forms_unsigned, strict=True):
            # Matches a fact-sheet magnitude with the opposite direction: never launder via report_forms.
            kind = "unsupported"
        elif _agrees(c, report_forms):
            kind = "report"
        else:
            kind = "unsupported"
        key = (kind, label, c["snippet"])
        if key not in seen:
            seen.add(key)
            out[kind].append(f"{label} — “{c['snippet']}”")
    return out


def unverified_claims(text: str, sheet: Mapping[str, Any] | None, references: Iterable[str]) -> list[str]:
    """The unsupported claims in ``text`` (see :func:`classify_claims`)."""
    return classify_claims(text, sheet, references)["unsupported"]


_REPORT_LIST_LIMIT = 8

# The OCC form, also in the padded OSI spelling ("IREN  261120C00049000").
_OCC_ANY = re.compile(r"\b([A-Z]{1,6})\s*(\d{6}[CP]\d{8})\b")
_CANDIDATE = re.compile(r"^Candidate (\S+) ")
_OPTION_LINE = re.compile(r"\*\*Option\*\*:\s*([^\n]*)")
_LINE_SAYS_NONE = re.compile(r"^\W*(?:none|no (?:call|put)|do not buy|don't buy)\b", re.IGNORECASE)
_LIMIT = re.compile(r"limit\s*(?:of\s*|at\s*)?\$?(\d+(?:\.\d+)?)", re.IGNORECASE)


def _occ_symbols(text: str) -> list[str]:
    return list(dict.fromkeys(a + b for a, b in _OCC_ANY.findall(text)))


def check_option(decision: str, state: Mapping[str, Any]) -> dict:
    """For an option question: does the decision name exactly one real candidate, sensibly?

    The answer lives on the "**Option**:" line - one candidate's OCC symbol
    and a limit, or "none". Symbols elsewhere are discussion; each must still
    be a real candidate, so an invented contract cannot hide in the prose.
    """
    side = state.get("option_question")
    if not side:
        return {}
    facts = (state.get("fact_sheet") or {}).get("facts") or []
    candidates = {m.group(1): f for f in facts if (m := _CANDIDATE.match(f["label"]))}
    line_match = _OPTION_LINE.search(decision)
    line = line_match.group(1).strip() if line_match else ""
    says_none = bool(line_match) and bool(_LINE_SAYS_NONE.search(line))
    chosen = [] if says_none else _occ_symbols(line)
    notes, problems = [], []
    if not candidates:
        # Nothing to choose from (a past date, no usable quotes): "none" is the
        # only answer, and asking again cannot change that.
        notes.append(f"the fact sheet has no {side} candidates")
    problems += [f"names {sym}, which is not a candidate row in the fact sheet"
                 for sym in _occ_symbols(decision) if sym not in candidates]
    if not line_match:
        if candidates:
            problems.append(f"has no '**Option**:' line naming one {side} (or 'none')")
    elif not says_none:
        if len(chosen) != 1:
            problems.append(f"the Option line must name exactly one {side} or 'none'; it names {len(chosen)}")
        for sym in chosen[:1]:
            limit = _LIMIT.search(line)
            ask = re.search(r"ask (\d+(?:\.\d+)?)", candidates[sym]["value"]) if sym in candidates else None
            if limit is None:
                problems.append(f"no limit price is given for {sym}")
            elif ask and float(limit.group(1)) > float(ask.group(1)) * 1.001:
                problems.append(f"the limit {limit.group(1)} for {sym} is above its ask {ask.group(1)}")
    return {"question": side, "none": says_none, "chosen": chosen,
            "cited": {sym: candidates[sym]["id"] for sym in chosen if sym in candidates},
            "notes": notes, "problems": problems}


def _footer(result: Mapping[str, Any]) -> str:
    # Blank line before and after `---` ensures CommonMark parses it as <hr>
    # rather than turning the decision's final paragraph into a Setext <h2> heading.
    lines = ["", "", "---", "", "**Fact check**"]
    if result["status"] == "skipped":
        lines.append(f"- Not run: {result['reason']}")
    else:
        final = result["final"]
        seen_labels: set[str] = set()
        unique_report: list[str] = []
        for r in final["report"]:
            lbl = r.split(" ", 1)[0]
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                unique_report.append(r)
        lines.append(
            f"- Percentages and multiples: {len(final['verified'])} verified against the fact sheet, "
            f"{len(unique_report)} taken from an analyst report (not independently checked), "
            f"{len(final['proposal'])} proposals, {len(final['unsupported'])} unsupported.")
        if result["revised"]:
            lines.append(f"- Revised once to correct {len(result['initial'])} unsupported number(s).")
            if result["call_before"] != result["call_after"]:
                lines.append(f"- The call changed in revision, from {result['call_before']} "
                             f"to {result['call_after']}.")
        if final["unsupported"]:
            lines.append("- Unsupported (not in the fact sheet or any report):")
            lines += [f"  - {r}" for r in final["unsupported"]]
        option = result.get("option") or {}
        if option:
            if option["none"]:
                lines.append(f"- Option question ({option['question']}): answered none.")
            elif option["chosen"]:
                cited = ", ".join(f"{s} [{option['cited'][s]}]" if s in option["cited"] else s
                                  for s in option["chosen"])
                lines.append(f"- Option question ({option['question']}): chose {cited}.")
            else:
                lines.append(f"- Option question ({option['question']}): no contract chosen.")
            lines += [f"  - note: {n}" for n in option["notes"]]
            lines += [f"  - PROBLEM: {p}" for p in option["problems"]]
        if unique_report:
            lines.append("- From analyst reports only:")
            lines += [f"  - {r}" for r in unique_report[:_REPORT_LIST_LIMIT]]
            if len(unique_report) > _REPORT_LIST_LIMIT:
                lines.append(f"  - and {len(unique_report) - _REPORT_LIST_LIMIT} more")
        if not final["verified"] and not final["report"]:
            lines.append("- Note: decision cites 0 percentages or multiples from the fact sheet or analyst reports.")
    # The rating parser reads the LAST "rating: X" in the text; neutralize standalone
    # "rating" tokens (never corrupting substrings inside words like "de-rating" or "operating").
    return re.sub(r"(?<![A-Za-z-])rating\b", "grade", "\n".join(lines), flags=re.IGNORECASE)


def _revision_prompt(decision: str, flagged: list[str], state: Mapping[str, Any]) -> str:
    items = "\n".join(f"- {f}" for f in flagged)
    return f"""You wrote the trading decision below. An automated check found problems in it: numbers that match neither the fact sheet nor any analyst report, comparisons that cite no fact, or an option choice that does not check out:

{items}

For each one:
- If it is a factual claim about the company or the price covered by the fact sheet, replace it with the exact fact sheet value and cite the id (e.g. [F12]), or remove it if unsupported.
- If it is your own proposal (a position size, a trim fraction, a stop, or an invalidation threshold you are recommending), keep it.
- Rewrite ONLY the affected sentence(s) cleanly as a standalone first-draft decision. NEVER add meta-commentary or edit-narration phrases such as "this correction", "original and corrected", "still stands after correction", "as revised", or any reference to a prior draft or automated check.
- If a corrected fact changes your conviction, update the rating and thesis seamlessly without mentioning the revision.
- For an option problem, choose a contract from the fact sheet's candidate rows (OCC symbol exactly as listed, limit at or below its ask), or say plainly that none should be bought.

Keep the exact same structure and ALL headings from the original decision (including **Rating**, **Executive Summary**, **Investment Thesis**, **Key Evidence**, **Dated Catalysts**, **What Would Change the View**, **Price Target**, **Time Horizon**, and **View** whenever present). Return only the revised decision.

{fact_sheet_block(state)}

{option_task_block(state)}

---
DECISION TO REVISE:
{decision}""" + get_language_instruction()


_PROSE_PRICE_TARGET = re.compile(r"\bPrice Target\b\s*[:=]?\s*\$(\d+(?:,\d{3})*(?:\.\d+)?)", re.IGNORECASE)


def _check_price_target_direction(decision: str, sheet: Mapping[str, Any] | None) -> list[str]:
    """Flag a Price Target that contradicts the stated Rating vs Latest close, or contradicts prose."""
    m = _PRICE_TARGET_LINE.search(decision or "")
    if not m:
        return []
    raw_line = m.group(1).strip()
    raw = raw_line.lstrip("$€£¥").replace(",", "")
    try:
        target = float(raw)
    except ValueError:
        # Catch self-contradiction: Executive Summary states "Price Target $27.39" while **Price Target**: not provided.
        if raw_line.lower() in ("not provided", "none", "n/a"):
            prose_before = (decision or "")[:m.start()]
            pm = _PROSE_PRICE_TARGET.search(prose_before)
            if pm:
                return [
                    f"Price Target contradiction: prose states Price Target ${pm.group(1)} while "
                    f"**Price Target** says '{raw_line}' (set **Price Target**: {pm.group(1).replace(',', '')})"
                ]
        return []
    facts = (sheet or {}).get("facts") or []
    latest = next((f.get("value") for f in facts if f.get("label") == "Latest close" and isinstance(f.get("value"), (int, float))), None)
    if not isinstance(latest, (int, float)) or latest <= 0:
        return []
    rating = parse_rating(decision)
    if rating in ("Sell", "Underweight") and target > latest:
        return [
            f"Price Target {target:g} is ABOVE Latest close {latest:g} despite a {rating} rating "
            f"(do not copy Wall Street consensus target on a bearish call; state a target below {latest:g} or 'not provided')"
        ]
    if rating in ("Buy", "Overweight") and target < latest:
        return [
            f"Price Target {target:g} is BELOW Latest close {latest:g} despite a {rating} rating "
            f"(state a target above {latest:g} or 'not provided')"
        ]
    return []


_ISO_DATE_CITE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b[^.\n]{0,40}\[(F\d+(?:\s*(?:,|;|&|/|and|-|\u2013)\s*F?\d+)*)\]")


def _check_date_citations(decision: str, sheet: Mapping[str, Any] | None) -> list[str]:
    """Flag an ISO date explicitly citing a date-unit fact when its YYYY-MM-DD disagrees."""
    facts = {int(f["id"][1:]): f for f in (sheet or {}).get("facts") or [] if f.get("unit") == "date"}
    if not facts:
        return []
    problems: list[str] = []
    for m in _ISO_DATE_CITE.finditer(decision or ""):
        stated = m.group(1)
        ids = _cited_ids(f"[{m.group(2)}]")
        date_facts = [facts[i] for i in ids if i in facts]
        if not date_facts:
            continue
        if not any(stated in str(f.get("value", "")) for f in date_facts):
            expected = ", ".join(f"{f['id']}={f['value']}" for f in date_facts)
            problems.append(f"Date {stated} disagrees with cited date fact ({expected})")
    return problems


_ATR_BUFFER_CLAIM = re.compile(
    r"\$(?P<a>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"[^.\n]{0,80}?\b(?:above|below)\s+(?:the\s+)?\$(?P<b>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"[^.\n]{0,45}?\bby\s+(?P<op>>=|≥|>|more\s+than|at\s+least|roughly|~|≈)?\s*(?P<k>\d+(?:\.\d+)?)\s*x?\s*ATR\b",
    re.IGNORECASE,
)


def _check_atr_buffer_claims(decision: str, sheet: Mapping[str, Any] | None) -> list[str]:
    """Flag arithmetic mismatches like '$45.13 above $43.80 by >1x ATR' when |$45.13-$43.80|/ATR = 0.26x."""
    facts = (sheet or {}).get("facts") or []
    atr = next(
        (
            float(f["value"])
            for f in facts
            if str(f.get("label", "")).startswith("ATR(14),")
            and isinstance(f.get("value"), (int, float))
            and float(f["value"]) > 0
        ),
        None,
    )
    if atr is None:
        return []
    problems: list[str] = []
    for m in _ATR_BUFFER_CLAIM.finditer(decision or ""):
        a = float(m.group("a").replace(",", ""))
        b = float(m.group("b").replace(",", ""))
        k = float(m.group("k"))
        op = (m.group("op") or "").strip().lower()
        actual = abs(a - b) / atr
        is_min = op in (">", ">=", "≥", "more than", "at least")
        if is_min and actual < k * 0.85:
            problems.append(
                f"ATR buffer mismatch: |${a:g} - ${b:g}| / ${atr:.2f} ATR = {actual:.2f}x ATR, "
                f"not {op} {k:g}x ATR (measure >=1x ATR distance from entry price, or show the exact subtraction)"
            )
        elif not is_min and abs(actual - k) > max(0.25, 0.20 * k):
            problems.append(
                f"ATR buffer mismatch: |${a:g} - ${b:g}| / ${atr:.2f} ATR = {actual:.2f}x ATR, not {k:g}x ATR"
            )
    return problems


_WEEKDAY_LABEL = re.compile(
    r"\b(20\d{2}-\d{2}-\d{2})\s*\(\s*(?:[^()]*?\b)?(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
    re.IGNORECASE,
)


def _check_weekday_labels(decision: str) -> list[str]:
    """Flag mismatched weekday annotations like '2027-02-18 (Wednesday)' when 2027-02-18 is Thursday."""
    problems: list[str] = []
    seen_p: set[tuple[str, str]] = set()
    for m in _WEEKDAY_LABEL.finditer(decision or ""):
        iso_s, stated = m.group(1), m.group(2).capitalize()
        try:
            actual = _date.fromisoformat(iso_s).strftime("%A")
        except ValueError:
            continue
        if actual != stated and (iso_s, stated) not in seen_p:
            seen_p.add((iso_s, stated))
            problems.append(f"Weekday mismatch: {iso_s} is a {actual}, not {stated}")
    return problems


def _preserves_headings(original: str, revised: str) -> bool:
    """Ensure a revision pass does not silently drop required rendered headings."""
    for heading in ("**Price Target**:", "**Time Horizon**:", "**View**:"):
        if heading in original and heading not in revised:
            return False
    return True


def check_decision(decision: str, state: Mapping[str, Any], llm: Any | None) -> tuple[str, dict]:
    """Check (and at most once revise) ``decision``; returns (text with footer, result)."""
    sheet = state.get("fact_sheet")
    if not (sheet or {}).get("facts"):
        result = {"status": "skipped", "reason": "no fact sheet was computed for this run"}
        return decision + _footer(result), result

    references = [
        state.get(k) or ""
        for k in (
            "market_report",
            "fundamentals_report",
            "news_report",
            "sentiment_report",
            "past_context",
        )
    ]
    initial = classify_claims(decision, sheet, references)
    option = check_option(decision, state)
    pt_problems = _check_price_target_direction(decision, sheet)
    date_problems = _check_date_citations(decision, sheet)
    atr_problems = _check_atr_buffer_claims(decision, sheet)
    wk_problems = _check_weekday_labels(decision)
    flagged = (
        initial["unsupported"]
        + [f"OPTION: {p}" for p in option.get("problems", [])]
        + pt_problems
        + date_problems
        + atr_problems
        + wk_problems
    )
    result = {"status": "checked", "initial": flagged, "revised": False,
              "call_before": parse_rating(decision)}
    final = initial

    if flagged and llm is not None:
        try:
            revised = llm.invoke(_revision_prompt(decision, flagged, state)).content
        except Exception as exc:  # noqa: BLE001 — a failed revision keeps the original, flagged
            logger.warning("fact check: revision failed (%s); keeping the original decision", exc)
            revised = ""
        if (
            isinstance(revised, str)
            and revised.strip()
            and not is_review(parse_rating(revised))
            and _preserves_headings(decision, revised)
        ):
            decision = revised.strip()
            result["revised"] = True
            final = classify_claims(decision, sheet, references)
            option = check_option(decision, state)
            pt_problems = _check_price_target_direction(decision, sheet)
            date_problems = _check_date_citations(decision, sheet)
            atr_problems = _check_atr_buffer_claims(decision, sheet)
            wk_problems = _check_weekday_labels(decision)
    extra_problems = pt_problems + date_problems + atr_problems + wk_problems
    if extra_problems:
        final = {**final, "unsupported": [*final["unsupported"], *extra_problems]}

    result["call_after"] = parse_rating(decision)
    result["option"] = option
    result["final"] = final
    return decision + _footer(result), result


def create_fact_checker(llm):
    def fact_check_node(state) -> dict:
        decision, result = check_decision(state["final_trade_decision"], state, llm)
        out: dict[str, Any] = {"final_trade_decision": decision, "fact_check": result}
        if result.get("revised") and result.get("call_after") and not is_review(result["call_after"]):
            out["final_rating"] = result["call_after"]
        return out

    return fact_check_node
