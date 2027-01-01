"""Company statements as they were filed, from SEC EDGAR.

Every other fundamentals vendor serves a period's current value and cuts the
statement at the fiscal period end. That is two claims a run should not make: a
period that has ended is not public until the company files, weeks later, and a
figure that was later restated is not what investors saw at the time.

EDGAR reports every fact with the date it was filed, so a run dated ``as_of_date``
serves exactly what was on file by then, restatements included at the vintage
that was current: Apple's 2008 total assets read 39.6B until the 2010 amendment
restated them to 36.2B.

Access needs no key or account, only a User-Agent identifying the caller, which
SEC requires and refuses requests without. US filers only: anything absent from
EDGAR's ticker map falls through to the next configured vendor.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import date, datetime
from pathlib import Path

import requests

from tradingagents import __version__
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.files import replace_file

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{name}"

# A filing history only changes when something new is filed, so one fetch per
# company per day serves every date a run asks about. Submissions (which include
# intraday 8-Ks, S-3s, and 424B5s) use a shorter cache window.
_CACHE_TTL_SECONDS = 24 * 60 * 60
_SUBMISSIONS_CACHE_TTL_SECONDS = 4 * 60 * 60

# SEC Fair Access policy caps automated traffic at 10 requests/second.
_RATE_LIMIT_LOCK = threading.Lock()
_MIN_REQUEST_INTERVAL_SECONDS = 0.12
_last_request_at: float | None = None

# Line items, each with the tags filers use for it, best first. First match wins
# and values are never summed across tags: a company reporting revenue under two
# tags would otherwise be counted twice.
_STATEMENTS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "balance_sheet": [
        ("Total Assets", ("Assets",)),
        ("Current Assets", ("AssetsCurrent",)),
        ("Cash and Equivalents", ("CashAndCashEquivalentsAtCarryingValue",)),
        ("Marketable Securities", ("MarketableSecuritiesCurrent", "ShortTermInvestments")),
        ("Accounts Receivable", ("AccountsReceivableNetCurrent", "ReceivablesNetCurrent")),
        ("Inventory", ("InventoryNet", "InventoryFinishedGoods")),
        ("Total Liabilities", ("Liabilities",)),
        ("Current Liabilities", ("LiabilitiesCurrent",)),
        ("Current Debt", ("DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings", "CommercialPaper")),
        ("Long-Term Debt", ("LongTermDebtNoncurrent", "LongTermDebt")),
        ("Current Deferred Revenue", ("ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent")),
        ("Non-Current Deferred Revenue", ("ContractWithCustomerLiabilityNoncurrent", "DeferredRevenueNoncurrent")),
        ("Stockholders Equity", ("StockholdersEquity",
                                 "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")),
    ],
    "income_statement": [
        ("Revenue", ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                     "SalesRevenueNet")),
        ("Cost of Revenue", ("CostOfRevenue", "CostOfGoodsAndServicesSold")),
        ("Gross Profit", ("GrossProfit",)),
        ("R&D Expense", ("ResearchAndDevelopmentExpense",)),
        ("SG&A Expense", ("SellingGeneralAndAdministrativeExpense",)),
        ("Operating Income", ("OperatingIncomeLoss",)),
        ("Interest Expense", ("InterestExpense", "InterestExpenseDebt")),
        ("Net Income", ("NetIncomeLoss",)),
        ("Diluted EPS", ("EarningsPerShareDiluted",)),
        ("Diluted Shares", ("WeightedAverageNumberOfDilutedSharesOutstanding",)),
    ],
    "cashflow": [
        ("Operating Cash Flow", ("NetCashProvidedByUsedInOperatingActivities",
                                 "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")),
        ("Investing Cash Flow", ("NetCashProvidedByUsedInInvestingActivities",)),
        ("Financing Cash Flow", ("NetCashProvidedByUsedInFinancingActivities",)),
        ("Capital Expenditure", ("PaymentsToAcquirePropertyPlantAndEquipment",
                                 "PaymentsToAcquireProductiveAssets")),
        ("Stock-Based Compensation", ("ShareBasedCompensation",)),
        ("Share Repurchases", ("PaymentsForRepurchaseOfCommonStock",)),
        ("Dividends Paid", ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends")),
    ],
}

# A statement's figures cover a span: a quarter is about 90 days, a year about
# 365. One filing reports both the quarter and the year to date under the same
# end date, so a match on the end date alone can report half a year as a quarter.
_SPANS = {"quarterly": (60, 115), "annual": (300, 400)}

# A 10-Q's cash flows are often filed only year to date. A quarterly table takes
# the quarter where filed, else the span to date, named in the column; it never
# subtracts one filing from another, which would give a figure no filing states.
_YEAR_TO_DATE = ((150, 200, 6), (240, 290, 9))

# A fiscal year is a period an annual report covers. A 10-Q balance has no span
# to reject, and some filers' 10-Qs report twelve-month totals that pass the span
# check, so either would read as a fiscal year. The value is still the latest
# filing of any form: a recast after a split or spin-off counts from its filing.
_ANNUAL_FORMS = ("10-K", "20-F", "40-F")


def _user_agent() -> str:
    """Who SEC sees. No account or key exists; callers identify themselves.

    www.sec.gov, which serves the ticker map, refuses a User-Agent carrying no
    contact address: a client name alone or with a project URL gets 403, one
    with an address gets 200. So the default carries a placeholder address and
    the package version. Set SEC_EDGAR_USER_AGENT to your own name and address
    so SEC can reach you about your traffic rather than the project.
    """
    configured = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    return configured or f"TradingAgents/{__version__} (contact@example.com)"


def _throttle() -> None:
    """Space live SEC EDGAR HTTP calls so bursts stay under SEC's 10 req/s ceiling."""
    global _last_request_at
    with _RATE_LIMIT_LOCK:
        now = time.monotonic()
        if _last_request_at is not None:
            wait = _MIN_REQUEST_INTERVAL_SECONDS - (now - _last_request_at)
            if wait > 0:
                time.sleep(wait)
        _last_request_at = time.monotonic()


def _fetch_json(url: str) -> dict:
    """Read a public EDGAR document, respecting SEC's identification and fair-access rules."""
    _throttle()
    try:
        response = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        # Every failure here is "this vendor cannot serve it now", so the router
        # moves on instead of seeing a transport exception it has no rule for.
        raise VendorUnavailableError(f"SEC EDGAR request failed ({status or type(exc).__name__})") from exc
    except ValueError as exc:
        raise VendorUnavailableError("SEC EDGAR returned an unreadable response") from exc


def _cached_json(url: str, name: str, ttl_seconds: int = _CACHE_TTL_SECONDS) -> dict:
    path = Path(get_config()["data_cache_dir"]) / "sec_edgar" / name
    if path.exists() and time.time() - path.stat().st_mtime < ttl_seconds:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass  # a truncated file is a miss, not a failure
    data = _fetch_json(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, lambda temp: Path(temp).write_text(json.dumps(data), encoding="utf-8"))
    return data


def cik_for(ticker: str) -> str | None:
    """The filer's CIK, or None when the ticker is not a US filer."""
    table = _cached_json(_TICKERS_URL, "company_tickers.json")
    wanted = ticker.strip().upper()
    for entry in table.values():
        if entry.get("ticker", "").upper() == wanted:
            return f"{int(entry['cik_str']):010d}"
    return None


def get_submissions(cik: str | int) -> dict:
    """Fetch and cache the SEC EDGAR submissions index for a filer's CIK."""
    cik10 = f"{int(str(cik).strip()):010d}"
    return _cached_json(
        _SUBMISSIONS_URL.format(cik=cik10),
        f"submissions-CIK{cik10}.json",
        ttl_seconds=_SUBMISSIONS_CACHE_TTL_SECONDS,
    )


def get_submissions_file(name: str) -> dict:
    """Fetch and cache an older SEC EDGAR submissions archive file by filename."""
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"invalid SEC EDGAR submissions archive filename: {name!r}")
    return _cached_json(
        _SUBMISSIONS_FILE_URL.format(name=cleaned),
        cleaned,
        ttl_seconds=_CACHE_TTL_SECONDS,
    )


def _span_index(fact: dict, spans: tuple[tuple[int, int], ...]) -> int | None:
    """Which of ``spans`` a duration fact covers (0 for an instant fact), or None."""
    if "start" not in fact:
        return 0
    days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    return next((i for i, (low, high) in enumerate(spans) if low <= days <= high), None)


def _as_of(facts: dict, tags: tuple[str, ...], as_of_date: str, spans: tuple[tuple[int, int], ...],
           forms: tuple[str, ...] = ()) -> tuple[dict, str]:
    """({(period end, span index): value}, unit) for the tags the filer reports, as known then.

    A period reported more than once takes its latest filing on or before the
    date, so an amendment counts from the day it was filed and not before. The
    unit comes from the filing: most lines are USD, earnings per share are
    USD/shares, and scaling those alike would print a real figure as zero. A
    duration fact (revenue, cash flow) must cover one of ``spans``; an instant
    fact (a balance) has no span and serves any.
    """
    values: dict[tuple[str, int], float] = {}
    chosen_unit = "USD"
    # Tags are tried in order and a period keeps the first one that reports it:
    # filers renamed lines over the years, so one tag covers only part of the
    # history. Values are never added across tags, which would double count.
    for tag in tags:
        for unit, unit_values in ((facts.get(tag) or {}).get("units", {})).items():
            latest: dict[tuple[str, int], dict] = {}
            covered: set[tuple[str, int]] = set()   # periods a filing of ``forms`` reports
            for fact in unit_values:
                index = _span_index(fact, spans)
                key = (fact["end"], index)
                if fact["filed"] > as_of_date or index is None or key in values:
                    continue
                if not forms or fact.get("form", "").startswith(forms):
                    covered.add(key)
                seen = latest.get(key)
                if seen is None or fact["filed"] >= seen["filed"]:
                    latest[key] = fact
            latest = {key: fact for key, fact in latest.items() if key in covered}
            if latest:
                chosen_unit = unit
                values.update({key: fact["val"] for key, fact in latest.items()})
    return dict(sorted(values.items())), chosen_unit


def _statement(kind: str, ticker: str, freq: str, as_of_date: str, title: str) -> str:
    as_of_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    cik = cik_for(ticker)
    if cik is None:
        raise NoMarketDataError(ticker, ticker, "not a US SEC filer")

    facts = _cached_json(_FACTS_URL.format(cik=cik), f"CIK{cik}.json")
    us_gaap = (facts.get("facts") or {}).get("us-gaap")
    if not us_gaap:
        raise NoMarketDataError(ticker, ticker, "US filer with no us-gaap facts")

    quarterly = freq.lower() == "quarterly"
    if quarterly:
        spans = (_SPANS["quarterly"], *((low, high) for low, high, _ in _YEAR_TO_DATE))
        names = ["", *(f" ({months} months)" for _, _, months in _YEAR_TO_DATE)]
    else:
        spans, names = (_SPANS["annual"],), [""]
    forms = () if quarterly else _ANNUAL_FORMS
    lines = {label: _as_of(us_gaap, tags, as_of_date, spans, forms) for label, tags in _STATEMENTS[kind]}
    # Each row takes the shortest span it reports for a period, and a column
    # holds one span of one period, so a row filed only to date keeps its figure
    # beside a row filed by quarter.
    chosen = {label: {} for label in lines}
    for label, (values, _) in lines.items():
        for end, index in values:
            chosen[label][end] = min(index, chosen[label].get(end, index))
    periods = sorted({(end, index) for spans_of in chosen.values() for end, index in spans_of.items()})
    if not periods:
        raise NoMarketDataError(ticker, ticker, f"no {freq} {title.lower()} filed by {as_of_date}")
    tagged = {label: line for label, line in lines.items() if line[0]}
    untagged = [label for label in lines if label not in tagged]
    # Derive Free Cash Flow only when OCF and CapEx share an exact (end, index) period and unit.
    if kind == "cashflow" and "Operating Cash Flow" in tagged and "Capital Expenditure" in tagged:
        ocf_vals, ocf_unit = tagged["Operating Cash Flow"]
        capex_vals, capex_unit = tagged["Capital Expenditure"]
        if ocf_unit == capex_unit:
            fcf_vals = {
                key: ocf_vals[key] - abs(capex_vals[key])
                for key in ocf_vals
                if key in capex_vals
                and chosen["Operating Cash Flow"].get(key[0]) == key[1]
                and chosen["Capital Expenditure"].get(key[0]) == key[1]
            }
            if fcf_vals:
                tagged["Free Cash Flow"] = (fcf_vals, ocf_unit)
                chosen["Free Cash Flow"] = {end: idx for end, idx in fcf_vals}

    q4_note = (
        "# Note: quarterly SEC filings omit standalone Q4; use annual statements or the fact sheet for fiscal Q4.\n"
        if quarterly and kind in ("income_statement", "cashflow")
        else ""
    )
    header = (
        f"# {title} for {ticker.upper()} ({freq}), USD in millions unless the column says otherwise\n"
        f"# SEC EDGAR facts filed on or before {as_of_date}, at the values filed then\n"
        + q4_note
        + (f"# Not tagged by this filer: {', '.join(untagged)}\n" if untagged else "")
        + "\n"
    )
    # One row per period, so every figure sits beside its own date: across a
    # filer's whole history a row per line item ran to dozens of columns and was
    # read a column off (#1517).
    def _col_header(label: str, unit: str) -> str:
        if unit == "USD":
            return label
        if unit == "shares":
            return f"{label} (millions)"
        return f"{label} ({unit})"

    rows = [",".join(["Period"] + [_col_header(label, unit) for label, (_, unit) in tagged.items()])]
    for end, index in periods:
        cells = []
        for label, (values, unit) in tagged.items():
            value = values.get((end, index)) if chosen[label].get(end) == index else None
            if value is None:
                cells.append("")
            elif unit in ("USD", "shares"):
                cells.append(_millions(value))
            else:
                cells.append(f"{value:.2f}")
        rows.append(",".join([end + names[index]] + cells))
    return header + "\n".join(rows) + "\n"


def _millions(value: float) -> str:
    """USD in millions; under a million, three significant digits, so it is not printed as 0.

    Plain numbers: a thousands separator would split the CSV field.
    """
    millions = value / 1e6
    if millions == 0 or abs(millions) >= 1:
        return f"{millions:.0f}"
    return f"{millions:.{2 - math.floor(math.log10(abs(millions)))}f}"


def get_balance_sheet(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Balance sheet as filed on or before ``as_of_date``."""
    return _statement("balance_sheet", ticker, freq, as_of_date, "Balance Sheet")


def get_income_statement(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Income statement as filed on or before ``as_of_date``.

    A fourth quarter is never derived: filers report it only inside the annual
    figure, and subtracting three separately filed quarters would invent a number
    with no filing date behind it.
    """
    return _statement("income_statement", ticker, freq, as_of_date, "Income Statement")


def get_cashflow(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Cash flow statement as filed on or before ``as_of_date``."""
    return _statement("cashflow", ticker, freq, as_of_date, "Cash Flow Statement")
