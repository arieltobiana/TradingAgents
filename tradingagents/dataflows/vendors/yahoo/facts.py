"""Deterministic fact sheet: the numbers every agent is allowed to reason from.

The agents pass prose to each other, so an arithmetic slip in one report
becomes a premise for every agent downstream: a fundamentals analyst once read
receivables +341% against revenue "4.7x" and called receivables the faster of
the two, and three later agents built a thesis on it. This module computes the
growth rates, ratios and comparisons in code, once, so no agent has to derive
one. Each fact carries an id (``F1``..) that agents cite and the fact checker
matches against.

Point in time: prices come from ``load_ohlcv`` (rows after the analysis date
dropped). This vendor dates statements by period end, not filing date, and
serves restated values, so a run dated in the past treats a quarter as unknown
until a conservative filing lag has passed (longer for a fiscal Q4, which is
filed with the 10-K, and for non-US listings). Everything is best-effort: a
section that cannot be computed is reported as a gap, never as zero.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.symbols import normalize_symbol, resolve_benchmark
from tradingagents.dataflows.vendors import sec_edgar
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv, yf_retry

logger = logging.getLogger(__name__)

_NY = ZoneInfo("America/New_York")
_MAIN_UNIT = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}
_EARNINGS_HISTORY = 8

# 10-Q deadlines are 40-45 days after quarter end; a 10-K (fiscal Q4) is 60-90
# days; foreign filers are later still.
QUARTER_LAG_DAYS = 45
FISCAL_YEAR_END_LAG_DAYS = 90
NON_US_LAG_DAYS = 120
INSIDER_WINDOW_DAYS = 90
MIN_RECEIVABLES_BASE_DAYS = 5
_YEAR_AGO_TOLERANCE_DAYS = 20
_QUARTER_GAP_DAYS = (70, 110)


@dataclass(frozen=True)
class Fact:
    id: str
    label: str
    value: float | str
    unit: str  # "money", "price", "pct", "x", "days", "level", "date", "text"
    source: str
    currency: str = "USD"

    def display(self) -> str:
        v = self.value
        if isinstance(v, str):
            return v
        if self.unit == "money":
            return _money(v, self.currency)
        if self.unit == "price":
            if not self.currency or self.currency == "unknown-currency":
                return f"{v:,.2f}"
            sign = "-" if v < 0 else ""
            prefix = "$" if self.currency == "USD" else f"{self.currency} "
            return f"{sign}{prefix}{abs(v):,.2f}"
        if self.unit == "pct":
            signed = any(w in self.label.lower() for w in ("change", "growth", " vs "))
            return f"{v:+.1f}%" if signed else f"{v:.1f}%"
        if self.unit == "x":
            return f"{v:.2f}x"
        if self.unit == "days":
            return f"{v:.0f} days"
        if self.unit == "level":
            return f"{v:.1f}"
        return f"{v:,.2f}"


def _money(v: float, currency: str) -> str:
    a, sign = abs(v), "-" if v < 0 else ""
    prefix = "$" if currency == "USD" else f"{currency} "
    if a >= 1e9:
        return f"{sign}{prefix}{a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}{prefix}{a / 1e6:,.1f}M"
    return f"{sign}{prefix}{a:,.0f}"


class _Sheet:
    def __init__(self):
        self.facts: list[Fact] = []
        self.gaps: list[str] = []
        self.currency = "USD"
        self.quote_currency = "USD"

    def add(self, label, value, unit, source) -> None:
        if value is None:
            return
        if not isinstance(value, str):
            value = float(value)
            if not math.isfinite(value):
                return
        if unit == "money":
            currency = self.currency
        elif unit == "price":
            currency = self.quote_currency
        else:
            currency = "USD"
        self.facts.append(Fact(f"F{len(self.facts) + 1}", label, value, unit, source, currency))

    def add_gap(self, message: str) -> None:
        if message and message not in self.gaps:
            self.gaps.append(message)


class _SymbolContext:
    """Per-symbol lazy ``yf.Ticker`` holder and once-fetched ``info`` cache.

    Reuses a single ``yf.Ticker`` across sections on the happy path so ``t.info``
    is fetched at most once per symbol. On any retry attempt (``attempt > 0``)
    inside ``yf_retry``, constructs a fresh ``yf.Ticker`` so a rate-limited or
    failed request never reads back a poisoned cached empty dict.
    """

    def __init__(self, canonical: str):
        self.canonical = canonical
        self._ticker: yf.Ticker | None = None
        self._info_loaded = False
        self._info: dict | None = None
        self._info_error: Exception | None = None

    def ticker(self) -> yf.Ticker:
        if self._ticker is None:
            self._ticker = yf.Ticker(self.canonical)
        return self._ticker

    def call(self, getter):
        attempt = 0

        def _invoke():
            nonlocal attempt
            current = attempt
            attempt += 1
            if current == 0:
                t = self.ticker()
            else:
                t = yf.Ticker(self.canonical)
                self._ticker = t
            return getter(t)

        return yf_retry(_invoke)

    def get_info(self) -> dict | None:
        if not self._info_loaded:
            self._info_loaded = True
            try:
                raw = self.call(lambda t: getattr(t, "info", None))
                self._info = raw if isinstance(raw, dict) else {}
            except Exception as exc:  # noqa: BLE001
                self._info_error = exc
                self._info = None
        if self._info_error is not None:
            raise self._info_error
        return self._info


# ---------------------------------------------------------------- price facts

def _session_open(trade_date: str) -> bool:
    """Whether ``trade_date`` is today and the US cash session has not closed."""
    now = datetime.now(ZoneInfo("America/New_York"))
    return trade_date == get_current_date() and now.weekday() < 5 and now.hour < 16


def _price_facts(sheet: _Sheet, symbol: str, trade_date: str, asset_type: str) -> None:
    df = load_ohlcv(symbol, trade_date, fill_gaps=False).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"])
    df = df[(df["Date"] <= pd.to_datetime(trade_date)) & (df["Close"] > 0)]
    df = df.sort_values("Date").reset_index(drop=True)
    if len(df) < 2:
        sheet.gaps.append("price history (fewer than 2 bars)")
        return

    close, high, low = df["Close"], df["High"], df["Low"]
    last = float(close.iloc[-1])
    last_date = f"{df['Date'].iloc[-1]:%Y-%m-%d}"
    src = f"daily bars through {last_date}"
    if asset_type == "stock" and last_date == trade_date and _session_open(trade_date):
        src += " (the last bar is an unfinished session: its close is a live price)"
    sheet.add("Latest close", last, "price", src)
    sheet.add("Latest bar date", last_date, "date", src)

    for n in (1, 5, 20, 60):
        if len(close) > n:
            unit_lbl = "session" if n == 1 else "sessions"
            sheet.add(f"Price change over last {n} {unit_lbl}",
                      (last / float(close.iloc[-1 - n]) - 1) * 100, "pct", src)

    peak = float(close.tail(10).max())
    sheet.add("Highest close in last 10 sessions", peak, "price", src)
    sheet.add("Current close vs highest close of last 10 sessions", (last / peak - 1) * 100, "pct", src)

    yr = df[df["Date"] > df["Date"].iloc[-1] - pd.Timedelta(days=365)]
    hi_idx = yr["Close"].idxmax()
    lo_idx = yr["Close"].idxmin()
    hi_val, hi_date = float(yr.loc[hi_idx, "Close"]), f"{yr.loc[hi_idx, 'Date']:%Y-%m-%d}"
    lo_val, lo_date = float(yr.loc[lo_idx, "Close"]), f"{yr.loc[lo_idx, 'Date']:%Y-%m-%d}"
    sheet.add(f"52-week closing high ({hi_date})", hi_val, "price", src)
    sheet.add(f"52-week closing low ({lo_date})", lo_val, "price", src)
    sheet.add("Current close vs 52-week closing high", (last / hi_val - 1) * 100, "pct", src)
    sheet.add("Current close vs 52-week closing low", (last / lo_val - 1) * 100, "pct", src)

    for n in (50, 200):
        if len(close) >= n:
            sma = float(close.tail(n).mean())
            sheet.add(f"{n}-day simple moving average", sma, "price", src)
            sheet.add(f"Close vs {n}-day SMA", (last / sma - 1) * 100, "pct", src)
        else:
            sheet.gaps.append(f"{n}-day SMA (only {len(close)} bars)")

    ema10 = float(close.ewm(span=10, adjust=False).mean().iloc[-1])
    sheet.add("10-day EMA", ema10, "price", src)
    sheet.add("Close vs 10-day EMA", (last / ema10 - 1) * 100, "pct", src)

    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    sheet.add("RSI(14)", float(rsi.iloc[-1]), "level", src)

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    atr_pct = atr / last * 100
    sheet.add("ATR(14), average daily range", atr, "price", src)
    sheet.add("ATR(14) as % of close", atr_pct, "pct", src)
    for mult in (1.0, 1.5, 2.0):
        sheet.add(f"Price {mult:g} ATR below close (long stop / short downside target)", last - mult * atr, "price", src)
    for mult in (1.0, 1.5, 2.0):
        sheet.add(f"Price {mult:g} ATR above close (short stop / upside resistance)", last + mult * atr, "price", src)
    if atr_pct > 0:
        sheet.add("Max POSITION NOTIONAL (% NAV) so 1.0 ATR stop-out loss = 1% NAV", 100.0 / (1.0 * atr_pct), "pct", src)
        sheet.add("Max POSITION NOTIONAL (% NAV) so 1.5 ATR stop-out loss = 1% NAV", 100.0 / (1.5 * atr_pct), "pct", src)
        sheet.add("Max POSITION NOTIONAL (% NAV) so 2.0 ATR gap loss = 1% NAV", 100.0 / (2.0 * atr_pct), "pct", src)

    daily = close.pct_change().dropna().tail(20)
    if len(daily) >= 10:
        periods = 365 if asset_type == "crypto" else 252
        sheet.add("Annualized volatility, last 20 sessions", float(daily.std()) * periods ** 0.5 * 100, "pct", src)


# ---------------------------------------------------------- fundamental facts

def _row(frame: pd.DataFrame, *names: str) -> pd.Series | None:
    for name in names:
        if name in frame.index:
            s = frame.loc[name]
            if isinstance(s, pd.DataFrame):  # a duplicated row label
                s = s.iloc[0]
            s = pd.to_numeric(s, errors="coerce").dropna()
            if not s.empty:
                return s
    return None


def _published(frame, trade_date: str, fiscal_year_ends: set, non_us: bool) -> pd.DataFrame:
    """Quarterly columns known on ``trade_date``, newest first."""
    if frame is None or getattr(frame, "empty", True):
        return pd.DataFrame()
    live = trade_date >= get_current_date()
    run = pd.Timestamp(trade_date)
    keep = []
    for col in frame.columns:
        end = pd.to_datetime(col, errors="coerce")
        if pd.isna(end) or end > run:
            continue
        if not live:
            lag = (NON_US_LAG_DAYS if non_us else
                   FISCAL_YEAR_END_LAG_DAYS if end.normalize() in fiscal_year_ends else QUARTER_LAG_DAYS)
            if end + pd.Timedelta(days=lag) > run:
                continue
        keep.append(col)
    out = frame[keep]
    return out[sorted(out.columns, key=pd.Timestamp, reverse=True)]


def _dated(s: pd.Series, anchor, days: int, tolerance: int):
    """The label of the value ``days`` before ``anchor``, or None."""
    anchor = pd.Timestamp(anchor)
    for d in s.index:
        if abs((anchor - pd.Timestamp(d)).days - days) <= tolerance:
            return d
    return None


def _growth(sheet: _Sheet, name: str, s: pd.Series, src: str, yoy_rate: bool = True) -> dict:
    """Latest, quarter-on-quarter and year-on-year for one quarterly series."""
    out: dict = {}
    latest_d, latest = s.index[0], float(s.iloc[0])
    out["latest"] = latest
    sheet.add(f"{name}, latest quarter ({pd.Timestamp(latest_d):%Y-%m-%d})", latest, "money", src)
    lo, hi = _QUARTER_GAP_DAYS
    prior = next((d for d in s.index[1:] if lo <= (pd.Timestamp(latest_d) - pd.Timestamp(d)).days <= hi), None)
    if prior is not None and s[prior] > 0 and latest >= 0:
        sheet.add(f"{name} growth vs prior quarter", (latest / float(s[prior]) - 1) * 100, "pct", src)
    yago = _dated(s, latest_d, 365, _YEAR_AGO_TOLERANCE_DAYS)
    if yago is not None:
        base = float(s[yago])
        sheet.add(f"{name}, same quarter a year earlier ({pd.Timestamp(yago):%Y-%m-%d})", base, "money", src)
        if yoy_rate and base > 0 and latest >= 0:
            g = (latest / base - 1) * 100
            out["yoy_pct"] = g
            sheet.add(f"{name} growth year over year (percent)", g, "pct", src)
            sheet.add(f"{name} year over year as a multiple (latest / year-ago; {g:+.1f}% growth)",
                      latest / base, "x", src)
    return out


def _fundamental_facts(
    sheet: _Sheet,
    symbol: str,
    trade_date: str,
    *,
    ctx: _SymbolContext | None = None,
    info: dict | None = None,
) -> None:
    canonical = normalize_symbol(symbol)
    local_ctx = ctx or _SymbolContext(canonical)
    try:
        info_meta = (info if info is not None else local_ctx.get_info()) or {}
        sheet.currency = info_meta.get("financialCurrency") or "USD"
        quote_ccy = info_meta.get("currency")
        if quote_ccy:
            sheet.quote_currency = quote_ccy
            # Backfill true quote currency onto earlier price rows for non-US tickers (.L, .T, .DE, etc.).
            if quote_ccy != "USD":
                sheet.facts = [
                    replace(f, currency=quote_ccy) if f.unit == "price" else f
                    for f in sheet.facts
                ]
    except Exception:  # noqa: BLE001 — unknown currency is stated, not assumed away
        sheet.currency = "unknown-currency"
    try:
        annual = local_ctx.call(lambda t: t.income_stmt)
        fy_ends = {pd.Timestamp(c).normalize() for c in annual.columns} if annual is not None else set()
    except Exception:  # noqa: BLE001 — without it every quarter takes the longer lag
        fy_ends = None
    non_us = "." in canonical
    lag_args = (fy_ends if fy_ends is not None else _AllQuarters(), non_us)

    inc = _published(local_ctx.call(lambda t: t.quarterly_income_stmt), trade_date, *lag_args)
    bal = _published(local_ctx.call(lambda t: t.quarterly_balance_sheet), trade_date, *lag_args)
    cf = _published(local_ctx.call(lambda t: t.quarterly_cashflow), trade_date, *lag_args)
    if inc.empty:
        sheet.gaps.append("quarterly income statement")
        return
    src = "quarterly statements, dated by period end, as currently reported (may include restatements)"

    rev = _row(inc, "Total Revenue", "Operating Revenue")
    if rev is not None:
        _growth(sheet, "Revenue", rev, src)
    ni = _row(inc, "Net Income", "Net Income Common Stockholders")
    if ni is not None:
        _growth(sheet, "Net income", ni, src)
    gp = _row(inc, "Gross Profit")
    if rev is not None and gp is not None:
        margin = (gp / rev.reindex(gp.index) * 100).dropna()
        if not margin.empty:
            sheet.add("Gross margin, latest quarter", float(margin.iloc[0]), "pct", src)
            yago = _dated(margin, margin.index[0], 365, _YEAR_AGO_TOLERANCE_DAYS)
            if yago is not None:
                sheet.add("Gross margin, same quarter a year earlier", float(margin[yago]), "pct", src)

    if not bal.empty:
        ar = _row(bal, "Accounts Receivable", "Receivables")
        if ar is not None:
            # Receivables are judged against revenue through days sales
            # outstanding (91-day quarter), not by comparing two growth rates:
            # a growth rate off a tiny base (IREN: $1.6M to $21.1M, +1,247%)
            # reads as alarming while collections actually sped up.
            dso = (ar / rev.reindex(ar.index) * 91).dropna() if rev is not None else pd.Series(dtype=float)
            yago_dso = None
            if not dso.empty:
                top = dso.index[0]
                d = _dated(dso, top, 365, _YEAR_AGO_TOLERANCE_DAYS)
                yago_dso = float(dso[d]) if d is not None else None
            tiny_base = yago_dso is not None and yago_dso < MIN_RECEIVABLES_BASE_DAYS
            _growth(sheet, "Accounts receivable", ar, src, yoy_rate=not tiny_base)
            if tiny_base:
                sheet.gaps.append(
                    f"accounts receivable growth rate (year-ago base was {yago_dso:.1f} days of sales, "
                    "too small for a rate to mean anything; use days sales outstanding)")
            if not dso.empty:
                sheet.add("Days sales outstanding, latest quarter", float(dso.iloc[0]), "days", src)
                prior = _dated(dso, top, 91, _YEAR_AGO_TOLERANCE_DAYS)
                if prior is not None:
                    sheet.add("Days sales outstanding, prior quarter", float(dso[prior]), "days", src)
                if yago_dso is not None:
                    sheet.add("Days sales outstanding, year-ago quarter", yago_dso, "days", src)
                if yago_dso is not None and not tiny_base:
                    now = float(dso.iloc[0])
                    faster, moved = ("FASTER", "rose") if now > yago_dso else ("SLOWER", "fell")
                    sheet.add("Receivables vs revenue, year over year",
                              f"receivables grew {faster} than revenue: days sales outstanding {moved} "
                              f"from {yago_dso:.0f} to {now:.0f} days", "text", src)
        bal_vals: dict[str, float] = {}
        for label, names in (("Cash and equivalents", ("Cash And Cash Equivalents",)),
                             ("Total debt", ("Total Debt",)),
                             ("Inventory", ("Inventory",))):
            s = _row(bal, *names)
            if s is not None:
                val = float(s.iloc[0])
                bal_vals[label] = val
                sheet.add(f"{label}, latest quarter", val, "money", src)
        if "Cash and equivalents" in bal_vals and "Total debt" in bal_vals:
            sheet.add(
                "Net cash / (net debt), latest quarter (cash minus total debt)",
                bal_vals["Cash and equivalents"] - bal_vals["Total debt"],
                "money",
                src,
            )
        # Customer prepayments: revenue already paid for and not yet earned.
        # Left off the sheet, a true claim about it read as unverifiable and
        # was discounted (IREN, $1.84B at 2026-06-30).
        parts = [p for p in (_row(bal, "Current Deferred Revenue"), _row(bal, "Non Current Deferred Revenue"))
                 if p is not None]
        if parts:
            deferred = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
            deferred = deferred[sorted(deferred.index, key=pd.Timestamp, reverse=True)]
            sheet.add("Deferred revenue (customer prepayments), latest quarter", float(deferred.iloc[0]), "money", src)
            prior = _dated(deferred, deferred.index[0], 91, _YEAR_AGO_TOLERANCE_DAYS)
            if prior is not None:
                sheet.add("Deferred revenue, prior quarter", float(deferred[prior]), "money", src)

    if not cf.empty:
        ocf = _row(cf, "Operating Cash Flow")
        if ocf is not None:
            sheet.add("Operating cash flow, latest quarter", float(ocf.iloc[0]), "money", src)
        fcf = _row(cf, "Free Cash Flow")
        if fcf is not None:
            # Operating cash flow minus what this vendor classes as capital
            # spending, which can be broader than the filing's PP&E line
            # (IREN FY2026: $4.45B here, $3.0B in the 10-K).
            sheet.add("Free cash flow, latest quarter (vendor's definition of capital spending; "
                      "may differ from the filing)", float(fcf.iloc[0]), "money", src)

    # Share count and YoY dilution (catches heavy equity issuance that revenue/margin rows hide).
    shares = None
    share_basis = ""
    for candidate_label, frame_src, row_names in (
        ("Diluted average share count", inc, ("Diluted Average Shares",)),
        ("Basic average share count", inc, ("Basic Average Shares",)),
        ("Period-end share count", bal, ("Ordinary Shares Number", "Share Issued")),
    ):
        if frame_src is not None and not frame_src.empty:
            s = _row(frame_src, *row_names)
            if s is not None and len(s) >= 1:
                shares, share_basis = s, candidate_label
                break
    if shares is not None and len(shares) >= 1:
        latest_sh = float(shares.iloc[0])
        if latest_sh > 0:
            sheet.add(f"{share_basis}, latest quarter (millions)", latest_sh / 1e6, "level", src)
            yago = _dated(shares, shares.index[0], 365, _YEAR_AGO_TOLERANCE_DAYS)
            if yago is not None and float(shares[yago]) > 0:
                sheet.add("Share count change year over year", (latest_sh / float(shares[yago]) - 1) * 100, "pct", src)


class _AllQuarters(set):
    """Stands in for unknown fiscal year ends: every quarter takes the Q4 lag."""

    def __contains__(self, item) -> bool:
        return True


def _insider_facts(
    sheet: _Sheet,
    symbol: str,
    trade_date: str,
    *,
    ctx: _SymbolContext | None = None,
) -> None:
    local_ctx = ctx or _SymbolContext(normalize_symbol(symbol))
    data = local_ctx.call(lambda t: t.insider_transactions)
    if data is None or data.empty or "Start Date" not in data:
        sheet.gaps.append("insider transactions")
        return
    end = pd.Timestamp(trade_date)
    start = end - pd.Timedelta(days=INSIDER_WINDOW_DAYS)
    dates = pd.to_datetime(data["Start Date"], errors="coerce")
    # The vendor serves only recent filings; a window it does not reach back to
    # is unobserved, not a window with no insider activity.
    if dates.min() > start:
        sheet.gaps.append(f"insider transactions before {dates.min():%Y-%m-%d} (vendor serves recent filings only)")
        return
    d = data[(dates <= end) & (dates > start)]
    text = d.get("Text", pd.Series("", index=d.index)).fillna("").astype(str)
    value = pd.to_numeric(d.get("Value", pd.Series(0.0, index=d.index)), errors="coerce").fillna(0)
    is_sale = text.str.contains("Sale", case=False)
    is_buy = text.str.contains("Purchase", case=False)
    unstated = (text.str.strip() == "") & (value > 0)
    src = f"insider filings, {INSIDER_WINDOW_DAYS} days to {trade_date} (dated by transaction; filed up to 2 business days later)"
    currency, sheet.currency = sheet.currency, "USD"
    sheet.add(f"Insider open-market sales, last {INSIDER_WINDOW_DAYS} days (value)", float(value[is_sale].sum()), "money", src)
    sheet.add(f"Insider open-market purchases, last {INSIDER_WINDOW_DAYS} days (value)", float(value[is_buy].sum()), "money", src)
    if unstated.any():
        sheet.add(f"Insider transactions with no stated type, last {INSIDER_WINDOW_DAYS} days (value)",
                  float(value[unstated].sum()), "money", src)
    sales = d[is_sale]
    if not sales.empty:
        who = sales["Insider"].fillna("?") + " (" + sales.get("Position", pd.Series("", index=sales.index)).fillna("") + ")"
        for name, v in value[is_sale].groupby(who).sum().sort_values(ascending=False).items():
            sheet.add(f"Insider sales by {name}", float(v), "money", src)
    sheet.currency = currency


def _calendar_facts(
    sheet: _Sheet,
    symbol: str,
    trade_date: str,
    *,
    ctx: _SymbolContext | None = None,
) -> None:
    """Next earnings date (live-only) and historical earnings-day reactions (point-in-time safe)."""
    canonical = normalize_symbol(symbol)
    local_ctx = ctx or _SymbolContext(canonical)
    live = trade_date >= get_current_date()
    today = date.fromisoformat(trade_date)

    events: list[tuple[pd.Timestamp, str]] = []
    non_us = "." in canonical
    try:
        def _fetch_earnings_dates(t):
            getter = getattr(t, "get_earnings_dates", None)
            return getter(limit=_EARNINGS_HISTORY + 4) if callable(getter) else None

        frame = local_ctx.call(_fetch_earnings_dates)
        if frame is not None and not getattr(frame, "empty", True):
            for ts in frame.index:
                ts = pd.Timestamp(ts)
                local = ts.tz_convert(_NY) if ts.tzinfo else ts
                if non_us:
                    # US Eastern hours do not classify foreign-exchange sessions.
                    when = "time not confirmed"
                else:
                    minutes = local.hour * 60 + local.minute
                    when = (
                        "before open" if minutes < 9 * 60 + 30
                        else "after close" if minutes >= 16 * 60
                        else "time not confirmed"
                    )
                events.append((local, when))
    except Exception:  # noqa: BLE001 — fall back to calendar below
        events = []

    added_next = False
    if live and events:
        upcoming = [e for e in events if e[0].date() >= today]
        if upcoming:
            next_report = min(upcoming, key=lambda e: e[0])
            sheet.add(
                "Next earnings report",
                f"{next_report[0]:%Y-%m-%d} ({next_report[1]})",
                "date",
                "vendor earnings calendar",
            )
            added_next = True

    if live and not added_next:
        cal = local_ctx.call(lambda t: getattr(t, "calendar", None)) or {}
        dates = cal.get("Earnings Date") or [] if isinstance(cal, dict) else []
        if dates:
            sheet.add("Next scheduled earnings date", str(dates[0]), "date", "vendor calendar (live)")

    if events:
        try:
            bars = load_ohlcv(symbol, trade_date, fill_gaps=False).copy()
            bars["Date"] = pd.to_datetime(bars["Date"], errors="coerce").dt.normalize()
            closes = bars.dropna(subset=["Date", "Close"]).set_index("Date")["Close"]
            moves_list: list[tuple[str, float]] = []
            for ts, when in events:
                day = pd.Timestamp(ts.date())
                if day >= pd.Timestamp(trade_date) or when == "time not confirmed":
                    continue
                before = closes[closes.index < day] if when != "after close" else closes[closes.index <= day]
                after = closes[closes.index >= day] if when != "after close" else closes[closes.index > day]
                if before.empty or after.empty:
                    continue
                b_day, a_day = before.index[-1], after.index[0]
                tag = "AMC" if when == "after close" else "BMO"
                moves_list.append((
                    f"{day:%Y-%m-%d} {tag} ({b_day:%Y-%m-%d}->{a_day:%Y-%m-%d})",
                    (float(after.iloc[0]) / float(before.iloc[-1]) - 1) * 100,
                ))
                if len(moves_list) == _EARNINGS_HISTORY:
                    break
            if moves_list:
                abs_moves = [abs(m) for _, m in moves_list]
                sheet.add(
                    f"Average absolute earnings-day move, last {len(abs_moves)} reports",
                    sum(abs_moves) / len(abs_moves),
                    "pct",
                    "daily closes around past report dates",
                )
                sheet.add(
                    f"Largest absolute earnings-day move, last {len(abs_moves)} reports",
                    max(abs_moves),
                    "pct",
                    "daily closes around past report dates",
                )
                sheet.add(
                    "Past earnings-day moves, pre-report close to first post-report close (newest first)",
                    ", ".join(f"{d}: {m:+.1f}%" for d, m in moves_list),
                    "text",
                    "daily closes around past report dates",
                )
            # Compute largest single-session move OUTSIDE earnings (+-1 trading day) over last 60 sessions
            # so downstream agents never mislabel an earnings-day drop as an unscheduled gap.
            recent_bars = closes.tail(61)
            if len(recent_bars) >= 5:
                rets = recent_bars.pct_change().dropna() * 100
                earnings_days = {pd.Timestamp(ts.date()) for ts, _ in events}
                bar_idx = list(closes.index)
                excluded = set()
                for ed in earnings_days:
                    excluded.add(ed)
                    pos = closes.index.searchsorted(ed)
                    for adj in (pos - 1, pos, pos + 1):
                        if 0 <= adj < len(bar_idx):
                            excluded.add(bar_idx[adj])
                non_earn = rets[~rets.index.isin(excluded)]
                if not non_earn.empty:
                    worst_dt = non_earn.abs().idxmax()
                    worst_pct = float(non_earn.loc[worst_dt])
                    sheet.add(
                        "Largest single-session move outside earnings (±1 trading day), last 60 sessions",
                        f"{worst_dt:%Y-%m-%d}: {worst_pct:+.1f}%",
                        "text",
                        "daily bars excluding earnings dates",
                    )
        except Exception:  # noqa: BLE001 — price history unavailable
            pass


def _benchmark_facts(sheet: _Sheet, symbol: str, trade_date: str) -> None:
    """Point-in-time relative performance against the regional benchmark."""
    canonical = normalize_symbol(symbol)
    benchmark = resolve_benchmark(symbol, get_config())
    if not benchmark or normalize_symbol(benchmark) == canonical:
        return
    try:
        stock_df = load_ohlcv(symbol, trade_date, fill_gaps=False).copy()
        bench_df = load_ohlcv(benchmark, trade_date, fill_gaps=False).copy()
    except Exception:  # noqa: BLE001 — benchmark optional
        return
    for frame in (stock_df, bench_df):
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    s = (
        stock_df.dropna(subset=["Date", "Close"])
        .loc[lambda d: (d["Date"] <= pd.Timestamp(trade_date)) & (d["Close"] > 0)]
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")["Close"]
        .sort_index()
    )
    b = (
        bench_df.dropna(subset=["Date", "Close"])
        .loc[lambda d: (d["Date"] <= pd.Timestamp(trade_date)) & (d["Close"] > 0)]
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")["Close"]
        .sort_index()
    )
    aligned = pd.concat({"stock": s, "bench": b}, axis=1).dropna()
    if len(aligned) < 6:
        return
    last_date = f"{aligned.index[-1]:%Y-%m-%d}"
    src = f"daily bars vs {benchmark} through {last_date}"
    s_last, b_last = float(aligned["stock"].iloc[-1]), float(aligned["bench"].iloc[-1])
    for n in (5, 20, 60):
        if len(aligned) > n:
            s_ret = (s_last / float(aligned["stock"].iloc[-1 - n]) - 1) * 100
            b_ret = (b_last / float(aligned["bench"].iloc[-1 - n]) - 1) * 100
            sheet.add(f"Relative performance vs {benchmark}, last {n} sessions", s_ret - b_ret, "pct", src)


def _valuation_and_consensus_facts(
    sheet: _Sheet,
    symbol: str,
    trade_date: str,
    *,
    ctx: _SymbolContext | None = None,
    info: dict | None = None,
) -> None:
    """Live-only valuation multiples, analyst targets, consensus estimates, surprises, and revisions."""
    if trade_date < get_current_date():
        return
    canonical = normalize_symbol(symbol)
    local_ctx = ctx or _SymbolContext(canonical)
    saved_currency = sheet.currency
    latest_close = next((float(f.value) for f in sheet.facts if f.label == "Latest close" and isinstance(f.value, (int, float))), None)

    # 1) Valuation multiples & short interest from Ticker.info (reuses cached info when available)
    try:
        resolved_info = info if info is not None else local_ctx.get_info()
        if isinstance(resolved_info, dict) and any(v is not None for v in resolved_info.values()):
            quote = resolved_info.get("currency")
            main_ccy = _MAIN_UNIT.get(quote, quote) if quote else "unknown-currency"
            if quote:
                sheet.quote_currency = quote
                sheet.facts = [
                    replace(f, currency=quote) if f.unit == "price" and (not f.currency or f.currency != quote) else f
                    for f in sheet.facts
                ]
            src = "Yahoo quote overview (live)"
            sheet.currency = main_ccy
            sheet.add("Market cap", resolved_info.get("marketCap"), "money", src)
            sheet.add("Enterprise value", resolved_info.get("enterpriseValue"), "money", src)
            sheet.currency = saved_currency
            bvps = resolved_info.get("bookValue")
            pb_val = resolved_info.get("priceToBook")
            if not (isinstance(bvps, (int, float)) and math.isfinite(bvps) and bvps > 0):
                if (
                    latest_close
                    and isinstance(pb_val, (int, float))
                    and math.isfinite(pb_val)
                    and pb_val > 0
                ):
                    bvps = latest_close / pb_val
            if isinstance(bvps, (int, float)) and math.isfinite(bvps) and bvps > 0:
                sheet.add("Book value per share", float(bvps), "price", src)
            for label, key, require_pos in (
                ("Trailing P/E (TTM)", "trailingPE", True),
                ("Forward P/E (next FY)", "forwardPE", True),
                ("PEG ratio", "pegRatio", True),
                ("Price / sales (TTM)", "priceToSalesTrailing12Months", True),
                ("Enterprise value / revenue (TTM)", "enterpriseToRevenue", True),
                ("Enterprise value / EBITDA", "enterpriseToEbitda", True),
                ("Price / book", "priceToBook", True),
            ):
                val = resolved_info.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val):
                    if require_pos and val <= 0:
                        continue
                    sheet.add(label, val, "x", src)
            short_pct = resolved_info.get("shortPercentOfFloat")
            if isinstance(short_pct, (int, float)) and math.isfinite(short_pct):
                sheet.add("Short interest (% of float)", short_pct * 100, "pct", src)
            beta = resolved_info.get("beta")
            if isinstance(beta, (int, float)) and math.isfinite(beta):
                sheet.add("Beta", beta, "level", src)
        else:
            sheet.add_gap("valuation: info (empty)")
    except Exception as exc:  # noqa: BLE001
        sheet.currency = saved_currency
        logger.warning("fact sheet: valuation info unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: info ({type(exc).__name__})")

    # 2) Analyst price targets
    try:
        targets = local_ctx.call(lambda t: getattr(t, "analyst_price_targets", None))
        if isinstance(targets, dict) and targets:
            src = "Yahoo analyst consensus (live)"
            mean = targets.get("mean")
            low, high = targets.get("low"), targets.get("high")
            if isinstance(mean, (int, float)) and math.isfinite(mean):
                sheet.add("Analyst price target (mean)", mean, "price", src)
                cur = latest_close or targets.get("current")
                if isinstance(cur, (int, float)) and cur > 0 and math.isfinite(cur):
                    sheet.add("Analyst mean target vs latest close", (mean / cur - 1) * 100, "pct", src)
            if (
                isinstance(low, (int, float)) and isinstance(high, (int, float))
                and math.isfinite(low) and math.isfinite(high)
            ):
                p = "$" if sheet.quote_currency == "USD" else f"{sheet.quote_currency} "
                sheet.add("Analyst price target range (low-high)", f"{p}{low:,.2f}-{p}{high:,.2f}", "text", src)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fact sheet: analyst_price_targets unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: analyst_price_targets ({type(exc).__name__})")

    # 3) Consensus EPS & revenue estimates (current quarter, current FY, next FY)
    saved_qccy = sheet.quote_currency
    try:
        eps_est = local_ctx.call(lambda t: getattr(t, "earnings_estimate", None))
        if isinstance(eps_est, pd.DataFrame) and not eps_est.empty:
            src = "Yahoo analyst consensus (live)"
            for period, plabel in (
                ("0q", "current quarter"),
                ("0y", "current fiscal year"),
                ("+1y", "next fiscal year"),
            ):
                if period in eps_est.index:
                    row = eps_est.loc[period]
                    avg = row.get("avg")
                    year_ago = row.get("yearAgoEps")
                    n_analysts = row.get("numberOfAnalysts")
                    growth = row.get("growth")
                    ccy = row.get("currency")
                    eps_ccy = str(ccy) if pd.notna(ccy) and str(ccy) else saved_qccy
                    suffix = f" ({int(n_analysts)} analysts)" if pd.notna(n_analysts) else ""
                    if pd.notna(avg):
                        sheet.quote_currency = eps_ccy
                        sheet.add(f"Consensus EPS estimate, {plabel}{suffix}", float(avg), "price", src)
                        sheet.quote_currency = saved_qccy
                        if period == "0y" and latest_close and float(avg) > 0 and eps_ccy == saved_qccy:
                            sheet.add("Implied P/E (current FY consensus)", latest_close / float(avg), "x", src)
                    # Only emit EPS growth % when both bases are positive and non-tiny
                    # (sign flips like +0.03 -> -1.25 produce meaningless -4,225% noise).
                    if (
                        pd.notna(growth)
                        and pd.notna(avg)
                        and pd.notna(year_ago)
                        and float(year_ago) >= 0.05
                        and float(avg) > 0
                    ):
                        sheet.add(f"Consensus EPS growth (year over year), {plabel}", float(growth) * 100, "pct", src)
    except Exception as exc:  # noqa: BLE001
        sheet.quote_currency = saved_qccy
        logger.warning("fact sheet: earnings_estimate unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: earnings_estimate ({type(exc).__name__})")

    try:
        rev_est = local_ctx.call(lambda t: getattr(t, "revenue_estimate", None))
        if isinstance(rev_est, pd.DataFrame) and not rev_est.empty:
            src = "Yahoo analyst consensus (live)"
            latest_q_rev = next(
                (
                    f
                    for f in sheet.facts
                    if f.label.startswith("Revenue, latest quarter (")
                    and isinstance(f.value, (int, float))
                    and f.value > 0
                ),
                None,
            )
            for period, plabel in (
                ("0q", "current quarter"),
                ("0y", "current fiscal year"),
                ("+1y", "next fiscal year"),
            ):
                if period in rev_est.index:
                    row = rev_est.loc[period]
                    avg = row.get("avg")
                    growth = row.get("growth")
                    ccy = row.get("currency")
                    est_ccy = str(ccy) if pd.notna(ccy) and str(ccy) else saved_currency
                    if pd.notna(avg):
                        sheet.currency = est_ccy
                        sheet.add(f"Consensus revenue estimate, {plabel}", float(avg), "money", src)
                        sheet.currency = saved_currency
                        if (
                            period == "0q"
                            and latest_q_rev is not None
                            and float(avg) > 0
                            and (not latest_q_rev.currency or not est_ccy or latest_q_rev.currency == est_ccy)
                        ):
                            seq_pct = (float(avg) / float(latest_q_rev.value) - 1) * 100
                            sheet.add(
                                "Implied sequential revenue change (current quarter consensus vs latest reported quarter)",
                                seq_pct,
                                "pct",
                                src,
                            )
                    if pd.notna(growth):
                        sheet.add(f"Consensus revenue growth (year over year), {plabel}", float(growth) * 100, "pct", src)
    except Exception as exc:  # noqa: BLE001
        sheet.currency = saved_currency
        logger.warning("fact sheet: revenue_estimate unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: revenue_estimate ({type(exc).__name__})")

    # 4) Quarterly EPS surprise history
    try:
        hist = local_ctx.call(lambda t: getattr(t, "earnings_history", None))
        if isinstance(hist, pd.DataFrame) and not hist.empty and "surprisePercent" in hist.columns:
            src = "Yahoo earnings history (live)"
            recent = hist.dropna(subset=["surprisePercent"]).tail(4)
            if not recent.empty:
                entries = []
                beats = 0
                for idx, row in recent.iloc[::-1].iterrows():
                    sp = float(row["surprisePercent"]) * 100
                    if sp > 0:
                        beats += 1
                    qdate = f"{pd.Timestamp(idx):%Y-%m-%d}" if not isinstance(idx, str) else idx
                    entries.append(f"{qdate}: {sp:+.1f}%")
                sheet.add(f"Quarterly EPS surprises (last {len(entries)}, newest first)", ", ".join(entries), "text", src)
                sheet.add(f"EPS beat count, last {len(entries)} quarters", f"{beats}/{len(entries)}", "text", src)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fact sheet: earnings_history unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: earnings_history ({type(exc).__name__})")

    # 5) EPS estimate revisions & recommendations summary
    try:
        rev = local_ctx.call(lambda t: getattr(t, "eps_revisions", None))
        if isinstance(rev, pd.DataFrame) and not rev.empty:
            src = "Yahoo analyst consensus (live)"
            cols = {str(c).lower(): c for c in rev.columns}
            up30_col, dn30_col = cols.get("uplast30days"), cols.get("downlast30days")
            if up30_col and dn30_col:
                for period, plabel in (("0q", "current quarter"), ("0y", "current fiscal year")):
                    if period in rev.index:
                        up30, dn30 = rev.loc[period, up30_col], rev.loc[period, dn30_col]
                        if pd.notna(up30) and pd.notna(dn30):
                            sheet.add(f"EPS revisions ({plabel}, last 30 days)", f"{int(up30)} up / {int(dn30)} down", "text", src)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fact sheet: eps_revisions unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: eps_revisions ({type(exc).__name__})")

    try:
        recs = local_ctx.call(lambda t: getattr(t, "recommendations_summary", None))
        if isinstance(recs, pd.DataFrame) and not recs.empty and "period" in recs.columns:
            cur_rec = recs[recs["period"] == "0m"]
            if not cur_rec.empty:
                r = cur_rec.iloc[0]
                parts = [
                    f"{int(r[col])} {label}"
                    for col, label in (
                        ("strongBuy", "Strong Buy"),
                        ("buy", "Buy"),
                        ("hold", "Hold"),
                        ("sell", "Sell"),
                        ("strongSell", "Strong Sell"),
                    )
                    if col in r and pd.notna(r[col])
                ]
                if parts:
                    sheet.add("Wall Street analyst ratings (current month)", ", ".join(parts), "text", "Yahoo analyst consensus (live)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("fact sheet: recommendations_summary unavailable for %s: %s", symbol, exc)
        sheet.add_gap(f"valuation: recommendations_summary ({type(exc).__name__})")

    sheet.currency = saved_currency


_SEC_DILUTION_FORMS = frozenset({
    "S-3", "S-3ASR", "S-3/A",
    "F-3", "F-3ASR", "F-3/A",
    "424B5", "424B3",
})
_SEC_MATERIAL_FORMS = frozenset({
    "8-K", "8-K/A", "PRE 14A", "DEF 14A", "DEFA14A",
    "S-3", "S-3ASR", "S-3/A", "F-3", "F-3ASR", "F-3/A",
    "424B5", "424B3",
    "10-Q", "10-Q/A", "10-K", "10-K/A", "20-F", "20-F/A", "40-F", "6-K",
    "SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A", "S-8",
})
_NOTABLE_EXHIBITS = ("EX-1.1", "EX-5.1", "EX-10.1", "EX-10.2", "EX-99.1")
_NO_RECENT_SEC_FILINGS_VALUE = "None (no material filings)"


def _select_sec_filing_entries(
    matched: list[tuple[date, str, str]],
    limit: int = 8,
) -> tuple[list[str], bool]:
    """Sort newest-first, deduplicate, and cap while never dropping dilution forms."""
    matched_sorted = sorted(matched, key=lambda x: x[0], reverse=True)
    deduped: list[tuple[date, str, str]] = []
    seen: set[str] = set()
    for item in matched_sorted:
        if item[2] not in seen:
            seen.add(item[2])
            deduped.append(item)

    has_dilution = any(form in _SEC_DILUTION_FORMS for _, form, _ in deduped)
    if len(deduped) <= limit:
        return [entry for _, _, entry in deduped], has_dilution

    dilutions = [item for item in deduped if item[1] in _SEC_DILUTION_FORMS]
    non_dilutions = [item for item in deduped if item[1] not in _SEC_DILUTION_FORMS]
    keep_non_dilution = max(0, limit - len(dilutions))
    chosen = sorted(dilutions + non_dilutions[:keep_non_dilution], key=lambda x: x[0], reverse=True)
    return [entry for _, _, entry in chosen], has_dilution


def _collect_edgar_filing_rows(
    block: dict,
    as_of: date,
    cutoff: date,
    matched: list[tuple[date, str, str]],
) -> date | None:
    """Extract material filings in ``[cutoff, as_of]`` from an EDGAR submissions block."""
    forms = block.get("form") or []
    dates = block.get("filingDate") or []
    descs = block.get("primaryDocDescription") or []
    items_col = block.get("items") or []
    if not isinstance(forms, list) or not isinstance(dates, list):
        return None
    earliest: date | None = None
    for idx in range(min(len(forms), len(dates))):
        raw_date = dates[idx]
        if not isinstance(raw_date, str):
            continue
        try:
            f_date = date.fromisoformat(raw_date[:10])
        except ValueError:
            continue
        if earliest is None or f_date < earliest:
            earliest = f_date
        if f_date > as_of or f_date < cutoff:
            continue
        form = str(forms[idx] or "").strip().upper()
        if form not in _SEC_MATERIAL_FORMS:
            continue
        desc = str(descs[idx] or "").strip() if isinstance(descs, list) and idx < len(descs) else ""
        if desc.upper() in ("", form, f"FORM {form}"):
            desc = ""
        else:
            desc = desc.replace("(", "[").replace(")", "]").replace(";", ",")
        raw_items = items_col[idx] if isinstance(items_col, list) and idx < len(items_col) else None
        item_codes: list[str] = []
        if isinstance(raw_items, list):
            item_codes = [str(x).strip() for x in raw_items if str(x).strip()]
        elif isinstance(raw_items, str) and raw_items.strip():
            item_codes = [x.strip() for x in raw_items.split(",") if x.strip()]
        detail_parts = []
        if desc:
            detail_parts.append(desc)
        if item_codes:
            detail_parts.append(f"items: {', '.join(item_codes[:4])}")
        detail = "; ".join(detail_parts)
        entry = f"{f_date:%Y-%m-%d} {form} ({detail})" if detail else f"{f_date:%Y-%m-%d} {form}"
        matched.append((f_date, form, entry))
    return earliest


def _fetch_edgar_recent_filings(
    symbol: str,
    as_of: date,
    cutoff: date,
) -> dict | None:
    """Fetch 90-day material filings directly from SEC EDGAR submissions JSON.

    Returns ``{"recent_sec_filings": list[str], "has_recent_dilution_filing": bool}``
    when EDGAR resolves a CIK and returns valid submissions data, or ``None`` when
    the symbol has no SEC CIK. Raises on EDGAR transport/payload errors so the
    caller can fall back to Yahoo ``sec_filings``.
    """
    cik = sec_edgar.cik_for(symbol)
    if not cik:
        return None
    payload = sec_edgar.get_submissions(cik)
    filings = payload.get("filings") if isinstance(payload, dict) else None
    recent = filings.get("recent") if isinstance(filings, dict) else None
    if not isinstance(recent, dict) or "form" not in recent or "filingDate" not in recent:
        raise ValueError("SEC EDGAR submissions response missing filings.recent")

    matched: list[tuple[date, str, str]] = []
    earliest_seen = _collect_edgar_filing_rows(recent, as_of, cutoff, matched)

    archive_files = filings.get("files") if isinstance(filings, dict) else None
    if isinstance(archive_files, list) and (earliest_seen is None or earliest_seen > cutoff):
        for meta in archive_files:
            if not isinstance(meta, dict):
                continue
            name = str(meta.get("name") or "").strip()
            if not name or "/" in name or "\\" in name or ".." in name:
                continue
            try:
                f_from = date.fromisoformat(str(meta.get("filingFrom", ""))[:10])
                f_to = date.fromisoformat(str(meta.get("filingTo", ""))[:10])
            except ValueError:
                continue
            if f_from <= as_of and f_to >= cutoff:
                archive = sec_edgar.get_submissions_file(name)
                if isinstance(archive, dict):
                    _collect_edgar_filing_rows(archive, as_of, cutoff, matched)

    entries, has_dilution = _select_sec_filing_entries(matched)
    return {
        "recent_sec_filings": entries,
        "has_recent_dilution_filing": has_dilution,
    }


def _fetch_yahoo_recent_filings(
    ctx: _SymbolContext,
    as_of: date,
    cutoff: date,
) -> dict | None:
    """Fallback 90-day SEC filings lookup via Yahoo ``Ticker.sec_filings``."""
    raw = ctx.call(lambda t: getattr(t, "sec_filings", None))
    if not isinstance(raw, list) or not raw:
        return None
    matched: list[tuple[date, str, str]] = []
    valid_records = 0
    for item in raw:
        if not isinstance(item, dict):
            continue
        f_date = item.get("date")
        if isinstance(f_date, str):
            try:
                f_date = date.fromisoformat(f_date[:10])
            except ValueError:
                continue
        elif not isinstance(f_date, date):
            continue
        valid_records += 1
        if f_date > as_of or f_date < cutoff:
            continue
        form = str(item.get("type") or "").strip().upper()
        if form not in _SEC_MATERIAL_FORMS:
            continue
        title = str(item.get("title") or "").strip()
        exhibits = item.get("exhibits") if isinstance(item.get("exhibits"), dict) else {}
        notable = [k for k in _NOTABLE_EXHIBITS if k in exhibits][:3]
        detail = title
        if notable:
            detail = f"{title}; exhibits: {', '.join(notable)}" if title else f"exhibits: {', '.join(notable)}"
        entry = f"{f_date:%Y-%m-%d} {form} ({detail})" if detail else f"{f_date:%Y-%m-%d} {form}"
        matched.append((f_date, form, entry))
    if valid_records == 0:
        return None
    entries, has_dilution = _select_sec_filing_entries(matched)
    return {
        "recent_sec_filings": entries,
        "has_recent_dilution_filing": has_dilution,
    }


def _sec_filing_facts(
    sheet: _Sheet,
    symbol: str,
    trade_date: str,
    *,
    ctx: _SymbolContext | None = None,
) -> None:
    """Point-in-time recent SEC filings index (90-day lookback through trade_date).

    Uses SEC EDGAR submissions JSON directly as the primary source and falls
    back to Yahoo ``sec_filings`` only if EDGAR has no CIK or fails. If both
    fail, appends an explicit gap and omits the filing fact so downstream
    consumers see ``has_recent_dilution_filing: None``.
    """
    canonical = normalize_symbol(symbol)
    if "." in canonical:
        return
    as_of = date.fromisoformat(trade_date)
    cutoff = date.fromordinal(as_of.toordinal() - 90)

    edgar_reason: str | None = None
    result: dict | None = None
    source: str | None = None

    try:
        result = _fetch_edgar_recent_filings(canonical, as_of, cutoff)
        if result is not None:
            source = f"SEC EDGAR submissions through {trade_date}"
        else:
            edgar_reason = "no CIK"
    except Exception as exc:  # noqa: BLE001 — fall back to Yahoo sec_filings
        edgar_reason = type(exc).__name__
        logger.warning("fact sheet: SEC EDGAR filings unavailable for %s: %s", canonical, exc)

    if result is None:
        local_ctx = ctx or _SymbolContext(canonical)
        yahoo_reason = "empty"
        try:
            result = _fetch_yahoo_recent_filings(local_ctx, as_of, cutoff)
            if result is not None:
                source = f"SEC filing index via Yahoo through {trade_date}"
        except Exception as exc:  # noqa: BLE001
            yahoo_reason = type(exc).__name__
            logger.warning("fact sheet: Yahoo sec_filings unavailable for %s: %s", canonical, exc)

        if result is None:
            sheet.add_gap(f"recent SEC filings (EDGAR: {edgar_reason}; Yahoo: {yahoo_reason})")
            return

    entries = result["recent_sec_filings"]
    value = "; ".join(entries) if entries else _NO_RECENT_SEC_FILINGS_VALUE
    sheet.add(
        "Recent SEC filings, last 90 days (newest first)",
        value,
        "text",
        source,
    )


# ------------------------------------------------------------------ assembly

def build_fact_sheet(symbol: str, trade_date: str, asset_type: str = "stock",
                     option_right: str | None = None, cache_dir: str | None = None) -> dict:
    """Compute the fact sheet. Returns ``{"facts": [Fact dicts], "gaps": [str]}``.

    ``option_right`` ("call" or "put") adds the options section: chain-level
    volatility and event facts plus a table of candidate contracts on that side.
    """
    sheet = _Sheet()
    ctx = _SymbolContext(normalize_symbol(symbol))
    sections = [("price", lambda s, sym, d: _price_facts(s, sym, d, asset_type))]
    if asset_type == "stock":
        sections += [
            ("fundamentals", lambda s, sym, d: _fundamental_facts(s, sym, d, ctx=ctx)),
            ("insiders", lambda s, sym, d: _insider_facts(s, sym, d, ctx=ctx)),
            ("sec_filings", lambda s, sym, d: _sec_filing_facts(s, sym, d, ctx=ctx)),
            ("calendar", lambda s, sym, d: _calendar_facts(s, sym, d, ctx=ctx)),
            ("benchmark", _benchmark_facts),
            ("valuation", lambda s, sym, d: _valuation_and_consensus_facts(s, sym, d, ctx=ctx)),
        ]
    if option_right and asset_type == "stock":
        from tradingagents.dataflows.vendors.options import option_facts

        right = {"call": "C", "put": "P"}[option_right]
        sections.append(("options", lambda s, sym, d: option_facts(s, sym, d, right, cache_dir)))
    for name, fn in sections:
        try:
            fn(sheet, symbol, trade_date)
        except Exception as exc:  # noqa: BLE001 — a missing section is a gap, not a failed run
            logger.warning("fact sheet: %s unavailable for %s: %s", name, symbol, exc)
            sheet.add_gap(f"{name} ({type(exc).__name__})")
    return {"facts": [asdict(f) for f in sheet.facts], "gaps": sheet.gaps}
