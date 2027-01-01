"""Export deterministic per-ticker fact-sheet snapshots for downstream consumers.

Runs ``build_fact_sheet`` for one or more tickers and writes one atomic JSON
snapshot per symbol (``<out>/<SYMBOL>.json``) plus a run manifest
(``<out>/_manifest.json``).

Guardrail: conflicting stop-loss levels (``ATR below close``, ``ATR above
close``) and 1%-NAV position-sizing rules (``Max POSITION NOTIONAL``) are
stripped from every exported snapshot and recorded under ``stripped_labels`` so
downstream execution engines (such as ``trade-dash``) remain the sole authority
on stops and position sizing.

Example::

    python -m tradingagents.facts_snapshot --out /tmp/facts AAPL MSFT
    python -m tradingagents.facts_snapshot --out /tmp/facts --file watchlist.txt --no-options
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.dataflows.vendors.yahoo.facts import build_fact_sheet
from tradingagents.default_config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_DELAY_SECONDS = 0.6
CACHE_GUARD_MAX_AGE_DAYS = 7

# Conflicting stop-loss and 1%-NAV position-sizing fact labels stripped on
# export so downstream execution systems remain the sole stop/sizing authority.
_STRIP_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bATR\s+below\s+close\b", re.IGNORECASE),
    re.compile(r"\bATR\s+above\s+close\b", re.IGNORECASE),
    re.compile(r"\bMax\s+POSITION\s+NOTIONAL\b", re.IGNORECASE),
    re.compile(r"\bstop-out\s+loss\b", re.IGNORECASE),
    re.compile(r"\b1%\s*NAV\b", re.IGNORECASE),
)

_DILUTION_FILING_RE = re.compile(
    r"\b(?:S-3ASR|S-3(?:/A)?|F-3ASR|F-3(?:/A)?|424B5|424B3)\b",
    re.IGNORECASE,
)
_NO_FILINGS_RE = re.compile(r"^none(?:\b|$)", re.IGNORECASE)
_EPS_REVISIONS_RE = re.compile(r"(\d+)\s+up\s*/\s*(\d+)\s+down", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_SEC_FILINGS_LABEL = "Recent SEC filings, last 90 days (newest first)"


def _utc_now(now: datetime | None = None) -> datetime:
    ts = now if now is not None else datetime.now(UTC)
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _validate_date(value: str) -> str:
    """Return canonical ``YYYY-MM-DD`` or raise ``ValueError``."""
    cleaned = value.strip()
    try:
        canonical = datetime.strptime(cleaned, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"date must be in YYYY-MM-DD format, got {value!r}") from exc
    if canonical != cleaned:
        raise ValueError(f"date must be in YYYY-MM-DD format, got {value!r}")
    return canonical


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as formatted UTF-8 JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_symbols(
    tickers: Sequence[str] = (),
    files: Sequence[str | os.PathLike[str]] = (),
) -> list[str]:
    """Collect, normalize, deduplicate, and sort symbols from args and files."""
    raw: list[str] = []
    for item in tickers:
        raw.extend(tok for tok in re.split(r"[\s,]+", item.strip()) if tok)
    for file_arg in files:
        text = Path(file_arg).expanduser().read_text(encoding="utf-8")
        for line in text.splitlines():
            content = line.split("#", 1)[0]
            raw.extend(tok for tok in re.split(r"[\s,]+", content) if tok)
    normalized = {normalize_symbol(tok).upper() for tok in raw if tok.strip()}
    return sorted(normalized)


def should_strip_fact(label: str) -> bool:
    """Whether ``label`` is a conflicting stop-loss or 1%-NAV sizing fact."""
    return any(pattern.search(label) for pattern in _STRIP_LABEL_PATTERNS)


def filter_facts(facts: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Split ``facts`` into ``(kept_facts, stripped_labels)`` without mutating inputs."""
    kept: list[dict[str, Any]] = []
    stripped_labels: list[str] = []
    for fact in facts:
        label = str(fact.get("label", ""))
        if should_strip_fact(label):
            stripped_labels.append(label)
        else:
            kept.append(dict(fact))
    return kept, stripped_labels


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _split_sec_filings(raw: str) -> list[str]:
    """Split semicolon-delimited SEC filing entries without splitting inside parentheses."""
    text = raw.strip()
    if not text:
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ";" and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _first_by_exact(facts: Sequence[dict[str, Any]], label: str) -> dict[str, Any] | None:
    return next((fact for fact in facts if fact.get("label") == label), None)


def _first_by_prefix(facts: Sequence[dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    return next((fact for fact in facts if str(fact.get("label", "")).startswith(prefix)), None)


def _extract_eps_revisions_30d(facts: Sequence[dict[str, Any]]) -> tuple[int | None, int | None]:
    """Extract 30-day EPS up/down revision counts (prefers current fiscal year, else current quarter)."""
    candidates = [
        _first_by_exact(facts, "EPS revisions (current fiscal year, last 30 days)"),
        _first_by_exact(facts, "EPS revisions (current quarter, last 30 days)"),
    ]
    for fact in facts:
        label = str(fact.get("label", ""))
        if label.startswith("EPS revisions (") and label.endswith(", last 30 days)"):
            candidates.append(fact)

    for fact in candidates:
        if fact is None:
            continue
        text = _as_str(fact.get("value"))
        if text is None:
            continue
        match = _EPS_REVISIONS_RE.search(text)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None, None


def _extract_next_earnings_date(facts: Sequence[dict[str, Any]]) -> str | None:
    for label in ("Next earnings report", "Next scheduled earnings date"):
        fact = _first_by_exact(facts, label)
        if fact is None:
            continue
        text = _as_str(fact.get("value"))
        if text is None:
            continue
        match = _ISO_DATE_RE.search(text)
        if match:
            return match.group(1)
    return None


def _extract_sec_filings(facts: Sequence[dict[str, Any]]) -> tuple[list[str] | None, bool | None]:
    fact = _first_by_exact(facts, _SEC_FILINGS_LABEL)
    if fact is None:
        return None, None
    raw = _as_str(fact.get("value"))
    if raw is None:
        return None, None
    if _NO_FILINGS_RE.match(raw):
        return [], False
    entries = _split_sec_filings(raw)
    if not entries:
        return None, None
    has_dilution = any(_DILUTION_FILING_RE.search(entry) for entry in entries)
    return entries, has_dilution


def extract_summary(facts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build a deterministic fundamental-gating summary solely from kept ``facts``.

    Missing facts always stay ``None`` and are never faked as ``0``.
    """
    latest_close_fact = _first_by_exact(facts, "Latest close")
    latest_bar_fact = _first_by_exact(facts, "Latest bar date")
    rev_yoy_fact = _first_by_exact(facts, "Revenue growth year over year (percent)")
    ni_yoy_fact = _first_by_exact(facts, "Net income growth year over year (percent)")
    gross_margin_fact = _first_by_exact(facts, "Gross margin, latest quarter")
    fcf_fact = _first_by_prefix(facts, "Free cash flow, latest quarter")
    net_cash_fact = _first_by_prefix(facts, "Net cash / (net debt), latest quarter")
    dilution_fact = _first_by_exact(facts, "Share count change year over year")
    forward_pe_fact = _first_by_exact(facts, "Forward P/E (next FY)")
    peg_fact = _first_by_exact(facts, "PEG ratio")
    ev_rev_fact = _first_by_exact(facts, "Enterprise value / revenue (TTM)")
    iv_rank_fact = _first_by_prefix(facts, "IV rank")
    beta_fact = _first_by_exact(facts, "Beta")
    upside_fact = _first_by_exact(facts, "Analyst mean target vs latest close")
    market_cap_fact = _first_by_exact(facts, "Market cap")
    short_interest_fact = _first_by_exact(facts, "Short interest (% of float)")
    iv30_fact = _first_by_exact(facts, "30-day implied volatility (IV30)")

    eps_up_30d, eps_down_30d = _extract_eps_revisions_30d(facts)
    recent_sec_filings, has_recent_dilution_filing = _extract_sec_filings(facts)

    fin_ccy_fact = (
        _first_by_prefix(facts, "Revenue, latest quarter (")
        or fcf_fact
        or net_cash_fact
    )

    return {
        "latest_close": _as_float(latest_close_fact.get("value")) if latest_close_fact else None,
        "latest_bar_date": _as_str(latest_bar_fact.get("value")) if latest_bar_fact else None,
        "revenue_yoy_pct": _as_float(rev_yoy_fact.get("value")) if rev_yoy_fact else None,
        "net_income_yoy_pct": _as_float(ni_yoy_fact.get("value")) if ni_yoy_fact else None,
        "gross_margin_pct": _as_float(gross_margin_fact.get("value")) if gross_margin_fact else None,
        "fcf": _as_float(fcf_fact.get("value")) if fcf_fact else None,
        "net_cash": _as_float(net_cash_fact.get("value")) if net_cash_fact else None,
        "yoy_dilution_pct": _as_float(dilution_fact.get("value")) if dilution_fact else None,
        "forward_pe": _as_float(forward_pe_fact.get("value")) if forward_pe_fact else None,
        "peg": _as_float(peg_fact.get("value")) if peg_fact else None,
        "ev_to_revenue": _as_float(ev_rev_fact.get("value")) if ev_rev_fact else None,
        "eps_revisions_up_30d": eps_up_30d,
        "eps_revisions_down_30d": eps_down_30d,
        "next_earnings_date": _extract_next_earnings_date(facts),
        "has_recent_dilution_filing": has_recent_dilution_filing,
        "recent_sec_filings": recent_sec_filings,
        "iv_rank": _as_float(iv_rank_fact.get("value")) if iv_rank_fact else None,
        "beta": _as_float(beta_fact.get("value")) if beta_fact else None,
        "analyst_upside_pct": _as_float(upside_fact.get("value")) if upside_fact else None,
        "market_cap": _as_float(market_cap_fact.get("value")) if market_cap_fact else None,
        "short_interest_pct": (
            _as_float(short_interest_fact.get("value")) if short_interest_fact else None
        ),
        "iv30": _as_float(iv30_fact.get("value")) if iv30_fact else None,
        "quote_currency": _as_str(latest_close_fact.get("currency")) if latest_close_fact else None,
        "financial_currency": _as_str(fin_ccy_fact.get("currency")) if fin_ccy_fact else None,
    }


def _has_valuation_gap(gaps: Sequence[str]) -> bool:
    return any(str(g).strip().lower().startswith("valuation") for g in gaps)


def is_incomplete_snapshot(summary: dict[str, Any], gaps: Sequence[str]) -> bool:
    """Whether a snapshot is missing core valuation (with a valuation gap) or SEC filings."""
    core_valuation_missing = (
        summary.get("forward_pe") is None
        and summary.get("market_cap") is None
        and summary.get("analyst_upside_pct") is None
        and _has_valuation_gap(gaps)
    )
    sec_filings_missing = summary.get("has_recent_dilution_filing") is None
    return bool(core_valuation_missing or sec_filings_missing)


def _load_recent_complete_snapshot(
    path: Path,
    now: datetime,
    *,
    max_age_days: int = CACHE_GUARD_MAX_AGE_DAYS,
) -> dict[str, Any] | None:
    """Return existing JSON snapshot if it is complete and <= ``max_age_days`` old."""
    if not path.exists():
        return None
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(existing, dict) or not isinstance(existing.get("summary"), dict):
        return None
    if existing.get("incomplete"):
        return None

    existing_ts: datetime | None = None
    raw_ts = existing.get("fetched_at")
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            parsed = datetime.fromisoformat(raw_ts.strip())
            existing_ts = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        except ValueError:
            existing_ts = None
    if existing_ts is None:
        try:
            existing_ts = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        except OSError:
            return None

    if now - existing_ts > timedelta(days=max_age_days):
        return None
    return existing


def _jittered_delay(base_delay: float) -> float:
    """Return ``base_delay`` jittered uniformly within ±20%."""
    return base_delay * random.uniform(0.8, 1.2)


def _snapshot_symbol_with_status(
    symbol: str,
    trade_date: str,
    *,
    out_dir: Path,
    no_options: bool = False,
    cache_dir: str | None = None,
    fetched_at: datetime | None = None,
    force: bool = False,
) -> tuple[Path, dict[str, Any], bool]:
    """Build, sanitize, summarize, and atomically write (or preserve) one snapshot."""
    canonical = safe_ticker_component(normalize_symbol(symbol).upper())
    option_right = None if no_options else "call"
    if cache_dir is not None:
        with run_config({"data_cache_dir": cache_dir}):
            sheet = build_fact_sheet(
                canonical,
                trade_date,
                asset_type="stock",
                option_right=option_right,
                cache_dir=cache_dir,
            )
    else:
        sheet = build_fact_sheet(
            canonical,
            trade_date,
            asset_type="stock",
            option_right=option_right,
            cache_dir=None,
        )

    if not isinstance(sheet, dict) or not isinstance(sheet.get("facts"), list):
        raise ValueError(f"build_fact_sheet returned unexpected payload for {canonical}")

    raw_gaps = sheet.get("gaps", [])
    if not isinstance(raw_gaps, list):
        raise ValueError(f"build_fact_sheet returned non-list gaps for {canonical}")

    gaps = [str(g) for g in raw_gaps]
    kept_facts, stripped_labels = filter_facts(sheet["facts"])
    summary = extract_summary(kept_facts)
    incomplete = is_incomplete_snapshot(summary, gaps)
    ts = _utc_now(fetched_at)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "symbol": canonical,
        "trade_date": trade_date,
        "fetched_at": ts.isoformat(),
        "incomplete": incomplete,
        "facts": kept_facts,
        "gaps": gaps,
        "stripped_labels": stripped_labels,
        "summary": summary,
    }
    out_path = out_dir / f"{canonical}.json"
    if incomplete and not force:
        existing = _load_recent_complete_snapshot(out_path, ts)
        if existing is not None:
            existing_ts = existing.get("fetched_at") or "unknown time"
            msg = (
                f"{canonical}: new snapshot is incomplete "
                f"(gaps={gaps!r}, has_recent_dilution_filing={summary.get('has_recent_dilution_filing')!r}); "
                f"preserving existing complete snapshot from {existing_ts} at {out_path} "
                f"(pass --force to overwrite)"
            )
            logger.warning(msg)
            print(f"warning: {msg}", file=sys.stderr)
            return out_path, payload, True

    _write_json_atomic(out_path, payload)
    return out_path, payload, False


def snapshot_symbol(
    symbol: str,
    trade_date: str,
    *,
    out_dir: Path,
    no_options: bool = False,
    cache_dir: str | None = None,
    fetched_at: datetime | None = None,
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Build, sanitize, summarize, and atomically write one symbol's snapshot."""
    out_path, payload, _ = _snapshot_symbol_with_status(
        symbol,
        trade_date,
        out_dir=out_dir,
        no_options=no_options,
        cache_dir=cache_dir,
        fetched_at=fetched_at,
        force=force,
    )
    return out_path, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tradingagents.facts_snapshot",
        description="Export sanitized per-ticker fact-sheet JSON snapshots and a run manifest.",
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="tickers to snapshot",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output directory for <SYMBOL>.json snapshots and _manifest.json",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="trade date in YYYY-MM-DD (default: today via get_current_date())",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        help="watchlist file: tickers separated by whitespace/commas, '#' comments (repeatable)",
    )
    parser.add_argument(
        "--no-options",
        action="store_true",
        help="skip the options section (passes option_right=None to build_fact_sheet)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="cache directory for OHLCV and options IV history (default: data_cache_dir)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=(
            "delay in seconds between tickers in multi-ticker batches, jittered ±20%% "
            f"(default: {DEFAULT_DELAY_SECONDS}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing complete snapshots even when the new snapshot is incomplete",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.delay) or args.delay < 0:
        print(f"error: --delay must be a non-negative finite number, got {args.delay!r}", file=sys.stderr)
        return 2

    try:
        trade_date = _validate_date(args.date) if args.date is not None else get_current_date()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        symbols = load_symbols(args.tickers, args.file)
    except OSError as exc:
        print(f"error: could not read symbols file: {exc}", file=sys.stderr)
        return 2

    if not symbols:
        print("error: no tickers supplied (pass positional TICKERS and/or --file)", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser()
    cache_dir = (
        os.path.expanduser(args.cache_dir)
        if args.cache_dir is not None
        else DEFAULT_CONFIG["data_cache_dir"]
    )
    run_fetched_at = _utc_now()

    succeeded: list[str] = []
    failed: dict[str, str] = {}
    incomplete_symbols: list[str] = []
    preserved_symbols: list[str] = []

    for idx, symbol in enumerate(symbols):
        if idx > 0 and len(symbols) > 1 and args.delay > 0:
            time.sleep(_jittered_delay(args.delay))
        try:
            out_path, payload, preserved = _snapshot_symbol_with_status(
                symbol,
                trade_date,
                out_dir=out_dir,
                no_options=args.no_options,
                cache_dir=cache_dir,
                force=args.force,
            )
        except Exception as exc:  # noqa: BLE001 — one ticker failure must not stop the batch
            err = f"{type(exc).__name__}: {exc}"
            failed[symbol] = err
            print(f"{symbol}: FAILED {err}", file=sys.stderr)
            continue
        succeeded.append(symbol)
        if payload["incomplete"]:
            incomplete_symbols.append(symbol)
        if preserved:
            preserved_symbols.append(symbol)
        n_facts = len(payload["facts"])
        n_stripped = len(payload["stripped_labels"])
        n_gaps = len(payload["gaps"])
        if preserved:
            print(
                f"{symbol}: {n_facts} facts ({n_stripped} stripped, {n_gaps} gaps, incomplete) "
                f"-> preserved existing complete {out_path}"
            )
        elif payload["incomplete"]:
            print(
                f"{symbol}: {n_facts} facts ({n_stripped} stripped, {n_gaps} gaps, incomplete) -> {out_path}"
            )
        else:
            print(
                f"{symbol}: {n_facts} facts ({n_stripped} stripped, {n_gaps} gaps) -> {out_path}"
            )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "trade_date": trade_date,
        "fetched_at": run_fetched_at.isoformat(),
        "options_enabled": not args.no_options,
        "succeeded": succeeded,
        "failed": failed,
        "incomplete": incomplete_symbols,
        "preserved": preserved_symbols,
    }
    manifest_path = out_dir / "_manifest.json"
    _write_json_atomic(manifest_path, manifest)

    summary_line = (
        f"Snapshot complete ({trade_date}): {len(succeeded)}/{len(symbols)} succeeded, "
        f"{len(failed)} failed -> {manifest_path}"
    )
    print(summary_line)
    if failed:
        failed_list = ", ".join(sorted(failed))
        print(f"Failed tickers ({len(failed)}): {failed_list}", file=sys.stderr)

    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
