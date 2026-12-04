"""
yahoo_data.py - live Yahoo Finance data for the app.

  fetch_universe()   download annual statements (up to 4 years) for every company in the universe file,
                     convert to the engine's schema, and save a cache (yahoo_cache.csv + yahoo_cache.json).
  load_cache()       read that cache back (the app prefers it over the bundled workbook when it exists).
  price_history()    daily closing prices for one ticker (any period Yahoo serves, e.g. 5y or max).

Yahoo Finance is an unofficial, free source: it serves four annual statements per company, some lines are
missing for some companies, and it can rate-limit or change without notice. So a refresh is all-or-nothing:
if too few companies download, the existing data is kept and nothing is overwritten.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import convert_report as C
import template_io as T

ROOT = Path(__file__).resolve().parent
CACHE_CSV = ROOT / "yahoo_cache.csv"
CACHE_META = ROOT / "yahoo_cache.json"


def fetch_universe(uni: pd.DataFrame, sector_of: dict | None = None, yf_module=None, progress=None,
                   pause: float = 0.4, min_share: float = 0.8, cache_dir: Path | None = None):
    """Returns (fin DataFrame, info dict). Raises RuntimeError (and writes nothing) if fewer than
    `min_share` of the companies download."""
    yf = yf_module
    if yf is None:
        import yfinance as yf
    sector_of = sector_of or {}
    frames, failed = [], []
    for i, row in enumerate(uni.itertuples(index=False), start=1):
        sym = row.ticker
        key = sym.replace(".NS", "").upper()
        try:
            t = yf.Ticker(sym)
            data = C.map_yf(t.income_stmt, t.balance_sheet, t.cashflow)
            if not data:
                raise ValueError("no statements returned")
            meta = {"company": row.company, "ticker": key, "sector": sector_of.get(key, getattr(row, "sector", "")), "unit": "INR crore"}
            frames.append(T.to_engine_frame(meta, data))
        except Exception as e:                                   # one bad ticker must not stop the run
            failed.append({"ticker": key, "reason": str(e)[:100]})
        if progress:
            progress(i, len(uni), key)
        if pause:
            time.sleep(pause)
    if len(frames) < min_share * len(uni):
        raise RuntimeError(f"Only {len(frames)} of {len(uni)} companies downloaded from Yahoo Finance, so the existing data was kept. "
                           "Try again in a few minutes (Yahoo rate-limits busy connections).")
    fin = pd.concat(frames, ignore_index=True)
    info = {"fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "n_ok": len(frames), "n_total": len(uni), "failed": failed,
            "years": sorted(int(y) for y in fin["year"].unique())}
    d = cache_dir or ROOT
    fin.to_csv(d / CACHE_CSV.name, index=False)
    (d / CACHE_META.name).write_text(json.dumps(info, indent=1))
    return fin, info


def load_cache(cache_dir: Path | None = None):
    d = cache_dir or ROOT
    c, m = d / CACHE_CSV.name, d / CACHE_META.name
    if not (c.exists() and m.exists()):
        return None
    return pd.read_csv(c), json.loads(m.read_text())


def clear_cache(cache_dir: Path | None = None):
    d = cache_dir or ROOT
    for p in (d / CACHE_CSV.name, d / CACHE_META.name):
        p.unlink(missing_ok=True)


def price_history(symbol: str, period: str = "5y", yf_module=None) -> pd.Series:
    """Daily adjusted closes. Empty Series if Yahoo returns nothing."""
    yf = yf_module
    if yf is None:
        import yfinance as yf
    sym = symbol if "." in symbol or symbol.startswith("^") else symbol + ".NS"
    h = yf.Ticker(sym).history(period=period, auto_adjust=True)
    return h["Close"].dropna() if h is not None and len(h) and "Close" in h else pd.Series(dtype=float)


# --------------------------------------------------------------------------- #
# any single company (the app's front door)
# --------------------------------------------------------------------------- #
_SECTOR_MAP = {"Technology": "IT Services", "Healthcare": "Healthcare", "Financial Services": "Financial Services",
               "Consumer Defensive": "FMCG", "Consumer Cyclical": "Other non-financial", "Industrials": "Capital Goods",
               "Basic Materials": "Metals", "Energy": "Oil & Gas", "Utilities": "Power", "Real Estate": "Real Estate",
               "Communication Services": "Telecommunications"}
_INDUSTRY_HINTS = [("insurance", "Insurance"), ("bank", "Banking"), ("credit services", "NBFC"), ("capital markets", "Financial Services"),
                   ("auto", "Automobiles"), ("cement", "Cement"), ("airlines", "Airlines"), ("pharma", "Pharmaceuticals"),
                   ("drug", "Pharmaceuticals"), ("steel", "Metals"), ("aluminum", "Metals"), ("copper", "Metals"),
                   ("textile", "Textiles"), ("apparel", "Textiles"), ("chemical", "Chemicals"), ("engineering & construction", "Engineering & Construction"),
                   ("infrastructure", "Engineering & Construction"), ("specialty retail", "Retail"), ("department stores", "Retail"),
                   ("internet retail", "Consumer Internet"), ("electronic gaming", "Consumer Internet"), ("marine shipping", "Ports & Logistics"),
                   ("integrated freight", "Ports & Logistics"), ("airports", "Ports & Logistics"), ("coal", "Mining"), ("mining", "Mining"),
                   ("aerospace", "Defence Electronics"), ("conglomerates", "Diversified / Conglomerates"), ("durables", "Consumer Durables"),
                   ("appliances", "Consumer Durables"), ("jewel", "Consumer / Jewellery"), ("paint", "Consumer / Paints")]


def guess_sector(info: dict) -> str:
    ind = str(info.get("industry") or "").lower()
    for hint, sec in _INDUSTRY_HINTS:
        if hint in ind:
            return sec
    return _SECTOR_MAP.get(info.get("sector"), "Other non-financial")


class FetchError(Exception):
    """A message that is safe and useful to show the user as it is."""


def _symbol_candidates(text: str):
    s = text.strip().upper().replace(" ", "")
    if not s:
        return []
    if "." in s or s.startswith("^"):
        return [s]
    return [s + ".NS", s + ".BO"]


def suggest(query: str, yf_module=None, limit: int = 5):
    """Best-effort 'did you mean' from Yahoo's search. Empty list on any failure."""
    try:
        yf = yf_module or __import__("yfinance")
        quotes = yf.Search(query, max_results=limit).quotes
        return [(q["symbol"], q.get("longname") or q.get("shortname") or "") for q in quotes
                if str(q.get("symbol", "")).endswith((".NS", ".BO"))][:limit]
    except Exception:
        return []


def fetch_company(text: str, yf_module=None) -> dict:
    """Four annual statements for any NSE/BSE company -> {meta, data, notes, symbol, suggestions}.
    Raises FetchError with a plain-language reason (never a raw traceback)."""
    yf = yf_module
    if yf is None:
        import yfinance as yf
    cands = _symbol_candidates(text)
    if not cands:
        raise FetchError("Type a company's exchange ticker, for example RELIANCE or DMART.")
    last = None
    for sym in cands:
        try:
            t = yf.Ticker(sym)
            inc, bs, cf = t.income_stmt, t.balance_sheet, t.cashflow
            try:
                info = dict(t.info or {})
            except Exception:
                info = {}
        except Exception as e:                                   # network / rate limit
            last = e
            continue
        cur = str(info.get("financialCurrency") or "INR").upper()
        if cur not in ("INR", "USD"):
            raise FetchError(f"{sym} reports in {cur}. The app scores rupee and dollar reporters only.")
        scale = 1e7 if cur == "INR" else 1e6
        data = C.map_yf(inc, bs, cf, scale=scale)
        if not data:
            continue
        key = sym.replace(".NS", "").replace(".BO", "")
        meta = {"company": info.get("longName") or info.get("shortName") or key, "ticker": key, "sector": guess_sector(info),
                "unit": "INR crore" if cur == "INR" else "USD million", "basis": "Consolidated", "source": "Yahoo Finance (yfinance)"}
        return {"meta": meta, "data": data, "notes": {k: "Yahoo Finance" for k in T.KEYS}, "symbol": sym}
    if last is not None:
        raise FetchError("Could not reach Yahoo Finance right now (it limits busy connections). Wait a minute and try again.")
    sug = suggest(text, yf)
    hint = ("  Did you mean: " + ", ".join(f"{s} ({n})" if n else s for s, n in sug) + "?") if sug else ""
    raise FetchError(f"Yahoo Finance has no annual statements for '{text.strip()}'. Use the exchange ticker "
                     f"(RELIANCE for NSE, or 500325.BO for a BSE-only listing).{hint}")
