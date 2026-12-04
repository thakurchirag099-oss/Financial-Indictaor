"""
build_dashboard.py - turn the master workbook into one self-contained HTML dashboard.

    python build_dashboard.py                 # scores + AI notes from cache -> Nifty50_Early_Warning_Dashboard.html
    python build_dashboard.py --market        # also embed a 1-year price-stress snapshot (needs internet + yfinance)

Re-run it whenever the workbook changes (new quarterly results). Scores, status changes, the
findings and the AI-note staleness check all recalculate; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import ai_notes
import engine

ROOT = Path(__file__).resolve().parent
SHORT = {
    "ADANIPORTS": "Adani Ports", "POWERGRID": "Power Grid", "ONGC": "ONGC", "INDIGO": "IndiGo", "LT": "L&T",
    "M&M": "M&M", "MAXHEALTH": "Max Healthcare", "APOLLOHOSP": "Apollo Hospitals", "BAJAJ-AUTO": "Bajaj Auto",
    "BEL": "BEL", "HINDUNILVR": "HUL", "DRREDDY": "Dr. Reddy's", "SUNPHARMA": "Sun Pharma",
    "TATACONSUM": "Tata Consumer", "TATASTEEL": "Tata Steel", "ULTRACEMCO": "UltraTech", "NESTLEIND": "Nestle India",
    "TCS": "TCS", "HCLTECH": "HCL Tech", "TECHM": "Tech Mahindra", "COALINDIA": "Coal India",
    "HEROMOTOCO": "Hero MotoCorp", "EICHERMOT": "Eicher", "JSWSTEEL": "JSW Steel", "ASIANPAINT": "Asian Paints",
    "BHARTIARTL": "Bharti Airtel", "ADANIENT": "Adani Ent.", "RELIANCE": "Reliance", "ETERNAL": "Eternal",
    "GRASIM": "Grasim", "HINDALCO": "Hindalco", "INFY": "Infosys", "ITC": "ITC", "MARUTI": "Maruti",
    "NTPC": "NTPC", "TITAN": "Titan", "TRENT": "Trent", "WIPRO": "Wipro", "CIPLA": "Cipla",
}


def clean(o):
    """JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def company_payload(t, r, fin, hist, prior_map, cache):
    short = SHORT.get(t, r["company"].replace(" Ltd", ""))
    g = fin[fin.ticker_key == t].sort_values("year")
    series = []
    for _, row in g.iterrows():
        series.append({"year": int(row["year"]),
                       "revenue": row.get("revenue"), "net_income": row.get("net_income"),
                       "cfo": row.get("cfo"), "total_debt": row.get("total_debt")})
    p = {"ticker": t, "name": r["company"], "short": short, "sector": r["sector"], "fy": r["year"],
         "scope": r["scope"], "ews": r["ews"], "band": r["band"], "status": r["status"],
         "pillars": r["pillars"], "prior": prior_map.get(t),
         "delta": (r["ews"] - prior_map[t]) if (t in prior_map and r["ews"] is not None) else None,
         "conflict": r["conflict"], "confidence": r["confidence"], "drivers": r["drivers"],
         "action": r["action"], "trend": r["trend"], "outliers": r["outliers"],
         "metrics": r["metrics"], "data_note": r.get("data_note", ""), "series": series,
         "currency_issue": t in engine.DATA_ISSUES,
         "context": engine.SECTOR_CONTEXT.get(r["sector"], ""),
         "history": hist.get(t, [])}
    if r["scope"] == "Scored":
        sg = r["signals"]
        p["signals"] = [{"pillar": s.Pillar, "name": s.Signal, "value": s.Value, "verdict": s.Verdict,
                         "risk": s.Risk, "rule": s.Rule, "note": s.Note} for s in sg.itertuples()]
        ev = ai_notes.build_evidence(r, prior_map.get(t))
        note, meta = ai_notes.resolve_note(t, ev, cache)
        v = meta["verification"]
        p["ai"] = {"note": note, "source": meta["source"], "model": meta.get("model"),
                   "generated_on": meta.get("generated_on"), "stale": meta.get("stale", False),
                   "stale_reason": meta.get("stale_reason"), "n_checked": v["n_checked"], "n_ok": v["n_ok"],
                   "verified": v["ok"], "evidence": ev}
    else:
        p["signals"] = []
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", default=str(ROOT / "Nifty50_Master_Financial_Database.xlsx"))
    ap.add_argument("--universe", default=str(ROOT / "nifty50_universe.csv"))
    ap.add_argument("--out", default=str(ROOT / "Nifty50_Early_Warning_Dashboard.html"))
    ap.add_argument("--market", action="store_true", help="embed a 1-year price-stress snapshot (needs internet)")
    a = ap.parse_args()

    fin, cov_detail, cov_summary, comp_summary, raw_audit = engine.load_master_workbook(a.workbook)
    uni = pd.read_csv(a.universe)
    max_year = int(fin["year"].max())
    res = engine.apply_company_names(engine.score_all(fin), uni)
    prior = engine.score_all(fin, as_of=max_year - 1)
    prior_map = engine.prior_scores(res, prior)
    df = engine.results_frame(res, prior)

    h = engine.ews_history(fin)
    hist = {t: g.sort_values("Year")[["Year", "EWS"]].rename(columns={"Year": "year", "EWS": "ews"}).to_dict("records")
            for t, g in h.groupby("ticker")}

    cache = ai_notes.load_cache()
    companies = [company_payload(t, r, fin, hist, prior_map, cache) for t, r in res.items()]
    order = {t: i for i, t in enumerate(df["ticker"])}
    companies.sort(key=lambda c: order.get(c["ticker"], 999))

    # Portfolio brief
    pev = ai_notes.build_portfolio_evidence(df)
    pnote, pmeta = ai_notes.resolve_note("__portfolio__", pev, cache)
    pv = pmeta["verification"]
    portfolio = {"findings": engine.portfolio_findings(df),
                 "ai": {"note": pnote, "source": pmeta["source"], "model": pmeta.get("model"),
                        "generated_on": pmeta.get("generated_on"), "stale": pmeta.get("stale", False),
                        "stale_reason": pmeta.get("stale_reason"), "n_checked": pv["n_checked"], "n_ok": pv["n_ok"],
                        "verified": pv["ok"], "evidence": pev}}

    # Coverage by signal
    scored = [c for c in companies if c["scope"] == "Scored"]
    cov = []
    for name, rule in engine.DISTRESS_MODELS + engine.QUALITY_TESTS + engine.CASH_RULES:
        n = sum(1 for c in scored for s in c["signals"] if s["name"] == name and s["verdict"])
        cov.append({"name": name, "pillar": engine.PILLAR_OF[name], "calculated": n, "total": len(scored), "rule": rule})

    market = None
    if a.market:
        tick = [t + ".NS" for t in uni["ticker"].str.replace(".NS", "", regex=False)]
        close, bench = engine.fetch_close_prices(tick)
        if len(close.columns):
            mm = engine.market_metrics(close, bench)
            mm = mm.rename(columns={"1y return": "1y_return", "Drawdown from 52w high": "drawdown_from_52w_high",
                                    "Return vs Nifty 50": "return_vs_nifty_50", "Market stress": "market_stress"})
            market = {"asof": dt.date.today().isoformat(), "rows": mm.to_dict("records")}
            print(f"market snapshot: {len(mm)} tickers")
        else:
            print("market snapshot unavailable (no data returned); building without it")

    audit_n = int(len(raw_audit))
    data = {
        "meta": {"built": dt.date.today().isoformat(), "fy": max_year, "source": "Yahoo Finance via yfinance, bundled in Nifty50_Master_Financial_Database.xlsx",
                 "n_total": int(len(df)), "n_scored": int((df["Scope"] == "Scored").sum()),
                 "n_out_of_scope": int((df["Scope"] == "Out of scope (financial)").sum()),
                 "n_insufficient": int((df["Scope"] == "Insufficient data").sum()),
                 "raw_observations": audit_n, "years": sorted(int(y) for y in fin["year"].dropna().unique())},
        "params": {"pillars": engine.PILLARS, "bands": {"amber": engine.BAND_AMBER, "red": engine.BAND_RED},
                   "distress": engine.DISTRESS_MODELS, "quality": engine.QUALITY_TESTS, "cash": engine.CASH_RULES,
                   "data_issues": engine.DATA_ISSUES},
        "companies": companies, "portfolio": portfolio, "coverage": cov, "market": market,
        "prompt": ai_notes.SYSTEM_PROMPT,
    }
    html = (ROOT / "dashboard_template.html").read_text(encoding="utf-8")
    payload = json.dumps(clean(data), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    assert "__DATA_JSON__" in html
    Path(a.out).write_text(html.replace("__DATA_JSON__", payload), encoding="utf-8")
    print(f"wrote {a.out}  ({Path(a.out).stat().st_size/1024:.0f} KB; {len(scored)} scored, "
          f"{data['meta']['n_out_of_scope']} out of scope)")


if __name__ == "__main__":
    main()
