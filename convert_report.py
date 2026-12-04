"""
convert_report.py - turn a financial report into the standard Excel template.

    python convert_report.py blank   --out blank_template.xlsx
    python convert_report.py pdf     FY26_report.pdf [FY25_report.pdf] --ticker ABC --company "ABC Ltd" --sector FMCG --out ABC.xlsx
    python convert_report.py screener ABC.xlsx_export.xlsx --ticker ABC --sector FMCG --out ABC.xlsx
    python convert_report.py yf      ABC            --sector FMCG --out ABC.xlsx      # Yahoo Finance (latest 3 years)
    python convert_report.py master  MAXHEALTH      --out MAXHEALTH.xlsx              # from the bundled Nifty 50 workbook

Then open the Excel file, check the numbers against the report, and upload it on the dashboard.

How the PDF route stays honest
  1. Statement pages are found by keywords, not by the model.
  2. Claude reads those pages and returns numbers with the page they came from.
  3. A script checks that EVERY number appears in that page's text. A number that does not is
     removed and listed, never kept.
  4. The unit (crore / lakh / million) is read from the page by a regular expression, not by the model.
  5. The Excel file carries a source note per line, so the analyst can verify in seconds.
Annual reports show two years per statement. Pass two reports to get three years; where years overlap
the newer report wins (its prior-year column is restated).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import template_io as T

MODEL = "claude-sonnet-5-5"


# --------------------------------------------------------------------------- #
# source 1: the bundled Nifty 50 workbook (also used to test the template round-trip)
# --------------------------------------------------------------------------- #
def from_master(ticker, workbook):
    import engine
    fin = engine.load_master_workbook(workbook)[0]
    g = fin[fin.ticker_key == ticker.upper()].sort_values("year").tail(T.MAX_YEARS)
    if g.empty:
        raise SystemExit(f"{ticker} is not in the workbook")
    data = {int(r["year"]): {k: r.get(k) for k in T.KEYS} for _, r in g.iterrows()}
    last = g.iloc[-1]
    meta = {"company": ticker.upper(), "ticker": ticker.upper(), "sector": last.get("sector", ""), "unit": "INR crore",
            "basis": "Consolidated", "source": "Nifty 50 master workbook (Yahoo Finance)"}
    return meta, data, {k: "bundled workbook" for k in T.KEYS}


# --------------------------------------------------------------------------- #
# source 2: Yahoo Finance
# --------------------------------------------------------------------------- #
YF_NAMES = {   # first name found wins
    "revenue": ["Total Revenue", "Operating Revenue"], "cogs": ["Cost Of Revenue"],
    "sga": ["Selling General And Administration", "General And Administrative Expense"],
    "depreciation": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement", "Depreciation Amortization Depletion"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating"], "pretax_income": ["Pretax Income"],
    "ebit": ["EBIT"], "tax_provision": ["Tax Provision"], "net_income": ["Net Income", "Net Income Common Stockholders"],
    "receivables": ["Accounts Receivable", "Receivables"], "inventory": ["Inventory"],
    "cash_and_equivalents": ["Cash And Cash Equivalents"], "current_assets": ["Current Assets"], "ppe_net": ["Net PPE"],
    "total_assets": ["Total Assets"], "current_liabilities": ["Current Liabilities"],
    "total_liabilities": ["Total Liabilities Net Minority Interest"], "total_debt": ["Total Debt"],
    "total_equity": ["Stockholders Equity", "Common Stock Equity"], "retained_earnings": ["Retained Earnings"],
    "shares_outstanding": ["Ordinary Shares Number", "Share Issued"],
    "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
}


def map_yf(inc: pd.DataFrame, bs: pd.DataFrame, cf: pd.DataFrame, scale: float = 1e7):
    """yfinance frames (rows = line item, columns = period-end dates, raw INR) -> {year: {key: INR crore}}."""
    frames = [f for f in (inc, bs, cf) if f is not None and len(f)]
    data = {}
    for f in frames:
        for col in f.columns:
            y = pd.Timestamp(col).year
            d = data.setdefault(y, {})
            for key, names in YF_NAMES.items():
                if key in d and pd.notna(d[key]):
                    continue
                for n in names:
                    if n in f.index and pd.notna(f.loc[n, col]):
                        d[key] = float(f.loc[n, col]) / (1.0 if key == 'shares_outstanding' else scale)
                        break
    return {y: d for y, d in sorted(data.items())[-T.MAX_YEARS:]}


def from_yfinance(ticker, sector="", company="", yf_module=None):
    yf = yf_module
    if yf is None:
        import yfinance as yf
    sym = ticker if "." in ticker else ticker + ".NS"
    t = yf.Ticker(sym)
    data = map_yf(t.income_stmt, t.balance_sheet, t.cashflow)
    if not data:
        raise SystemExit(f"Yahoo Finance returned no statements for {sym}")
    meta = {"company": company or ticker.upper(), "ticker": ticker.upper().replace(".NS", ""), "sector": sector, "unit": "INR crore",
            "basis": "Consolidated", "source": "Yahoo Finance (yfinance)"}
    return meta, data, {k: "Yahoo Finance" for k in T.KEYS}


# --------------------------------------------------------------------------- #
# source 3: Screener.in "Export to Excel"
# --------------------------------------------------------------------------- #
def from_screener(path, ticker="", company="", sector=""):
    import screener_parse
    df = screener_parse.parse_screener(path).tail(T.MAX_YEARS)

    def col(n): return df[n] if n in df.columns else pd.Series(np.nan, index=df.index)
    cost_parts = [c for c in ("Raw Material Cost", "Change in Inventory", "Power and Fuel", "Other Mfr. Exp") if c in df.columns]
    cogs = df[cost_parts].sum(axis=1, min_count=1) if cost_parts else pd.Series(np.nan, index=df.index)
    liab = col("Borrowings") + col("Other Liabilities")
    m = {"revenue": col("Sales"), "cogs": cogs, "sga": col("Selling and admin"), "depreciation": col("Depreciation"),
         "interest_expense": col("Interest"), "pretax_income": col("Profit before tax"), "tax_provision": col("Tax"),
         "net_income": col("Net profit"), "receivables": col("Receivables"), "inventory": col("Inventory"),
         "cash_and_equivalents": col("Cash & Bank"), "ppe_net": col("Net Block"), "total_assets": col("Total Assets"),
         "total_liabilities": liab, "total_debt": col("Borrowings"),
         "total_equity": col("Equity Share Capital") + col("Reserves"), "retained_earnings": col("Reserves"),
         "cfo": col("Cash from Operating Activity"), "shares_outstanding": col("No. of Equity Shares")}
    data = {int(ix.year): {k: (None if pd.isna(v.loc[ix]) else float(v.loc[ix])) for k, v in m.items()} for ix in df.index}
    note = {k: "Screener export" for k in m}
    note["cogs"] = "Screener export: sum of material, inventory change, power and other manufacturing costs (approximate)"
    note["current_assets"] = note["current_liabilities"] = "Screener does not give the current/non-current split: fill from the annual report"
    meta = {"company": company or ticker, "ticker": ticker, "sector": sector, "unit": "INR crore", "basis": "Consolidated",
            "source": "Screener.in export"}
    return meta, data, note


# --------------------------------------------------------------------------- #
# source 4: annual report PDF (Claude extracts, a script verifies)
# --------------------------------------------------------------------------- #
STATEMENT_HINTS = {
    "balance_sheet": [r"total\s+assets", r"equity\s+and\s+liabilities", r"total\s+current\s+liabilities"],
    "profit_loss": [r"revenue\s+from\s+operations", r"profit\s*/?\s*\(?loss\)?\s*before\s+tax|profit\s+before\s+tax", r"finance\s+costs?"],
    "cash_flow": [r"cash\s+flows?\s+from", r"operating\s+activities", r"net\s+cash\s+(generated|flow|from|used)"],
}

SYSTEM = """You extract numbers from the financial statements of an Indian listed company's annual report.
Return ONLY a JSON object, no prose:
{"periods": {"<column label as printed>": <fiscal year the period ends, e.g. 2026>},
 "values": {"<key>": {"<fiscal year>": <number or null>, "page": <page number the figures are on>}}}
Rules:
- Copy each number exactly as printed in the statement. Do not calculate, estimate, convert units or add items up.
- Brackets or a minus sign mean negative. Use null when a line is not shown. Never use 0 for "not shown".
- Use the CONSOLIDATED statements when both consolidated and standalone appear, unless told otherwise.
- Keys and what they mean:
%s
"""


def pdf_pages(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(pdf.pages)]


def find_statement_pages(pages, basis="Consolidated", per_statement=2):
    """Score pages by keyword hits; prefer pages whose text names the requested basis."""
    chosen = {}
    for stmt, pats in STATEMENT_HINTS.items():
        scored = []
        for n, txt in pages:
            low = txt.lower()
            hits = sum(1 for p in pats if re.search(p, low))
            if hits < 2:
                continue
            numbers = len(re.findall(r"\d[\d,]*\.\d\d|\(\d[\d,]*\)", txt))
            bonus = 2 if basis.lower() in low else 0
            if basis == "Consolidated" and "standalone" in low and "consolidated" not in low:
                bonus -= 3
            scored.append((hits + bonus + min(numbers, 40) / 40, n))
        chosen[stmt] = [n for _, n in sorted(scored, reverse=True)[:per_statement]]
    return chosen


UNIT_PATTERNS = [(r"(₹|rs\.?|inr)?\s*in\s+crores?|\bcrores?\b", "INR crore"), (r"in\s+lakhs?|\blakhs?\b", "INR lakh"),
                 (r"in\s+millions?|\bmillions?\b", "INR million"), (r"in\s+billions?", "INR billion"),
                 (r"in\s+thousands?|'000", "INR thousand")]


def detect_unit(text):
    low = text.lower()
    found = [(low.find(m.group(0)), u) for p, u in UNIT_PATTERNS if (m := re.search(p, low))]
    return min(found)[1] if found else None


def fiscal_year(label):
    s = str(label)
    m = re.search(r"(20\d\d)\s*[-–/]\s*(\d{2})\b", s)
    if m:
        return 2000 + int(m.group(2))
    ys = re.findall(r"(?:19|20)\d{2}", s)
    return int(max(ys)) if ys else None


def _variants(x):
    """Ways a number can be printed in a statement."""
    a = abs(x)
    out = set()
    for fmt in (f"{a:,.2f}", f"{a:,.1f}", f"{a:,.0f}", f"{a:.2f}", f"{a:.0f}"):
        out.add(fmt)
        out.add(fmt.replace(",", ""))
    if float(a).is_integer():
        out.add(f"{int(a):,}")
    # Indian digit grouping: 12,34,567
    s = f"{a:.2f}"
    ip, fp = s.split(".")
    if len(ip) > 3:
        head, tail = ip[:-3], ip[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        out.add(f"{head},{tail}.{fp}"); out.add(f"{head},{tail}")
    return out


def number_on_page(x, text):
    t = text.replace("−", "-")
    return any(re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d])", t) for v in _variants(x))


def extract_pdf(paths, client, basis="Consolidated", model=MODEL):
    """Returns (data, notes, unit, report). data = {year: {key: number as printed}} (unit given by `unit`)."""
    all_data, all_notes, report, units = {}, {}, {"removed": [], "pages": {}, "files": []}, []
    for path in paths:                                   # oldest report first, so the newest overwrites
        pages = pdf_pages(path)
        pagemap = dict(pages)
        chosen = find_statement_pages(pages, basis)
        report["pages"][Path(path).name] = chosen
        wanted = sorted({n for ns in chosen.values() for n in ns})
        if not wanted:
            report["files"].append(f"{Path(path).name}: no financial-statement pages found")
            continue
        body = "\n\n".join(f"=== PAGE {n} ===\n{pagemap[n]}" for n in wanted)
        u = detect_unit(body)
        if u: units.append(u)
        keys = "\n".join(f"  {k}: {T.LABEL[k]}. {h}" for k, _, _, h in [(f[0], 0, 0, f[3]) for f in T.FIELDS])
        msg = client.messages.create(model=model, max_tokens=4000, system=SYSTEM % keys,
                                     messages=[{"role": "user", "content": f"Basis requested: {basis}\n\n{body}"}])
        text = "".join(getattr(b, "text", "") for b in msg.content)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            js = json.loads(m.group(0))
        except Exception:
            report["files"].append(f"{Path(path).name}: the model did not return valid JSON")
            continue
        year_of = {}
        for lab, y in (js.get("periods") or {}).items():
            year_of[str(lab)] = fiscal_year(y) or fiscal_year(lab)
        for key, d in (js.get("values") or {}).items():
            if key not in T.KEYS or not isinstance(d, dict):
                continue
            pg = d.get("page")
            ptxt = pagemap.get(int(pg), "") if str(pg).isdigit() else ""
            for lab, v in d.items():
                if lab == "page" or v is None:
                    continue
                y = year_of.get(str(lab)) or fiscal_year(lab)
                if y is None or not isinstance(v, (int, float)):
                    continue
                if not ptxt or not number_on_page(v, ptxt):
                    report["removed"].append(f"{T.LABEL[key]} FY{y} = {v}: not found on page {pg} of {Path(path).name}")
                    continue
                all_data.setdefault(y, {})[key] = float(v)
                all_notes[key] = f"p.{pg} of {Path(path).name} (AI-read, number verified on page)"
        report["files"].append(f"{Path(path).name}: statement pages {wanted}")
    unit = units[-1] if units else None
    keep = sorted(all_data)[-T.MAX_YEARS:]
    return {y: all_data[y] for y in keep}, all_notes, unit, report


def from_pdf(paths, client=None, ticker="", company="", sector="", basis="Consolidated", model=MODEL):
    if client is None:
        import anthropic
        import ai_notes
        client = anthropic.Anthropic(api_key=ai_notes.get_api_key())
    data, notes, unit, report = extract_pdf(paths, client, basis, model)
    meta = {"company": company or ticker, "ticker": ticker, "sector": sector, "unit": unit if unit in T.UNITS else "INR crore",
            "basis": basis, "source": "Annual report PDF: " + ", ".join(Path(p).name for p in paths)}
    if not unit:
        report["unit_note"] = "the unit was not found on the statement pages; assumed INR crore. CHECK IT."
    return meta, data, notes, report


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blank"); b.add_argument("--out", default="blank_template.xlsx")
    for name in ("pdf", "screener", "yf", "master"):
        s = sub.add_parser(name)
        s.add_argument("src", nargs="+")
        s.add_argument("--ticker", default=""); s.add_argument("--company", default=""); s.add_argument("--sector", default="")
        s.add_argument("--basis", default="Consolidated", choices=T.BASIS)
        s.add_argument("--workbook", default=str(Path(__file__).resolve().parent / "Nifty50_Master_Financial_Database.xlsx"))
        s.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "blank":
        T.make_template(a.out); print("wrote", a.out); return
    report = {}
    if a.cmd == "pdf":
        meta, data, notes, report = from_pdf(a.src, ticker=a.ticker, company=a.company, sector=a.sector, basis=a.basis)
    elif a.cmd == "screener":
        meta, data, notes = from_screener(a.src[0], a.ticker, a.company, a.sector)
    elif a.cmd == "yf":
        meta, data, notes = from_yfinance(a.src[0], a.sector, a.company)
    else:
        meta, data, notes = from_master(a.src[0], a.workbook)
    out = a.out or f"{(meta.get('ticker') or 'company')}_template.xlsx"
    T.make_template(out, meta, data, notes)
    print(f"wrote {out}  (years {sorted(data)})")
    for k in ("unit_note",):
        if report.get(k): print("NOTE:", report[k])
    for line in report.get("files", []): print("  ", line)
    if report.get("removed"):
        print(f"REMOVED {len(report['removed'])} numbers the model returned that are not on the cited page:")
        for r in report["removed"]: print("   -", r)
    fin, m2, checks, _ = T.load_template(out)
    bad = [c for c in checks if c["level"] != "info"]
    print("checks:", "all passed" if not bad else "")
    for c in bad: print(f"   [{c['level']}] {c['check']}: {c['detail']}")


if __name__ == "__main__":
    main()
