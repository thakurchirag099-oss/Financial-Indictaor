"""
template_io.py - the standard Excel template: build it, read it back, check it.

One template = one company, up to 3 fiscal years, ~25 line items copied from the
financial statements. convert_report.py fills it from a PDF / Screener export /
Yahoo Finance; the dashboard reads it and scores the company.

Conventions (also written on the template's README sheet)
  * Columns are fiscal years, labelled by the year the FY ends (FY ending Mar-2026 = 2026).
  * One unit for the whole file (set on the Company sheet); everything is converted to INR crore.
  * Leave a cell blank when the report does not give the number. Never type 0 for "not reported":
    the models skip blank inputs instead of imputing them.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

# key, label, statement, where to find it
FIELDS = [
    ("revenue", "Revenue from operations", "P&L", "Total revenue from operations (exclude other income)."),
    ("cogs", "Cost of goods sold", "P&L", "Materials consumed + purchases of stock-in-trade + change in inventories (+ direct manufacturing costs). Leave blank if expenses are shown by nature and cannot be split."),
    ("sga", "Selling, general & administrative", "P&L", "Selling, distribution and administrative expenses, or 'other expenses' if that is all the report gives."),
    ("depreciation", "Depreciation & amortisation", "P&L", "Depreciation and amortisation expense."),
    ("interest_expense", "Finance costs (interest expense)", "P&L", "Finance costs."),
    ("pretax_income", "Profit before tax", "P&L", "Profit before tax (after exceptional items)."),
    ("ebit", "EBIT", "P&L", "Profit before tax + finance costs. Leave blank to have it derived automatically."),
    ("tax_provision", "Tax expense", "P&L", "Current + deferred tax."),
    ("net_income", "Net profit (after tax)", "P&L", "Profit for the year attributable to owners; for a net loss enter a negative number."),
    ("receivables", "Trade receivables", "Balance sheet", "Trade receivables (current), net of allowance."),
    ("inventory", "Inventories", "Balance sheet", "Inventories."),
    ("cash_and_equivalents", "Cash & cash equivalents", "Balance sheet", "Cash and cash equivalents (not bank balances held as deposits unless you want them counted)."),
    ("current_assets", "Total current assets", "Balance sheet", "Total current assets."),
    ("ppe_net", "Net property, plant & equipment", "Balance sheet", "Net PPE (include right-of-use assets only if you include lease debt)."),
    ("total_assets", "Total assets", "Balance sheet", "Total assets (= Total equity and liabilities)."),
    ("current_liabilities", "Total current liabilities", "Balance sheet", "Total current liabilities."),
    ("total_liabilities", "Total liabilities (excluding equity)", "Balance sheet", "Total equity and liabilities MINUS total equity."),
    ("total_debt", "Total borrowings", "Balance sheet", "Long-term + short-term borrowings + current maturities (be consistent about lease liabilities)."),
    ("total_equity", "Total equity", "Balance sheet", "Equity share capital + other equity (+ non-controlling interest if consolidated)."),
    ("retained_earnings", "Retained earnings / reserves", "Balance sheet", "Retained earnings; if not shown, 'other equity' / reserves & surplus."),
    ("shares_outstanding", "Equity shares outstanding", "Balance sheet", "Number of equity shares at year end, in any one consistent unit. Used only to test whether new shares were issued (Piotroski)."),
    ("cfo", "Net cash from operating activities", "Cash flow", "Net cash flow from operating activities, after tax."),
]
KEYS = [f[0] for f in FIELDS]
LABEL = {f[0]: f[1] for f in FIELDS}
CORE = ["revenue", "total_assets", "total_liabilities", "current_assets", "current_liabilities",
        "ebit", "net_income", "cfo", "total_debt"]   # same list the engine needs to score a year

UNITS = {"INR crore": 1.0, "INR lakh": 0.01, "INR million": 0.1, "INR billion": 100.0,
         "INR thousand": 1e-4, "INR (absolute)": 1e-7, "USD million": 0.1, "USD (absolute)": 1e-7}
SECTORS = ["Airlines", "Automobiles", "Capital Goods", "Cement", "Chemicals", "Consumer Durables", "Consumer Internet",
           "Consumer / Jewellery", "Consumer / Paints", "Defence Electronics", "Diversified / Conglomerates", "Diversified / Materials",
           "Engineering & Construction", "FMCG", "Healthcare", "IT Services", "Metals", "Mining", "Oil & Gas", "Pharmaceuticals",
           "Ports & Logistics", "Power", "Power Transmission", "Real Estate", "Retail", "Telecommunications", "Textiles",
           "Other non-financial", "Banking", "Financial Services", "Insurance", "NBFC"]
MAX_YEARS = 4          # Yahoo Finance serves four annual statements
NOTE_COL = 3 + MAX_YEARS
META_ROWS = [("Company name", "company"), ("NSE ticker (or any short code)", "ticker"), ("Sector", "sector"),
             ("Unit of the numbers below", "unit"), ("Statement basis", "basis"), ("Source", "source")]
BASIS = ["Consolidated", "Standalone"]

_HDR = PatternFill("solid", fgColor="10294A")
_SEC = PatternFill("solid", fgColor="E8EEF6")
_INP = PatternFill("solid", fgColor="FFFBE6")


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def make_template(path, meta: dict | None = None, data: dict | None = None, notes: dict | None = None):
    """Write the template. `data` = {year: {key: value}} in the unit named in meta['unit'];
    `notes` = {key: 'where this came from'}."""
    meta, data, notes = dict(meta or {}), data or {}, notes or {}
    years = sorted(data)[-MAX_YEARS:] if data else []
    if not years:
        y = date.today().year
        years = [y - 2, y - 1, y]
    while len(years) < MAX_YEARS:           # pad on the left so the layout is always MAX_YEARS columns
        years.insert(0, years[0] - 1)

    wb = Workbook()
    ws = wb.active
    ws.title = "Company"
    ws["A1"] = "Company details"; ws["A1"].font = Font(bold=True, size=13)
    for i, (lab, key) in enumerate(META_ROWS, start=3):
        ws.cell(i, 1, lab).font = Font(bold=True)
        c = ws.cell(i, 2, meta.get(key, {"unit": "INR crore", "basis": "Consolidated"}.get(key, "")))
        c.fill = _INP
    ws.column_dimensions["A"].width = 34; ws.column_dimensions["B"].width = 48
    for cell, items in (("B5", SECTORS), ("B6", list(UNITS)), ("B7", BASIS)):
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True)
        if cell == "B5":                      # sector list is long: put it on a hidden sheet instead
            hs = wb.create_sheet("_lists"); hs.sheet_state = "hidden"
            for r, s in enumerate(items, start=1): hs.cell(r, 1, s)
            dv = DataValidation(type="list", formula1=f"=_lists!$A$1:$A${len(items)}", allow_blank=True)
        ws.add_data_validation(dv); dv.add(ws[cell])
    ws["A11"] = "Banks, insurers and NBFCs are accepted but not scored (the models do not suit lenders)."
    ws["A11"].font = Font(italic=True, color="666666")

    fs = wb.create_sheet("Financials", 1)
    fs["A1"] = "Financial statements: copy the numbers from the annual report (up to 4 years)"; fs["A1"].font = Font(bold=True, size=13)
    fs["A2"] = "Yellow cells are inputs. Blank = not reported (never type 0 for 'not reported'). Years = year the FY ends."
    fs["A2"].font = Font(italic=True, color="666666")
    head = ["Line item", "Key", *years, "Source / page / note", "Where to find it"]
    for j, h in enumerate(head, start=1):
        c = fs.cell(4, j, h); c.font = Font(bold=True, color="FFFFFF"); c.fill = _HDR
        c.alignment = Alignment(horizontal="center" if 3 <= j < NOTE_COL else "left")
    row, last_stmt = 5, None
    for key, label, stmt, hint in FIELDS:
        if stmt != last_stmt:
            for j in range(1, NOTE_COL + 2): fs.cell(row, j).fill = _SEC
            fs.cell(row, 1, {"P&L": "Profit & loss", "Balance sheet": "Balance sheet", "Cash flow": "Cash flow"}[stmt]).font = Font(bold=True)
            row += 1; last_stmt = stmt
        fs.cell(row, 1, label)
        fs.cell(row, 2, key).font = Font(color="999999")
        for k, y in enumerate(years):
            v = data.get(y, {}).get(key)
            c = fs.cell(row, 3 + k, None if v is None or (isinstance(v, float) and np.isnan(v)) else v)
            c.fill = _INP; c.number_format = '#,##0.00;[Red]-#,##0.00'
        fs.cell(row, NOTE_COL, notes.get(key, "")).alignment = Alignment(wrap_text=True)
        h = fs.cell(row, NOTE_COL + 1, hint); h.alignment = Alignment(wrap_text=True, vertical="top"); h.font = Font(color="666666", size=9)
        row += 1
    for col, w in zip("ABCDEFGH", (38, 20, *([14] * MAX_YEARS), 36, 70)):
        fs.column_dimensions[col].width = w
    fs.freeze_panes = "C5"
    fs.column_dimensions["B"].hidden = False

    rd = wb.create_sheet("README", 0)
    lines = [
        ("How to fill this template", True),
        ("1. Company sheet: name, ticker, sector, the unit of your numbers, consolidated or standalone.", False),
        ("2. Financials sheet: type the fiscal years in the header cells (up to four) (the year the FY ends, e.g. 2026 for FY ending March 2026).", False),
        ("3. Copy each line from the statements. Use the SAME unit for every number. Use negative numbers for losses and outflows.", False),
        ("4. Leave a cell blank if the report does not give the number. Do not type 0 and do not estimate.", False),
        ("5. Upload the file to the dashboard (Analyse a company). It checks the file first and tells you what to fix.", False),
        ("", False),
        ("Why more than one year: Beneish, Piotroski and the trend flags compare a year with the one before. Four years (the most Yahoo Finance gives) allow three comparisons and a score history.", False),
        ("Annual reports show two years per statement. For more years combine reports (the newer report's prior-year column wins, because it is restated).", False),
        ("Not computable without market prices: original Altman Z and Kaplan-Zingales.", False),
    ]
    for i, (t, b) in enumerate(lines, start=1):
        rd.cell(i, 1, t).font = Font(bold=b, size=13 if b else 11)
    rd.column_dimensions["A"].width = 140
    wb.save(path)
    return path if hasattr(path, 'write') else Path(path)


# --------------------------------------------------------------------------- #
# read
# --------------------------------------------------------------------------- #
def _num(v):
    if v is None: return np.nan
    if isinstance(v, (int, float, np.number)): return float(v)
    s = str(v).strip().replace(",", "").replace("₹", "")
    if s in ("", "-", "–", "—", "NA", "N/A", "n/a", "nil", "Nil"): return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try: x = float(s)
    except ValueError: return np.nan
    return -x if neg else x


def _year(v):
    m = re.search(r"(19|20)\d{2}", str(v)) if v is not None else None
    return int(m.group(0)) if m else None


def read_template(src):
    """Return (meta, rows) where rows = {year: {key: value}} (raw, unit not yet converted) and
    notes = {key: str}. `src` is a path or file-like object. Raises ValueError on a wrong file."""
    wb = load_workbook(src, data_only=True)
    if "Financials" not in wb.sheetnames or "Company" not in wb.sheetnames:
        raise ValueError("This is not the standard template: the 'Company' and 'Financials' sheets are missing.")
    cs = wb["Company"]
    meta = {}
    for i, (lab, key) in enumerate(META_ROWS, start=3):
        v = cs.cell(i, 2).value
        meta[key] = "" if v is None else str(v).strip()
    fs = wb["Financials"]
    ycols = {}
    for j in range(3, NOTE_COL):
        y = _year(fs.cell(4, j).value)
        if y: ycols[j] = y
    rows = {y: {} for y in ycols.values()}
    notes = {}
    for r in range(5, fs.max_row + 1):
        key = fs.cell(r, 2).value
        if key not in KEYS: continue
        for j, y in ycols.items():
            rows[y][key] = _num(fs.cell(r, j).value)
        n = fs.cell(r, NOTE_COL).value
        if n: notes[key] = str(n)
    return meta, rows, notes


def to_engine_frame(meta: dict, rows: dict):
    """Convert to the schema the engine uses (INR crore, one row per year)."""
    unit = meta.get("unit") or "INR crore"
    f = UNITS.get(unit, 1.0)
    tk = (meta.get("ticker") or meta.get("company") or "UPLOAD").upper().replace(".NS", "").replace(" ", "")
    recs = []
    for y in sorted(rows):
        d = {k: ((v if k == 'shares_outstanding' else v * f) if pd.notna(v) else np.nan) for k, v in rows[y].items()}
        if pd.isna(d.get("ebit", np.nan)) and pd.notna(d.get("pretax_income", np.nan)) and pd.notna(d.get("interest_expense", np.nan)):
            d["ebit"] = d["pretax_income"] + d["interest_expense"]
        recs.append({"ticker": tk, "ticker_key": tk, "company": meta.get("company") or tk, "sector": meta.get("sector") or "Other non-financial",
                     "year": y, "currency": "USD" if unit.startswith("USD") else "INR", **d})
    fin = pd.DataFrame(recs)
    for k in KEYS:
        if k not in fin.columns: fin[k] = np.nan
    # the engine reads these too; they are not template inputs
    for k in ("market_cap", "gross_profit", "working_capital"):
        if k not in fin.columns: fin[k] = np.nan
    return fin


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def validate(meta: dict, rows: dict, fin: pd.DataFrame) -> list:
    """Return [{'level': 'error'|'warn'|'info', 'check': str, 'detail': str}].
    error = the result is probably wrong, fix before relying on it; warn = look at it; info = FYI."""
    out = []
    add = lambda lvl, chk, det: out.append({"level": lvl, "check": chk, "detail": det})
    if not meta.get("company"): add("warn", "Company name", "Missing; the ticker or 'UPLOAD' will be shown instead.")
    if meta.get("unit", "").startswith("USD"): add("warn", "Currency", "Numbers are in USD. Size-dependent signals (Ohlson, Fulmer) are excluded because they assume rupees.")
    if not meta.get("unit"): add("warn", "Unit", "No unit chosen; assuming INR crore.")
    if meta.get("sector") in ("Banking", "Financial Services", "Insurance", "NBFC"):
        add("info", "Sector", "Financial companies are not scored: manufacturing-style distress models do not describe a lender.")
    years = sorted(y for y in rows if any(pd.notna(v) for v in rows[y].values()))
    if not years:
        add("error", "Years", "No year has any numbers."); return out
    if len(years) > 1 and any(b - a != 1 for a, b in zip(years, years[1:])):
        add("warn", "Years", f"Years {years} are not consecutive; year-on-year models need the immediately preceding year.")
    if len(years) < 2:
        add("warn", "Years", "Only one year: Beneish, Piotroski and the trend flags need a prior year and will be N/A.")
    for y in years:
        r = fin[fin["year"] == y].iloc[0]
        miss = [LABEL[k] for k in CORE if pd.isna(r.get(k))]
        if miss and y == years[-1]:
            add("warn", f"FY{y} missing inputs", "Needed for the full score: " + ", ".join(miss) + ". Related models will show N/A.")
        ta, tl, eq = r.get("total_assets"), r.get("total_liabilities"), r.get("total_equity")
        if pd.notna(ta) and pd.notna(tl) and pd.notna(eq) and ta != 0:
            gap = abs(ta - (tl + eq)) / abs(ta)
            if gap > 0.05: add("error", f"FY{y} balance sheet", f"Total assets {ta:,.0f} ≠ liabilities {tl:,.0f} + equity {eq:,.0f} (off by {gap:.0%}). Check total liabilities excludes equity and the unit is the same everywhere.")
            elif gap > 0.01: add("warn", f"FY{y} balance sheet", f"Assets and liabilities + equity differ by {gap:.1%}. Minor items may be missing.")
        e, p, i = r.get("ebit"), r.get("pretax_income"), r.get("interest_expense")
        if pd.notna(e) and pd.notna(p) and pd.notna(i) and abs(e) > 0 and abs(e - (p + i)) / abs(e) > 0.10 and rows[y].get("ebit") is not None and pd.notna(rows[y].get("ebit")):
            add("warn", f"FY{y} EBIT", f"EBIT {e:,.0f} differs from profit before tax + finance costs ({p + i:,.0f}) by more than 10%.")
        ca, rec, cash = r.get("current_assets"), r.get("receivables"), r.get("cash_and_equivalents")
        if pd.notna(ta) and pd.notna(ca) and ca > ta * 1.001: add("error", f"FY{y} current assets", "Current assets exceed total assets.")
        if pd.notna(ca) and pd.notna(rec) and rec > ca * 1.001: add("warn", f"FY{y} receivables", "Receivables exceed current assets.")
        if pd.notna(ca) and pd.notna(cash) and cash > ca * 1.001: add("warn", f"FY{y} cash", "Cash exceeds current assets.")
        if pd.notna(r.get("total_debt")) and r["total_debt"] < 0: add("warn", f"FY{y} borrowings", "Negative borrowings; enter debt as a positive number.")
        rev = r.get("revenue")
        if pd.notna(rev) and rev <= 0: add("warn", f"FY{y} revenue", "Revenue is zero or negative.")
        if pd.notna(rev) and pd.notna(ta) and ta > 0 and rev > 0 and not 0.02 <= rev / ta <= 15:
            add("warn", f"FY{y} units", f"Revenue / total assets = {rev / ta:.2f}, unusual. Are the P&L and balance sheet in the same unit?")
        ni = r.get("net_income")
        if pd.notna(ni) and pd.notna(p) and p > 0 and ni > p * 1.05: add("warn", f"FY{y} net profit", "Net profit exceeds profit before tax; check for a tax credit or a sign error.")
        if pd.notna(ta) and not 1 <= ta <= 5e7 and meta.get("unit", "INR crore").startswith("INR"):
            add("warn", f"FY{y} size", f"Total assets of ₹{ta:,.2f} crore looks wrong; check the unit on the Company sheet.")
    if len(years) >= 2:
        a, b = fin[fin["year"] == years[-2]].iloc[0], fin[fin["year"] == years[-1]].iloc[0]
        for k in ("revenue", "total_assets"):
            if pd.notna(a.get(k)) and pd.notna(b.get(k)) and a[k] > 0 and not 0.1 <= b[k] / a[k] <= 10:
                add("warn", f"{LABEL[k]} jump", f"Changed by {b[k] / a[k]:.1f}x in one year. A merger, or a unit mismatch between years?")
    if not any(o["level"] in ("error", "warn") for o in out):
        add("info", "All checks", "No problems found.")
    return out


def load_template(src):
    """Convenience: read + convert + validate. Returns (fin, meta, checks, notes)."""
    meta, rows, notes = read_template(src)
    fin = to_engine_frame(meta, rows)
    return fin, meta, validate(meta, rows, fin), notes
