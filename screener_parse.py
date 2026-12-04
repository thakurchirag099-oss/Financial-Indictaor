"""Read a Screener.in "Export to Excel" file (Data Sheet) into one DataFrame per company."""
import numpy as np
import pandas as pd
from openpyxl import load_workbook

SECTION_KEYS = ["PROFIT & LOSS", "QUARTERS", "BALANCE SHEET", "CASH FLOW", "PRICE", "DERIVED"]


# ---------------------------------------------------------------- parsing
def _norm(x):
    return str(x).strip().rstrip(":").upper() if x is not None else ""


def parse_screener(path):
    """Return one DataFrame (index = fiscal year-end) with P&L, BS and CF line items."""
    wb = load_workbook(path, data_only=True)
    ws = wb["Data Sheet"] if "Data Sheet" in wb.sheetnames else wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]

    starts = {}
    for i, r in enumerate(rows):
        n = _norm(r[0])
        if n in SECTION_KEYS and n not in starts:
            starts[n] = i
    order = sorted(starts.items(), key=lambda kv: kv[1])

    def block(name):
        if name not in starts:
            return []
        s = starts[name]
        nxt = [i for _, i in order if i > s]
        e = nxt[0] if nxt else len(rows)
        return rows[s + 1:e]

    frames = []
    for sec in ["PROFIT & LOSS", "BALANCE SHEET", "CASH FLOW"]:
        blk = block(sec)
        if not blk:
            continue
        dates, data, totals = None, {}, []
        for r in blk:
            lab = str(r[0]).strip() if r[0] is not None else ""
            if not lab:
                continue
            vals = r[1:]
            if lab.lower() == "report date":
                dates = vals
                continue
            if lab.lower() == "total":
                totals.append(vals)
                continue
            if lab not in data:
                data[lab] = vals
        if dates is None:
            continue
        if sec == "BALANCE SHEET":
            if len(totals) >= 1:
                data["Total Liabilities"] = totals[0]
            if len(totals) >= 2:
                data["Total Assets"] = totals[1]
            elif len(totals) == 1:
                data["Total Assets"] = totals[0]
        df = pd.DataFrame(data, index=pd.to_datetime(list(dates), errors="coerce"))
        df = df[df.index.notna()]
        df = df.apply(pd.to_numeric, errors="coerce")
        frames.append(df)
    if not frames:
        raise ValueError("No P&L / Balance Sheet / Cash Flow section found in " + path)
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()].sort_index()
    return out


