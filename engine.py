"""
engine.py - analytics engine for the Nifty 50 Credit Early-Warning dashboard.

No Streamlit code lives here, so every number can be unit-tested and reproduced
outside the dashboard.

Layers
  1. Data loading        (master workbook, INR -> INR crore)
  2. Forensic models     (Altman, Zmijewski, Springate, Grover, Ohlson, Fulmer,
                          Beneish, Piotroski, Montier, Sloan)  <- unchanged logic
  3. Early-Warning Score (verdicts -> three pillars -> 0-100 score -> status)
  4. Analyst signals     (model conflict, trend breaks, peer outliers, confidence)
  5. Market stress       (price history -> drawdown / volatility / relative return)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 1. DATA LOADING
# --------------------------------------------------------------------------- #
# Yahoo Finance statements are stored in raw INR; the dashboard works in INR crore.
MONETARY_COLS = [
    "revenue", "cogs", "receivables", "current_assets", "ppe_net", "current_liabilities",
    "total_assets", "total_liabilities", "retained_earnings", "ebit", "market_cap", "total_debt",
    "net_income", "cfo", "depreciation", "sga", "gross_profit", "inventory", "interest_expense",
    "pretax_income", "total_equity", "working_capital", "cash_and_equivalents", "short_term_debt",
    "long_term_debt", "operating_income", "operating_expense", "total_expenses", "tax_provision",
    "free_cash_flow", "capital_expenditure", "investing_cash_flow", "financing_cash_flow",
    "change_in_working_capital",
]


def normalise_ticker(series: pd.Series) -> pd.Series:
    return series.astype(str).str.upper().str.strip().str.replace(r"\.NS$", "", regex=True)


def load_master_workbook(path):
    """Read every sheet of the master workbook and convert INR to INR crore."""
    fin = pd.read_excel(path, sheet_name="Standardised_Data")
    coverage_detail = pd.read_excel(path, sheet_name="Data_Coverage_Detail")
    coverage_summary = pd.read_excel(path, sheet_name="Coverage_Summary")
    company_summary = pd.read_excel(path, sheet_name="Company_Summary")
    raw_audit = pd.read_excel(path, sheet_name="Raw_Source_Audit")
    for c in MONETARY_COLS:
        if c in fin.columns:
            fin[c] = pd.to_numeric(fin[c], errors="coerce") / 1e7
    fin["ticker_key"] = normalise_ticker(fin["ticker"])
    fin["year"] = pd.to_numeric(fin["year"], errors="coerce")
    return fin, coverage_detail, coverage_summary, company_summary, raw_audit


# --------------------------------------------------------------------------- #
# 2. FORENSIC MODELS  (verbatim from the original app.py - logic unchanged)
# --------------------------------------------------------------------------- #
def _v(row, col):
    return pd.to_numeric(row.get(col, np.nan), errors="coerce")

def _ratio(a, b):
    if pd.isna(a) or pd.isna(b) or b == 0: return np.nan
    return a / b

def _log_positive(x):
    if pd.isna(x) or x <= 0: return np.nan
    return float(np.log(x))

def _model_result(score, status="Calculated", note=""):
    return {"Score": score, "Status": status if pd.notna(score) else "N/A", "Note": note}

def calculate_forensic_models(group):
    """Calculate only models whose required inputs exist; no zero-filling or imputation."""
    g = group.sort_values("year").drop_duplicates("year", keep="last")
    if g.empty:
        return pd.DataFrame()
    x = g.iloc[-1]
    p = g.iloc[-2] if len(g) >= 2 else None
    TA, TL = _v(x,"total_assets"), _v(x,"total_liabilities")
    CA, CL = _v(x,"current_assets"), _v(x,"current_liabilities")
    WC = CA-CL if pd.notna(CA) and pd.notna(CL) else np.nan
    RE, EBIT = _v(x,"retained_earnings"), _v(x,"ebit")
    NI, CFO = _v(x,"net_income"), _v(x,"cfo")
    REV, COGS = _v(x,"revenue"), _v(x,"cogs")
    DEBT = _v(x,"total_debt")
    EQ = _v(x,"total_equity")
    if pd.isna(EQ) and pd.notna(TA) and pd.notna(TL): EQ = TA-TL
    EBT, INT = _v(x,"pretax_income"), _v(x,"interest_expense")
    PPE, DEP, SGA = _v(x,"ppe_net"), _v(x,"depreciation"), _v(x,"sga")
    CASH = _v(x,"cash_and_equivalents")
    out=[]

    # Altman original public manufacturing: market equity is historical and absent in this workbook.
    out.append(("Altman Z (Original)", np.nan, "N/A", "N/A: historical market value of equity is missing in the workbook. Current/live market cap must not be substituted for historical years."))
    # Altman Z-prime private manufacturing.
    req=[WC,RE,EBIT,EQ,TL,REV,TA]
    z1=np.nan
    if all(pd.notna(v) for v in req) and TA>0 and TL>0:
        z1=.717*WC/TA+.847*RE/TA+3.107*EBIT/TA+.420*EQ/TL+.998*REV/TA
    out.append(("Altman Z' (Private Manufacturing)",z1,"Calculated" if pd.notna(z1) else "N/A","Z-prime uses book equity and is a private-manufacturing variant, not the original listed-company Z. Exclude financial firms and apply original population limitations."))
    z2=np.nan
    if all(pd.notna(v) for v in [WC,RE,EBIT,EQ,TL,TA]) and TA>0 and TL>0:
        z2=6.56*WC/TA+3.26*RE/TA+6.72*EBIT/TA+1.05*EQ/TL
    out.append(("Altman Z'' (Non-manufacturing)",z2,"Calculated" if pd.notna(z2) else "N/A","Z-double-prime is a separate non-manufacturing variant, not the original listed-company Z. Exclude financial firms and apply original population limitations."))

    # Beneish M-Score
    bene=np.nan
    if p is not None:
        vals=[_v(p,c) for c in ["receivables","revenue","cogs","total_assets","depreciation","ppe_net","sga","total_debt","current_assets","net_income","cfo"]]
        if all(pd.notna(v) for v in vals) and all(pd.notna(_v(x,c)) for c in ["receivables","revenue","cogs","total_assets","depreciation","ppe_net","sga","total_debt","current_assets","net_income","cfo"]):
            pr,prevrev,pcogs,pta,pdep,pppe,psga,pdebt,pca,pni,pcfo=vals
            dsri=_ratio(_ratio(_v(x,"receivables"),REV),_ratio(pr,prevrev))
            gmi=_ratio(_ratio(prevrev-pcogs,prevrev),_ratio(REV-COGS,REV))
            aqi=_ratio(1-_ratio(CA+PPE,TA),1-_ratio(pca+pppe,pta))
            sgi=_ratio(REV,prevrev)
            depi=_ratio(_ratio(pdep,pdep+pppe),_ratio(DEP,DEP+PPE))
            sgai=_ratio(_ratio(SGA,REV),_ratio(psga,prevrev))
            lvgi=_ratio(_ratio(DEBT,TA),_ratio(pdebt,pta))
            tata=_ratio(NI-CFO,TA)
            arr=[dsri,gmi,aqi,sgi,depi,sgai,lvgi,tata]
            if all(pd.notna(v) for v in arr):
                bene=-4.84+.92*dsri+.528*gmi+.404*aqi+.892*sgi+.115*depi-.172*sgai+4.679*tata-.327*lvgi
    out.append(("Beneish M-Score",bene,"Calculated" if pd.notna(bene) else "N/A","Needs two consecutive years and all eight indices; conventionally M > -1.78 is a manipulation-risk flag, not proof."))

    # Zmijewski X-Score
    zm=np.nan
    if all(pd.notna(v) for v in [NI,TA,TL,CA,CL]) and TA>0:
        zm=-4.3-4.5*(NI/TA)+5.7*(TL/TA)-.004*(CA/CL)
    out.append(("Zmijewski X-Score",zm,"Calculated" if pd.notna(zm) else "N/A","X > 0 is commonly interpreted as higher distress risk; original sample/cut-off limitations apply."))

    # Springate S-Score
    spr=np.nan
    if all(pd.notna(v) for v in [WC,TA,EBIT,EBT,CL,REV]) and TA>0 and CL>0:
        spr=1.03*WC/TA+3.07*EBIT/TA+.66*EBT/CL+.4*REV/TA
    out.append(("Springate S-Score",spr,"Calculated" if pd.notna(spr) else "N/A","S < 0.862 indicates potential distress; S >= 0.862 is on the non-distress side of the original cut-off. High values can result from strong EBIT/assets and sales/assets; validate inputs and sector fit."))

    # Grover G-Score
    gro=np.nan
    if all(pd.notna(v) for v in [WC,TA,EBIT,NI]) and TA>0:
        gro=1.650*WC/TA+3.404*EBIT/TA-.016*(NI/TA)+.057
    out.append(("Grover G-Score",gro,"Calculated" if pd.notna(gro) else "N/A","Common benchmarks: G <= -0.02 distressed; G >= 0.01 non-distressed; grey zone between."))

    # Ohlson (1980) Model 1, India-adapted implementation.
    # SIZE uses ln(total assets in INR crore); CFO proxies funds from operations.
    ohl=np.nan
    ohl_note="Requires positive assets/current assets, liabilities and two consecutive years of net income; CFO is used as funds-from-operations proxy. SIZE uses ln(total assets in INR crore), so this is an India-adapted screening score, not the original US-calibrated probability."
    if p is not None:
        pni=_v(p,"net_income")
        required=[TA,TL,CA,CL,WC,NI,CFO,pni]
        if all(pd.notna(v) for v in required) and TA>0 and TL>0 and CA>0:
            size=np.log(TA); tlta=TL/TA; wcta=WC/TA; clca=CL/CA
            oeneg=1 if TL>TA else 0; nita=NI/TA; futl=CFO/TL
            intwo=1 if (NI<0 and pni<0) else 0
            chin=(NI-pni)/(abs(NI)+abs(pni)) if (abs(NI)+abs(pni))>0 else np.nan
            vals=[size,tlta,wcta,clca,oeneg,nita,futl,intwo,chin]
            if all(pd.notna(v) and np.isfinite(v) for v in vals):
                ohl=(-1.32-.407*size+6.03*tlta-1.43*wcta+.0757*clca-1.72*oeneg
                     -2.37*nita-1.83*futl+.285*intwo-.521*chin)
                prob=1/(1+np.exp(-np.clip(ohl,-50,50)))
                ohl_note += f" Logit transform: {prob:.1%}; not calibrated to Indian defaults."
    out.append(("Ohlson O-Score (India-adapted)",ohl,"Calculated" if pd.notna(ohl) else "N/A",ohl_note))

    # Piotroski F-Score
    fscore=np.nan
    if p is not None:
        prior={c:_v(p,c) for c in ["net_income","total_assets","cfo","total_debt","current_liabilities","current_assets","shares_outstanding","revenue","cogs"]}
        curr={c:_v(x,c) for c in prior}
        needed=list(prior.values())+list(curr.values())
        if all(pd.notna(v) for v in needed) and _v(x,"total_assets")>0 and _v(p,"total_assets")>0:
            roa0=prior["net_income"]/prior["total_assets"]; roa1=curr["net_income"]/curr["total_assets"]
            cfo_roa=curr["cfo"]/curr["total_assets"]
            lev0=prior["total_debt"]/prior["total_assets"]; lev1=curr["total_debt"]/curr["total_assets"]
            cr0=_ratio(prior["current_assets"],prior["current_liabilities"]); cr1=_ratio(curr["current_assets"],curr["current_liabilities"])
            gm0=_ratio(prior["revenue"]-prior["cogs"],prior["revenue"]); gm1=_ratio(curr["revenue"]-curr["cogs"],curr["revenue"])
            at0=_ratio(prior["revenue"],prior["total_assets"]); at1=_ratio(curr["revenue"],curr["total_assets"])
            tests=[roa1>0,cfo_roa>0,roa1>roa0,curr["cfo"]>curr["net_income"],lev1<lev0,
                   cr1>cr0,curr["shares_outstanding"]<=prior["shares_outstanding"],gm1>gm0,at1>at0]
            if all(pd.notna(v) for v in [cr0,cr1,gm0,gm1,at0,at1]): fscore=int(sum(tests))
    out.append(("Piotroski F-Score",fscore,"Calculated" if pd.notna(fscore) else "N/A","Nine binary signals; requires two consecutive years and complete inputs. Score range 0–9."))

    # Fulmer (1984) nine-factor H-score, with disclosed average-balance adaptations.
    ful=np.nan
    ful_note="Requires all nine inputs. Uses average balances where prior-year data exists; X7=ln(tangible PPE in INR crore), X9=ln(EBIT/interest expense). This is a disclosed India-adapted screening score, not a locally recalibrated PD."
    if p is not None:
        pta=_v(p,"total_assets"); pre=_v(p,"retained_earnings"); prevrev=_v(p,"revenue")
        pdebt=_v(p,"total_debt"); pppe=_v(p,"ppe_net"); p_eq=_v(p,"total_equity")
        pca=_v(p,"current_assets"); pcl=_v(p,"current_liabilities")
        ta_avg=(TA+pta)/2 if pd.notna(TA) and pd.notna(pta) else np.nan
        debt_avg=(DEBT+pdebt)/2 if pd.notna(DEBT) and pd.notna(pdebt) else np.nan
        p_wc=pca-pcl if pd.notna(pca) and pd.notna(pcl) else np.nan
        wc_avg=(WC+p_wc)/2 if pd.notna(WC) and pd.notna(p_wc) else np.nan
        eq_avg=(EQ+p_eq)/2 if pd.notna(EQ) and pd.notna(p_eq) else np.nan
        ppe_avg=(PPE+pppe)/2 if pd.notna(PPE) and pd.notna(pppe) else np.nan
        if all(pd.notna(v) for v in [RE,ta_avg,REV,EBIT,eq_avg,CFO,debt_avg,CL,wc_avg,ppe_avg,INT]) and all(v>0 for v in [ta_avg,eq_avg,debt_avg,ppe_avg,EBIT,INT]):
            x1=RE/ta_avg; x2=REV/ta_avg; x3=EBIT/eq_avg
            x4=CFO/debt_avg; x5=debt_avg/eq_avg; x6=CL/ta_avg
            x7=np.log(ppe_avg); x8=wc_avg/debt_avg; x9=np.log(EBIT/INT)
            vals_h=[x1,x2,x3,x4,x5,x6,x7,x8,x9]
            if all(np.isfinite(v) for v in vals_h):
                ful=5.528*x1+.212*x2+.073*x3+1.270*x4-.120*x5+2.335*x6+.575*x7+1.083*x8+.894*x9-6.075
    out.append(("Fulmer H-Score (India-adapted)",ful,"Calculated" if pd.notna(ful) else "N/A",ful_note))


    # Montier C-Score: 6 accounting-based warning flags (not a probability).
    mont=np.nan
    if p is not None:
        p_rev,p_rec,p_inv,p_cogs,p_ppe,p_dep,p_sga=[_v(p,c) for c in ["revenue","receivables","inventory","cogs","ppe_net","depreciation","sga"]]
        inv=_v(x,"inventory")
        if all(pd.notna(v) for v in [REV,p_rev,_v(x,"receivables"),p_rec,inv,p_inv,COGS,p_cogs,PPE,p_ppe,DEP,p_dep,SGA,p_sga]) and REV>0 and p_rev>0:
            flags=[
                (_v(x,"receivables")/REV)>(p_rec/p_rev),
                (inv/REV)>(p_inv/p_rev),
                ((REV-COGS)/REV)<((p_rev-p_cogs)/p_rev),
                (REV/TA)<(p_rev/_v(p,"total_assets")) if _v(p,"total_assets")>0 else False,
                (REV/p_rev)>1.2,
                (DEP/PPE)<(p_dep/p_ppe) if PPE>0 and p_ppe>0 else False
            ]
            mont=int(sum(flags))
    out.append(("Montier C-Score",mont,"Calculated" if pd.notna(mont) else "N/A","Six available accounting red-flag tests; adapted implementation, not a validated probability or standalone fraud verdict."))

    # KZ Index is not a distress/fraud score and requires market value/equity market inputs absent here.

    # Sloan accrual ratio / balance-sheet and cash-flow accrual proxy
    sloan=np.nan
    if all(pd.notna(v) for v in [NI,CFO,TA]) and TA!=0:
        sloan=(NI-CFO)/TA
    out.append(("Sloan Accrual Ratio",sloan,"Calculated" if pd.notna(sloan) else "N/A","(Net income − CFO) / total assets; average total assets is preferred but not available consistently in the current year-only calculation."))

    df=pd.DataFrame(out,columns=["Model / Test","Score","Status","Data / interpretation note"])
    return df


# --------------------------------------------------------------------------- #
# 3. EARLY-WARNING SCORE
# --------------------------------------------------------------------------- #
# Banks, insurers and NBFCs are out of scope: manufacturing-style distress models
# and working-capital ratios do not describe a lender's balance sheet.
FINANCIAL_SECTORS = {"Banking", "Financial Services", "Insurance", "NBFC"}

PILLARS = {
    "Distress": 0.40,           # will the firm fail to service its obligations?
    "Earnings quality": 0.30,   # are reported profits backed by cash / unmanipulated?
    "Cash & leverage": 0.30,    # can it carry its debt out of operating cash flow?
}
# A pillar only counts if enough of its signals could be computed.
MIN_SIGNALS = {"Distress": 3, "Earnings quality": 2, "Cash & leverage": 3}
N_SIGNALS = {"Distress": 7, "Earnings quality": 4, "Cash & leverage": 5}

BAND_AMBER = 25.0   # EWS >= 25  -> Watchlist
BAND_RED = 45.0     # EWS >= 45  -> Investigate

STATUS = {  # band -> (status name, emoji)
    "Green": ("Monitor", "🟢"),
    "Amber": ("Watchlist", "🟡"),
    "Red": ("Investigate", "🔴"),
}

# (model name in calculate_forensic_models, human rule text)
DISTRESS_MODELS = [
    ("Altman Z' (Private Manufacturing)", "Z' > 2.9 Safe · 1.23-2.9 Grey · < 1.23 Distress"),
    ("Altman Z'' (Non-manufacturing)", "Z'' > 2.6 Safe · 1.1-2.6 Grey · < 1.1 Distress (no 3.25 constant)"),
    ("Zmijewski X-Score", "X <= 0 Safe · X > 0 Distress"),
    ("Springate S-Score", "S >= 0.862 Safe · S < 0.862 Distress"),
    ("Grover G-Score", "G >= 0.01 Safe · -0.02 to 0.01 Grey · G <= -0.02 Distress"),
    ("Ohlson O-Score (India-adapted)", "Implied probability < 10% Safe · 10-50% Grey · >= 50% Distress (analyst-set bands)"),
    ("Fulmer H-Score (India-adapted)", "H >= 0 Safe · H < 0 Distress"),
]
QUALITY_TESTS = [
    ("Beneish M-Score", "M <= -2.22 Clear · -2.22 to -1.78 Watch · M > -1.78 Flag"),
    ("Piotroski F-Score", "F >= 7 Clear · 4-6 Watch · F <= 3 Flag"),
    ("Montier C-Score", "C <= 3 Clear · 4 Watch · C >= 5 Flag (stricter than the usual >= 4: the adapted 6-test score reads 4+ for 46% of the Nifty 50)"),
    ("Sloan Accrual Ratio", "Accruals <= 5% of assets Clear · 5-10% Watch · > 10% Flag"),
]
CASH_RULES = [
    ("CFO / Net income", "Cash conversion >= 1.0 Clear · 0.7-1.0 Watch · < 0.7 Flag (loss-making: Watch if CFO > 0, else Flag)"),
    ("Debt / Equity", "< 1.0 Clear · 1.0-2.0 Watch · > 2.0 Flag (negative equity: Flag)"),
    ("Interest cover (EBIT / interest)", ">= 3.0 Clear · 1.5-3.0 Watch · < 1.5 Flag"),
    ("Debt / EBITDA", "<= 3.0 Clear · 3.0-5.0 Watch · > 5.0 Flag (negative EBITDA: Flag)"),
    ("Current ratio", ">= 1.0 Clear · 0.7-1.0 Watch · < 0.7 Flag (many consumer/service firms run < 1 by design)"),
]
RULE_TEXT = {m: t for m, t in DISTRESS_MODELS + QUALITY_TESTS + CASH_RULES}


def ohlson_probability(o_score):
    if pd.isna(o_score):
        return np.nan
    return float(1.0 / (1.0 + np.exp(-np.clip(o_score, -50, 50))))


def classify_model(model: str, score: float):
    """Return (verdict label, risk 0 / 0.5 / 1) or (None, nan) if not computable."""
    if score is None or pd.isna(score):
        return None, np.nan
    s = float(score)
    if model == "Altman Z' (Private Manufacturing)":
        return ("Safe", 0.0) if s > 2.9 else ("Grey", 0.5) if s >= 1.23 else ("Distress", 1.0)
    if model == "Altman Z'' (Non-manufacturing)":
        return ("Safe", 0.0) if s > 2.6 else ("Grey", 0.5) if s >= 1.1 else ("Distress", 1.0)
    if model == "Zmijewski X-Score":
        return ("Safe", 0.0) if s <= 0 else ("Distress", 1.0)
    if model == "Springate S-Score":
        return ("Safe", 0.0) if s >= 0.862 else ("Distress", 1.0)
    if model == "Grover G-Score":
        return ("Safe", 0.0) if s >= 0.01 else ("Grey", 0.5) if s > -0.02 else ("Distress", 1.0)
    if model == "Ohlson O-Score (India-adapted)":
        p = ohlson_probability(s)
        return ("Safe", 0.0) if p < 0.10 else ("Grey", 0.5) if p < 0.50 else ("Distress", 1.0)
    if model == "Fulmer H-Score (India-adapted)":
        return ("Safe", 0.0) if s >= 0 else ("Distress", 1.0)
    if model == "Beneish M-Score":
        return ("Clear", 0.0) if s <= -2.22 else ("Watch", 0.5) if s <= -1.78 else ("Flag", 1.0)
    if model == "Piotroski F-Score":
        return ("Clear", 0.0) if s >= 7 else ("Watch", 0.5) if s >= 4 else ("Flag", 1.0)
    if model == "Montier C-Score":
        return ("Clear", 0.0) if s <= 3 else ("Watch", 0.5) if s <= 4 else ("Flag", 1.0)
    if model == "Sloan Accrual Ratio":
        return ("Clear", 0.0) if s <= 0.05 else ("Watch", 0.5) if s <= 0.10 else ("Flag", 1.0)
    return None, np.nan


# Structural context an analyst would apply before reading a leverage or liquidity flag.
# This is domain knowledge, not data: it is passed to the AI note as text, never as numbers.
SECTOR_CONTEXT = {
    "Airlines": "Lease-heavy and capital-intensive; reported debt includes lease liabilities, which inflates leverage-based distress signals.",
    "Power": "Asset-heavy utility with long-dated project debt; high leverage is largely structural.",
    "Power Transmission": "Regulated, asset-heavy utility; high debt is largely structural and backed by regulated returns.",
    "Telecommunications": "Capital-intensive with large spectrum and licence obligations; high leverage is largely structural.",
    "Metals": "Cyclical and capital-intensive; earnings and leverage swing with commodity prices.",
    "Mining": "Cyclical and capital-intensive; earnings swing with commodity prices.",
    "Oil & Gas": "Cyclical and capital-intensive; earnings swing with commodity prices.",
    "Cement": "Cyclical and capital-intensive; leverage tracks expansion capex.",
    "Engineering & Construction": "Contractor model: receivables and current-ratio signals reflect project billing cycles.",
    "FMCG": "Fast inventory turns; a current ratio near or below 1 is common by design.",
    "Retail": "Fast inventory turns and lease obligations; low current ratios are common by design.",
    "Consumer Internet": "Growth-stage economics; cash flow and margins are still scaling.",
    "Consumer / Jewellery": "Inventory-heavy (gold) and working-capital intensive; financed by short-term borrowing.",
    "Consumer / Paints": "Asset-light with strong cash generation; leverage signals rarely bind.",
    "IT Services": "Asset-light and cash-rich; leverage signals rarely bind.",
    "Pharmaceuticals": "Cash-generative with R&D and acquisition-driven swings in earnings.",
    "Healthcare": "Hospital chains are asset-heavy and expand through debt and leases.",
    "Automobiles": "Cyclical; working capital moves with launch cycles and dealer stocking.",
    "Defence Electronics": "Order-book driven; receivables and cash flow move with project milestones.",
    "Ports & Logistics": "Asset-heavy infrastructure with long-dated debt.",
    "Diversified": "Multi-business group; consolidated ratios blend very different businesses.",
    "Diversified / Conglomerates": "Multi-business group with large capex and group-level borrowing; consolidated ratios blend very different businesses.",
    "Diversified / Materials": "Multi-business group (materials and chemicals) with large capex; consolidated ratios blend different businesses.",
}


# Known source-data problems found while auditing the master workbook. Ratio-based models are
# unaffected by a currency mix-up, but anything using the absolute size of the balance sheet is.
DATA_ISSUES = {
    "INFY": "Yahoo Finance returns Infosys statements in USD, not INR (FY2026 revenue shows about 2,016 'crore' "
            "instead of roughly 1.7 lakh crore). Ratio-based models are unaffected; the size-dependent Ohlson and "
            "Fulmer terms are not comparable, so those two signals are excluded for this company.",
}
SIZE_DEPENDENT_SIGNALS = ["Ohlson O-Score (India-adapted)", "Fulmer H-Score (India-adapted)"]


def _equity(x):
    eq = _v(x, "total_equity")
    if pd.isna(eq):
        ta, tl = _v(x, "total_assets"), _v(x, "total_liabilities")
        eq = ta - tl if pd.notna(ta) and pd.notna(tl) else np.nan
    return eq


def cash_leverage_signals(x):
    """Five cash-conversion / leverage signals from the latest year. Returns list of
    (name, value, verdict, risk, display_note)."""
    ni, cfo = _v(x, "net_income"), _v(x, "cfo")
    debt, ebit, dep = _v(x, "total_debt"), _v(x, "ebit"), _v(x, "depreciation")
    intexp = _v(x, "interest_expense")
    ca, cl = _v(x, "current_assets"), _v(x, "current_liabilities")
    eq = _equity(x)
    out = []

    # Cash conversion
    if pd.notna(ni) and pd.notna(cfo):
        if ni > 0:
            v = cfo / ni
            lab, risk = ("Clear", 0.0) if v >= 1.0 else ("Watch", 0.5) if v >= 0.7 else ("Flag", 1.0)
            out.append(("CFO / Net income", v, lab, risk, ""))
        else:
            lab, risk = ("Watch", 0.5) if cfo > 0 else ("Flag", 1.0)
            out.append(("CFO / Net income", np.nan, lab, risk, "net loss"))
    # Debt / equity
    if pd.notna(debt) and pd.notna(eq):
        if eq <= 0:
            out.append(("Debt / Equity", np.nan, "Flag", 1.0, "negative equity"))
        else:
            v = debt / eq
            lab, risk = ("Clear", 0.0) if v < 1.0 else ("Watch", 0.5) if v <= 2.0 else ("Flag", 1.0)
            out.append(("Debt / Equity", v, lab, risk, ""))
    # Interest cover
    if pd.notna(ebit) and pd.notna(intexp):
        if intexp <= 0:
            out.append(("Interest cover (EBIT / interest)", np.nan, "Clear", 0.0, "no interest expense"))
        elif ebit <= 0:
            out.append(("Interest cover (EBIT / interest)", ebit / intexp, "Flag", 1.0, "EBIT not positive"))
        else:
            v = ebit / intexp
            lab, risk = ("Clear", 0.0) if v >= 3.0 else ("Watch", 0.5) if v >= 1.5 else ("Flag", 1.0)
            out.append(("Interest cover (EBIT / interest)", v, lab, risk, ""))
    # Debt / EBITDA
    if pd.notna(debt) and pd.notna(ebit) and pd.notna(dep):
        ebitda = ebit + dep
        if ebitda <= 0:
            out.append(("Debt / EBITDA", np.nan, "Flag" if debt > 0 else "Clear", 1.0 if debt > 0 else 0.0, "EBITDA not positive"))
        else:
            v = debt / ebitda
            lab, risk = ("Clear", 0.0) if v <= 3.0 else ("Watch", 0.5) if v <= 5.0 else ("Flag", 1.0)
            out.append(("Debt / EBITDA", v, lab, risk, ""))
    # Current ratio
    if pd.notna(ca) and pd.notna(cl) and cl > 0:
        v = ca / cl
        lab, risk = ("Clear", 0.0) if v >= 1.0 else ("Watch", 0.5) if v >= 0.7 else ("Flag", 1.0)
        out.append(("Current ratio", v, lab, risk, ""))
    return out


PILLAR_OF = {m: "Distress" for m, _ in DISTRESS_MODELS}
PILLAR_OF.update({m: "Earnings quality" for m, _ in QUALITY_TESTS})
PILLAR_OF.update({m: "Cash & leverage" for m, _ in CASH_RULES})


def build_signal_table(forensic_df: pd.DataFrame, latest_row) -> pd.DataFrame:
    """One row per signal: pillar, name, value, verdict, risk, rule."""
    rows = []
    for m, _ in DISTRESS_MODELS + QUALITY_TESTS:
        sub = forensic_df[forensic_df["Model / Test"] == m]
        score = sub["Score"].iloc[0] if len(sub) else np.nan
        lab, risk = classify_model(m, score)
        rows.append({"Pillar": PILLAR_OF[m], "Signal": m, "Value": score, "Verdict": lab,
                     "Risk": risk, "Rule": RULE_TEXT[m], "Note": ""})
    for name, val, lab, risk, note in cash_leverage_signals(latest_row):
        rows.append({"Pillar": "Cash & leverage", "Signal": name, "Value": val, "Verdict": lab,
                     "Risk": risk, "Rule": RULE_TEXT[name], "Note": note})
    # Keep the cash signals in canonical order, add the ones that could not be computed.
    have = {r["Signal"] for r in rows}
    for name, _ in CASH_RULES:
        if name not in have:
            rows.append({"Pillar": "Cash & leverage", "Signal": name, "Value": np.nan, "Verdict": None,
                         "Risk": np.nan, "Rule": RULE_TEXT[name], "Note": "missing inputs"})
    order = {n: i for i, (n, _) in enumerate(DISTRESS_MODELS + QUALITY_TESTS + CASH_RULES)}
    df = pd.DataFrame(rows)
    df["_o"] = df["Signal"].map(order)
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def pillar_scores(signals: pd.DataFrame) -> dict:
    """Pillar risk 0-100 (mean of available signal risks) or None if too few signals."""
    out = {}
    for p in PILLARS:
        s = signals[(signals["Pillar"] == p) & signals["Risk"].notna()]
        out[p] = float(100 * s["Risk"].mean()) if len(s) >= MIN_SIGNALS[p] else None
    return out


def composite_ews(pillars: dict):
    """Weighted 0-100 score re-normalised over available pillars. Needs Distress + one other."""
    if pillars.get("Distress") is None:
        return None
    avail = {p: v for p, v in pillars.items() if v is not None}
    if len(avail) < 2:
        return None
    wsum = sum(PILLARS[p] for p in avail)
    return float(sum(PILLARS[p] * v for p, v in avail.items()) / wsum)


def band_of(ews):
    if ews is None or pd.isna(ews):
        return None
    return "Red" if ews >= BAND_RED else "Amber" if ews >= BAND_AMBER else "Green"


def model_conflict(signals: pd.DataFrame) -> dict:
    """Do the distress models disagree? Index 0 = unanimous, 1 = evenly split."""
    d = signals[(signals["Pillar"] == "Distress") & signals["Verdict"].notna()]
    n_dis = int((d["Verdict"] == "Distress").sum())
    n_safe = int((d["Verdict"] == "Safe").sum())
    n_grey = int((d["Verdict"] == "Grey").sum())
    conflict = n_dis >= 1 and n_safe >= 1
    index = (2 * min(n_dis, n_safe) / (n_dis + n_safe)) if (n_dis + n_safe) else 0.0
    return {
        "conflict": bool(conflict), "index": float(index), "n_models": int(len(d)),
        "n_distress": n_dis, "n_safe": n_safe, "n_grey": n_grey,
        "distress_models": d[d["Verdict"] == "Distress"]["Signal"].tolist(),
        "safe_models": d[d["Verdict"] == "Safe"]["Signal"].tolist(),
    }


def data_confidence(signals: pd.DataFrame, latest_year, max_year) -> dict:
    n_have = int(signals["Risk"].notna().sum())
    n_all = int(len(signals))
    pct = 100.0 * n_have / n_all if n_all else 0.0
    stale = pd.notna(latest_year) and pd.notna(max_year) and latest_year < max_year
    label = "High" if pct >= 85 else "Medium" if pct >= 60 else "Low"
    if stale and label == "High":
        label = "Medium"
    return {"label": label, "pct": float(pct), "n_have": n_have, "n_all": n_all, "stale": bool(stale)}


# --------------------------------------------------------------------------- #
# 4. ANALYST SIGNALS: key metrics, trend breaks, peer outliers
# --------------------------------------------------------------------------- #
def key_metrics(x) -> dict:
    rev, ebit, ni, cfo = _v(x, "revenue"), _v(x, "ebit"), _v(x, "net_income"), _v(x, "cfo")
    rec, debt = _v(x, "receivables"), _v(x, "total_debt")
    eq = _equity(x)
    return {
        "Revenue (₹ cr)": rev,
        "EBIT margin": _ratio(ebit, rev),
        "Net income (₹ cr)": ni,
        "CFO (₹ cr)": cfo,
        "CFO / Net income": _ratio(cfo, ni) if pd.notna(ni) and ni > 0 else np.nan,
        "Debt (₹ cr)": debt,
        "Debt / Equity": _ratio(debt, eq) if pd.notna(eq) and eq > 0 else np.nan,
        "Receivables / Revenue": _ratio(rec, rev),
    }


def trend_flags(g: pd.DataFrame) -> list:
    """Year-on-year breaks that a credit analyst would want to see explained."""
    g = g.sort_values("year").drop_duplicates("year", keep="last")
    if len(g) < 2:
        return []
    x, p = g.iloc[-1], g.iloc[-2]
    fl = []
    rev, prev_rev = _v(x, "revenue"), _v(p, "revenue")
    rec, prev_rec = _v(x, "receivables"), _v(p, "receivables")
    if all(pd.notna(v) and v > 0 for v in (rev, prev_rev, prev_rec)) and pd.notna(rec):
        rg, cg = rev / prev_rev - 1, rec / prev_rec - 1
        if cg - rg > 0.15:
            fl.append({"flag": "Receivables outpacing sales",
                       "text": f"Receivables grew {cg:.0%} while revenue grew {rg:.0%} (gap {100*(cg-rg):.0f} pp)",
                       "values": {"receivables_growth": cg, "revenue_growth": rg}})
    ni, pni, cfo, pcfo = _v(x, "net_income"), _v(p, "net_income"), _v(x, "cfo"), _v(p, "cfo")
    if all(pd.notna(v) for v in (ni, pni, cfo, pcfo)) and ni > 0 and pni > 0:
        c1, c0 = cfo / ni, pcfo / pni
        if c1 < 1.0 and c0 - c1 > 0.30:
            fl.append({"flag": "Cash conversion deteriorating",
                       "text": f"CFO / net income fell from {c0:.2f} to {c1:.2f}",
                       "values": {"cfo_ni_prev": c0, "cfo_ni_now": c1}})
    eq, peq, debt, pdebt = _equity(x), _equity(p), _v(x, "total_debt"), _v(p, "total_debt")
    if all(pd.notna(v) for v in (eq, peq, debt, pdebt)) and eq > 0 and peq > 0:
        d1, d0 = debt / eq, pdebt / peq
        if d1 - d0 > 0.30:
            fl.append({"flag": "Leverage rising",
                       "text": f"Debt / equity rose from {d0:.2f} to {d1:.2f}",
                       "values": {"de_prev": d0, "de_now": d1}})
    m1, m0 = _ratio(_v(x, "ebit"), rev), _ratio(_v(p, "ebit"), prev_rev)
    if pd.notna(m1) and pd.notna(m0) and m0 - m1 > 0.03:
        fl.append({"flag": "Margin compression",
                   "text": f"EBIT margin fell from {m0:.1%} to {m1:.1%}",
                   "values": {"margin_prev": m0, "margin_now": m1}})
    return fl


OUTLIER_METRICS = [  # (metric, adverse direction)
    ("EBIT margin", "low"),
    ("CFO / Net income", "low"),
    ("Debt / Equity", "high"),
    ("Receivables / Revenue", "high"),
]
# Minimum spread used in the robust z-score. Without a floor, a peer group whose members are
# all nearly identical produces absurd z-scores (e.g. 27) from tiny differences.
OUTLIER_MIN_SCALE = {"EBIT margin": 0.03, "CFO / Net income": 0.25, "Debt / Equity": 0.25, "Receivables / Revenue": 0.03}


def _attach_outliers(results: dict):
    """Robust z-scores (median / MAD) against sector peers, else the Nifty-50 non-financial set."""
    scored = {t: r for t, r in results.items() if r["scope"] == "Scored"}
    for t, r in results.items():
        r["outliers"] = []
        if r["scope"] != "Scored":
            continue
        peers = [k for k, v in scored.items() if v["sector"] == r["sector"]]
        basis = f"{r['sector']} peers"
        if len(peers) < 4:
            peers, basis = list(scored.keys()), "Nifty 50 non-financial median"
        for metric, adverse in OUTLIER_METRICS:
            vals = np.array([scored[k]["metrics"].get(metric, np.nan) for k in peers], dtype=float)
            vals = vals[np.isfinite(vals)]
            mine = r["metrics"].get(metric, np.nan)
            if len(vals) < 4 or not np.isfinite(mine):
                continue
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            z = (mine - med) / max(1.4826 * mad, OUTLIER_MIN_SCALE[metric])
            bad = (z <= -2.0) if adverse == "low" else (z >= 2.0)
            if bad:
                fmt = (lambda v: f"{v:.1%}") if metric in ("EBIT margin", "Receivables / Revenue") else (lambda v: f"{v:.2f}")
                r["outliers"].append({
                    "metric": metric, "value": float(mine), "median": med, "z": float(z), "basis": basis,
                    "text": f"{metric} {fmt(mine)} vs {basis} {fmt(med)} (robust z = {z:.1f})"})


def suggested_action(status: str, conflict: dict, confidence: dict, drivers: list) -> str:
    top = ", ".join(d for d in drivers[:2]) if drivers else "the flagged signals"
    if status == "Investigate":
        txt = f"Open a credit review: obtain the latest results and auditor notes, ask management to explain {top}, and consider a limit or covenant review."
    elif status == "Watchlist":
        txt = f"Add to the watchlist and re-score on the next quarterly result; track {top}."
    else:
        txt = "Routine monitoring; no action beyond the scheduled review."
    if conflict.get("conflict"):
        txt += f" Models disagree ({conflict['n_distress']} flag distress, {conflict['n_safe']} say safe): check model-specific inputs before acting."
    if confidence.get("label") == "Low":
        txt += " Data confidence is low: verify inputs against filings before relying on this score."
    return txt


def _drivers(signals: pd.DataFrame, k: int = 3) -> list:
    """Top-k adverse signals as (name, readable text), worst first."""
    s = signals[signals["Risk"].notna() & (signals["Risk"] > 0)].copy()
    s = s.sort_values(["Risk"], ascending=False, kind="stable")
    out = []
    for _, r in s.head(k).iterrows():
        v = r["Value"]
        vtxt = "" if pd.isna(v) else f" {v:.2f}"
        note = f" ({r['Note']})" if r["Note"] else ""
        out.append((r["Signal"], f"{r['Signal']}{vtxt} → {r['Verdict']}{note}"))
    return out


USABLE_FIELDS = ["revenue", "total_assets", "total_liabilities", "current_assets", "current_liabilities",
                 "ebit", "net_income", "cfo", "total_debt"]


def prepare_history(g: pd.DataFrame):
    """Pick the latest year that has usable data, and keep a prior year only if it is
    the immediately preceding fiscal year (the models compare year t with t-1).
    Returns (frame, note). `frame` ends with the year that will be scored."""
    g = g.sort_values("year").drop_duplicates("year", keep="last")
    note = ""
    usable = g[USABLE_FIELDS].notna().sum(axis=1) >= 7
    if not usable.any():
        return g, "no year has enough data"
    last_ok = g[usable].index[-1]
    if last_ok != g.index[-1]:
        skipped = int(g.iloc[-1]["year"])
        g = g.loc[:last_ok]
        note = f"FY{skipped} is incomplete in the source data, so the latest complete year (FY{int(g.iloc[-1]['year'])}) is scored"
    if len(g) >= 2 and g.iloc[-1]["year"] - g.iloc[-2]["year"] != 1:
        gap = int(g.iloc[-1]["year"] - g.iloc[-2]["year"])
        g = g.iloc[[-1]]
        note = (note + "; " if note else "") + f"prior fiscal year missing (gap of {gap} years), so year-on-year models are N/A"
    return g, note


def _score_one(g: pd.DataFrame, max_year=None) -> dict:
    g, data_note = prepare_history(g)
    latest = g.iloc[-1]
    base = {"ticker": str(latest["ticker_key"]), "company": str(latest.get("company", latest["ticker_key"])),
            "sector": str(latest.get("sector", "")), "year": int(latest["year"]) if pd.notna(latest["year"]) else None,
            "data_note": data_note}
    base["metrics"] = key_metrics(latest)
    if base["sector"] in FINANCIAL_SECTORS:
        base.update(data_note="", scope="Out of scope (financial)", ews=None, band=None, status=None, pillars={},
                    signals=pd.DataFrame(), conflict={}, confidence={}, trend=[], drivers=[], action="")
        return base
    forensic = calculate_forensic_models(g)
    signals = build_signal_table(forensic, latest)
    usd = str(latest.get("currency", "INR")).upper() not in ("INR", "", "NAN")
    if base["ticker"] in DATA_ISSUES or usd:
        hit = signals["Signal"].isin(SIZE_DEPENDENT_SIGNALS)
        signals.loc[hit, ["Value", "Verdict", "Risk"]] = [np.nan, None, np.nan]
        signals.loc[hit, "Note"] = "excluded: statements reported in USD"
        base["data_note"] = (base["data_note"] + "; " if base["data_note"] else "") + DATA_ISSUES.get(base["ticker"], "statements are in USD, so the size-dependent Ohlson and Fulmer signals are excluded")
    pillars = pillar_scores(signals)
    ews = composite_ews(pillars)
    conf = data_confidence(signals, base["year"], max_year)
    if ews is None:
        base.update(scope="Insufficient data", ews=None, band=None, status=None, pillars=pillars,
                    signals=signals, conflict=model_conflict(signals), confidence=conf, trend=trend_flags(g),
                    drivers=[], action="Too few signals could be computed; collect the missing inputs before scoring.")
        return base
    band = band_of(ews)
    status = STATUS[band][0]
    items = _drivers(signals)
    drivers = [t for _, t in items]
    driver_names = [n for n, _ in items]
    conflict = model_conflict(signals)
    base.update(scope="Scored", ews=ews, band=band, status=status, pillars=pillars, signals=signals,
                conflict=conflict, confidence=conf, trend=trend_flags(g), drivers=drivers,
                action=suggested_action(status, conflict, conf, driver_names))
    return base


def score_all(fin: pd.DataFrame, as_of=None) -> dict:
    """Score every company using data up to and including `as_of` (default: all years)."""
    data = fin if as_of is None else fin[fin["year"] <= as_of]
    max_year = data["year"].max()
    results = {}
    for tk, g in data.groupby("ticker_key"):
        if g.empty:
            continue
        results[tk] = _score_one(g, max_year)
    _attach_outliers(results)
    return results


def apply_company_names(results: dict, universe: pd.DataFrame) -> dict:
    """The workbook stores tickers in the company column; show proper names from the universe file."""
    names = {t.replace(".NS", "").upper(): n for t, n in zip(universe["ticker"], universe["company"])}
    for t, r in results.items():
        r["company"] = names.get(t, r["company"])
    return results


def prior_scores(results: dict, prior_results: dict | None) -> dict:
    """Prior-year score per ticker, only where the prior run really scored an earlier fiscal year."""
    out = {}
    for t, r in results.items():
        pr = (prior_results or {}).get(t)
        if (pr and pr.get("ews") is not None and r.get("ews") is not None
                and pr.get("year") is not None and r.get("year") is not None and pr["year"] < r["year"]):
            out[t] = float(pr["ews"])
    return out


def results_frame(results: dict, prior: dict | None = None) -> pd.DataFrame:
    rows = []
    pmap = prior_scores(results, prior)
    for t, r in results.items():
        prior_ews = pmap.get(t, np.nan)
        rows.append({
            "ticker": t, "Company": r["company"], "Sector": r["sector"], "FY": r["year"], "Scope": r["scope"],
            "EWS": np.nan if r["ews"] is None else r["ews"], "Band": r["band"], "Status": r["status"],
            "Distress pillar": (r["pillars"] or {}).get("Distress"),
            "Earnings quality pillar": (r["pillars"] or {}).get("Earnings quality"),
            "Cash & leverage pillar": (r["pillars"] or {}).get("Cash & leverage"),
            "Prior-year EWS": prior_ews,
            "Δ EWS": (np.nan if r["ews"] is None else r["ews"] - prior_ews) if pd.notna(prior_ews) else np.nan,
            "Conflict": bool(r["conflict"].get("conflict")) if r["conflict"] else False,
            "Conflict index": r["conflict"].get("index", np.nan) if r["conflict"] else np.nan,
            "Confidence": (r["confidence"] or {}).get("label"),
            "Confidence %": (r["confidence"] or {}).get("pct", np.nan),
            "Top drivers": "; ".join(r["drivers"][:3]),
            "Action": r["action"],
            "Trend flags": len(r["trend"]), "Peer outliers": len(r["outliers"]),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("EWS", ascending=False, na_position="last").reset_index(drop=True)


def ews_history(fin: pd.DataFrame, years=None) -> pd.DataFrame:
    """EWS per company for each as-of year (uses only data available at that date)."""
    ys = sorted(int(y) for y in fin["year"].dropna().unique())
    ys = [y for y in ys if y >= (ys[-1] - 2)] if years is None else years
    out = []
    for y in ys:
        res = score_all(fin, as_of=y)
        for t, r in res.items():
            if r["scope"] == "Scored":
                out.append({"ticker": t, "Company": r["company"], "Year": y, "EWS": r["ews"], "Status": r["status"]})
    return pd.DataFrame(out)


def portfolio_findings(df: pd.DataFrame) -> list:
    """Plain-language findings computed directly from the results table (always reproducible)."""
    sc = df[df["Scope"] == "Scored"]
    out_scope = int((df["Scope"] == "Out of scope (financial)").sum())
    insuff = int((df["Scope"] == "Insufficient data").sum())
    n = len(sc)
    if n == 0:
        return ["No companies could be scored."]
    f = []
    cnt = sc["Status"].value_counts()
    f.append(f"{n} of {len(df)} Nifty 50 companies are scored; {out_scope} financial firms are out of scope and {insuff} lack enough data. "
             f"Status split: {int(cnt.get('Investigate', 0))} Investigate, {int(cnt.get('Watchlist', 0))} Watchlist, {int(cnt.get('Monitor', 0))} Monitor.")
    top = sc.head(3)
    f.append("Highest early-warning scores: " + "; ".join(f"{r.Company} ({r.EWS:.0f}, {r.Status})" for r in top.itertuples()) + ".")
    nconf = int(sc["Conflict"].sum())
    if nconf:
        names = ", ".join(sc[sc["Conflict"]].sort_values("Conflict index", ascending=False).head(4)["Company"])
        f.append(f"{nconf} companies show model conflict (at least one distress model says Distress while another says Safe), led by {names}. These need manual review of inputs before any decision.")
    sec = sc.groupby("Sector").agg(avg=("EWS", "mean"), n=("EWS", "size")).query("n >= 2").sort_values("avg", ascending=False)
    if len(sec):
        s0 = sec.iloc[0]
        f.append(f"Sector with the highest average score (2+ companies): {sec.index[0]} ({s0['avg']:.0f} across {int(s0['n'])} companies).")
    mv = sc.dropna(subset=["Δ EWS"])
    if len(mv):
        up, dn = mv.sort_values("Δ EWS", ascending=False).iloc[0], mv.sort_values("Δ EWS").iloc[0]
        f.append(f"Largest deterioration versus the prior year: {up.Company} (+{up['Δ EWS']:.0f} points); largest improvement: {dn.Company} ({dn['Δ EWS']:.0f} points).")
    low = int((sc["Confidence"] == "Low").sum())
    if low:
        f.append(f"{low} scored companies have low data confidence; treat their scores as indicative only.")
    return f


def evidence_hash(obj) -> str:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in sorted(o.items())}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else round(float(o), 4)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    return hashlib.sha1(json.dumps(clean(obj), sort_keys=True).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# 5. MARKET STRESS  (price history is a *second opinion* on the fundamentals)
# --------------------------------------------------------------------------- #
def market_metrics(close: pd.DataFrame, bench: pd.Series | None = None) -> pd.DataFrame:
    """Per-ticker 1-year return, annualised volatility, drawdown from 52-week high, and
    return relative to the Nifty 50 index. `close` columns are tickers (e.g. 'TCS.NS')."""
    rows = []
    bench_ret = np.nan
    if bench is not None:
        b = bench.dropna()
        if len(b) > 60:
            bench_ret = float(b.iloc[-1] / b.iloc[0] - 1)
    for tk in close.columns:
        s = close[tk].dropna()
        if len(s) < 60:
            continue
        lr = np.log(s / s.shift(1)).dropna()
        ret = float(s.iloc[-1] / s.iloc[0] - 1)
        dd = float(s.iloc[-1] / s.max() - 1)
        rel = ret - bench_ret if np.isfinite(bench_ret) else np.nan
        stress = ("Stress" if (dd <= -0.25 or (np.isfinite(rel) and rel <= -0.20))
                  else "Watch" if dd <= -0.15 else "Calm")
        rows.append({"ticker": tk.replace(".NS", ""), "Last price": float(s.iloc[-1]), "1y return": ret,
                     "1y volatility": float(lr.std() * np.sqrt(252)), "Drawdown from 52w high": dd,
                     "Return vs Nifty 50": rel, "Market stress": stress})
    return pd.DataFrame(rows)


def fetch_close_prices(tickers, period="1y"):
    """Download adjusted closes (one batched call). Returns (close_df, bench_series) or (empty, None)."""
    try:
        import yfinance as yf
        data = yf.download(list(tickers) + ["^NSEI"], period=period, auto_adjust=True,
                           progress=False, group_by="column", threads=True)
        close = data["Close"]
        bench = close["^NSEI"] if "^NSEI" in close.columns else None
        close = close.drop(columns=[c for c in ["^NSEI"] if c in close.columns])
        return close, bench
    except Exception:
        return pd.DataFrame(), None


def divergence(band: str | None, market_stress: str | None) -> str | None:
    """Where fundamentals and the market disagree - the most useful place to start looking."""
    if band is None or market_stress is None:
        return None
    if market_stress == "Stress" and band == "Green":
        return "Market is pricing stress that the fundamentals do not show yet"
    if market_stress == "Calm" and band == "Red":
        return "Fundamentals look weak but the market is calm (possible complacency)"
    if market_stress == "Stress" and band == "Red":
        return "Fundamentals and market agree: stress"
    return None
