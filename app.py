"""
Credit Early-Warning - Streamlit app.

    streamlit run app.py

Pages (top menu)
  Company     check ANY listed company: a Nifty 50 name, any NSE/BSE ticker (Yahoo Finance) or an Excel sheet
  Portfolio   the Nifty 50 priority queue, or your own watchlist
  Market      share prices as a second opinion on the fundamentals
  About       method, how AI is used and checked, data and limits
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai_notes
import convert_report
import engine
import template_io as T
import ui
import yahoo_data

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "Nifty50_Master_Financial_Database.xlsx"
UNIVERSE = ROOT / "nifty50_universe.csv"

st.set_page_config(page_title="Credit Early-Warning", page_icon="📉", layout="wide")
ui.inject()

GLYPH = {"Safe": "✓ Safe", "Clear": "✓ Clear", "Grey": "▲ Grey", "Watch": "▲ Watch", "Distress": "◆ Distress", "Flag": "◆ Flag"}
STATUS_TXT = {"Investigate": "◆ Investigate", "Watchlist": "▲ Watchlist", "Monitor": "✓ Monitor"}
COLOR = {"Investigate": "#dc3c3d", "Watchlist": "#f0a400", "Monitor": "#12a150"}
SHAPE = {"Investigate": "diamond", "Watchlist": "triangle-up", "Monitor": "circle"}
BLUE = "#257de0"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def build_view(fin: pd.DataFrame, uni: pd.DataFrame | None = None, source: str = "") -> dict:
    max_year = int(fin["year"].max())
    res = engine.score_all(fin)
    if uni is not None:
        res = engine.apply_company_names(res, uni)
    prior = engine.score_all(fin, as_of=max_year - 1)
    pmap = engine.prior_scores(res, prior)
    df = engine.results_frame(res, prior)
    return dict(fin=fin, res=res, pmap=pmap, df=df, hist=engine.ews_history(fin), cache=ai_notes.load_cache(), max_year=max_year,
                source=source, sc=df[df["Scope"] == "Scored"].reset_index(drop=True))


@st.cache_resource(show_spinner="Scoring the Nifty 50 ...")
def load_master(token):
    book = engine.load_master_workbook(WORKBOOK)[0]
    cached = yahoo_data.load_cache()
    fin = cached[0] if cached else book
    uni = pd.read_csv(UNIVERSE)
    src = f"Yahoo Finance, refreshed {cached[1]['fetched_at']}" if cached else "bundled workbook (Yahoo Finance extract)"
    v = build_view(fin, uni, src)
    v["sector_of"] = dict(zip(book.ticker_key, book.sector))
    v["uni"] = uni
    return v


def _token():
    c = yahoo_data.CACHE_META
    return (WORKBOOK.stat().st_mtime, c.stat().st_mtime if c.exists() else 0)


@st.cache_resource(show_spinner="Scoring your watchlist ...")
def watch_view(keys: tuple, _fins):
    return build_view(pd.concat(_fins, ignore_index=True), None, "your watchlist")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_company_cached(text: str) -> dict:
    return yahoo_data.fetch_company(text)          # failures raise, and are therefore never cached


@st.cache_data(ttl=3600, show_spinner=False)
def cached_prices(sym: str, period: str) -> pd.Series:
    s = yahoo_data.price_history(sym, period)
    if not len(s):
        raise LookupError("no prices")
    return s


@st.cache_data(ttl=3600, show_spinner=False)
def market_data(symbols: tuple):
    close, bench = engine.fetch_close_prices(list(symbols))
    if not len(close.columns):
        raise RuntimeError("Yahoo Finance returned no prices")
    return engine.market_metrics(close, bench), pd.Timestamp.now().strftime("%d %b %Y, %H:%M")


@st.cache_data(show_spinner=False)
def blank_template_bytes():
    b = io.BytesIO(); T.make_template(b); return b.getvalue()


@st.cache_data(show_spinner=False)
def example_template_bytes(ticker):
    meta, data, notes = convert_report.from_master(ticker, WORKBOOK)
    b = io.BytesIO(); T.make_template(b, meta, data, notes); return b.getvalue()


M = load_master(_token())
NIFTY_LABEL = {f"{r['Company']} · {r['ticker']}": r["ticker"] for _, r in M["df"].iterrows()}


def r1(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def note_for(V, t):
    r = V["res"][t]
    ev = ai_notes.build_evidence(r, V["pmap"].get(t))
    note, meta = ai_notes.resolve_note(t, ev, V["cache"])
    return note, meta, ev


def score_upload(fin, meta, checks, notes):
    res = engine.score_all(fin)
    t = next(iter(res))
    r = res[t]
    yrs = sorted(int(y) for y in fin["year"].dropna().unique())
    pr = None
    if len(yrs) >= 2:
        pres = engine.score_all(fin, as_of=yrs[-2]).get(t)
        if pres and pres["ews"] is not None and yrs[-2] < (r["year"] or 0):
            pr = pres["ews"]
    return dict(fin=fin, meta=meta, checks=checks, notes=notes, r=r, t=t, prior=pr)


def rule_pack(r, prior):
    ev = ai_notes.build_evidence(r, prior)
    note = ai_notes.template_note(ev)
    return note, {"source": "rule-based", "model": None, "generated_on": None, "verification": ai_notes.verify_note(note, ev), "stale": False}, ev


# --------------------------------------------------------------------------- #
# charts and tables
# --------------------------------------------------------------------------- #
def band_chart(ews, prior):
    mx = max(60, int(np.ceil((ews + 6) / 10) * 10))
    fig = go.Figure()
    for x0, x1, col, lab in [(0, engine.BAND_AMBER, "rgba(18,161,80,.22)", "Monitor"), (engine.BAND_AMBER, engine.BAND_RED, "rgba(240,164,0,.28)", "Watchlist"),
                             (engine.BAND_RED, mx, "rgba(220,60,61,.22)", "Investigate")]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, fillcolor=col, line_width=0)
        fig.add_annotation(x=(x0 + x1) / 2, y=0.5, text=lab, showarrow=False, font=dict(size=12))
    fig.add_vline(x=ews, line_width=3, line_color="#14202b")
    fig.add_annotation(x=ews, y=1.3, text=f"<b>{ews:.1f}</b>", showarrow=False)
    if prior is not None and not pd.isna(prior):
        fig.add_vline(x=prior, line_width=2, line_dash="dot", line_color="#667085")
        fig.add_annotation(x=prior, y=-0.35, text=f"last year {prior:.1f}", showarrow=False, font=dict(size=11, color="#667085"))
    fig.update_xaxes(range=[0, mx], showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_layout(height=130, margin=dict(l=0, r=0, t=26, b=26), showlegend=False)
    return fig


def verdict_style(df, cols):
    def f(v):
        s = str(v)
        if s.startswith("✓"): return "background-color: rgba(18,161,80,.16)"
        if s.startswith("▲"): return "background-color: rgba(240,164,0,.22)"
        if s.startswith("◆"): return "background-color: rgba(220,60,61,.18)"
        return ""
    return df.style.map(f, subset=cols)


def signal_table(sig, pillar):
    d = sig[sig["Pillar"] == pillar].copy()
    d["Value"] = d.apply(lambda r: r["Note"] if pd.isna(r["Value"]) and r["Note"] else ("—" if pd.isna(r["Value"]) else f"{r['Value']:.3f}"), axis=1)
    d["Verdict"] = d["Verdict"].map(lambda v: GLYPH.get(v, "n/a") if v else "n/a")
    return verdict_style(d[["Signal", "Value", "Verdict", "Rule"]], ["Verdict"]), len(d)


def distress_strip(sig, conflict):
    d = sig[sig["Pillar"] == "Distress"]
    rows = []
    for _, r in d.iterrows():
        v = r["Verdict"]
        rows.append({"Model": r["Signal"], "Safe": "✓" if v == "Safe" else "", "Grey": "▲" if v == "Grey" else "",
                     "Distress": "◆" if v == "Distress" else "", "Score": "n/a" if pd.isna(r["Value"]) else f"{r['Value']:.3f}"})
    df = pd.DataFrame(rows)

    def colour(v):
        return {"✓": "background-color: rgba(18,161,80,.25)", "▲": "background-color: rgba(240,164,0,.32)", "◆": "background-color: rgba(220,60,61,.28)"}.get(v, "")
    if conflict and conflict.get("n_models"):
        k = conflict
        if k["conflict"]:
            ui.callout(f"<b>The models disagree:</b> {k['n_distress']} say Distress, {k['n_safe']} say Safe, {k['n_grey']} Grey. Check the inputs before acting.", "warn")
        elif k["n_distress"]:
            ui.callout("<b>The models agree:</b> distress.", "bad")
        else:
            ui.callout(f"<b>The models agree:</b> {k['n_safe']} Safe" + (f", {k['n_grey']} Grey." if k["n_grey"] else "."), "ok")
    st.dataframe(df.style.map(colour, subset=["Safe", "Grey", "Distress"]), hide_index=True, width="stretch", height=ui.table_height(len(df)))
    st.caption("Grey is a zone between safe and distressed, not a missing value. n/a means a required input is missing.")


def mini_bar(g, col, title):
    d = g[["year", col]].dropna()
    fig = go.Figure(go.Bar(x=d["year"].astype(int).astype(str), y=d[col], marker_color=BLUE, hovertemplate="FY%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=210, margin=dict(l=0, r=0, t=34, b=0), yaxis=dict(tickformat=","))
    return fig


def history_chart(hist_c, hist_all, name, ref_name="Nifty 50 median"):
    med = hist_all.groupby("Year")["EWS"].median()
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=engine.BAND_AMBER, fillcolor="rgba(18,161,80,.08)", line_width=0)
    fig.add_hrect(y0=engine.BAND_AMBER, y1=engine.BAND_RED, fillcolor="rgba(240,164,0,.12)", line_width=0)
    fig.add_hrect(y0=engine.BAND_RED, y1=100, fillcolor="rgba(220,60,61,.08)", line_width=0)
    fig.add_trace(go.Scatter(x=med.index.astype(str), y=med.values, mode="lines", name=ref_name, line=dict(color="#9aa3ad", dash="dot")))
    fig.add_trace(go.Scatter(x=hist_c["Year"].astype(str), y=hist_c["EWS"], mode="lines+markers+text", name=name, line=dict(color=BLUE, width=3),
                             text=[f"{v:.1f}" for v in hist_c["EWS"]], textposition="top center"))
    top = max(60, float(max(hist_c["EWS"].max(), med.max())) + 10)
    fig.update_yaxes(range=[0, top], title="Early-warning score")
    fig.update_xaxes(type="category")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
    return fig


def note_card(note, meta, ev, title="Analyst note"):
    with st.container(border=True):
        ver = meta["verification"]
        src = ("Rule-based summary, not AI" if meta["source"] == "rule-based" else
               f"Written by {meta.get('model') or 'Claude'} from the evidence, then checked"
               + (f" · {meta['generated_on']}" if meta.get("generated_on") else ""))
        a, b = st.columns([3, 2])
        a.markdown(f"**{title}**")
        b.caption(src + (f" · ✓ {ver['n_ok']} of {ver['n_checked']} figures match" if ver["ok"] else " · ✗ verification failed"))
        st.markdown(f"##### {note['headline']}")
        st.write(note["assessment"])
        st.markdown("**Check next**")
        for x in note["investigate"]:
            st.markdown(f"- {x}")
        ui.callout(f"<b>Next step.</b> {ui.esc(note['action'])}")
        if meta.get("stale"):
            st.caption(f"A saved AI note exists but is out of date ({meta.get('stale_reason')}), so the rule-based summary is shown.")
        with st.expander("Evidence this note was written from"):
            st.json(ev, expanded=False)


# --------------------------------------------------------------------------- #
# the company view
# --------------------------------------------------------------------------- #
def peer_table(r):
    sc = M["sc"]
    pct = float((sc["EWS"] < r["ews"]).mean() * 100)
    st.markdown(f"**Against the Nifty 50.** Riskier than {pct:.0f}% of the {len(sc)} scored companies (median score {sc['EWS'].median():.1f}).")
    rows = []
    for name in ["EBIT margin", "CFO / Net income", "Debt / Equity", "Receivables / Revenue"]:
        mine = r["metrics"].get(name)
        vals = [M["res"][t]["metrics"].get(name) for t in sc["ticker"]]
        peers = sc[sc["Sector"] == r["sector"]]["ticker"]
        pv = [M["res"][t]["metrics"].get(name) for t in peers]
        rows.append({"Metric": name, "This company": r1(mine, 2), "Nifty 50 median": r1(np.nanmedian(vals), 2),
                     "Sector median": (r1(np.nanmedian(pv), 2) + f" (n={len(peers)})") if len(peers) >= 3 else f"too few peers (n={len(peers)})"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=ui.table_height(len(rows)))


def numbers_table(g):
    d = g.sort_values("year").set_index("year")[T.KEYS].T
    d.index = [T.LABEL[k] for k in d.index]
    d.columns = [f"FY{int(c)}" for c in d.columns]
    st.dataframe(d.style.format("{:,.1f}", na_rep="—"), width="stretch", height=ui.table_height(len(d)))


def price_panel(sym, key):
    per = st.segmented_control("Period", ["1y", "5y", "max"], default="5y", key=f"per_{key}")
    try:
        px = cached_prices(sym, per or "5y")
    except BaseException:
        st.caption("Yahoo Finance returned no price history for this ticker right now.")
        return
    fig = go.Figure(go.Scatter(x=px.index, y=px.values, mode="lines", line=dict(color=BLUE, width=2), hovertemplate="%{x|%d %b %Y}: %{y:,.1f}<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch", key=f"px_{key}")
    st.caption(f"{len(px):,} daily closes, {px.index[0]:%d %b %Y} to {px.index[-1]:%d %b %Y}, adjusted for splits and dividends.")


def render_company(r, prior, g, hist_c, pack, key, hist_all, ref_name, checks=None, sym=None, template=None, source_note=""):
    meta_txt = f"{r['ticker']} · {r['sector']} · FY{r['year']}"
    if r["scope"] != "Scored":
        ui.hero(r["company"], meta_txt, None, None, "—", "")
        if r["scope"].startswith("Out of scope"):
            ui.callout("<b>Not scored.</b> Manufacturing-style distress models and working-capital ratios do not describe a bank, insurer or lender, "
                       "so this firm is left out rather than given a misleading number.", "warn")
        else:
            ui.callout(f"<b>Not scored.</b> {ui.esc(r.get('action') or 'Too few signals could be computed.')}", "warn")
        if checks:
            with st.expander("Checks on the numbers"):
                _checks(checks)
        return
    delta = None if prior is None or pd.isna(prior) else r["ews"] - prior
    ui.hero(r["company"], meta_txt, r["ews"], r["status"], f"{r['confidence']['label']} ({r['confidence']['pct']:.0f}%)",
            "no prior year to compare" if delta is None else f"{delta:+.1f} vs last year")
    tabs = st.tabs(["Summary", "Signals", "Financials", "Data & checks"])
    with tabs[0]:
        ui.callout(f"<b>Suggested action.</b> {ui.esc(r['action'])}")
        if r.get("data_note"):
            ui.callout(ui.esc(r["data_note"]), "warn")
        ctx = engine.SECTOR_CONTEXT.get(r["sector"])
        if ctx:
            st.caption(f"Sector context: {ctx}")
        note, nmeta, ev = pack
        note_card(note, nmeta, ev)
        l, rr = st.columns(2, gap="large")
        with l:
            st.markdown("#### Where the score comes from")
            st.plotly_chart(band_chart(r["ews"], prior), width="stretch", key=f"band_{key}")
            p = r["pillars"]
            names = list(engine.PILLARS)
            fig = go.Figure(go.Bar(y=[f"{n} ({int(engine.PILLARS[n] * 100)}%)" for n in names][::-1], x=[p.get(n) or 0 for n in names][::-1],
                                   orientation="h", marker_color=BLUE, text=[r1(p.get(n)) for n in names][::-1], textposition="outside"))
            fig.update_xaxes(range=[0, 115], title="Share of signals that are adverse (0–100)")
            fig.update_layout(height=210, margin=dict(l=0, r=10, t=0, b=0))
            st.plotly_chart(fig, width="stretch", key=f"pil_{key}")
        with rr:
            st.markdown("#### Breaks and outliers")
            items = [f"**{t['flag']}.** {t['text']}" for t in r["trend"]] + [f"**Peer outlier.** {o['text']}" for o in r["outliers"]]
            if items:
                for i in items:
                    st.markdown(f"▲ {i}")
            else:
                st.markdown("✓ No year-on-year breaks and no adverse peer outliers.")
    with tabs[1]:
        st.markdown("#### Do the distress models agree?")
        distress_strip(r["signals"], r["conflict"])
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("#### Are profits backed by cash?")
            sty, n = signal_table(r["signals"], "Earnings quality")
            st.dataframe(sty, hide_index=True, width="stretch", height=ui.table_height(n))
        with b:
            st.markdown("#### Can it carry its debt?")
            sty, n = signal_table(r["signals"], "Cash & leverage")
            st.dataframe(sty, hide_index=True, width="stretch", height=ui.table_height(n))
    with tabs[2]:
        usd = str(g["currency"].iloc[-1]).upper() == "USD" if "currency" in g.columns else r["ticker"] in engine.DATA_ISSUES
        cols = st.columns(4)
        for col, (k, t) in zip(cols, [("revenue", "Revenue"), ("net_income", "Net income"), ("cfo", "Operating cash flow"), ("total_debt", "Total debt")]):
            col.plotly_chart(mini_bar(g, k, t + (" (USD)" if usd else " (₹ cr)")), width="stretch", key=f"{k}_{key}")
        if len(hist_c) >= 2:
            st.markdown("#### Score over time")
            st.plotly_chart(history_chart(hist_c, hist_all, r["company"], ref_name), width="stretch", key=f"hist_{key}")
            st.caption("Each year is scored using only the data available at that date.")
        else:
            st.caption("Only one scorable year, so there is no score history. Yahoo Finance gives up to four years.")
        peer_table(r)
        if sym:
            st.markdown("#### Share price")
            price_panel(sym, key)
    with tabs[3]:
        if source_note:
            st.caption(source_note)
        if checks:
            st.markdown("#### Checks on the numbers")
            _checks(checks)
        st.markdown("#### Standardised numbers used for the score")
        numbers_table(g)
        st.caption("₹ crore (shares as a count). Missing lines are never imputed; a model that needs one shows n/a.")
        if template:
            st.download_button("Download as an Excel template", template, f"{r['ticker']}_template.xlsx", XLSX)


def _checks(checks):
    lv = {"error": lambda m: ui.callout(m, "bad"), "warn": lambda m: ui.callout(m, "warn"), "info": lambda m: ui.callout(m, "ok")}
    for c in sorted(checks, key=lambda c: ["error", "warn", "info"].index(c["level"])):
        lv[c["level"]](f"<b>{ui.esc(c['check'])}.</b> {ui.esc(c['detail'])}")


# --------------------------------------------------------------------------- #
# Company page (front door)
# --------------------------------------------------------------------------- #
def go_open(label):
    st.session_state["_open"] = label


def page_company():
    ui.header("Check any listed company",
              "Pick a Nifty 50 name or type any NSE or BSE ticker. Statements come from Yahoo Finance, are checked, then scored on 16 signals "
              "with a plain-language note on what to investigate.")
    src = st.segmented_control("Source", ["Yahoo Finance", "Excel sheet"], default="Yahoo Finance", key="src", label_visibility="collapsed")
    if src == "Excel sheet":
        excel_flow()
    else:
        yahoo_flow()


def yahoo_flow():
    if "_open" in st.session_state:                           # set by 'Open company' on the Portfolio page
        st.session_state["company_pick"] = st.session_state.pop("_open")
    with st.container(key="finder"):
        choice = st.selectbox("Company or ticker", list(NIFTY_LABEL), index=None, accept_new_options=True, key="company_pick",
                              placeholder="Search the Nifty 50, or type any ticker such as DMART, ZOMATO or 500325.BO",
                              label_visibility="collapsed")
        st.caption("NSE tickers work as typed (RELIANCE). For a BSE-only listing add .BO.")
        slot = st.container()
    if not choice:
        ui.empty("Choose a company above to see its early-warning score.")
        ui.chips([("16 signals", "7 distress models, 4 earnings-quality tests, 5 cash and leverage tests"),
                  ("Plain-language note", "What changed and what to check next, with every figure verified"),
                  ("Share price", "Up to the full price history, from the same Yahoo Finance source")])
        return
    if choice in NIFTY_LABEL:
        t = NIFTY_LABEL[choice]
        r = M["res"][t]
        g = M["fin"][M["fin"].ticker_key == t].sort_values("year")
        hc = M["hist"][M["hist"]["ticker"] == t].sort_values("Year")
        pack = note_for(M, t) if r["scope"] == "Scored" else None
        render_company(r, M["pmap"].get(t), g, hc, pack, f"n_{t}", M["hist"], "Nifty 50 median", sym=t + ".NS",
                       template=example_template_bytes(t) if r["scope"] == "Scored" else None,
                       source_note=f"Nifty 50 data: {M['source']}.")
        return
    with st.spinner(f"Fetching {choice} from Yahoo Finance ..."):
        try:
            ex = fetch_company_cached(choice)
        except yahoo_data.FetchError as e:
            ui.callout(ui.esc(str(e)), "bad")
            return
        except BaseException as e:
            ui.callout("Could not reach Yahoo Finance right now. Wait a minute and try again. " + ui.esc(str(e))[:120], "bad")
            return
    meta = dict(ex["meta"])
    meta["sector"] = slot.selectbox("Sector (detected from Yahoo; change it if wrong)", T.SECTORS, index=T.SECTORS.index(meta["sector"]), key=f"sec_{ex['symbol']}")
    fin = T.to_engine_frame(meta, ex["data"])
    checks = T.validate(meta, ex["data"], fin)
    v = score_upload(fin, meta, checks, ex["notes"])
    r = v["r"]
    g = v["fin"].sort_values("year")
    hc = engine.ews_history(v["fin"]) if r["scope"] == "Scored" else pd.DataFrame(columns=["Year", "EWS"])
    buf = io.BytesIO(); T.make_template(buf, meta, ex["data"], ex["notes"])
    render_company(r, v["prior"], g, hc, rule_pack(r, v["prior"]) if r["scope"] == "Scored" else None, f"y_{ex['symbol']}", M["hist"], "Nifty 50 median",
                   checks=checks, sym=ex["symbol"], template=buf.getvalue(),
                   source_note="Fetched live from Yahoo Finance (unofficial, free; up to four annual statements, some lines may be missing).")
    if r["scope"] == "Scored":
        c = st.columns([1, 4])
        if c[0].button("Add to my watchlist", key=f"add_{ex['symbol']}"):
            st.session_state.setdefault("watch", {})[meta["ticker"]] = dict(fin=fin, symbol=ex["symbol"])
            st.toast(f"{meta['company']} added to your watchlist")


def excel_flow():
    with st.expander("Need the template?"):
        st.markdown("Download the blank Excel sheet (about 20 lines, up to four years), fill it from the annual report and upload it below. "
                    "`convert_report.py` can also fill it from Yahoo Finance or a Screener export (see the README).")
        c1, c2 = st.columns(2)
        c1.download_button("Download blank template", blank_template_bytes(), "blank_template.xlsx", XLSX)
        ex = c2.selectbox("…or a filled example", ["(choose a Nifty 50 company)"] + list(M["sc"]["ticker"]), label_visibility="collapsed")
        if ex != "(choose a Nifty 50 company)":
            c2.download_button(f"Download {ex} example", example_template_bytes(ex), f"{ex}_template.xlsx", XLSX)
    with st.container(key="finder"):
        files = st.file_uploader("Template file(s)", type=["xlsx"], accept_multiple_files=True, label_visibility="collapsed")
    if not files:
        ui.empty("Upload one or more filled templates to see the score, the checks on your numbers and what to investigate.")
        return
    scored = {}
    for f in files:
        try:
            fin, meta, checks, notes = T.load_template(f)
        except Exception as e:
            ui.callout(f"<b>{ui.esc(f.name)}:</b> {ui.esc(e)}", "bad")
            continue
        scored[f.name] = score_upload(fin, meta, checks, notes)
    if not scored:
        return
    if len(scored) > 1:
        rows = [{"File": n, "Company": v["r"]["company"], "FY": v["r"]["year"], "Score": v["r"]["ews"], "Status": STATUS_TXT.get(v["r"]["status"], v["r"]["scope"]),
                 "Checks to review": sum(c["level"] in ("error", "warn") for c in v["checks"])} for n, v in scored.items()]
        bdf = pd.DataFrame(rows).sort_values("Score", ascending=False, na_position="last")
        st.markdown("#### Batch summary")
        st.dataframe(bdf, hide_index=True, width="stretch", height=ui.table_height(len(bdf)),
                     column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})
        st.download_button("Download summary (CSV)", bdf.to_csv(index=False), "uploaded_company_scores.csv", "text/csv")
        pick = st.selectbox("Open a company", list(scored), format_func=lambda n: f"{scored[n]['r']['company']} ({n})")
    else:
        pick = next(iter(scored))
    v = scored[pick]
    r = v["r"]
    g = v["fin"].sort_values("year")
    hc = engine.ews_history(v["fin"]) if r["scope"] == "Scored" else pd.DataFrame(columns=["Year", "EWS"])
    render_company(r, v["prior"], g, hc, rule_pack(r, v["prior"]) if r["scope"] == "Scored" else None, f"u_{pick}", M["hist"], "Nifty 50 median",
                   checks=v["checks"], source_note="Numbers from your uploaded Excel sheet.")


# --------------------------------------------------------------------------- #
# Portfolio page
# --------------------------------------------------------------------------- #
def watch_manager():
    W = st.session_state.setdefault("watch", {})
    with st.container(key="finder"):
        txt = st.text_input("Add companies (tickers, comma separated)", placeholder="DMART, ZOMATO, PIDILITIND", key="watch_txt")
        c = st.columns([1, 1, 4])
        add = c[0].button("Add", type="primary", disabled=not txt.strip())
        if W and c[1].button("Clear all"):
            W.clear(); st.rerun()
    if add:
        bad = []
        bar = st.progress(0.0, text="Fetching ...")
        items = [x.strip() for x in txt.split(",") if x.strip()]
        for i, x in enumerate(items, 1):
            try:
                ex = fetch_company_cached(x)
                fin = T.to_engine_frame(ex["meta"], ex["data"])
                W[ex["meta"]["ticker"]] = dict(fin=fin, symbol=ex["symbol"])
            except Exception as e:
                bad.append(f"{x}: {e}")
            bar.progress(i / len(items), text=f"{i}/{len(items)}: {x}")
        bar.empty()
        for b in bad:
            ui.callout(ui.esc(b), "bad")
        st.session_state["watch_txt"] = ""
        if not bad:
            st.rerun()
    return W


def universe_view(which):
    if which == "My watchlist":
        W = watch_manager()
        if not W:
            ui.empty("Your watchlist is empty. Add tickers above, or use 'Add to my watchlist' on any company page.")
            return None, None
        keys = tuple(sorted(W))
        return watch_view(keys, [W[k]["fin"] for k in keys]), {k: W[k]["symbol"] for k in keys}
    return M, {t: t + ".NS" for t in M["sc"]["ticker"]}


def page_portfolio():
    ui.header("Portfolio early-warning", "Where to look first. Companies are ranked by early-warning score; open one for the full brief.")
    which = st.segmented_control("Universe", ["Nifty 50", "My watchlist"], default="Nifty 50", key="uni_pick", label_visibility="collapsed") or "Nifty 50"
    V, _ = universe_view(which)
    if V is None:
        return
    SC = V["sc"]
    k = SC["Status"].value_counts()
    n_out = int((V["df"]["Scope"] != "Scored").sum())
    ui.kpis([("◆ Investigate", int(k.get("Investigate", 0)), "open a credit review", "Investigate"),
             ("▲ Watchlist", int(k.get("Watchlist", 0)), "re-score next quarter", "Watchlist"),
             ("✓ Monitor", int(k.get("Monitor", 0)), "routine review", "Monitor"),
             ("Not scored", n_out, "banks, insurers, NBFCs, thin data", "neutral")])
    if not len(SC):
        ui.empty("No company in this list could be scored.")
        return

    st.markdown("### Priority queue")
    flt = st.segmented_control("Show", ["Needs attention", "All", "Investigate", "Watchlist", "Monitor"], default="Needs attention",
                               key=f"flt_{which}", label_visibility="collapsed") or "Needs attention"
    q = SC if flt == "All" else SC[SC["Status"].isin(["Investigate", "Watchlist"])] if flt == "Needs attention" else SC[SC["Status"] == flt]
    q = q.reset_index(drop=True)
    if not len(q):
        st.caption("Nothing in this view.")
    else:
        show = pd.DataFrame({"Company": q["Company"], "Sector": q["Sector"], "Score": q["EWS"], "Status": q["Status"].map(STATUS_TXT),
                             "vs last year": q["Δ EWS"], "Models": q["Conflict"].map({True: "split", False: "agree"}), "Main driver": q["Top drivers"].str.split(";").str[0]})
        ev = st.dataframe(show, hide_index=True, width="stretch", height=ui.table_height(len(show)), on_select="rerun",
                          selection_mode="single-row", key=f"queue_{which}_{flt}",
                          column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                                         "vs last year": st.column_config.NumberColumn(format="%+.1f"),
                                         "Main driver": st.column_config.TextColumn(width="large")})
        sel = ev.selection.rows
        if sel:
            row = q.iloc[sel[0]]
            label = next((lab for lab, tk in NIFTY_LABEL.items() if tk == row["ticker"]), row["ticker"])
            if st.button(f"Open {row['Company']} →", type="primary", on_click=go_open, args=(label,)):
                st.switch_page(PG_COMPANY)
        else:
            st.caption("Select a row to open that company's brief.")

    t1, t2, t3 = st.tabs(["Where the risk sits", "What stands out", "Movers and sectors"])
    with t1:
        d = SC.dropna(subset=["Distress pillar", "Earnings quality pillar"])
        fig = go.Figure()
        pos = ["top right", "bottom right", "top left", "bottom left", "top center", "bottom center"]
        for stt in ["Monitor", "Watchlist", "Investigate"]:
            s = d[d["Status"] == stt]
            lab = s["Company"].str.replace(r" (Ltd|Limited|Corporation of India|Industries|Corporation)\b.*", "", regex=True).str.slice(0, 16).where(s["Status"] != "Monitor", "")
            fig.add_trace(go.Scatter(x=s["Distress pillar"], y=s["Earnings quality pillar"], mode="markers+text", name=STATUS_TXT[stt], text=lab,
                                     textposition=[pos[i % len(pos)] for i in range(len(s))], textfont=dict(size=10), customdata=s[["Company", "EWS"]],
                                     marker=dict(size=12, color=COLOR[stt], symbol=SHAPE[stt], line=dict(width=1.5, color="white")),
                                     hovertemplate="%{customdata[0]}<br>score %{customdata[1]:.1f}<br>distress %{x:.0f} · quality %{y:.0f}<extra></extra>"))
        fig.update_xaxes(title="Distress pillar (7 models)", range=[-4, 106])
        fig.update_yaxes(title="Earnings-quality pillar (4 tests)", range=[-4, 106])
        fig.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.14))
        st.plotly_chart(fig, width="stretch", key=f"scatter_{which}")
        st.caption("Top-right means both pillars are adverse. Watchlist and Investigate names are labelled.")
    with t2:
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("#### Key findings")
            for f in engine.portfolio_findings(V["df"]):
                st.markdown(f"- {f}")
        with b:
            pev = ai_notes.build_portfolio_evidence(V["df"], "Nifty 50" if which == "Nifty 50" else "watchlist")
            pnote, pmeta = ai_notes.resolve_note("__portfolio__" if which == "Nifty 50" else "__watchlist__", pev, V["cache"])
            note_card(pnote, pmeta, pev, "Portfolio brief")
    with t3:
        a, b = st.columns(2, gap="large")
        mv = SC.dropna(subset=["Δ EWS"]).sort_values("Δ EWS", ascending=False)
        with a:
            st.markdown("#### Biggest moves since last year")
            if len(mv):
                st.markdown("**Deteriorating**")
                for _, r in mv.head(3).iterrows():
                    st.markdown(f"▲ {r['Company']}: {r['Prior-year EWS']:.1f} → {r['EWS']:.1f} ({r['Δ EWS']:+.1f})")
                st.markdown("**Improving**")
                for _, r in mv.tail(3).iloc[::-1].iterrows():
                    st.markdown(f"▼ {r['Company']}: {r['Prior-year EWS']:.1f} → {r['EWS']:.1f} ({r['Δ EWS']:+.1f})")
            else:
                st.caption("No prior-year scores to compare.")
        with b:
            st.markdown("#### Average score by sector")
            g = SC.groupby("Sector")["EWS"].agg(["mean", "count"]).query("count >= 2").sort_values("mean")
            if len(g):
                fig = go.Figure(go.Bar(y=g.index, x=g["mean"], orientation="h", marker_color=BLUE,
                                       text=[f"{m:.1f} (n={c})" for m, c in zip(g["mean"], g["count"])], textposition="outside"))
                fig.update_xaxes(range=[0, g["mean"].max() * 1.4])
                fig.update_layout(height=70 + 34 * len(g), margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, width="stretch", key=f"sector_{which}")
                st.caption("Sectors with two or more scored companies. Higher means more adverse signals.")
            else:
                st.caption("No sector has two or more scored companies.")


# --------------------------------------------------------------------------- #
# Market page
# --------------------------------------------------------------------------- #
READING = {"Market is pricing stress that the fundamentals do not show yet": "Market stressed, fundamentals fine",
           "Fundamentals look weak but the market is calm (possible complacency)": "Fundamentals weak, market calm",
           "Fundamentals and market agree: stress": "Both point to stress"}
MKT_COLOR = {"Calm": "#12a150", "Watch": "#f0a400", "Stress": "#dc3c3d"}


def page_market():
    ui.header("Market check", "Share prices as a second opinion on the fundamentals. Where the two disagree is the best place to start looking.")
    which = st.segmented_control("Universe", ["Nifty 50", "My watchlist"], default="Nifty 50", key="mkt_uni", label_visibility="collapsed") or "Nifty 50"
    V, syms = universe_view(which) if which == "Nifty 50" else (None, None)
    if which == "My watchlist":
        W = st.session_state.get("watch", {})
        if not W:
            ui.empty("Your watchlist is empty. Add companies on the Portfolio page.")
            return
        keys = tuple(sorted(W))
        V, syms = watch_view(keys, [W[k]["fin"] for k in keys]), {k: W[k]["symbol"] for k in keys}
    SC = V["sc"]
    sym_of = {t: syms[t] for t in SC["ticker"] if t in syms}
    key = tuple(sorted(sym_of.values()))
    with st.spinner("Downloading one year of prices from Yahoo Finance ..."):
        try:
            mm, when = market_data(key)
        except BaseException:
            ui.callout("Yahoo Finance returned no prices. It may be limiting this connection. Nothing was saved, so trying again is safe.", "bad")
            if st.button("Try again", type="primary"):
                market_data.clear(); st.rerun()
            return
    back = {s.replace(".NS", ""): t for t, s in sym_of.items()}
    mm = mm.assign(ticker=mm["ticker"].map(lambda s: back.get(s, s)))
    d = mm.merge(SC[["ticker", "Company", "Status", "EWS"]], on="ticker")
    if not len(d):
        ui.empty("No prices matched the companies in this list.")
        return
    d["Reading"] = [READING.get(engine.divergence(V["res"][t]["band"], m) or "", "") for t, m in zip(d["ticker"], d["Market stress"])]
    n = lambda txt: int((d["Reading"] == txt).sum())
    ui.kpis([("Companies priced", len(d), f"fetched {when}", "neutral"),
             ("Both point to stress", n("Both point to stress"), "fundamentals and market agree", "Investigate"),
             ("Market ahead", n("Market stressed, fundamentals fine"), "price stress, fundamentals fine", "Watchlist"),
             ("Market complacent?", n("Fundamentals weak, market calm"), "weak fundamentals, calm price", "Watchlist")])
    c = st.columns([5, 1])
    c[1].button("Refresh prices", on_click=market_data.clear, width="stretch")

    t1, t2, t3 = st.tabs(["Where they disagree", "Chart", "All companies"])
    with t1:
        for lab, title in [("Market stressed, fundamentals fine", "The market is worried, the statements are not (yet)"),
                           ("Fundamentals weak, market calm", "Weak fundamentals, but the market is calm"),
                           ("Both point to stress", "Both agree: stress")]:
            s = d[d["Reading"] == lab].sort_values("EWS", ascending=False)
            st.markdown(f"#### {title}")
            if len(s):
                ui.chips([(r["Company"], f"score {r['EWS']:.1f} · {r['Drawdown from 52w high'] * 100 + 0:.0f}% from 52-week high") for _, r in s.iterrows()])
            else:
                st.caption("None.")
    with t2:
        fig = go.Figure()
        for stress in ["Calm", "Watch", "Stress"]:
            s = d[d["Market stress"] == stress]
            lab = [r["Company"][:16] if r["Reading"] else "" for _, r in s.iterrows()]
            fig.add_trace(go.Scatter(x=s["EWS"], y=(s["Drawdown from 52w high"] * 100).round(1) + 0.0, mode="markers+text", name=f"Market: {stress}", text=lab,
                                     textposition="top center", textfont=dict(size=10), customdata=s[["Company", "Reading"]],
                                     marker=dict(size=11, color=MKT_COLOR[stress], line=dict(width=1.5, color="white")),
                                     hovertemplate="%{customdata[0]}<br>score %{x:.1f} · %{y:.0f}% from high<br>%{customdata[1]}<extra></extra>"))
        fig.add_vline(x=engine.BAND_RED, line_dash="dot", line_color="#98a2b3", annotation_text="Investigate →", annotation_position="top")
        fig.add_hline(y=-25, line_dash="dot", line_color="#98a2b3", annotation_text="market stress", annotation_position="bottom right")
        fig.update_xaxes(title="Early-warning score (higher = weaker fundamentals)", range=[-2, max(60, float(d["EWS"].max()) + 5)])
        fig.update_yaxes(title="Drawdown from 52-week high (%)", ticksuffix="%")
        fig.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.16))
        st.plotly_chart(fig, width="stretch", key=f"mkt_scatter_{which}")
        st.caption("Bottom-right (weak statements, big price fall) is where both views agree. Labelled points are the disagreements.")
    with t3:
        pct = lambda s: (s * 100).round(0) + 0.0         # + 0.0 turns -0.0 into 0.0
        show = pd.DataFrame({"Company": d["Company"], "Fundamentals": d["Status"].map(STATUS_TXT), "Score": d["EWS"].round(1),
                             "1y return": pct(d["1y return"]), "From 52w high": pct(d["Drawdown from 52w high"]),
                             "vs Nifty (pp)": pct(d["Return vs Nifty 50"]), "Market": d["Market stress"], "Reading": d["Reading"]}).sort_values("Score", ascending=False)
        st.dataframe(show, hide_index=True, width="stretch", height=ui.table_height(len(show)),
                     column_config={"Company": st.column_config.TextColumn(width="medium"),
                                    "Score": st.column_config.NumberColumn(format="%.1f"),
                                    "1y return": st.column_config.NumberColumn(format="%.0f%%"),
                                    "From 52w high": st.column_config.NumberColumn(format="%.0f%%"),
                                    "vs Nifty (pp)": st.column_config.NumberColumn(format="%+.0f"),
                                    "Reading": st.column_config.TextColumn(width="large")})
    st.caption("Market stress = down 25% or more from the 52-week high, or 20 points behind the Nifty 50 over one year. Prices are not part of the score.")


# --------------------------------------------------------------------------- #
# About page
# --------------------------------------------------------------------------- #
def refresh_controls():
    st.markdown(f"Current source: **{M['source']}**. A refresh downloads the latest annual statements (up to four years) for all 50 companies from Yahoo Finance "
                "and re-scores everything. It takes a few minutes. If too many companies fail, nothing is overwritten.")
    c = st.columns(2)
    if c[0].button("Refresh Nifty 50 from Yahoo Finance", type="primary"):
        bar = st.progress(0.0, text="Starting ...")
        try:
            _, info = yahoo_data.fetch_universe(M["uni"], M["sector_of"], progress=lambda i, n, t: bar.progress(i / n, text=f"{i}/{n}: {t}"))
            st.cache_resource.clear()
            st.success(f"Downloaded {info['n_ok']} of {info['n_total']} companies" + (f"; failed: {', '.join(f['ticker'] for f in info['failed'])}" if info["failed"] else "") + ". Reloading ...")
            st.rerun()
        except RuntimeError as e:
            bar.empty(); st.error(str(e))
        except Exception as e:
            bar.empty(); st.error(f"Could not reach Yahoo Finance: {e}")
    if yahoo_data.load_cache() and c[1].button("Go back to the bundled data"):
        yahoo_data.clear_cache(); st.cache_resource.clear(); st.rerun()
    st.caption("After a refresh, saved AI notes are marked out of date automatically (their evidence changed) and a rule-based summary is shown instead.")


def page_about():
    ui.header("About this tool", "How the score is built, how AI is used and checked, and what the data can and cannot tell you.")
    t1, t2, t3 = st.tabs(["Method", "AI and checks", "Data and limits"])
    SC = M["sc"]
    with t1:
        w = engine.PILLARS
        st.markdown(f"""
1. **Sixteen signals** from the latest complete fiscal year: seven distress models, four earnings-quality tests, five cash and leverage tests.
2. Each gets a **verdict** from its published cut-off: clear (0), watch or grey (0.5), flag or distress (1).
3. Verdicts average into **three pillars** (0–100). A pillar counts only if enough of its signals could be computed.
4. Pillars combine with weights **{', '.join(f'{k} {int(v * 100)}%' for k, v in w.items())}**, re-normalised over the pillars available.
5. **Monitor** below {engine.BAND_AMBER:.0f}, **Watchlist** from {engine.BAND_AMBER:.0f}, **Investigate** from {engine.BAND_RED:.0f}.
""")
        ex = SC.iloc[0]
        parts = " + ".join(f"{ex[c]:.1f} × {w[n]}" for c, n in [("Distress pillar", "Distress"), ("Earnings quality pillar", "Earnings quality"),
                                                                  ("Cash & leverage pillar", "Cash & leverage")] if pd.notna(ex[c]))
        ui.callout(f"<b>Worked example, {ui.esc(ex['Company'])}:</b> {parts} = <b>{ex['EWS']:.1f}</b> → {STATUS_TXT[ex['Status']]}")
        rows = [{"Signal": n, "Pillar": p, "Rule": r} for lst, p in [(engine.DISTRESS_MODELS, "Distress"), (engine.QUALITY_TESTS, "Earnings quality"),
                                                                      (engine.CASH_RULES, "Cash & leverage")] for n, r in lst]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=ui.table_height(len(rows)),
                     column_config={"Rule": st.column_config.TextColumn(width="large")})
        st.markdown("#### Judgement calls to disclose")
        st.markdown("""
- **Montier C-Score is stricter than usual.** The adapted six-test score reads 4 or more for 46% of the Nifty 50, so a Flag needs 5 or more and 4 is Watch. The cut-off was chosen after seeing that distribution.
- **Ohlson and Fulmer are India-adapted, not recalibrated.** Ohlson's size term uses log of assets in ₹ crore; the probability bands (10% and 50%) are analyst-set. Published Fulmer definitions differ between sources.
- **Altman Z″ is used without the 3.25 emerging-market constant**, so its cut-offs are 1.1 and 2.6.
- **Piotroski measures change, not level.** A strong, stable company can score low if margins or turnover did not improve.
- **Structural leverage looks like distress** (utilities, telecoms, airlines), which is why model conflict is shown and sector context is given to the notes.
- **Any other company** is scored with the same rules from up to four years of Yahoo Finance statements. Original Altman Z and Kaplan-Zingales need market prices and are not computed.
- **Not back-tested.** Treat the score as a screen for where to look, not a default predictor.
""")
    with t2:
        allv = [note_for(M, t)[1]["verification"] for t in SC["ticker"]]
        tot, ok = sum(v["n_checked"] for v in allv), sum(v["n_ok"] for v in allv)
        st.markdown(f"""
AI writes the analyst note; it never touches raw statements and never does arithmetic.
1. **Evidence.** The engine builds a small JSON per company: score, pillars, every signal, conflicts, trend breaks, outliers, confidence, sector context.
2. **Note.** The model may use only numbers in that evidence, must state the status exactly, never alleges fraud, and says what to check next.
3. **Verifier.** A script matches every figure in the note to the evidence and checks the status word. A failed note is retried once, then replaced by a rule-based summary.
4. **Display.** The badge shows how many figures matched. Notes are cached by an evidence hash, so a note for old data is flagged stale.
5. **Other companies.** Companies you look up get the rule-based summary, built from the same evidence with the same verifier.

**This build:** {sum(v['ok'] for v in allv)} of {len(allv)} Nifty 50 notes verified · {ok} of {tot} figures matched.
""")
        ui.callout("<b>What the verifier does not catch:</b> it confirms a figure exists in the evidence, not that it is attached to the right metric. "
                   "The shipped Nifty 50 notes were drafted by Claude in-session from the evidence, not by a live API call.", "warn")
        with st.expander("Instructions the model is given"):
            st.code(ai_notes.SYSTEM_PROMPT, language=None)
    with t3:
        st.markdown("#### Update the Nifty 50 data")
        refresh_controls()
        st.markdown("#### Sources")
        st.markdown(f"""
Yahoo Finance statements (via yfinance), FY{M['fin']['year'].min():.0f}–FY{M['max_year']}, converted to ₹ crore.
Nifty 50 universe: {len(M['df'])} companies; {len(SC)} scored; {int((M['df']['Scope'] == 'Out of scope (financial)').sum())} financial firms out of scope.
""")
        st.markdown("#### Which signals could be computed (Nifty 50)")
        cov = []
        for name, rule in engine.DISTRESS_MODELS + engine.QUALITY_TESTS + engine.CASH_RULES:
            n = int(sum(1 for t in SC["ticker"] if M["res"][t]["signals"].loc[M["res"][t]["signals"]["Signal"] == name, "Verdict"].notna().any()))
            cov.append({"Signal": name, "Pillar": engine.PILLAR_OF[name], "Computed for": n, "Of": len(SC)})
        st.dataframe(pd.DataFrame(cov), hide_index=True, width="stretch", height=ui.table_height(len(cov)),
                     column_config={"Computed for": st.column_config.ProgressColumn(min_value=0, max_value=len(SC), format="%d")})
        st.markdown("#### Known data issues")
        for t, m in engine.DATA_ISSUES.items():
            st.markdown(f"- **{t}.** {m}")
        for t in SC["ticker"]:
            nn = M["res"][t].get("data_note")
            if nn and t not in engine.DATA_ISSUES:
                st.markdown(f"- **{M['res'][t]['company']}.** {nn}")
        st.markdown("- **Universe file.** Confirm the company list against NSE's official Nifty 50 constituents for your as-of date.\n"
                    "- **Yahoo Finance coverage varies** by company and year; missing inputs are never imputed, so a model that needs them shows n/a.\n"
                    "- **Financial companies** (banks, insurers, NBFCs) are detected from Yahoo's sector and left unscored.")
        st.markdown("#### Out of scope")
        st.write(", ".join(M["df"][M["df"]["Scope"] == "Out of scope (financial)"]["Company"]))
        st.caption("Screening signals, not proof of fraud, insolvency or default, and not a credit rating. Educational decision-support prototype.")


# --------------------------------------------------------------------------- #
PG_COMPANY = st.Page(page_company, title="Company", icon="🔎", url_path="company", default=True)
PG_PORTFOLIO = st.Page(page_portfolio, title="Portfolio", icon="📋", url_path="portfolio")
PG_MARKET = st.Page(page_market, title="Market", icon="📈", url_path="market")
PG_ABOUT = st.Page(page_about, title="About", icon="ℹ️", url_path="about")
st.navigation([PG_COMPANY, PG_PORTFOLIO, PG_MARKET, PG_ABOUT], position="top").run()
