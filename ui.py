"""ui.py - look and feel: stylesheet and small HTML components (no data logic here)."""
from __future__ import annotations

import html

import streamlit as st

INK, MUTED, LINE, BLUE = "#14202b", "#667085", "#e6e9ee", "#257de0"
TONE = {  # status -> (text colour, soft background, glyph)
    "Investigate": ("#b42318", "#fdecea", "◆"),
    "Watchlist": ("#8a5a00", "#fff4d6", "▲"),
    "Monitor": ("#0b6b1d", "#e6f6e9", "✓"),
    "neutral": (INK, "#eef1f5", ""),
}

CSS = f"""
<style>
.block-container{{padding-top:2.2rem;padding-bottom:3rem;max-width:1180px}}
h1,h2,h3,h4{{letter-spacing:-.01em;color:{INK}}}
h1{{font-size:2rem!important;font-weight:700!important;padding-bottom:.2rem}}
h3{{font-size:1.15rem!important;font-weight:650!important;margin-top:.4rem}}
[data-testid="stCaptionContainer"]{{color:{MUTED}}}
.sub{{color:{MUTED};font-size:1.02rem;margin:-.2rem 0 1.4rem 0;max-width:46rem;line-height:1.5}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:.2rem 0 1.6rem 0}}
.kpi{{border:1px solid {LINE};border-radius:14px;padding:16px 18px;background:#fff}}
.kpi .l{{font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:{MUTED}}}
.kpi .v{{font-size:2.3rem;font-weight:700;line-height:1.15;margin-top:4px}}
.kpi .s{{font-size:.84rem;color:{MUTED};margin-top:2px}}
.pill{{display:inline-block;border-radius:999px;padding:3px 12px;font-size:.85rem;font-weight:650;white-space:nowrap}}
.hero{{display:flex;flex-wrap:wrap;gap:14px;align-items:stretch;margin:.4rem 0 1rem 0}}
.hero .id{{flex:3 1 280px;border:1px solid {LINE};border-radius:14px;padding:16px 20px;background:#fff}}
.hero .id .n{{font-size:1.5rem;font-weight:700;line-height:1.2}}
.hero .id .m{{color:{MUTED};font-size:.92rem;margin-top:4px}}
.hero .box{{flex:1 1 130px;border:1px solid {LINE};border-radius:14px;padding:14px 18px;background:#fff}}
.hero .box .l{{font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:{MUTED}}}
.hero .box .v{{font-size:1.9rem;font-weight:700;line-height:1.25}}
.hero .box .v.t{{font-size:1.5rem;padding-top:6px}}
.hero .box .v small{{font-size:.9rem;font-weight:500;color:{MUTED}}}
.callout{{border-left:4px solid {BLUE};background:#f2f7fe;border-radius:8px;padding:12px 16px;margin:.2rem 0 1rem 0;line-height:1.5}}
.callout.warn{{border-color:#f0a400;background:#fff8e6}}
.callout.bad{{border-color:#d92d20;background:#fef3f2}}
.callout.ok{{border-color:#12a150;background:#effaf3}}
.chips{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin:.2rem 0 1rem 0}}
.chip{{border:1px solid {LINE};border-radius:10px;padding:8px 12px;background:#fff;font-size:.9rem;line-height:1.35}}
.chip b{{display:block}}
.chip span{{color:{MUTED};font-size:.82rem}}
.empty{{border:1px dashed #c9d0da;border-radius:14px;padding:34px 24px;text-align:center;color:{MUTED};background:#fafbfc}}
div[data-testid="stTabs"] button{{font-size:.98rem;font-weight:600}}
div[data-testid="stVerticalBlockBorderWrapper"]{{border-radius:14px}}
.st-key-finder{{border:1px solid {LINE};border-radius:16px;padding:18px 20px 10px 20px;background:linear-gradient(180deg,#f4f8ff,#fff);margin-bottom:1.4rem}}
@media (max-width:760px){{.kpis{{grid-template-columns:repeat(2,1fr)}} h1{{font-size:1.6rem!important}}}}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def header(title: str, sub: str = ""):
    st.title(title)
    if sub:
        st.markdown(f'<div class="sub">{esc(sub)}</div>', unsafe_allow_html=True)


def pill(status: str | None, text: str | None = None) -> str:
    fg, bg, glyph = TONE.get(status or "neutral", TONE["neutral"])
    label = text or status or "Not scored"
    return f'<span class="pill" style="color:{fg};background:{bg}">{glyph} {esc(label)}</span>'.replace("  ", " ")


def kpis(items):
    """items: [(label, value, sub, status-for-colour or None)]"""
    out = []
    for lab, val, sub, tone in items:
        col = TONE[tone][0] if tone in TONE else INK
        out.append(f'<div class="kpi"><div class="l">{esc(lab)}</div><div class="v" style="color:{col}">{esc(val)}</div>'
                   f'<div class="s">{esc(sub)}</div></div>')
    st.markdown('<div class="kpis">' + "".join(out) + "</div>", unsafe_allow_html=True)


def hero(name, meta, score, status, confidence, delta_txt):
    sc = "—" if score is None else f"{score:.1f}"
    st.markdown(
        '<div class="hero">'
        f'<div class="id"><div class="n">{esc(name)}</div><div class="m">{esc(meta)}</div></div>'
        f'<div class="box"><div class="l">Early-warning score</div><div class="v">{sc}<small> /100</small></div>'
        f'<div class="s" style="color:{MUTED};font-size:.82rem">{esc(delta_txt)}</div></div>'
        f'<div class="box"><div class="l">Status</div><div class="v" style="padding-top:6px">{pill(status)}</div></div>'
        f'<div class="box"><div class="l">Data confidence</div><div class="v t">{esc(confidence)}</div></div>'
        "</div>", unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="callout {"" if kind == "info" else kind}">{text}</div>', unsafe_allow_html=True)


def chips(items):
    """items: [(title, subtitle)]"""
    st.markdown('<div class="chips">' + "".join(f'<div class="chip"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in items) + "</div>",
                unsafe_allow_html=True)


def empty(text: str):
    st.markdown(f'<div class="empty">{esc(text)}</div>', unsafe_allow_html=True)


def table_height(n_rows: int, row: int = 35, extra: int = 3) -> int:
    """Exact height so a dataframe shows every row with no inner scrollbar."""
    return row * (n_rows + 1) + extra
