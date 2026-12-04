"""
ai_notes.py - evidence-grounded AI analyst notes with an automatic verifier.

Design principle: the language model never sees raw statements and never does
arithmetic. It receives a small EVIDENCE JSON computed by engine.py, writes a short
analyst note, and verify_note() then checks that every figure the note quotes exists
in the evidence. A note that fails verification is rejected, never shown as verified.

Three sources of notes, in order of preference:
  1. cached   - ai_notes_cache.json (drafted by Claude, verified, keyed by evidence hash)
  2. live     - generate_with_llm() when an Anthropic API key is configured
  3. fallback - template_note(): deterministic, labelled "rule-based, not AI"
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import engine

CACHE_FILE = Path(__file__).parent / "ai_notes_cache.json"
DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
STATUS_WORDS = ["Investigate", "Watchlist", "Monitor"]

SYSTEM_PROMPT = """You are an assistant to a credit analyst who monitors listed Indian non-financial companies.
You are given an EVIDENCE JSON produced by a deterministic scoring engine. Write a short analyst note.

Rules (a script will check them and reject any note that breaks them):
1. Use ONLY numbers that appear in the EVIDENCE JSON (including numbers inside its text fields). Quote them exactly as given. Do not calculate, round differently, or estimate new numbers.
2. State the company's status exactly once, using the exact word in "status". Do not use any other status word (Investigate / Watchlist / Monitor) in the headline or assessment.
3. Connect signals across pillars (distress, earnings quality, cash & leverage); do not just list them. If models conflict, say which disagree and why that matters.
4. These are screening signals, not proof of fraud or default. Never allege manipulation or predict default.
5. Be specific about what an analyst should check next (documents, notes to accounts, management questions).
6. If data_confidence is not High or data_note is not empty, say so briefly.
7. "sector_context" is structural background, not data: you may use it in words to explain why a leverage or liquidity flag may be structural, but it never changes the status.

Return ONLY a JSON object with keys:
  "headline": one sentence, max 25 words,
  "assessment": 2-4 sentences linking the evidence,
  "investigate": a list of 2-3 short, concrete checks,
  "action": one sentence recommended next step consistent with status."""

USER_TEMPLATE = "EVIDENCE:\n{evidence}\n\nWrite the note now."


# --------------------------------------------------------------------------- #
# Evidence
# --------------------------------------------------------------------------- #
def _r(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
        return None
    return round(float(v), nd)


def build_evidence(r: dict, prior_ews=None) -> dict:
    """Compact, rounded, JSON-safe evidence for one scored company."""
    sig = r["signals"]
    signals = []
    for _, s in sig[sig["Risk"].notna()].iterrows():
        signals.append({"name": s["Signal"], "pillar": s["Pillar"], "value": _r(s["Value"], 3),
                        "verdict": s["Verdict"], "note": s["Note"], "rule": s["Rule"]})
    m = r["metrics"]
    km = {
        "revenue_cr": _r(m.get("Revenue (₹ cr)"), 0),
        "ebit_margin_pct": _r(100 * m["EBIT margin"], 1) if pd.notna(m.get("EBIT margin")) else None,
        "net_income_cr": _r(m.get("Net income (₹ cr)"), 0),
        "cfo_cr": _r(m.get("CFO (₹ cr)"), 0),
        "debt_cr": _r(m.get("Debt (₹ cr)"), 0),
        "receivables_to_revenue_pct": _r(100 * m["Receivables / Revenue"], 1) if pd.notna(m.get("Receivables / Revenue")) else None,
    }
    c = r["conflict"]
    return {
        "company": r["company"], "ticker": r["ticker"], "sector": r["sector"], "fiscal_year": r["year"],
        "status": r["status"], "early_warning_score": _r(r["ews"], 1),
        "pillar_scores": {k: _r(v, 1) for k, v in r["pillars"].items()},
        "prior_year_score": _r(prior_ews, 1),
        "score_change": _r(r["ews"] - prior_ews, 1) if prior_ews is not None and pd.notna(prior_ews) else None,
        "model_conflict": {"conflict": c["conflict"], "n_models": c["n_models"], "n_distress": c["n_distress"],
                           "n_safe": c["n_safe"], "n_grey": c["n_grey"],
                           "models_saying_distress": c["distress_models"], "models_saying_safe": c["safe_models"]},
        "signals": signals,
        "trend_flags": [t["text"] for t in r["trend"]],
        "peer_outliers": [o["text"] for o in r["outliers"]],
        "key_metrics": km,
        "data_confidence": {"label": r["confidence"]["label"], "pct": _r(r["confidence"]["pct"], 0)},
        "data_note": r.get("data_note", ""),
        "sector_context": engine.SECTOR_CONTEXT.get(r["sector"], ""),
        "score_bands": {"watchlist_from": engine.BAND_AMBER, "investigate_from": engine.BAND_RED},
    }


def build_portfolio_evidence(df: pd.DataFrame, universe: str = "Nifty 50") -> dict:
    sc = df[df["Scope"] == "Scored"].copy()
    cnt = sc["Status"].value_counts()
    top = sc.head(5)
    sec = sc.groupby("Sector").agg(avg=("EWS", "mean"), n=("EWS", "size")).query("n >= 2").sort_values("avg", ascending=False)
    mv = sc.dropna(subset=["Δ EWS"])
    ev = {
        "universe": universe, "n_total": int(len(df)), "n_scored": int(len(sc)),
        "n_out_of_scope_financial": int((df["Scope"] == "Out of scope (financial)").sum()),
        "n_investigate": int(cnt.get("Investigate", 0)), "n_watchlist": int(cnt.get("Watchlist", 0)),
        "n_monitor": int(cnt.get("Monitor", 0)),
        "n_model_conflicts": int(sc["Conflict"].sum()),
        "median_score": _r(sc["EWS"].median(), 1),
        "top_five": [{"company": row["Company"], "score": _r(row["EWS"], 1), "status": row["Status"],
                      "conflict": bool(row["Conflict"]), "drivers": row["Top drivers"]}
                     for _, row in top.iterrows()],
        "highest_sector": ({"sector": sec.index[0], "avg_score": _r(sec.iloc[0]["avg"], 1), "n": int(sec.iloc[0]["n"])}
                           if len(sec) else None),
        "largest_deterioration": ({"company": mv.sort_values("Δ EWS", ascending=False).iloc[0]["Company"],
                                   "change": _r(mv.sort_values("Δ EWS", ascending=False).iloc[0]["Δ EWS"], 1)} if len(mv) else None),
        "largest_improvement": ({"company": mv.sort_values("Δ EWS").iloc[0]["Company"],
                                 "change": _r(mv.sort_values("Δ EWS").iloc[0]["Δ EWS"], 1)} if len(mv) else None),
        "n_low_confidence": int((sc["Confidence"] == "Low").sum()),
        "score_bands": {"watchlist_from": engine.BAND_AMBER, "investigate_from": engine.BAND_RED},
    }
    return ev


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"(?<![A-Za-z0-9_.])[-−–]?\d[\d,]*(?:\.\d+)?")


def _strip_noise(text: str) -> str:
    text = re.sub(r"\bFY\s?\d{2,4}\b", " ", text)                      # FY2026, FY26
    text = re.sub(r"\b(?:19|20)\d{2}\b(?!\.\d)", " ", text)            # bare years
    text = re.sub(r"\b\d+-(?:year|month|day|pillar)s?\b", " ", text)   # 3-year
    return text


def _numbers_in(text: str):
    out = []
    for m in _NUM.finditer(_strip_noise(str(text))):
        tok = m.group(0).replace(",", "").replace("−", "-").replace("–", "-")
        try:
            d = len(tok.split(".")[1]) if "." in tok else 0
            out.append((abs(float(tok)), d, m.group(0)))
        except ValueError:
            continue
    return out


def _evidence_numbers(obj) -> list:
    nums = []
    if isinstance(obj, dict):
        for v in obj.values():
            nums += _evidence_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums += _evidence_numbers(v)
    elif isinstance(obj, bool) or obj is None:
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        if np.isfinite(obj):
            nums.append(abs(float(obj)))
    elif isinstance(obj, str):
        nums += [n for n, _, _ in _numbers_in(obj)]
    return nums


def note_text(note: dict) -> str:
    parts = [note.get("headline", ""), note.get("assessment", ""), note.get("action", "")]
    inv = note.get("investigate", [])
    parts += inv if isinstance(inv, list) else [str(inv)]
    return " ".join(str(p) for p in parts)


def verify_note(note: dict, evidence: dict) -> dict:
    """Check every figure quoted in the note against the evidence (sign-insensitive,
    rounding-tolerant) and the status word. Returns a verification report."""
    allowed = np.array(sorted(set(_evidence_numbers(evidence))), dtype=float)
    checked, bad = 0, []
    for val, dec, raw in _numbers_in(note_text(note)):
        checked += 1
        tol = 0.5 * 10 ** (-dec) + 1e-9
        hit = False
        if len(allowed):
            hit = bool(np.any(np.abs(allowed - val) <= tol) or np.any(np.abs(allowed * 100 - val) <= tol)
                       or np.any(np.abs(allowed - val) <= 0.005 * np.maximum(np.abs(allowed), 1e-9)))
        if not hit:
            bad.append(raw)
    problems = []
    status = evidence.get("status")
    if status:
        body = " ".join([note.get("headline", ""), note.get("assessment", "")])
        if status not in body:
            problems.append(f"status '{status}' is not stated")
        for w in STATUS_WORDS:
            if w != status and re.search(rf"\b{w}\b", body):
                problems.append(f"contradictory status word '{w}'")
    ok = (not bad) and (not problems)
    return {"ok": ok, "n_checked": checked, "n_ok": checked - len(bad), "unverified": bad, "problems": problems}


# --------------------------------------------------------------------------- #
# Notes: fallback, live LLM, cache
# --------------------------------------------------------------------------- #
def _fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def template_note(ev: dict) -> dict:
    """Deterministic fallback. Not AI. Every figure is taken straight from the evidence."""
    st, ews = ev["status"], ev["early_warning_score"]
    p = ev.get("pillar_scores", {})
    c = ev.get("model_conflict") or {"conflict": False, "n_models": 0, "n_distress": 0, "n_safe": 0}
    adverse = [s for s in ev.get("signals", []) if s["verdict"] in ("Distress", "Flag", "Watch", "Grey")]
    adverse.sort(key=lambda s: 0 if s["verdict"] in ("Distress", "Flag") else 1)
    pil = ", ".join(f"{k} {_fmt(v, 1)}" for k, v in p.items() if v is not None)
    head = f"{ev['company']} is rated {st} with an early-warning score of {_fmt(ews, 1)}."
    ass = f"Pillar scores: {pil}."
    if c["conflict"]:
        ass += f" {c['n_distress']} of {c['n_models']} distress models say Distress while {c['n_safe']} say Safe, so the models disagree."
    elif c["n_models"]:
        ass += f" The {c['n_models']} distress models are broadly aligned."
    if ev.get("trend_flags"):
        ass += " Trend: " + "; ".join(ev["trend_flags"][:2]) + "."
    inv = []
    for s in adverse[:3]:
        v = "" if s["value"] is None else f" {s['value']}"
        inv.append(f"{s['name']}{v} is rated {s['verdict']}: review the inputs behind it")
    if not inv:
        inv = ["No adverse signals; confirm with the next quarterly result"]
    act = {"Investigate": "Open a credit review and ask management to explain the flagged signals.",
           "Watchlist": "Add to the watchlist and re-score after the next quarterly result.",
           "Monitor": "Continue routine monitoring."}.get(st, "Review.")
    return {"headline": head, "assessment": ass, "investigate": inv, "action": act}


def template_portfolio_note(ev: dict) -> dict:
    """Deterministic portfolio summary (not AI). Every figure comes straight from the evidence."""
    n, sc = ev["n_total"], ev["n_scored"]
    head = (f"{ev['n_investigate']} of {sc} scored {ev['universe']} companies are rated Investigate and "
            f"{ev['n_watchlist']} Watchlist; {ev['n_monitor']} are Monitor.")
    ass = f"The median early-warning score is {_fmt(ev['median_score'], 1)}."
    if ev.get("highest_sector"):
        h = ev["highest_sector"]
        ass += f" {h['sector']} has the highest average score ({_fmt(h['avg_score'], 1)}, n={h['n']})."
    if ev["n_model_conflicts"]:
        ass += f" The distress models disagree for {ev['n_model_conflicts']} companies."
    inv = [f"{t['company']} ({_fmt(t['score'], 1)}, {t['status']}): review its main drivers" for t in ev.get("top_five", [])[:3]]
    mv = ev.get("largest_deterioration")
    if mv and mv["change"] > 0:
        inv.append(f"{mv['company']} deteriorated most ({mv['change']:+.1f} points)")
    return {"headline": head, "assessment": ass, "investigate": inv or ["No companies to review"],
            "action": "Work down the queue from the top; re-score after the next quarterly results."}


def parse_json_note(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("model did not return JSON")
    note = json.loads(m.group(0))
    for k in ("headline", "assessment", "investigate", "action"):
        if k not in note:
            raise ValueError(f"missing key {k}")
    if isinstance(note["investigate"], str):
        note["investigate"] = [note["investigate"]]
    return note


def get_api_key():
    """Key from Streamlit secrets or environment; never from the repository."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def generate_with_llm(ev: dict, client=None, model: str = DEFAULT_MODEL, max_tries: int = 2):
    """Ask the model for a note, verify it, and retry once with the failures listed.
    Returns (note, verification). `client` can be injected for testing."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=get_api_key())
    user = USER_TEMPLATE.format(evidence=json.dumps(ev, indent=1, default=str))
    note, ver = None, None
    for _ in range(max_tries):
        msg = client.messages.create(model=model, max_tokens=800, system=SYSTEM_PROMPT,
                                     messages=[{"role": "user", "content": user}])
        text = "".join(getattr(b, "text", "") for b in msg.content)
        try:
            note = parse_json_note(text)
        except Exception as e:
            user += f"\n\nYour previous answer was not valid ({e}). Return only the JSON object."
            continue
        ver = verify_note(note, ev)
        if ver["ok"]:
            return note, ver
        user += ("\n\nYour previous answer used figures or status words not found in EVIDENCE: "
                 f"{ver['unverified'] + ver['problems']}. Rewrite using only values quoted exactly as given.")
    return note, ver


def load_cache(path: Path = CACHE_FILE) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(cache: dict, path: Path = CACHE_FILE):
    Path(path).write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


def make_entry(note: dict, ev: dict, source: str, model: str | None = None) -> dict:
    ver = verify_note(note, ev)
    return {"evidence_hash": engine.evidence_hash(ev), "source": source, "model": model,
            "generated_on": dt.date.today().isoformat(), "note": note, "verification": ver}


def _fallback(ev: dict) -> dict:
    return template_portfolio_note(ev) if "n_scored" in ev else template_note(ev)


def resolve_note(key: str, ev: dict, cache: dict):
    """Return (note, meta) for display. Cached entry is used only if its evidence hash still
    matches the current data AND it passes verification now; otherwise the rule-based fallback."""
    h = engine.evidence_hash(ev)
    ent = cache.get(key)
    if ent:
        ver = verify_note(ent["note"], ev)
        if ent.get("evidence_hash") == h and ver["ok"]:
            return ent["note"], {"source": ent.get("source", "cached"), "model": ent.get("model"),
                                 "generated_on": ent.get("generated_on"), "verification": ver, "stale": False}
        reason = "data changed since this note was written" if ent.get("evidence_hash") != h else "note failed re-verification"
        note = _fallback(ev)
        return note, {"source": "rule-based", "model": None, "generated_on": None,
                      "verification": verify_note(note, ev), "stale": True, "stale_reason": reason}
    note = _fallback(ev)
    return note, {"source": "rule-based", "model": None, "generated_on": None,
                  "verification": verify_note(note, ev), "stale": False}
