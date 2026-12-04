"""Regenerate the AI analyst notes with the live Claude API (needs ANTHROPIC_API_KEY).

    pip install anthropic
    export ANTHROPIC_API_KEY=...
    python generate_ai_notes.py            # only notes that are missing or stale
    python generate_ai_notes.py --all      # regenerate everything
Then run:  python build_dashboard.py
Each note is verified against its evidence; failures fall back to the rule-based summary.
"""
import argparse
import pandas as pd
import ai_notes
import engine

ap = argparse.ArgumentParser()
ap.add_argument("--workbook", default="Nifty50_Master_Financial_Database.xlsx")
ap.add_argument("--universe", default="nifty50_universe.csv")
ap.add_argument("--all", action="store_true")
a = ap.parse_args()

fin = engine.load_master_workbook(a.workbook)[0]
uni = pd.read_csv(a.universe)
res = engine.apply_company_names(engine.score_all(fin), uni)
prior = engine.score_all(fin, as_of=int(fin["year"].max()) - 1)
pm = engine.prior_scores(res, prior)
df = engine.results_frame(res, prior)
cache = ai_notes.load_cache()

jobs = [(t, ai_notes.build_evidence(r, pm.get(t))) for t, r in res.items() if r["scope"] == "Scored"]
jobs.append(("__portfolio__", ai_notes.build_portfolio_evidence(df)))
for key, ev in jobs:
    _, meta = ai_notes.resolve_note(key, ev, cache)
    if not a.all and meta["source"] != "rule-based" and not meta.get("stale"):
        continue
    note, ver = ai_notes.generate_with_llm(ev)
    if note is None or not ver or not ver.get("ok"):
        print("REJECTED (kept previous/rule-based)", key, (ver or {}).get("problems")); continue
    cache[key] = ai_notes.make_entry(note, ev, "claude-api", ai_notes.DEFAULT_MODEL)
    print("ok", key, cache[key]["verification"]["ok"])
ai_notes.save_cache(cache)
