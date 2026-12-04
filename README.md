# Nifty 50 Credit Early-Warning (Streamlit)

Decision support for a credit analyst: **Monitor / Watchlist / Investigate** for listed Indian companies.

    pip install -r requirements.txt      # app only (requirements-dev.txt adds tests and the PDF/AI tools)
    streamlit run app.py

## Pages (top menu)
- **Company**: the front door. Pick a Nifty 50 name or type ANY NSE/BSE ticker (`RELIANCE`, `DMART`, BSE-only `500325.BO`); statements are fetched live from Yahoo Finance, checked and scored. Or switch to **Excel sheet** and upload the standard template.
- **Portfolio**: the Nifty 50 priority queue, or **My watchlist** of any tickers you add.
- **Market**: share prices vs fundamentals; shows where the two disagree.
- **About**: method, how AI is used and checked, data and limits, Nifty 50 refresh.
`Nifty50_Early_Warning_Dashboard.html` is a static snapshot of the Nifty 50 view.

## Excel route (optional)
    python convert_report.py blank                                   # empty template to type into
    python convert_report.py yf ABC --sector FMCG                    # Yahoo Finance, latest 4 years
    python convert_report.py screener export.xlsx --ticker ABC       # Screener.in export
    python convert_report.py master MAXHEALTH                        # example from the bundled workbook
Open the .xlsx, check it against the report, upload it on *Company > Excel sheet*.
- Up to **4 fiscal years** (what Yahoo Finance serves). Beneish, Piotroski and the trend flags need two consecutive years.
- The upload checks the file first (balance sheet balances, units consistent, EBIT reconciles, ...) and shows errors before the score.
- Banks, insurers and NBFCs are accepted but not scored (Yahoo's sector is used to detect them).
- A command-line PDF reader (`convert_report.py pdf`, needs `requirements-dev.txt` and an Anthropic key) still exists but is not part of the app.

## Yahoo Finance inside the app
Unofficial and free: 4 annual statements, some gaps, may rate-limit. A failed fetch is never cached; the app says so in plain words. Eyeball a company's numbers before relying on them.

## Put it online (no terminal for viewers): Streamlit Community Cloud
1. Create a GitHub repo and upload every file of this folder.
2. share.streamlit.io > sign in with GitHub > New app > pick the repo, main file `app.py`, Python 3.12 > Deploy.
3. You get a permanent `https://<name>.streamlit.app` link anyone can open. Edit a file on GitHub and it redeploys.
4. the app needs no API key at all.

## Refresh / AI notes
    python generate_ai_notes.py      # live Claude notes for the Nifty 50 (verified; cached by evidence hash)
    python build_dashboard.py        # rebuild the static HTML snapshot
    python tests/test_engine.py ; python tests/test_converter.py

## Disclose in the report
- Shipped Nifty 50 notes were drafted by Claude in-session from the evidence (source "claude-drafted"), then machine-verified.
- The verifier checks that quoted figures exist in the evidence, not that each is attached to the right metric.
- Montier C threshold (Flag >=5) chosen after seeing the distribution; Ohlson bands analyst-set; Fulmer is a variant.
- INFY statements are in USD (size-dependent signals excluded); Nestle scored on FY2025.
- Universe CSV lists Hero MotoCorp and Wipro because the workbook holds them: confirm against NSE's list.
- Screener exports lack current assets/liabilities: the converter leaves them blank (Altman and current ratio become N/A until filled).
- The Yahoo fetch was tested against a stand-in built from the bundled workbook; it works live on the deployed app, but check each company's numbers by eye.
- Not back-tested; screening signals, not proof of distress or fraud.
