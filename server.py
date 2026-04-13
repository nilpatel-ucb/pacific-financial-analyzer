#!/usr/bin/env python3
"""
Pacific Financial Analyzer — Local Server
----------------------------------------
Financial calculations run 100% locally in Python (no AI needed).
Chat uses Ollama (optional) for AI narrative. Calculations are always exact.

Usage:
  python server.py
  Open: http://localhost:5000

"""

"""to run command: python3 -c 
import server, os
server.app.run(port=8080, host='0.0.0.0')
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import requests as req
import os, io, json

app = Flask(__name__, static_folder="static")
CORS(app)

OLLAMA_BASE  = os.environ.get("OLLAMA_URL",   "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL",  "llama3.2:3b")

# ─────────────────────────────────────────────
#  COLUMN DETECTION
# ─────────────────────────────────────────────
#for finding out what each of the columns represent in terms of data
#PROBLEM: may not be an excat finding with tehse words, also seach complexity if the tables are too long -> 
PATTERNS = {
    "revenue":             ["revenue","sales","net_sales","total_revenue","net_revenue","income","turnover","gross_sales","total_sales"],
    "cogs":                ["cogs","cost_of_goods_sold","cost_of_goods","cost_of_revenue","cost_of_sales","cost_goods","cog"],
    "gross_profit":        ["gross_profit","gross_income","gross_margin_amount","gross_margin_dollar"],
    "ebitda":              ["ebitda","operating_income","ebit","operating_profit","op_income"],
    "net_income":          ["net_income","net_profit","profit","earnings","net_earnings","net_loss","bottom_line","net_income_loss"],
    "total_assets":        ["total_assets","assets","total_asset","sum_of_assets"],
    "current_assets":      ["current_assets","current_asset","ca"],
    "current_liabilities": ["current_liabilities","current_liability","current_liab","cl"],
    "shareholders_equity": ["equity","shareholders_equity","stockholders_equity","total_equity","book_value","net_assets","owners_equity"],
    "total_debt":          ["total_debt","debt","long_term_debt","total_liabilities","liabilities","borrowings","notes_payable"],
    "operating_cash_flow": ["operating_cash_flow","cash_from_operations","operating_activities","cfo","net_cash_operating","cash_ops"],
    "capex":               ["capex","capital_expenditure","capital_expenditures","purchases_of_ppe","investing_activities","capx"],
    "cash_flow":           ["cash_flow","fcf","free_cash_flow","net_cash_flow","net_cashflow"],
    "period":              ["year","period","date","quarter","fiscal_year","fy","month"],
}

def detect_columns(df):
    #esentially relates each type of data to the "concept" the code knows so it knows what each of the numbers mean -> finds ground truth
    mapping = {}
    cols_norm = {c.lower().strip().replace(" ","_").replace("-","_").replace("/","_"): c for c in df.columns}
    for concept, pats in PATTERNS.items():
        for norm_col, orig_col in cols_norm.items():
            for pat in pats:
                if (pat == norm_col or norm_col.startswith(pat) or pat in norm_col) and concept not in mapping:
                    mapping[concept] = orig_col
    return mapping

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def get_num(df, col_map, key, agg="last"):
    col = col_map.get(key)
    if not col or col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        return None
    ops = {"last": s.iloc[-1], "first": s.iloc[0], "sum": s.sum(), "mean": s.mean()}
    return float(ops.get(agg, s.iloc[-1]))
#handles missing data case and packages data so the front end can extract data properly 
def mk(val, unit, formula, calculation, available=True, reason=None):
    if not available or val is None:
        return {"available": False, "reason": reason or "Insufficient data", "unit": unit, "formula": formula}
    return {"available": True, "value": round(float(val), 4), "unit": unit, "formula": formula, "calculation": calculation}

def calc_irr(cashflows):
    if len(cashflows) < 2:
        return None
    def npv(r, cfs):
        return sum(cf / (1+r)**t for t, cf in enumerate(cfs))
    def dnpv(r, cfs):
        return sum(-t*cf / (1+r)**(t+1) for t, cf in enumerate(cfs))
    rate = 0.1
    for _ in range(2000):
        f, d = npv(rate, cashflows), dnpv(rate, cashflows)
        if abs(d) < 1e-12: break
        r2 = rate - f/d
        if abs(r2 - rate) < 1e-9: return round(r2*100, 4)
        rate = max(-0.9999, r2)
    return None

def calc_npv(cashflows, rate=0.10):
    return sum(cf / (1+rate)**t for t, cf in enumerate(cashflows))

# ─────────────────────────────────────────────
#  CORE CALCULATION ENGINE
# ─────────────────────────────────────────────
def calculate_metrics(df):
    cm = detect_columns(df)
    multi = len(df) > 1

    agg = "last" if multi else "sum"
    rev    = get_num(df, cm, "revenue",             agg)
    cogs   = get_num(df, cm, "cogs",                agg)
    gp_raw = get_num(df, cm, "gross_profit",         agg)
    ebitda = get_num(df, cm, "ebitda",               agg)
    ni     = get_num(df, cm, "net_income",           agg)
    ta     = get_num(df, cm, "total_assets",         "last")
    ca     = get_num(df, cm, "current_assets",       "last")
    cl     = get_num(df, cm, "current_liabilities",  "last")
    eq     = get_num(df, cm, "shareholders_equity",  "last")
    debt   = get_num(df, cm, "total_debt",           "last")
    ocf    = get_num(df, cm, "operating_cash_flow",  agg)
    capex  = get_num(df, cm, "capex",                agg)

    #checks if gross profit column exits if not creates it 
    gp = gp_raw if gp_raw is not None else ((rev - cogs) if rev is not None and cogs is not None else None)

    out = {"profitability": {}, "financial_health": {}, "growth": {}}

    # ── PROFITABILITY ──────────────────────────
    if rev and gp is not None and rev != 0:
        v = gp / rev * 100
        out["profitability"]["gross_margin"] = mk(v, "%", "(Revenue − COGS) / Revenue × 100",
            f"({rev:,.0f} − {rev-gp:,.0f}) / {rev:,.0f} × 100 = {v:.2f}%")
    else:
        out["profitability"]["gross_margin"] = mk(None, "%", "(Revenue − COGS) / Revenue × 100", None, False,
            "Revenue or COGS column not found")
    #ni = net_income 
    #calculates net margin
    if rev and ni is not None and rev != 0:
        v = ni / rev * 100
        out["profitability"]["net_margin"] = mk(v, "%", "Net Income / Revenue × 100",
            f"{ni:,.0f} / {rev:,.0f} × 100 = {v:.2f}%")
    else:
        out["profitability"]["net_margin"] = mk(None, "%", "Net Income / Revenue × 100", None, False,
            "Net Income or Revenue not found")
    #EBITDA Margin
    if rev and ebitda is not None and rev != 0:
        v = ebitda / rev * 100
        out["profitability"]["ebitda_margin"] = mk(v, "%", "EBITDA / Revenue × 100",
            f"{ebitda:,.0f} / {rev:,.0f} × 100 = {v:.2f}%")
    else:
        out["profitability"]["ebitda_margin"] = mk(None, "%", "EBITDA / Revenue × 100", None, False,
            "EBITDA or Revenue not found")
    #ROE -> return on equity 
    if eq and ni is not None and eq != 0:
        v = ni / eq * 100
        out["profitability"]["roe"] = mk(v, "%", "Net Income / Shareholders Equity × 100",
            f"{ni:,.0f} / {eq:,.0f} × 100 = {v:.2f}%")
    else:
        out["profitability"]["roe"] = mk(None, "%", "Net Income / Shareholders Equity × 100", None, False,
            "Net Income or Shareholders Equity not found")
    #Return on Assets
    if ta and ni is not None and ta != 0:
        v = ni / ta * 100
        out["profitability"]["roa"] = mk(v, "%", "Net Income / Total Assets × 100",
            f"{ni:,.0f} / {ta:,.0f} × 100 = {v:.2f}%")
    else:
        out["profitability"]["roa"] = mk(None, "%", "Net Income / Total Assets × 100", None, False,
            "Net Income or Total Assets not found")

    # ── FINANCIAL HEALTH ───────────────────────

    #current Ratio
    if ca and cl and cl != 0:
        v = ca / cl
        out["financial_health"]["current_ratio"] = mk(v, "x", "Current Assets / Current Liabilities",
            f"{ca:,.0f} / {cl:,.0f} = {v:.2f}x")
    else:
        out["financial_health"]["current_ratio"] = mk(None, "x", "Current Assets / Current Liabilities", None, False,
            "Current Assets or Current Liabilities not found")

    #debth to equity
    if debt is not None and eq and eq != 0:
        v = debt / eq
        out["financial_health"]["debt_to_equity"] = mk(v, "x", "Total Debt / Shareholders Equity",
            f"{debt:,.0f} / {eq:,.0f} = {v:.2f}x")
    else:
        out["financial_health"]["debt_to_equity"] = mk(None, "x", "Total Debt / Shareholders Equity", None, False,
            "Total Debt or Shareholders Equity not found")

    #free cash flow
    if ocf is not None and capex is not None:
        fcf = ocf - abs(capex)
        out["financial_health"]["free_cash_flow"] = mk(fcf, "$", "Operating Cash Flow − Capex",
            f"{ocf:,.0f} − {abs(capex):,.0f} = {fcf:,.0f}")
    else:
        out["financial_health"]["free_cash_flow"] = mk(None, "$", "Operating Cash Flow − Capex", None, False,
            "Operating Cash Flow or Capex not found")

    # ── GROWTH ────────────────────────────────
    rev_col = cm.get("revenue")
    #yoy Revenue Growth
    if rev_col and len(df) >= 2:
        rs = pd.to_numeric(df[rev_col], errors="coerce").dropna()
        if len(rs) >= 2:
            cur, prv = float(rs.iloc[-1]), float(rs.iloc[-2])
            n = len(rs) - 1
            if prv != 0:
                yoy = (cur - prv) / prv * 100
                out["growth"]["yoy_revenue_growth"] = mk(yoy, "%", "(Current − Prior) / Prior × 100",
                    f"({cur:,.0f} − {prv:,.0f}) / {prv:,.0f} × 100 = {yoy:.2f}%")
            else:
                out["growth"]["yoy_revenue_growth"] = mk(None, "%", "(Current − Prior) / Prior × 100", None, False, "Prior period is zero")
            #CAGR
            if float(rs.iloc[0]) > 0:
                cagr = ((float(rs.iloc[-1]) / float(rs.iloc[0])) ** (1/n) - 1) * 100
                out["growth"]["cagr"] = mk(cagr, "%", "(Ending / Beginning)^(1/n) − 1",
                    f"({rs.iloc[-1]:,.0f} / {rs.iloc[0]:,.0f})^(1/{n}) − 1 = {cagr:.2f}%")
            else:
                out["growth"]["cagr"] = mk(None, "%", "(Ending / Beginning)^(1/n) − 1", None, False, "Starting value must be positive")
        else:
            out["growth"]["yoy_revenue_growth"] = mk(None, "%", "(Current − Prior) / Prior × 100", None, False, "Need ≥ 2 periods")
            out["growth"]["cagr"] = mk(None, "%", "(Ending / Beginning)^(1/n) − 1", None, False, "Need ≥ 2 periods")
    else:
        out["growth"]["yoy_revenue_growth"] = mk(None, "%", "(Current − Prior) / Prior × 100", None, False, "Need multiple periods of revenue")
        out["growth"]["cagr"] = mk(None, "%", "(Ending / Beginning)^(1/n) − 1", None, False, "Need multiple periods of revenue")

    cf_col = cm.get("cash_flow") or cm.get("operating_cash_flow")
    if cf_col and len(df) >= 2:
        cfs = pd.to_numeric(df[cf_col], errors="coerce").dropna().tolist()
        if len(cfs) >= 2:
            irr = calc_irr(cfs)
            if irr is not None:
                out["growth"]["irr"] = mk(irr, "%", "IRR of cash flow series",
                    f"IRR({[round(x) for x in cfs[:6]]}) = {irr:.2f}%")
            else:
                out["growth"]["irr"] = mk(None, "%", "IRR of cash flow series", None, False,
                    "No convergence — cash flows may not have a sign change")

            npv_val = calc_npv(cfs, 0.10)
            out["growth"]["npv"] = mk(npv_val, "$", "Σ CF/(1+r)^t  (r = 10%)",
                f"NPV({[round(x) for x in cfs[:5]]}) @ 10% = {npv_val:,.0f}")
        else:
            out["growth"]["irr"] = mk(None, "%", "IRR", None, False, "Need ≥ 2 cash flow periods")
            out["growth"]["npv"] = mk(None, "$", "NPV", None, False, "Need ≥ 2 cash flow periods")
    else:
        out["growth"]["irr"] = mk(None, "%", "IRR of cash flow series", None, False, "No cash flow column detected")
        out["growth"]["npv"] = mk(None, "$", "Σ CF/(1+r)^t at 10%", None, False, "No cash flow column detected")

    avail = sum(1 for s in out.values() for m in s.values() if m.get("available"))
    inv_map = {v: k.replace("_"," ").title() for k, v in cm.items()}

    return {
        "metrics": out,
        "column_mapping": inv_map,
        "available_count": avail,
        "rows": len(df),
        "columns": list(df.columns),
    }

# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/api/upload", methods=["POST"])
#reading the csv and excel files
def upload():
    try:
        f = request.files.get("file")
        if not f:
            return jsonify({"error": "No file"}), 400
        name = f.filename.lower()
        if name.endswith(".csv") or name.endswith(".txt"):
            df = pd.read_csv(f)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(f)
        else:
            return jsonify({"error": "Unsupported file type (use CSV or Excel)"}), 400
        df.columns = df.columns.str.strip()
        #a df is a dataframe w a table in memory 
        cm = detect_columns(df)
        preview = df.head(30).fillna("").astype(str).to_dict(orient="records")
        return jsonify({
            "rows": len(df), "columns": list(df.columns),
            "preview": preview, "detected": list(cm.keys()),
            "column_mapping": {v: k.replace("_"," ").title() for k, v in cm.items()}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        f = request.files.get("file")
        if not f:
            return jsonify({"error": "No file"}), 400
        name = f.filename.lower()
        if name.endswith(".csv") or name.endswith(".txt"):
            df = pd.read_csv(f)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(f)
        else:
            return jsonify({"error": "Unsupported file"}), 400
        df.columns = df.columns.str.strip()
        result = calculate_metrics(df)
        result["summary"] = generate_summary(result, f.filename)
        result["preview"] = df.head(30).fillna("").astype(str).to_dict(orient="records")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    messages  = data.get("messages", [])
    context   = data.get("context", "")
    try:
        ollama_msgs = [
            {"role": "system", "content": f"You are Pacific AI, a financial analysis assistant. Be concise and precise. Show calculations when relevant.\n\nContext:\n{context}"}
        ] + messages
        resp = req.post(f"{OLLAMA_BASE}/api/chat", json={
            "model": OLLAMA_MODEL, "messages": ollama_msgs,
            "stream": False, "options": {"num_predict": 600}
        }, timeout=90)
        if resp.status_code == 200:
            return jsonify({"reply": resp.json()["message"]["content"]})
        return jsonify({"reply": f"Ollama returned {resp.status_code}. Is it running?", "error": True})
    except req.exceptions.ConnectionError:
        return jsonify({"reply": "Cannot reach Ollama.\n\n1. Install: https://ollama.ai\n2. Pull model: ollama pull llama3.2:3b\n3. Start: ollama serve", "error": True})
    except Exception as e:
        return jsonify({"reply": f"Error: {e}", "error": True})

@app.route("/api/status")
def status():
    try:
        resp = req.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        models = [m["name"] for m in resp.json().get("models", [])]
        return jsonify({"ollama": True, "models": models, "active_model": OLLAMA_MODEL})
    except Exception:
        return jsonify({"ollama": False, "models": [], "active_model": OLLAMA_MODEL})

def generate_summary(result, filename):
    try:
        bits = [f"{k.replace('_',' ')}: {m['value']}{m['unit']}"
                for s in result["metrics"].values()
                for k, m in s.items() if m.get("available")]
        prompt = (f"In ONE concise sentence, summarize the financial health of '{filename}'. "
                  f"Key metrics: {', '.join(bits[:6])}. No preamble.")
        resp = req.post(f"{OLLAMA_BASE}/api/generate", json={
            "model": OLLAMA_MODEL, "prompt": prompt,
            "stream": False, "options": {"num_predict": 80}
        }, timeout=15)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
    except Exception:
        pass
    n = result.get("available_count", 0)
    r = result.get("rows", 0)
    return f"{r}-row dataset analyzed — {n} financial metrics calculated deterministically."



# ─────────────────────────────────────────────
#  NEWS + SUGGESTED PROMPTS
# ─────────────────────────────────────────────
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime

#where we pull the news from 
NEWS_FEEDS = [
    "https://news.google.com/rss/search?q=business+economy+finance&hl=en-US&gl=US&ceid=US:en",
    "https://news.google.com/rss/search?q=tariffs+trade+inflation&hl=en-US&gl=US&ceid=US:en",
    "https://news.google.com/rss/search?q=stock+market+interest+rates&hl=en-US&gl=US&ceid=US:en",
]

@app.route("/api/news-debug")
def news_debug():
    _news_cache["fetched_at"] = None
    _news_cache["headlines"] = []
    headlines = fetch_headlines()
    return jsonify({"count": len(headlines), "headlines": headlines})

_news_cache = {"headlines": [], "fetched_at": None}

def fetch_headlines():
    now = datetime.now()
    if _news_cache["fetched_at"] and (now - _news_cache["fetched_at"]).seconds < 1800:
        return _news_cache["headlines"]

    headlines = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    for url in NEWS_FEEDS:
        try:
            response = req.get(url, headers=headers, timeout=8)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            items = root.findall(".//item")
            for item in items[:10]:
                title = item.findtext("title")
                link  = item.findtext("link") or ""
                if title:
                    clean = title.split(" - ")[0].strip()
                    # Avoid duplicates
                    if clean and not any(h["title"] == clean for h in headlines):
                        headlines.append({"title": clean, "url": link})
            print(f"[news] Got {len(items)} items from {url}")
        except Exception as e:
            print(f"[news] Failed {url}: {e}")
            continue

    _news_cache["headlines"] = headlines[:25]
    _news_cache["fetched_at"] = now
    print(f"[news] Total headlines cached: {len(headlines)}")
    return _news_cache["headlines"]
#themes the code uses in order to be able to see what can effect the industry we are in, we can customize this per our 
# various clients

FINANCIAL_THEMES = [
    #each theme is split with major ideas that are related to each theme that may effect company financials
    # Tariffs / Trade
    ("tariff",          "tariffs are rising"),
    ("trade war",       "trade tensions are escalating"),
    ("trade",           "trade conditions are shifting"),
    ("import",          "import costs are changing"),
    ("export",          "export conditions are shifting"),
    ("sanction",        "sanctions are impacting markets"),
    ("customs",         "customs costs are rising"),

    # Inflation / Rates
    ("inflation",       "inflation remains elevated"),
    ("rate hike",       "interest rates are rising"),
    ("interest rate",   "interest rates are shifting"),
    ("federal reserve", "the Fed is signaling policy changes"),
    ("fed ",            "the Fed is signaling policy changes"),
    ("cpi",             "consumer prices are rising"),
    ("price",           "pricing pressures are building"),

    # Energy
    ("oil",             "oil prices are volatile"),
    ("energy",          "energy costs are rising"),
    ("gas price",       "fuel costs are rising"),
    ("opec",            "oil supply is being restricted"),

    # Macro risk
    ("recession",       "recession risks are growing"),
    ("slowdown",        "economic slowdown is a concern"),
    ("gdp",             "GDP growth is slowing"),
    ("unemployment",    "labor market conditions are shifting"),
    ("layoff",          "layoffs are increasing"),
    ("job cut",         "job cuts are rising"),

    # Markets
    ("stock market",    "markets are volatile"),
    ("market crash",    "markets are under pressure"),
    ("sell off",        "markets are selling off"),
    ("dollar",          "the dollar is strengthening"),
    ("debt",            "debt concerns are mounting"),
    ("deficit",         "deficit concerns are rising"),
    ("bank",            "banking sector conditions are shifting"),
    ("credit",          "credit conditions are tightening"),

    # Supply chain
    ("supply chain",    "supply chains are under pressure"),
    ("shortage",        "shortages are impacting supply"),
    ("shipping",        "shipping costs are rising"),
    ("port",            "port disruptions are occurring"),

    # Tax / Policy
    ("tax",             "tax policy is changing"),
    ("budget",          "budget pressures are building"),
    ("regulation",      "regulatory environment is shifting"),
    ("spending",        "government spending is changing"),

    # General business
    ("economy",         "economic conditions are uncertain"),
    ("economic",        "economic conditions are shifting"),
    ("business",        "business conditions are changing"),
    ("profit",          "corporate profits are under pressure"),
    ("earnings",        "earnings expectations are shifting"),
    ("revenue",         "revenue growth is uncertain"),
    ("cost",            "cost pressures are building"),
    ("growth",          "growth outlook is uncertain"),
]

def build_prompts(metrics, headlines):
    # headlines is now diciontary of {"title": ..., "url": ...}
    active_themes = []
    seen_descriptions = set()
    # Map theme description -> source article
    theme_sources = {}

    #checks to c if any of the headlines have match with a word from the predetermined "fianical themes"
    for item in headlines:
        title_lower = item["title"].lower()
        for keyword, description in FINANCIAL_THEMES:
            if keyword in title_lower and description not in seen_descriptions:
                active_themes.append(description)
                seen_descriptions.add(description)
                #captres both url and title if any of the themes are matched
                theme_sources[description] = {"title": item["title"], "url": item["url"]}
                if len(active_themes) >= 5:
                    break
        if len(active_themes) >= 5:
            break

    print(f"[prompts] Headlines scanned: {len(headlines)}")
    print(f"[prompts] Themes detected: {active_themes}")


    #extracts the available metrics (ex: gross_margin, net_margin, cagr)
    avail = {}
    if metrics:
        for section in metrics.values():
            for k, v in section.items():
                if isinstance(v, dict) and v.get("available"):
                    avail[k] = v

    # prompts now stored as {"text": ..., "source": ..., "url": ...}
    prompts = []

    def add(text, theme=None):
        source = theme_sources.get(theme, None) if theme else None
        prompts.append({
            "text": text,
            "source": source["title"] if source else None,
            "url":    source["url"]   if source else None,
        })

    # Try Ollama first
    if avail:
        metric_summary = ", ".join(
            f"{k.replace('_',' ')}: {v['value']}{v['unit']}"
            for k, v in list(avail.items())[:6]
        )
        news_ctx = (
            "Current macro themes: " + "; ".join(active_themes[:4])
            if active_themes else "No major macro news detected."
        )
        prompt = f"""You are a CFO advisor. Given these financial metrics: {metric_summary}
And this macro context: {news_ctx}

Generate exactly 5 sharp, specific questions a CFO should ask to stress-test and 
deepen understanding of this data. Reference specific numbers or macro events where relevant.

Return ONLY a JSON array of 5 strings, no other text:
["question 1", "question 2", "question 3", "question 4", "question 5"]"""

        try:
            resp = req.post(f"{OLLAMA_BASE}/api/generate", json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 400}
            }, timeout=20)
            if resp.status_code == 200:
                raw = resp.json().get("response", "").strip()
                start, end = raw.find("["), raw.rfind("]")
                if start != -1 and end != -1:
                    questions = json.loads(raw[start:end+1])
                    if isinstance(questions, list) and len(questions) >= 3:
                        # Pair each Ollama question with the most relevant news source
                        result = []
                        for i, q in enumerate(questions[:6]):
                            # Try to match question to a theme source
                            matched_source = None
                            matched_url = None
                            q_lower = q.lower()
                            for theme, src in theme_sources.items():
                                keyword = theme.split()[0]
                                if keyword in q_lower:
                                    matched_source = src["title"]
                                    matched_url = src["url"]
                                    break
                            result.append({
                                "text": q,
                                "source": matched_source,
                                "url": matched_url
                            })
                        # Normalize — ensure every item is an object with text/source/url
            normalized = []
            for item in result:
                if isinstance(item, str):
                    normalized.append({"text": item, "source": None, "url": None})
                elif isinstance(item, dict):
                    normalized.append({
                        "text":   item.get("text", str(item)),
                        "source": item.get("source", None),
                        "url":    item.get("url", None),
                    })
            return {"prompts": normalized, "news_themes": active_themes[:4], "headlines": [h["title"] for h in headlines[:5]]}
        except Exception:
            pass

    # if ollama can't generate questions these are templates to use for generated questions
    if "gross_margin" in avail:
        v = avail["gross_margin"]["value"]
        if v < 30:
            add(f"Gross margin is only {v:.1f}% — which cost categories are driving this below industry average?")
        else:
            add(f"With gross margin at {v:.1f}%, what would a 5% rise in COGS do to net profitability?")

    if "current_ratio" in avail:
        v = avail["current_ratio"]["value"]
        if v < 1.5:
            add(f"Current ratio of {v:.2f}x is tight — what's the plan if a major customer delays payment by 60 days?")
        else:
            add(f"Current ratio is {v:.2f}x — are we holding too much idle cash that could be deployed?")

    if "debt_to_equity" in avail:
        v = avail["debt_to_equity"]["value"]
        add(f"Debt-to-equity is {v:.2f}x — how does our debt structure hold up if interest rates rise another 100bps?")

    if "cagr" in avail:
        v = avail["cagr"]["value"]
        add(f"CAGR is {v:.1f}% — is this growth organic or driven by acquisitions and pricing power?")

    if "free_cash_flow" in avail:
        v = avail["free_cash_flow"]["value"]
        add(f"Free cash flow is {'positive' if v > 0 else 'negative'} — what are the top 3 uses of capital we should prioritize?")

    # News-triggered questions with source attribution
    for theme, description in [
        ("tariffs are rising",              "With tariffs rising, how exposed is our cost base to imported components?"),
        ("tax policy is changing",          "With tax policy shifting, have we modeled the impact on our effective tax rate and net margin?"),
        ("economic conditions are shifting","Given uncertain economic conditions, which revenue stream is most cyclical and what's our downside scenario?"),
        ("interest rates are shifting",     "Given rate movements, should we refinance any floating-rate debt before the next Fed decision?"),
        ("inflation remains elevated",      "With inflation still elevated, are our pricing contracts indexed or are we absorbing margin compression?"),
        ("oil prices are volatile",         "Oil volatility is in the news — what's our direct and indirect energy cost exposure as a % of COGS?"),
        ("recession risks are growing",     "With recession risk rising, do we have 12 months of runway at current burn, and what triggers our contingency plan?"),
        ("supply chains are under pressure","Supply chain stress is elevated — which key inputs are single-sourced and most at risk?"),
        ("business conditions are changing","With business conditions shifting, which of our assumptions in the annual plan are now most at risk?"),
    ]:
        if theme in active_themes and len(prompts) < 6:
            add(description, theme)

    # Universal fallbacks
    universal = [
        "Which single business unit is most responsible for our profitability, and what is its risk profile?",
        "If our top 3 customers each reduced orders by 20%, what happens to our break-even point?",
        "What is our working capital cycle, and where is cash getting stuck the longest?",
        "How does our margin profile compare to the closest public-company peers in our sector?",
        "What would we need to believe for our growth rate to be 2x current — is it realistic in 3 years?",
        "Are there any one-time items in these numbers that would change the picture if stripped out?",
    ]
    for q in universal:
        if len(prompts) < 6:
            add(q)

        normalized = []
    for item in prompts[:6]:
        if isinstance(item, str):
            normalized.append({"text": item, "source": None, "url": None})
        elif isinstance(item, dict):
            normalized.append({
                "text":   item.get("text", str(item)),
                "source": item.get("source", None),
                "url":    item.get("url", None),
            })
    return {"prompts": normalized, "news_themes": active_themes[:4], "headlines": [h["title"] for h in headlines[:5]]}


@app.route("/api/prompts", methods=["POST"])
def get_prompts():
    try:
        data = request.json or {}
        metrics = data.get("metrics")
        headlines = fetch_headlines()
        result = build_prompts(metrics, headlines)
        return jsonify(result)
    except Exception as e:
        return jsonify({"prompts": [], "news_themes": [], "error": str(e)})

if __name__ == "__main__":
    print("\n🌊  Pacific Financial Analyzer — Local")
    print("=" * 42)
    print("   → Open:    http://localhost:5000")
    print(f"   → Ollama:  {OLLAMA_BASE}  (for chat)")
    print(f"   → Model:   {OLLAMA_MODEL}")
    print("\n   Calculations: 100% local Python (no AI)")
    print("   Chat:         Ollama local model (optional)")
    print("=" * 42 + "\n")
    app.run(debug=False, port=5000, host="0.0.0.0")
