# 🌊 Pacific Financial Analyzer — Local Setup

Financial calculations run **100% locally in Python** — no internet or AI required.
Chat uses **Ollama** (optional) for AI narrative via a small local model.

---

## Quick Start (2 steps)

### Step 1 — Install & run the server

```bash
# Install Python dependencies
pip install -r requirements.txt

# Start the server
python server.py
```

Then open **http://localhost:5000** in your browser.

---

### Step 2 — Set up local AI chat (optional)

Chat uses [Ollama](https://ollama.ai) — a free tool for running AI models locally.

**Mac / Linux:**
```bash
# 1. Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# 2. Pull a small model (pick one):
ollama pull llama3.2:3b       # 2.0 GB  — best all-around
ollama pull phi3.5             # 2.2 GB  — fast, good reasoning
ollama pull qwen2.5:3b        # 1.9 GB  — very capable

# 3. Start Ollama (usually auto-starts after install)
ollama serve
```

**Windows:**
1. Download the installer from https://ollama.ai
2. Run it — Ollama starts automatically
3. Open PowerShell and run: `ollama pull llama3.2:3b`

> **Note:** Financial calculations work without Ollama. You only need it for the AI chat tab.

---

## How it works

| Feature | Powered by | Needs internet? |
|---------|-----------|-----------------|
| File upload & parsing | Python (pandas) | No |
| Financial calculations | Python (deterministic math) | No |
| AI chat | Ollama local model | No |
| AI summary | Ollama (optional) | No |

**Calculations are exact** — Python does real arithmetic, not AI estimation.

---

## Supported file types

- `.csv` — comma-separated values
- `.xlsx` / `.xls` — Excel workbooks (first sheet used)
- `.txt` — tab or comma delimited text

## Column naming tips

For best automatic detection, name your columns close to these:

| Concept | Recognized column names |
|---------|------------------------|
| Revenue | Revenue, Sales, Net Sales, Total Revenue |
| Cost of Goods | COGS, Cost of Goods Sold, Cost of Revenue |
| Net Income | Net Income, Net Profit, Earnings |
| Total Assets | Total Assets, Assets |
| Current Assets | Current Assets |
| Current Liabilities | Current Liabilities |
| Shareholders Equity | Equity, Shareholders Equity, Total Equity |
| Total Debt | Total Debt, Debt, Long Term Debt |
| Operating Cash Flow | Operating Cash Flow, CFO, Cash from Operations |
| Capex | Capex, Capital Expenditure |
| EBITDA | EBITDA, Operating Income, EBIT |

---

## Changing the model

Set the `OLLAMA_MODEL` environment variable to use a different model:

```bash
OLLAMA_MODEL=phi3.5 python server.py
```

Or edit `server.py` line:
```python
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
```

---

## Troubleshooting

**"No module named flask"** → Run `pip install -r requirements.txt`

**"Cannot reach Ollama"** → Run `ollama serve` in a separate terminal

**No metrics calculated** → Check column names match the table above; rename if needed

**Excel file not working** → Make sure `openpyxl` is installed: `pip install openpyxl`
