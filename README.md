# Sankranthi Sentiment Analysis

Collects web-search evidence with Tavily and generates a structured Sankranthi
sentiment report with Gemini.

## Setup on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY` and `TAVILY_API_KEY`. Keep `.env` private;
it is excluded from Git. Then run:

```powershell
python .\1.py
```

The generated report is written to `sankranthi_sentiment_report.json`. Include
this file in your submission when a generated report is required.
