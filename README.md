# Spend It Right — AI Campaign Planning Co-Pilot
https://encodinglife-ca4xkik6ffryem7cz2ciym.streamlit.app/
An AI-powered influencer marketing co-pilot that converts plain-English campaign goals and budgets into data-backed creator allocations, 80% confidence interval view forecasts, and auditable spending plans.

## Key Features
* **Natural Language Planning:** Describe a campaign goal, target audience, and budget in plain English—no manual filters or forms required.
* **80% Confidence Interval Forecasting:** Predicts conservative (P10), expected (P50), and upside (P90) views per creator using quantile regression models.
* **Multi-Agent Architecture:** Combines a Trend Scout, Campaign Auditor (flagging inconsistent or risky creators), and Budget Allocator to balance reach and risk.
* **Interactive Analytics UI:** Built in Streamlit with side-by-side Plotly visualizations (Confidence Interval Bar Chart + Budget Split Donut Chart) and formatted spending tables.
* **Conversational Pushback & Auditing:** Supports follow-up questions (e.g., *"Why didn't you pick Creator_008?"* or *"Cut the budget to 6 lakh"*) with grounded, data-backed explanations powered by the Gemini API.

## Tech Stack
* **Frontend & UI:** Streamlit, Custom CSS, Plotly (`plotly.graph_objects`)
* **Machine Learning & Data:** Python, Pandas, NumPy, Scikit-Learn, Joblib
* **LLM Integration:** Google GenAI SDK (`google-genai`) with automatic retry handling

## Project Structure
* `app_.py` — Main Streamlit dashboard, chat interface, KPI cards, and Plotly charts
* `agents_.py` — Multi-agent logic for creator auditing, trend scouting, and budget optimization
* `train_influence_intel.py` — Temporal-split ML training pipeline for quantile view prediction
* `python prep_data.py` — Data preprocessing and feature engineering script
* `influencer_intel_models.joblib` — Serialized trained prediction models
* `master_creator_intel.csv` & `creators_pricing.csv` — Creator performance and simulated pricing datasets
* `requirements.txt` — Python dependencies

## Quick Start

1. **Clone the repository**
   ```bash
   git clone (https://github.com/sanu6182-crypto/encoding_life.git)
   cd encoding_life
   pip install -r requirements.txt
   # Windows (PowerShell)
$env:GEMINI_API_KEY="your_api_key_here"

# macOS / Linux
export GEMINI_API_KEY="your_api_key_here"
streamlit run app_.py
