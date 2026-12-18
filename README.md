# AC Demand Intelligence Dashboard

Interactive GUI for the **AC search-demand forecasting + Make.com AI Agent** project.
It reruns the same models as `AC_Demand_Forecasting.ipynb` (same split, metrics, prediction interval,
trigger rule and webhook payload), so every number matches what Colab sends to Make.com.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (6 tabs) |
| `forecasting.py` | Forecasting engine: models, metrics, trigger rule, payload builder |
| `data/ac_trends_history.csv` | The 261-week Google Trends series (India, "AC", Dec 2021 – Dec 2026) used in Colab |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Theme |
| `.streamlit/secrets.toml.example` | Template for the webhook URL and the agent-log link |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first load fits all models, which takes about 20 seconds. After that, results are cached.

## Run from Google Colab

```python
!pip -q install streamlit statsmodels plotly pytrends
!streamlit run app.py &>/content/log.txt &
from google.colab.output import serve_kernel_port_as_window
serve_kernel_port_as_window(8501)
```

## Deploy (free, shareable link)

1. Push this folder to a GitHub repository.
2. Go to share.streamlit.io, choose **New app**, select the repo, and set the main file to `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   MAKE_WEBHOOK_URL = "https://hook.eu1.make.com/…"
   AGENT_LOG_CSV_URL = "https://docs.google.com/spreadsheets/d/e/…/pub?output=csv"
   ```
4. Deploy. You get a public URL to put in the report.

Keep the webhook URL in Secrets, not in the code. Anyone who has the URL can trigger your scenario.

## Tabs

1. **Overview**: KPI cards, five years of history with a 13-week rolling mean and the forecast, descriptive statistics, raw data download.
2. **Trend & Seasonality**: year-over-year overlay, monthly averages, additive decomposition (period 52), ADF test, ACF.
3. **Model Comparison**: MAE/RMSE/MAPE table and chart on the hold-out weeks, back-test plot, residual analysis of the champion, comparison with the seasonal-naive baseline.
4. **Forecast**: 52-week forecast with a 95% band (±1.96 × test RMSE), other models overlaid, quarterly averages, peaks, CSV download.
5. **Trigger Monitor**: gauge of the 4-week change against the SURGE/DECLINE thresholds, plus a forward calendar showing when the rule is projected to fire.
6. **AI Agent & Webhook**: the live payload JSON, a human-approval checkbox, a **Send to Make.com** button, routing tests, the agent's reply, and a log of agent outputs from Google Sheets.

## Showing the AI Agent's output in the dashboard

Pick one or both:

- **Webhook response.** In Make.com, add **Webhooks → Webhook response** as the last module on each router path.
  Set the status to 200 and the body to `{"recommendation": "<map the AI Agent output here>"}`.
  The dashboard then shows the agent's text right after you press **Send**.
- **Google Sheet log.** If the scenario writes each run to a Google Sheet (date, trigger_flag, pct_change,
  recommendation, approval status), publish that sheet as CSV (File → Share → Publish to web → CSV).
  Then paste the link into the dashboard or into Secrets.
