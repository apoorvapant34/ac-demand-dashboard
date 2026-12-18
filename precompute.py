"""
Fits all models once on the bundled dataset (default settings) and saves the results,
so the deployed dashboard loads instantly instead of refitting on every start.

Run again only if you change the data or the models:   python precompute.py
"""
import json
from pathlib import Path

import pandas as pd

import forecasting as F

OUT = Path("data/precomputed")
DEFAULTS = {"test_weeks": 26, "horizon": 52, "include_sarima": True}


def main():
    s = F.load_series(pd.read_csv("data/ac_trends_history.csv"))
    res = F.run_pipeline(s, **DEFAULTS)
    OUT.mkdir(parents=True, exist_ok=True)
    res["test_preds"].to_csv(OUT / "test_preds.csv", index_label="date")
    res["forecast"].to_csv(OUT / "forecast.csv", index_label="date")
    res["comparison"].to_csv(OUT / "comparison.csv", index=False)
    meta = dict(DEFAULTS, arima_order=list(res["arima_order"]), n_obs=len(s),
                last_date=s.index[-1].strftime("%Y-%m-%d"), checksum=float(s.sum()))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved to", OUT)
    print(res["comparison"])


if __name__ == "__main__":
    main()
