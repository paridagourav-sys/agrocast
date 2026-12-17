# AgroCast — Crop Yield Forecasting on Real Government Data

Predict crop yields for any Indian district with a **genuinely trained ML model** — no simulated numbers. Select state → district → crop → season → area and get a forecast with an uncertainty band, the district's full yield history, live weather context, and an honest model card.

Built by **Gourav Parida**. Concept inspired by public agri-AI demos; unlike most of them, the model here is real.

## The model (the part that matters)

- **Data:** Ministry of Agriculture & Farmers Welfare district-wise APY statistics (data.gov.in), crop years 1997-98 to 2020-21 — 345K raw records, **253,484 after cleaning** (tonnes-only units, valid area/production, top 25 crops, 35 states).
- **Model (v2, Dec 2026):** scikit-learn RandomForestRegressor (60 trees, depth ≤ 16) predicting yield (t/ha) from state, district, crop, season, year, plus that district+crop+season's own history: last recorded yield and 3-year average (earlier years only, ignored if older than 3 years).
- **Honest evaluation — temporal holdout:** trained only on ≤ 2017 (226K records), evaluated on 2018+ (27K unseen records): **R² 0.935, MAE 0.98 t/ha** (test mean 5.32 t/ha); v1 without history was R² 0.917, MAE 1.09. No leakage of future data into training.
- **Benchmark:** on test rows with history (92%), "same as last year" scores MAE 0.912 vs the model's 0.935, so the model roughly matches the simple rule there, and adds value where history is missing plus an uncertainty band. Per-crop error is shown with every forecast.
- **Uncertainty:** the UI shows the 10th–90th percentile of individual tree predictions as an 80% band.
- **Feature importance (v2):** 3-year average yield 82% · crop 7% · last year's yield 6% · state 2% · year, district, season ~1% each — shown as a model card in the UI.

Retrain anytime: `python train/train_model.py` (needs `train/india_crop.csv`, pandas + scikit-learn).

## Stack

- FastAPI backend (`main.py`) serving the joblib model + precomputed metadata/history JSONs — no pandas at serve time
- Static single-page frontend (`static/index.html`): cascading dropdowns, SVG history chart, dark mode
- Optional OpenWeatherMap key for a live district weather strip
- Vercel Python serverless deploy (`api/index.py` + `vercel.json`)

## API

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | — | status, model_loaded, weather_enabled |
| `GET /api/meta` | — | states, districts, crops per district, seasons, model metrics |
| `POST /api/predict` | `{state, district, crop, season, area_ha}` | yield + band, production, district 5-yr benchmark, history, weather |

## Run locally

```bash
uv venv --python 3.11
uv pip install -r requirements.txt --python .venv/bin/python
cp .env.example .env   # optional weather key
.venv/bin/python -m uvicorn main:app --port 8011
```

## License

MIT. Data © Government of India (data.gov.in open data licence).
