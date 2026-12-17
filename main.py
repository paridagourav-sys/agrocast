"""AgroCast — crop yield forecasting on real Indian government data.

FastAPI backend serving a RandomForest model trained on the Ministry of
Agriculture's district-wise APY statistics (crop years 1997-98 to 2022-23, data.gov.in + data.desagri.gov.in).
See train/train_model.py for the training pipeline and honest evaluation
(temporal holdout: R² and MAE in model/meta.json).

Optional: OPENWEATHER_API_KEY adds a live weather strip for the district.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import infer

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
STATIC_DIR = BASE_DIR / "static"
OWM_KEY = os.getenv("OPENWEATHER_API_KEY", "")

app = FastAPI(title="AgroCast — Crop Yield Forecasting API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def _meta() -> dict:
    return json.loads((MODEL_DIR / "meta.json").read_text())


@lru_cache(maxsize=1)
def _history() -> dict:
    return json.loads((MODEL_DIR / "history.json").read_text())


class PredictRequest(BaseModel):
    state: str
    district: str
    crop: str
    season: str
    area_ha: float = 1.0
    year: int | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": (MODEL_DIR / "forest.npz").exists(),
            "weather_enabled": bool(OWM_KEY)}


@app.get("/api/meta")
def meta() -> dict:
    m = _meta()
    states = sorted({k.split("|")[0] for k in m["combos"]})
    districts: dict[str, list[str]] = {}
    for k in m["combos"]:
        s, d = k.split("|")
        districts.setdefault(s, []).append(d)
    return {
        "states": states,
        "districts": {s: sorted(d) for s, d in districts.items()},
        "crops_by_combo": m["combos"],
        "seasons_by_crop": m["seasons_by_crop"],
        "year_range": m["year_range"],
        "metrics": m["metrics"],
        "source": m["source"],
    }


async def _weather(place: str) -> dict | None:
    if not OWM_KEY:
        return None
    try:
        async with httpx.AsyncClient(timeout=6) as client:
            g = await client.get("https://api.openweathermap.org/geo/1.0/direct",
                                 params={"q": place, "limit": 1, "appid": OWM_KEY})
            if g.status_code != 200 or not g.json():
                return None
            d = g.json()[0]
            w = await client.get("https://api.openweathermap.org/data/2.5/weather",
                                 params={"lat": d["lat"], "lon": d["lon"],
                                         "appid": OWM_KEY, "units": "metric"})
            if w.status_code != 200:
                return None
            j = w.json()
            return {
                "temperature": round(j["main"]["temp"], 1),
                "humidity": j["main"]["humidity"],
                "rain_1h": float(j.get("rain", {}).get("1h", 0.0)),
                "description": j["weather"][0]["description"].capitalize(),
            }
    except Exception:
        return None


@app.post("/api/predict")
async def predict(req: PredictRequest) -> dict:
    m = _meta()
    cats = m["cats"]
    state, district = req.state.strip(), req.district.strip()
    crop, season = req.crop.strip(), req.season.strip()

    for value, table, label in ((state, "state", "state"), (district, "district", "district"),
                                (crop, "crop", "crop"), (season, "season", "season")):
        if value not in cats[table]:
            raise HTTPException(400, f"Unknown {label}: '{value}'")
    if req.area_ha <= 0 or req.area_ha > 1e6:
        raise HTTPException(400, "area_ha must be between 0 and 1,000,000")

    year = req.year or m["year_range"][1] + 1
    # v2 history features: last recorded yield and 3-year average for this
    # district+crop+season, only if recent enough (same rule as training)
    last_year, last_yield, avg3 = m["recent"].get(f"{state}|{district}|{crop}|{season}", [None, None, None])
    has_history = last_year is not None and 0 < year - last_year <= m["max_gap"]
    if not has_history:
        last_yield = avg3 = -1.0
    x = np.array([cats["state"][state], cats["district"][district],
                  cats["crop"][crop], cats["season"][season], year,
                  last_yield, avg3], dtype=np.float32)

    tree_preds = infer.predict_trees(x)
    yield_pred = float(tree_preds.mean())
    # per-tree spread as an honest uncertainty band
    lo, hi = float(np.percentile(tree_preds, 10)), float(np.percentile(tree_preds, 90))

    hist = _history().get(f"{state}|{district}|{crop}", [])
    recent = [y for yr, y in hist if yr >= m["year_range"][1] - 4]
    district_avg = round(float(np.mean(recent)), 3) if recent else None
    vs_avg = round((yield_pred / district_avg - 1) * 100, 1) if district_avg else None

    return {
        "state": state, "district": district, "crop": crop, "season": season,
        "year": year, "area_ha": req.area_ha,
        "yield_t_ha": round(yield_pred, 3),
        "yield_band": [round(lo, 3), round(hi, 3)],
        "production_t": round(yield_pred * req.area_ha, 1),
        "district_avg_5y": district_avg,
        "vs_district_avg_pct": vs_avg,
        "used_history": has_history,
        "last_yield": {"year": last_year, "t_ha": last_yield} if has_history else None,
        "crop_mae_t_ha": m["metrics"]["mae_by_crop"].get(crop),
        "history": hist,
        "weather": await _weather(f"{district}, IN"),
        "metrics": m["metrics"],
    }


@app.get("/")
def home() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "static/index.html not found")
    return FileResponse(index)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
