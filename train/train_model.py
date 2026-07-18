"""Train the AgroCast yield model on India's district-wise crop production data.

Data: Ministry of Agriculture APY statistics (data.gov.in), 1997–2022 —
State, District, Crop, Year, Season, Area (ha), Production (tonnes), Yield (t/ha).

Model: RandomForestRegressor predicting Yield from state, district, crop,
season and year. Temporal split (train ≤ 2017, test ≥ 2018) so the reported
accuracy reflects true forward prediction, not leakage.

Outputs into ../model/:
  forest.npz           — the trained forest exported to flat NumPy arrays, so
                         serving needs only numpy (no scikit-learn/scipy on the
                         serverless bundle → small + fast cold starts)
  meta.json            — category→code maps, crop lists per state/district, metrics
  history.json         — per (state|district|crop) yearly yields for charts
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "model"
OUT.mkdir(exist_ok=True)

TOP_CROPS = 25          # keep the UX focused on major crops
TEST_FROM_YEAR = 2018   # temporal holdout


def load() -> pd.DataFrame:
    df = pd.read_csv(HERE / "india_crop.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Production Units"] == "Tonnes"].copy()          # drop nuts/bales rows
    df["Season"] = df["Season"].str.strip()
    df["Crop"] = df["Crop"].str.strip()
    df["State"] = df["State"].str.strip()
    df["District"] = df["District"].str.strip().str.title()
    df["year"] = df["Year"].str.slice(0, 4).astype(int)
    df = df.dropna(subset=["Area", "Production", "Yield"])
    df = df[(df["Area"] > 0) & (df["Production"] >= 0)]
    # sane yield range (t/ha); sugarcane legitimately reaches ~100
    df = df[(df["Yield"] > 0) & (df["Yield"] < 120)]
    top = df["Crop"].value_counts().head(TOP_CROPS).index
    df = df[df["Crop"].isin(top)]
    return df


def main() -> None:
    df = load()
    print(f"rows after cleaning: {len(df):,}  crops: {df['Crop'].nunique()}  "
          f"states: {df['State'].nunique()}  years: {df['year'].min()}–{df['year'].max()}")

    cats = {}
    for col in ("State", "District", "Crop", "Season"):
        codes, uniques = pd.factorize(df[col], sort=True)
        df[col + "_code"] = codes
        cats[col.lower()] = {v: i for i, v in enumerate(uniques)}

    feats = ["State_code", "District_code", "Crop_code", "Season_code", "year"]
    X, y = df[feats].to_numpy(dtype=np.float32), df["Yield"].to_numpy(dtype=np.float32)

    train_m = df["year"] < TEST_FROM_YEAR
    X_tr, y_tr = X[train_m], y[train_m]
    X_te, y_te = X[~train_m.to_numpy()], y[~train_m.to_numpy()]
    print(f"train: {len(X_tr):,} (≤{TEST_FROM_YEAR-1})  test: {len(X_te):,} (≥{TEST_FROM_YEAR})")

    model = RandomForestRegressor(
        n_estimators=60, max_depth=16, min_samples_leaf=4,
        n_jobs=-1, random_state=42)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred)
    # relative MAE against mean yield of the test set
    print(f"holdout R²: {r2:.3f}   MAE: {mae:.3f} t/ha   mean actual: {y_te.mean():.2f} t/ha")

    importances = dict(zip(["state", "district", "crop", "season", "year"],
                           [round(float(v), 4) for v in model.feature_importances_]))
    print("feature importances:", importances)

    # ── Export the forest to flat NumPy arrays (no sklearn needed to serve) ──
    lefts, rights, feats, thr, vals, offsets = [], [], [], [], [], [0]
    for est in model.estimators_:
        t = est.tree_
        lefts.append(t.children_left.astype(np.int32))
        rights.append(t.children_right.astype(np.int32))
        feats.append(t.feature.astype(np.int16))               # -2 at leaves
        thr.append(t.threshold.astype(np.float32))
        vals.append(t.value.reshape(-1).astype(np.float32))     # regression leaf mean
        offsets.append(offsets[-1] + t.node_count)
    np.savez_compressed(
        OUT / "forest.npz",
        left=np.concatenate(lefts), right=np.concatenate(rights),
        feature=np.concatenate(feats), threshold=np.concatenate(thr),
        value=np.concatenate(vals), offsets=np.asarray(offsets, dtype=np.int64))
    size_mb = (OUT / "forest.npz").stat().st_size / 1e6
    print(f"forest.npz size: {size_mb:.1f} MB")

    # Verify the pure-NumPy forest reproduces sklearn's predictions exactly
    from importlib import import_module
    sys_path_added = str(OUT.parent)
    import sys as _sys
    if sys_path_added not in _sys.path:
        _sys.path.insert(0, sys_path_added)
    infer = import_module("infer")
    infer._forest.cache_clear()
    check = X_te[:500]
    np_pred = np.array([infer.predict_trees(row).mean() for row in check], dtype=np.float32)
    sk_pred = model.predict(check)
    max_diff = float(np.max(np.abs(np_pred - sk_pred)))
    print(f"pure-numpy vs sklearn max abs diff on 500 samples: {max_diff:.2e}")
    assert max_diff < 1e-3, "NumPy forest diverges from sklearn — export bug"

    # crops actually grown per state|district (for cascading dropdowns)
    combos = (df.groupby(["State", "District"])["Crop"]
                .apply(lambda s: sorted(s.unique())).to_dict())
    combos = {f"{k[0]}|{k[1]}": v for k, v in combos.items()}
    seasons_by_crop = (df.groupby("Crop")["Season"]
                         .apply(lambda s: sorted(s.unique())).to_dict())

    meta = {
        "cats": cats,
        "combos": combos,
        "seasons_by_crop": seasons_by_crop,
        "year_range": [int(df["year"].min()), int(df["year"].max())],
        "metrics": {
            "r2_holdout": round(float(r2), 3),
            "mae_t_ha": round(float(mae), 3),
            "test_mean_yield": round(float(y_te.mean()), 2),
            "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
            "test_from_year": TEST_FROM_YEAR,
            "importances": importances,
        },
        "source": "Ministry of Agriculture & Farmers Welfare APY statistics (data.gov.in), 1997–2022",
    }
    (OUT / "meta.json").write_text(json.dumps(meta))
    print(f"meta.json: {(OUT/'meta.json').stat().st_size/1e6:.1f} MB")

    hist = (df.groupby(["State", "District", "Crop", "year"])["Yield"]
              .mean().round(3).reset_index())
    hkey: dict[str, list] = {}
    for r in hist.itertuples(index=False):
        hkey.setdefault(f"{r.State}|{r.District}|{r.Crop}", []).append([int(r.year), float(r.Yield)])
    (OUT / "history.json").write_text(json.dumps(hkey))
    print(f"history.json: {(OUT/'history.json').stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
