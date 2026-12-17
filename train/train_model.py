"""Train the AgroCast yield model on India's district-wise crop production data.

Data: Ministry of Agriculture APY statistics — india_crop.csv (data.gov.in, crop years
1997-98 to 2020-21) plus india_crop_2020_23.csv (data.desagri.gov.in APY reports, 2020-21 to
2022-23; the old file held only 236 rows for 2020-21; Manipur not served by the portal) — State, District, Crop, Year, Season, Area (ha),
Production (tonnes), Yield (t/ha).

Model: RandomForestRegressor predicting Yield from state, district, crop,
season, year and (v2) that district+crop+season's own recent history:
last year's yield and its 3-year average. Temporal split (train ≤ 2020, test 2021-22 and 2022-23) so the reported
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
TEST_FROM_YEAR = 2021   # temporal holdout: the two newest crop years


# District/state renames, so one place keeps one name across years (old name -> current name)
RENAMES = {
    ("Karnataka", "Bagalkote"): "Bagalkot", ("Karnataka", "Belagavi"): "Belgaum",
    ("Karnataka", "Ballari"): "Bellary", ("Karnataka", "Vijayapura"): "Bijapur",
    ("Karnataka", "Chamarajanagara"): "Chamarajanagar", ("Karnataka", "Chikkaballapura"): "Chikballapur",
    ("Karnataka", "Chikkamagaluru"): "Chikmagalur", ("Karnataka", "Dakshina Kannada"): "Dakshin Kannad",
    ("Karnataka", "Kalaburagi"): "Gulbarga", ("Karnataka", "Mysuru"): "Mysore",
    ("Karnataka", "Shivamogga"): "Shimoga", ("Karnataka", "Tumakuru"): "Tumkur",
    ("Karnataka", "Uttara Kannada"): "Uttar Kannad", ("Karnataka", "Yadagiri"): "Yadgir",
    ("Maharashtra", "Ahmednagar"): "Ahilyanagar", ("Maharashtra", "Aurangabad"): "Chhatrapati Sambhajinagar",
    ("Maharashtra", "Osmanabad"): "Dharashiv",
    ("Tamil Nadu", "Tenkasi"): "Thenkasi", ("Tamil Nadu", "Tuticorin"): "Thoothukudi",
    ("Punjab", "Shahid Bhagat Singh Nagar"): "Nawanshahr", ("Punjab", "S"): "S.A.S Nagar",
    ("Telangana", "Hanumakonda"): "Warangal Urban", ("Telangana", "Medchal Malkajgiri"): "Medchal",
    ("Sikkim", "East District"): "Gangtok", ("Sikkim", "North District"): "Mangan",
    ("Sikkim", "South District"): "Namchi", ("Sikkim", "West District"): "Geyzing",
}
STATE_RENAMES = {"Laddakh": "Ladakh"}
MERGED_UT = "The Dadra & Nagar Haveli and Daman and Diu"   # portal's post-2020 name, split back


def load() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(HERE / "india_crop.csv"),
                    pd.read_csv(HERE / "india_crop_2020_23.csv")], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Production Units"] == "Tonnes"].copy()          # drop nuts/bales rows
    df["Season"] = df["Season"].str.strip()
    df["Crop"] = df["Crop"].str.strip()
    df["State"] = df["State"].str.strip()
    df["District"] = df["District"].str.strip().str.title()
    df["State"] = df["State"].replace(STATE_RENAMES)
    ut = df["State"] == MERGED_UT
    df.loc[ut, "State"] = np.where(df.loc[ut, "District"] == "Dadra And Nagar Haveli",
                                   "Dadra and Nagar Haveli", "Daman and Diu")
    df = df[~((df["State"] == "Telangana") & df["District"].isin(
        ["Dadra And Nagar Haveli", "Daman", "Diu", "The Dadra And Nagar Haveli And Daman And Diu"]))]
    df["District"] = [RENAMES.get((s, d), d) for s, d in zip(df["State"], df["District"])]
    df["year"] = df["Year"].str.slice(0, 4).astype(int)
    df = df.drop_duplicates(["State", "District", "Crop", "Season", "year"], keep="last")  # portal wins
    df = df.dropna(subset=["Area", "Production", "Yield"])
    df = df[(df["Area"] > 0) & (df["Production"] >= 0)]
    # sane yield range (t/ha); sugarcane legitimately reaches ~100
    df = df[(df["Yield"] > 0) & (df["Yield"] < 120)]
    top = df["Crop"].value_counts().head(TOP_CROPS).index
    df = df[df["Crop"].isin(top)]
    return df


KEY = ["State", "District", "Crop", "Season"]
MAX_GAP = 3             # history older than this many years counts as unknown
MISSING = -1.0          # what the model sees when there is no history


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """v2: add each district+crop+season's own past yields as features.

    last_yield = yield in the most recent earlier year on record
    avg3       = average of the last 3 earlier years on record
    Only EARLIER years are used, so no row ever sees its own answer.
    """
    df = df.sort_values(KEY + ["year"]).copy()
    grp = df.groupby(KEY)["Yield"]
    df["last_yield"] = grp.shift(1)
    df["avg3"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    gap = df["year"] - df.groupby(KEY)["year"].shift(1)
    df.loc[gap > MAX_GAP, ["last_yield", "avg3"]] = np.nan
    return df


def main() -> None:
    df = add_history(load())
    print(f"rows after cleaning: {len(df):,}  crops: {df['Crop'].nunique()}  "
          f"states: {df['State'].nunique()}  years: {df['year'].min()}–{df['year'].max()}")

    cats = {}
    for col in ("State", "District", "Crop", "Season"):
        codes, uniques = pd.factorize(df[col], sort=True)
        df[col + "_code"] = codes
        cats[col.lower()] = {v: i for i, v in enumerate(uniques)}

    feats = ["State_code", "District_code", "Crop_code", "Season_code", "year", "last_yield", "avg3"]
    X = df[feats].fillna(MISSING).to_numpy(dtype=np.float32)
    y = df["Yield"].to_numpy(dtype=np.float32)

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

    # Honest benchmark: "same as last year" on test rows that have a last year
    has = ~np.isnan(df.loc[~train_m, "last_yield"].to_numpy())
    naive_mae = mean_absolute_error(y_te[has], df.loc[~train_m, "last_yield"].to_numpy()[has])
    model_mae_hist = mean_absolute_error(y_te[has], pred[has])
    print(f"rows with history: MAE model {model_mae_hist:.3f} vs naive last-year {naive_mae:.3f}")

    # Typical error per crop, shown next to each forecast
    te_df = pd.DataFrame({"crop": df.loc[~train_m, "Crop"].to_numpy(), "err": np.abs(y_te - pred)})
    mae_by_crop = te_df.groupby("crop")["err"].mean().round(3).to_dict()

    importances = dict(zip(["state", "district", "crop", "season", "year", "last_yield", "avg3"],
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
            "mae_by_crop": mae_by_crop,
            "benchmark": {"rows_with_history_share": round(float(has.mean()), 3),
                          "model_mae": round(float(model_mae_hist), 3),
                          "last_year_mae": round(float(naive_mae), 3)},
        },
        # latest history per district+crop+season, to build next year's features at serve time
        "recent": {f"{r.State}|{r.District}|{r.Crop}|{r.Season}": [int(r.year), round(float(r.Yield), 3), round(float(r.avg_next), 3)]
                   for r in (df.assign(avg_next=df.groupby(KEY)["Yield"].transform(lambda s: s.rolling(3, min_periods=1).mean()))
                               .groupby(KEY).tail(1).itertuples(index=False))},
        "max_gap": MAX_GAP,
        "source": "Ministry of Agriculture & Farmers Welfare APY statistics (data.gov.in; data.desagri.gov.in for 2020-21 to 2022-23), crop years 1997-98 to 2022-23",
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
