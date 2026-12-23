#!/usr/bin/env python3
"""Unified Question 2 v2: 5 methods inside ONE Agentic Workflow (train_validation_test).

All 5 models execute inside the exact same eneygyexpert.pipeline.train_validation_test() call:
  Base pure-history models (3):
    1. AutoRidge  (MLForecast, L2 regularized linear regression)
    2. Theta      (StatsForecast, additive seasonal decomposition state-space update)
    3. AutoLGBM   (MLForecast, gradient boosted trees, 3 native search trials)
  Custom weather-aware Agentic Workflow adapters (2):
    4. RidgeNWP   (AutoRidgeNWPWindowAdapter: future 7 NWP cols + causal power lags)
    5. LGBMNWP    (AutoLGBMNWPWindowAdapter: future 7 NWP cols + causal power lags)

Evaluated across BOTH scenario dimensions on station00.csv (15,802 pts, 60/20/20 split):
  - Weather scenarios (h=96, 32 test windows): train median adjacent-day NWP diff = 709.28
      * small (平稳天气): <= 709.28 (8 windows / 768 pts)
      * large (剧烈天气): >  709.28 (24 windows / 2,304 pts)
  - Horizon scenarios (integer-day horizons preserving identical ~57.3% daytime fraction):
      * 24h (h=96,  step=96, 32 test windows)
      * 48h (h=192, step=96, 31 test windows)
      * 72h (h=288, step=96, 30 test windows)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "Wanxiang" / "packages" / "energy-expert"
DATA = PKG / "dataset" / "PVOD" / "station00.csv"
OUT_RAW = ROOT / "outputs" / "q2_v2"
OUT_TBL = ROOT / "tables" / "q2_v2"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "examples"))

from eneygyexpert.data import ForecastData  # noqa: E402
from eneygyexpert.pipeline import train_validation_test  # noqa: E402
from eneygyexpert.rolling_models import create_model  # noqa: E402
from eneygyexpert.rolling_models.report import save_pipeline_result  # noqa: E402
from nwp_workflow_models import AutoLGBMNWPWindowAdapter, AutoRidgeNWPWindowAdapter  # noqa: E402
from pvod_split_pipeline import load_station  # noqa: E402

PURE_MODELS = ["AutoRidge", "Theta", "AutoLGBM"]
NWP_MODELS = ["RidgeNWP", "LGBMNWP"]
ALL_MODELS = PURE_MODELS + NWP_MODELS
HORIZONS = [96, 192, 288]
TRAIN_END = 9481
VAL_END = 12641
STEP = 96
CONTEXT = 672


def compute_metrics(df: pd.DataFrame, model_cols: list[str], peak: float) -> list[dict]:
    y = df["y"].to_numpy(dtype=float)
    rows = []
    for m in model_cols:
        pred = df[m].to_numpy(dtype=float)
        err = pred - y
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        neg_cnt = int(np.sum(pred < -1e-8))
        rows.append({
            "model": m,
            "n_windows": int(df["origin"].nunique()),
            "points": int(len(df)),
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "nmae_train_peak_pct": round(100.0 * mae / peak, 4),
            "neg_count": neg_cnt,
        })
    return rows


def main() -> None:
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    OUT_TBL.mkdir(parents=True, exist_ok=True)

    frame = load_station(DATA).reset_index(drop=True)
    assert len(frame) == 15802, f"Expected 15802 rows, got {len(frame)}"
    if "unique_id" not in frame:
        frame["unique_id"] = "PVOD"

    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    data = ForecastData(
        frame,
        "15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )

    peak = float(frame["y"].iloc[:TRAIN_END].max())
    station_idx = frame.set_index("ds")

    # Train-set median adjacent-day NWP irradiance change (exact 709.28)
    offset = VAL_END % STEP
    tr_nwp = frame["nwp_globalirrad"].iloc[:TRAIN_END]
    n_days = (len(tr_nwp) - offset) // STEP
    sums = tr_nwp.iloc[offset : offset + n_days * STEP].to_numpy().reshape(n_days, STEP).sum(axis=1)
    delta_thr = float(np.median(np.abs(np.diff(sums))))
    assert abs(delta_thr - 709.28) < 1e-6, f"Unexpected threshold {delta_thr}"

    horizon_rows = []
    weather_rows = []
    val_summary = {}
    nwp_tuning_log = {}
    w_ridge_dict = {}
    w_nwp_dict = {}

    for h in HORIZONS:
        out_dir = OUT_RAW / f"h{h}"
        t0 = time.perf_counter()
        print(f"\n[RUN] Unified 5-model Agentic Workflow: h={h} ({h//4}h) ...", flush=True)

        models = [
            create_model("AutoRidge", h=h, season_length=96, context_length=CONTEXT, num_samples=3),
            create_model("Theta", h=h, season_length=96, tuning=False, params={"decomposition_type": "additive"}),
            create_model("AutoLGBM", h=h, season_length=96, context_length=CONTEXT, num_samples=3),
            AutoRidgeNWPWindowAdapter(future_covariate_cols=future, alias="RidgeNWP", context_length=CONTEXT),
            AutoLGBMNWPWindowAdapter(future_covariate_cols=future, alias="LGBMNWP", context_length=CONTEXT),
        ]

        result = train_validation_test(
            data,
            models,
            h=h,
            step_size=STEP,
            seasonality=96,
            top_k=len(models),
        )
        save_pipeline_result(result, out_dir)
        dt = time.perf_counter() - t0
        print(f"[DONE] h={h} finished in {dt:.1f}s | winner={result.selected_model} | inner_windows={result.inner_n_windows}", flush=True)
        print(result.leaderboard[["model", "mae", "rmse"]].to_string(index=False), flush=True)

        val_summary[f"h{h}"] = result.leaderboard.to_dict(orient="records")
        for mname in NWP_MODELS:
            logs = result.tuning_logs.get(mname, [])
            if logs:
                dec = logs[-1]
                nwp_tuning_log[f"h{h}_{mname}"] = {
                    "best_params": dec.best_params,
                    "inner_score": round(dec.inner_score, 6),
                    "metric": dec.metric,
                }

        # Read unified test forecasts from saved artifact (auditable!)
        fc = pd.read_csv(out_dir / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
        fc = fc[fc["model"].isin(ALL_MODELS)].sort_values(["model", "origin", "ds"])
        piv = fc.pivot(index=["origin", "ds", "lead", "y"], columns="model", values="y_pred").reset_index()
        piv = piv.sort_values(["origin", "ds"]).reset_index(drop=True)
        piv["nwp_globalirrad"] = station_idx.loc[piv["ds"], "nwp_globalirrad"].to_numpy(dtype=float)
        piv["lmd_totalirrad"] = station_idx.loc[piv["ds"], "lmd_totalirrad"].to_numpy(dtype=float)

        pos_frac = float((piv["y"] > 0).mean())
        for row in compute_metrics(piv, ALL_MODELS, peak):
            horizon_rows.append({"horizon_steps": h, "horizon_hours": h // 4, "daytime_frac": round(pos_frac, 4), **row})

        if h == 96:
            win_labels = []
            for origin, blk in piv.groupby("origin"):
                prev = station_idx.loc[:origin].tail(96)
                dn = float(blk["nwp_globalirrad"].sum() - prev["nwp_globalirrad"].sum())
                dl = float(blk["lmd_totalirrad"].sum() - prev["lmd_totalirrad"].sum())
                grp = "small" if abs(dn) <= delta_thr else "large"
                win_labels.append({"origin": origin, "delta_nwp": dn, "delta_lmd": dl, "weather": grp})
            wl_df = pd.DataFrame(win_labels)
            assert wl_df["weather"].value_counts().to_dict() == {"small": 8, "large": 24}
            m96 = piv.merge(wl_df, on="origin", validate="many_to_one")

            for grp_name, sub_df in [("small", m96[m96["weather"] == "small"]),
                                     ("large", m96[m96["weather"] == "large"]),
                                     ("all", m96)]:
                for row in compute_metrics(sub_df, ALL_MODELS, peak):
                    weather_rows.append({"weather": grp_name, **row})

            win_maes = []
            for origin, blk in m96.groupby("origin"):
                d = {
                    "origin": str(origin),
                    "start": str(blk["ds"].iloc[0]),
                    "weather": blk["weather"].iloc[0],
                    "delta_nwp": float(blk["delta_nwp"].iloc[0]),
                    "delta_lmd": float(blk["delta_lmd"].iloc[0]),
                    "mean_y": float(blk["y"].mean()),
                    "nwp_irrad_sum": float(blk["nwp_globalirrad"].sum()),
                    "lmd_irrad_sum": float(blk["lmd_totalirrad"].sum()),
                }
                for m in ALL_MODELS:
                    d[f"mae_{m}"] = float(np.mean(np.abs(blk[m] - blk["y"])))
                win_maes.append(d)
            wm_df = pd.DataFrame(win_maes)
            wm_df.to_csv(OUT_TBL / "window_maes_h96.csv", index=False)

            w_ridge = wm_df.sort_values("mae_AutoRidge", ascending=False).iloc[0]
            w_nwp = wm_df.sort_values("mae_LGBMNWP", ascending=False).iloc[0]
            w_ridge_dict = w_ridge.to_dict()
            w_nwp_dict = w_nwp.to_dict()

            m96[m96["origin"].astype(str) == w_ridge["origin"]].to_csv(OUT_TBL / "worst_window_5m.csv", index=False)
            m96[m96["origin"].astype(str) == w_nwp["origin"]].to_csv(OUT_TBL / "worst_nwp_window_5m.csv", index=False)

    w_df = pd.DataFrame(weather_rows)
    h_df = pd.DataFrame(horizon_rows)
    w_df.to_csv(OUT_TBL / "weather_scenarios.csv", index=False)
    h_df.to_csv(OUT_TBL / "horizon_scenarios.csv", index=False)

    summary = {
        "train_peak": peak,
        "weather_threshold": round(delta_thr, 2),
        "models": ALL_MODELS,
        "pure_models": PURE_MODELS,
        "nwp_models": NWP_MODELS,
        "horizons": HORIZONS,
        "wanxiang_val": val_summary,
        "nwp_tuning": nwp_tuning_log,
        "worst_autoridge_window": w_ridge_dict,
        "worst_lgbmnwp_window": w_nwp_dict,
    }
    (OUT_TBL / "summary_q2_v2.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== WEATHER SCENARIOS (h=96, threshold=709.28) ===")
    print(w_df.to_string(index=False))
    print("\n=== HORIZON SCENARIOS (24h / 48h / 72h) ===")
    print(h_df.to_string(index=False))
    print("\n=== NWP TUNING DECISIONS ===")
    print(json.dumps(nwp_tuning_log, indent=2, ensure_ascii=False))
    print("\n=== WORST AUTORIDGE WINDOW ===")
    print(json.dumps(w_ridge_dict, indent=2, ensure_ascii=False))
    print("\n=== WORST LGBMNWP WINDOW ===")
    print(json.dumps(w_nwp_dict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
