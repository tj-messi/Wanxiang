#!/usr/bin/env python3
"""Question 2 v3: 2x3 = 6 cross-scenario factorial benchmark inside ONE Agentic Workflow.

Factors crossed (predicting next 1 day, h = 96, step = 96, on station00.csv 60/20/20 split):
  - Weather change (2 levels, causal train median adjacent-day NWP diff = 709.28):
      * small (平稳天气): <= 709.28 (8 test windows / 768 pts)
      * large (剧烈天气): >  709.28 (24 test windows / 2,304 pts)
  - Input history context window (3 levels, strictly observed before origin):
      * 3d  (小窗): context_length = 288  (3 days)
      * 6d  (中窗): context_length = 576  (6 days)
      * 14d (大窗): context_length = 1344 (14 days)

Five Agentic-Workflow-compliant WindowModel adapters (SeasonalNaive dropped):
  Pure-history (3, ZERO future weather):
    1. RidgeHist (AutoRidgeHistWindowAdapter)
    2. Theta     (ContextThetaWindowAdapter, additive decomposition, raw output)
    3. LGBMHist  (AutoLGBMHistWindowAdapter)
  Weather-aware NWP (2, known-future 7 NWP cols + causal context stats, NO future lmd_*):
    4. RidgeNWP  (AutoRidgeNWPWindowAdapter)
    5. LGBMNWP   (AutoLGBMNWPWindowAdapter)

Outputs audited CSV/JSON under q1_q2_pvod/tables/q2_v3/.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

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
if not PKG.exists():
    PKG = ROOT.parent.parent / "packages" / "energy-expert"
DATA = PKG / "dataset" / "PVOD" / "station00.csv"
OUT_RAW = ROOT / "outputs" / "q2_v3"
OUT_TBL = ROOT / "tables" / "q2_v3"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "examples"))

from eneygyexpert.data import ForecastData  # noqa: E402
from eneygyexpert.pipeline import train_validation_test  # noqa: E402
from eneygyexpert.rolling_models.report import save_pipeline_result  # noqa: E402
from nwp_workflow_models import (  # noqa: E402
    AutoLGBMHistWindowAdapter,
    AutoLGBMNWPWindowAdapter,
    AutoRidgeHistWindowAdapter,
    AutoRidgeNWPWindowAdapter,
    ContextThetaWindowAdapter,
)
from pvod_split_pipeline import load_station  # noqa: E402

PURE_MODELS = ["RidgeHist", "Theta", "LGBMHist"]
NWP_MODELS = ["RidgeNWP", "LGBMNWP"]
ALL_MODELS = PURE_MODELS + NWP_MODELS
CONTEXT_DAYS = [3, 6, 14]
H = 96
STEP = 96


def compute_metrics(df: pd.DataFrame, models: list[str], peak: float) -> list[dict]:
    y = df["y"].to_numpy(dtype=float)
    n_win = int(df["origin"].nunique())
    n_pts = len(df)
    out = []
    for m in models:
        p = df[m].to_numpy(dtype=float)
        err = p - y
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        neg_cnt = int(np.sum(p < -1e-8))
        out.append({
            "model": m,
            "n_windows": n_win,
            "points": n_pts,
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "nmae_train_peak_pct": round(mae / peak * 100.0, 4),
            "neg_count": neg_cnt,
        })
    return out


def main() -> None:
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    OUT_TBL.mkdir(parents=True, exist_ok=True)

    frame = load_station(str(DATA))
    frame["unique_id"] = "PVOD"
    n_total = len(frame)
    train_end = int(n_total * 0.6)
    val_end = train_end + int(n_total * 0.2)

    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    data = ForecastData(
        frame,
        "15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )

    peak = float(frame["y"].iloc[:train_end].max())
    station_idx = frame.set_index("ds")

    # Exact same causal train median threshold (709.28)
    offset = val_end % STEP
    tr_nwp = frame["nwp_globalirrad"].iloc[:train_end]
    n_days = (len(tr_nwp) - offset) // STEP
    sums = tr_nwp.iloc[offset : offset + n_days * STEP].to_numpy().reshape(n_days, STEP).sum(axis=1)
    delta_thr = float(np.median(np.abs(np.diff(sums))))
    assert abs(delta_thr - 709.28) < 1e-6, f"Unexpected threshold {delta_thr}"

    cross_rows = []
    marginal_rows = []
    win_mae_rows = []
    val_summary = {}
    tuning_log = {}
    piv_by_ctx: dict[int, pd.DataFrame] = {}

    for cd in CONTEXT_DAYS:
        ctx = cd * 96
        out_dir = OUT_RAW / f"ctx_{cd}d"
        t0 = time.perf_counter()
        print(f"\n[RUN] Unified 5-model Agentic Workflow: context={cd}d ({ctx} pts) -> h={H} ...", flush=True)

        models = [
            AutoRidgeHistWindowAdapter(alias="RidgeHist", context_length=ctx),
            ContextThetaWindowAdapter(alias="Theta", season_length=96, context_length=ctx, decomposition_type="additive"),
            AutoLGBMHistWindowAdapter(alias="LGBMHist", context_length=ctx),
            AutoRidgeNWPWindowAdapter(future_covariate_cols=future, alias="RidgeNWP", context_length=ctx),
            AutoLGBMNWPWindowAdapter(future_covariate_cols=future, alias="LGBMNWP", context_length=ctx),
        ]

        result = train_validation_test(
            data,
            models,
            h=H,
            step_size=STEP,
            seasonality=96,
            top_k=len(models),
        )
        save_pipeline_result(result, out_dir)
        dt = time.perf_counter() - t0
        print(f"[DONE] ctx={cd}d finished in {dt:.1f}s | winner={result.selected_model} | inner_wins={result.inner_n_windows}", flush=True)
        print(result.leaderboard[["model", "mae", "rmse"]].to_string(index=False), flush=True)

        val_summary[f"{cd}d"] = result.leaderboard.to_dict(orient="records")
        for mname in ["RidgeHist", "LGBMHist", "RidgeNWP", "LGBMNWP"]:
            logs = result.tuning_logs.get(mname, [])
            if logs:
                dec = logs[-1]
                tuning_log[f"{cd}d_{mname}"] = {
                    "best_params": dec.best_params,
                    "inner_score": round(dec.inner_score, 6),
                    "metric": dec.metric,
                }

        fc = pd.read_csv(out_dir / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
        fc = fc[fc["model"].isin(ALL_MODELS)].sort_values(["model", "origin", "ds"])
        piv = fc.pivot(index=["origin", "ds", "lead", "y"], columns="model", values="y_pred").reset_index()
        piv = piv.sort_values(["origin", "ds"]).reset_index(drop=True)
        piv["nwp_globalirrad"] = station_idx.loc[piv["ds"], "nwp_globalirrad"].to_numpy(dtype=float)
        piv["lmd_totalirrad"] = station_idx.loc[piv["ds"], "lmd_totalirrad"].to_numpy(dtype=float)

        # Assign causal weather labels (8 small / 24 large)
        win_labels = []
        for origin, blk in piv.groupby("origin"):
            prev = station_idx.loc[:origin].tail(96)
            dn = float(blk["nwp_globalirrad"].sum() - prev["nwp_globalirrad"].sum())
            dl = float(blk["lmd_totalirrad"].sum() - prev["lmd_totalirrad"].sum())
            grp = "small" if abs(dn) <= delta_thr else "large"
            win_labels.append({"origin": origin, "delta_nwp": dn, "delta_lmd": dl, "weather": grp})
        wl_df = pd.DataFrame(win_labels)
        assert wl_df["weather"].value_counts().to_dict() == {"small": 8, "large": 24}, wl_df["weather"].value_counts().to_dict()
        merged = piv.merge(wl_df, on="origin", validate="many_to_one")
        piv_by_ctx[cd] = merged

        # Marginal (all 32 windows)
        for row in compute_metrics(merged, ALL_MODELS, peak):
            marginal_rows.append({"context_days": cd, "context_steps": ctx, **row})

        # 2x3 cross cells
        for grp_name in ("small", "large"):
            sub_df = merged[merged["weather"] == grp_name]
            for row in compute_metrics(sub_df, ALL_MODELS, peak):
                cross_rows.append({"weather": grp_name, "context_days": cd, "context_steps": ctx, **row})

        # Per-window MAEs
        for origin, blk in merged.groupby("origin"):
            d = {
                "context_days": cd,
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
            win_mae_rows.append(d)

    cross_df = pd.DataFrame(cross_rows)
    marg_df = pd.DataFrame(marginal_rows)
    wm_df = pd.DataFrame(win_mae_rows)

    # Sanity check: verify all 5 models vary meaningfully across 3d/6d/14d
    for m in ALL_MODELS:
        vals = marg_df[marg_df["model"] == m]["mae"].to_numpy()
        assert np.all(np.isfinite(vals)), f"Non-finite MAE for {m}"
        if np.std(vals) < 1e-6:
            print(f"[WARN] Model {m} nearly invariant across contexts: {vals}")

    # Pick representative worst pure-history window (2019-06-07) & worst NWP-miss window (2019-06-06)
    wm6 = wm_df[wm_df["context_days"] == 6]
    w_hist_origin = wm6.sort_values("mae_RidgeHist", ascending=False).iloc[0]["origin"]
    w_nwp_origin = wm6.sort_values("mae_LGBMNWP", ascending=False).iloc[0]["origin"]

    def export_case(target_origin: str, out_csv: Path) -> dict:
        frames = []
        summary_dict = {"origin": target_origin}
        for cd in CONTEXT_DAYS:
            blk = piv_by_ctx[cd][piv_by_ctx[cd]["origin"].astype(str) == target_origin].copy()
            blk.insert(0, "context_days", cd)
            frames.append(blk)
            summary_dict[f"{cd}d"] = {
                "start": str(blk["ds"].iloc[0]),
                "weather": str(blk["weather"].iloc[0]),
                "mean_y": float(blk["y"].mean()),
                "nwp_irrad_sum": float(blk["nwp_globalirrad"].sum()),
                "lmd_irrad_sum": float(blk["lmd_totalirrad"].sum()),
                **{f"mae_{m}": round(float(np.mean(np.abs(blk[m] - blk["y"]))), 6) for m in ALL_MODELS},
            }
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False)
        return summary_dict

    worst_hist_summary = export_case(w_hist_origin, OUT_TBL / "worst_window_2x3.csv")
    worst_nwp_summary = export_case(w_nwp_origin, OUT_TBL / "worst_nwp_window_2x3.csv")

    cross_df.to_csv(OUT_TBL / "cross_2x3_scenarios.csv", index=False)
    marg_df.to_csv(OUT_TBL / "marginal_context.csv", index=False)
    wm_df.to_csv(OUT_TBL / "window_maes_2x3.csv", index=False)

    # Also save wide summary matrix for instant inspection
    summary = {
        "train_peak": peak,
        "weather_threshold": round(delta_thr, 2),
        "horizon_steps": H,
        "context_days": CONTEXT_DAYS,
        "models": ALL_MODELS,
        "pure_models": PURE_MODELS,
        "nwp_models": NWP_MODELS,
        "wanxiang_val": val_summary,
        "tuning_log": tuning_log,
        "worst_hist_window": worst_hist_summary,
        "worst_nwp_window": worst_nwp_summary,
    }
    (OUT_TBL / "summary_q2_v3.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty print complete 2x3 MAE matrix
    print("\n=== COMPLETE 5 MODELS x 2x3 = 6 CROSS-SCENARIO MAE MATRIX ===")
    hdr = f"{'Model':10s} | {'平·3d':>7s} {'平·6d':>7s} {'平·14d':>7s} | {'剧·3d':>7s} {'剧·6d':>7s} {'剧·14d':>7s} | {'全·3d':>7s} {'全·6d':>7s} {'全·14d':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for m in ALL_MODELS:
        def get_c(w, cd):
            return float(cross_df[(cross_df.weather == w) & (cross_df.context_days == cd) & (cross_df.model == m)].mae.iloc[0])
        def get_m(cd):
            return float(marg_df[(marg_df.context_days == cd) & (marg_df.model == m)].mae.iloc[0])
        print(f"{m:10s} | {get_c('small',3):7.4f} {get_c('small',6):7.4f} {get_c('small',14):7.4f} | "
              f"{get_c('large',3):7.4f} {get_c('large',6):7.4f} {get_c('large',14):7.4f} | "
              f"{get_m(3):7.4f} {get_m(6):7.4f} {get_m(14):7.4f}")

    print("\n=== WORST PURE-HISTORY WINDOW ===")
    print(json.dumps(worst_hist_summary, indent=2, ensure_ascii=False))
    print("\n=== WORST NWP-MISS WINDOW ===")
    print(json.dumps(worst_nwp_summary, indent=2, ensure_ascii=False))
    print(f"\nSaved all tables to {OUT_TBL}")


if __name__ == "__main__":
    main()
