#!/usr/bin/env python3
"""Evaluate Question 2 models directly transferred onto Question 3 data.

Tests pure-history AutoRidge plus Q2's weather-aware Agentic Workflow adapters
(RidgeNWP, LGBMNWP) reusing q1_q2_pvod/nwp_workflow_models.py on BOTH:
  1. Q3 1-11 month 7-fold expanding-window main validation (175 days x 3 sites)
     with exact fold alignment verified against B0_Naive = 4.6285%.
  2. Q3 run.py December 12-case local engineering check (cutoff = day 333).

Outputs JSON summary to q3_agy/q2_transfer_summary.json (or same folder).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Q1Q2_DIR = ROOT / "q1_q2_pvod"
TRAIN_CSV = ROOT / "Wanxiang_PV_Student" / "train.csv"
OUT_JSON = HERE / "q2_transfer_summary.json"

sys.path.insert(0, str(Q1Q2_DIR))
PKG_DIR = Q1Q2_DIR / "Wanxiang" / "packages" / "energy-expert"
if not PKG_DIR.exists():
    # Inside published GitHub clone, energy-expert sits at repo root /packages/energy-expert
    PKG_DIR = ROOT.parent / "packages" / "energy-expert"
sys.path.insert(0, str(PKG_DIR))

from nwp_workflow_models import (  # noqa: E402
    _build_features_for_forecast,
    _build_features_from_history,
    _make_estimator,
    _sample_window_indices,
)

FOLD_STARTS = [109, 141, 173, 205, 237, 269, 301]
EVAL_OFFSET = 7
EVAL_LEN = 25
SITES = ["A", "B", "C"]
NWP_COLS = ("nwp_globalirrad", "nwp_temperature")
RIDGE_GRID = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 500.0)]
LGBM_GRID = [
    {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
    {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
    {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "n_estimators": 220},
]


def fit_pure_ridge(y_arr: np.ndarray, alpha: float = 10.0):
    n_days = len(y_arr) // 96
    Y = y_arr[: n_days * 96].reshape(n_days, 96)
    slots = np.arange(96) / 96.0
    s1, c1 = np.sin(2 * np.pi * slots), np.cos(2 * np.pi * slots)
    X_list, y_list = [], []
    for d in range(7, n_days):
        feats = [Y[d - k] for k in range(1, 8)]
        feats.append(np.full(96, Y[d - 1].mean()))
        feats.append(np.full(96, Y[d - 1].max()))
        feats.append(np.full(96, Y[d - 7 : d].mean()))
        feats.append(s1)
        feats.append(c1)
        X_list.append(np.column_stack(feats))
        y_list.append(Y[d])
    mdl = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    mdl.fit(np.vstack(X_list), np.concatenate(y_list))
    return mdl


def pred_pure_ridge(mdl, hist_y: np.ndarray) -> np.ndarray:
    Y = hist_y.reshape(7, 96)
    slots = np.arange(96) / 96.0
    feats = [Y[7 - k] for k in range(1, 8)]
    feats.append(np.full(96, Y[6].mean()))
    feats.append(np.full(96, Y[6].max()))
    feats.append(np.full(96, Y.mean()))
    feats.append(np.sin(2 * np.pi * slots))
    feats.append(np.cos(2 * np.pi * slots))
    return np.clip(mdl.predict(np.column_stack(feats)), 0.0, None)


def tune_and_fit_q2_nwp(kind: str, grid: list[dict], train_df: pd.DataFrame):
    n_total = len(train_df)
    h, ctx, step = 96, 672, 96
    o_tr, t_tr, l_tr = _sample_window_indices(ctx, n_total, h, step)
    X_tr = _build_features_from_history(train_df, o_tr, t_tr, l_tr, NWP_COLS)
    y_tr = train_df["y"].to_numpy(dtype=float)[t_tr]
    cut_points = [int(n_total * 0.55), int(n_total * 0.70), int(n_total * 0.85)]
    best_params, best_score = None, float("inf")
    for params in grid:
        fold_scores = []
        for ci, cp in enumerate(cut_points):
            nxt = cut_points[ci + 1] if ci + 1 < len(cut_points) else n_total
            m_fit = t_tr < cp
            m_val = (o_tr >= cp - 1) & (t_tr < nxt)
            if m_val.sum() == 0 or m_fit.sum() < 200:
                continue
            mdl = _make_estimator(kind, params)
            mdl.fit(X_tr[m_fit], y_tr[m_fit])
            pred = np.clip(mdl.predict(X_tr[m_val]), 0.0, None)
            fold_scores.append(float(np.mean(np.abs(pred - y_tr[m_val]))))
        sc = float(np.mean(fold_scores))
        if sc < best_score:
            best_score = sc
            best_params = dict(params)
    assert best_params is not None
    final_mdl = _make_estimator(kind, best_params)
    final_mdl.fit(X_tr, y_tr)
    return final_mdl, best_params


def to_q2_frame(sub: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "ds": sub["time"],
        "y": sub["power_mw"].astype(float),
        "nwp_globalirrad": sub["nwp_ghi"].astype(float),
        "nwp_temperature": sub["nwp_temp"].astype(float),
    })


def main() -> None:
    t0 = time.time()
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing dataset: {TRAIN_CSV}")

    df = pd.read_csv(TRAIN_CSV, parse_dates=["time"])
    site_dfs: dict[str, pd.DataFrame] = {}
    site_caps: dict[str, float] = {}
    for s in SITES:
        sub = df[df["site"] == s].sort_values("time").reset_index(drop=True)
        site_caps[s] = float(sub["capacity_mw"].iloc[0])
        site_dfs[s] = to_q2_frame(sub)

    models = ["B0_Naive_check", "AutoRidge_pure", "RidgeNWP_Q2", "LGBMNWP_Q2"]
    scores_7f: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SITES} for m in models}
    tuned_params: dict[str, dict] = {}

    # 1. Q3 1-11 month 7-fold expanding-window main validation (175 days x 3 sites)
    for fi, fs in enumerate(FOLD_STARTS, 1):
        tuned_params[f"F{fi}"] = {}
        for s in SITES:
            q2 = site_dfs[s]
            cap = site_caps[s]
            tr = q2.iloc[: fs * 96].reset_index(drop=True)
            mdl_pure = fit_pure_ridge(tr["y"].to_numpy(), alpha=10.0)
            mdl_rnwp, rp = tune_and_fit_q2_nwp("ridge", RIDGE_GRID, tr)
            mdl_lnwp, lp = tune_and_fit_q2_nwp("lgbm", LGBM_GRID, tr)
            tuned_params[f"F{fi}"][s] = {"ridge": rp, "lgbm": lp}

            for d in range(fs + EVAL_OFFSET, fs + EVAL_OFFSET + EVAL_LEN):
                past = q2.iloc[(d - 7) * 96 : d * 96].reset_index(drop=True)
                fut = q2.iloc[d * 96 : (d + 1) * 96].reset_index(drop=True)
                y_true = fut["y"].to_numpy()

                p_naive = past["y"].to_numpy()[-96:]
                p_pure = np.clip(pred_pure_ridge(mdl_pure, past["y"].to_numpy()), 0.0, cap)
                X_fut = _build_features_for_forecast(past, fut, NWP_COLS)
                p_rnwp = np.clip(mdl_rnwp.predict(X_fut), 0.0, cap)
                p_lnwp = np.clip(mdl_lnwp.predict(X_fut), 0.0, cap)

                for m, pred in [
                    ("B0_Naive_check", p_naive),
                    ("AutoRidge_pure", p_pure),
                    ("RidgeNWP_Q2", p_rnwp),
                    ("LGBMNWP_Q2", p_lnwp),
                ]:
                    nmae = float(np.mean(np.abs(pred - y_true)) / cap * 100.0)
                    scores_7f[m][s].append(nmae)
        print(f"Fold F{fi} (start={fs}) done in {time.time() - t0:.1f}s", flush=True)

    summary_7f = {}
    for m in models:
        per_site = {s: round(float(np.mean(scores_7f[m][s])), 6) for s in SITES}
        overall = float(np.mean([float(np.mean(scores_7f[m][s])) for s in SITES]))
        per_fold = {}
        for fi in range(7):
            per_fold[f"F{fi + 1}"] = round(
                float(np.mean([np.mean(scores_7f[m][s][fi * EVAL_LEN : (fi + 1) * EVAL_LEN]) for s in SITES])),
                6,
            )
        summary_7f[m] = {
            "n_days": 7 * EVAL_LEN,
            "nMAE_pct": round(overall, 6),
            "site_nMAE_pct": per_site,
            "per_fold_nMAE_pct": per_fold,
        }

    # Exact fold-alignment check against q3_agy/summary_agy.json B0_Naive = 4.6285%
    naive_val = summary_7f["B0_Naive_check"]["nMAE_pct"]
    assert abs(naive_val - 4.6285) < 1e-3, f"Fold alignment mismatch: B0_Naive_check={naive_val:.6f}% != 4.6285%"

    # 2. Q3 run.py December 12-case local engineering check (cutoff = min_time + 333 days)
    cutoff = df["time"].min() + pd.Timedelta(days=365 - 32)
    dec_scores: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SITES} for m in models}
    for s in SITES:
        cap = site_caps[s]
        tr_raw = df[(df["site"] == s) & (df["time"] < cutoff)].sort_values("time").reset_index(drop=True)
        te_raw = df[(df["site"] == s) & (df["time"] >= cutoff)].sort_values("time").reset_index(drop=True)
        tr = to_q2_frame(tr_raw)
        te = to_q2_frame(te_raw)

        mdl_pure = fit_pure_ridge(tr["y"].to_numpy(), alpha=10.0)
        mdl_rnwp, _ = tune_and_fit_q2_nwp("ridge", RIDGE_GRID, tr)
        mdl_lnwp, _ = tune_and_fit_q2_nwp("lgbm", LGBM_GRID, tr)

        for i in range(4):
            c = te.iloc[i * 768 : (i + 1) * 768].reset_index(drop=True)
            past = c.iloc[:-96].reset_index(drop=True)
            fut = c.iloc[-96:].reset_index(drop=True)
            y_true = fut["y"].to_numpy()

            p_naive = past["y"].to_numpy()[-96:]
            p_pure = np.clip(pred_pure_ridge(mdl_pure, past["y"].to_numpy()), 0.0, cap)
            X_fut = _build_features_for_forecast(past, fut, NWP_COLS)
            p_rnwp = np.clip(mdl_rnwp.predict(X_fut), 0.0, cap)
            p_lnwp = np.clip(mdl_lnwp.predict(X_fut), 0.0, cap)

            for m, pred in [
                ("B0_Naive_check", p_naive),
                ("AutoRidge_pure", p_pure),
                ("RidgeNWP_Q2", p_rnwp),
                ("LGBMNWP_Q2", p_lnwp),
            ]:
                dec_scores[m][s].append(float(np.mean(np.abs(pred - y_true)) / cap * 100.0))

    summary_dec = {}
    for m in models:
        per_site = {s: round(float(np.mean(dec_scores[m][s])), 6) for s in SITES}
        overall = float(np.mean([float(np.mean(dec_scores[m][s])) for s in SITES]))
        summary_dec[m] = {
            "n_cases": 12,
            "nMAE_pct": round(overall, 6),
            "site_nMAE_pct": per_site,
        }

    out = {
        "description": "Direct transfer of Q2 models (nwp_workflow_models.py + pure-history AutoRidge) onto Q3 data",
        "fold_starts": FOLD_STARTS,
        "eval_offset": EVAL_OFFSET,
        "eval_len": EVAL_LEN,
        "december_cutoff": str(cutoff),
        "runtime_seconds": round(time.time() - t0, 2),
        "table_a_7fold_175d": summary_7f,
        "december_12case": summary_dec,
        "tuned_params": tuned_params,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Q3 1-11m 7-fold Expanding Window (175 days x 3 sites) ===")
    for m in models:
        d = summary_7f[m]
        print(f"{m:16s}  overall={d['nMAE_pct']:.4f}%  A={d['site_nMAE_pct']['A']:.4f}%  B={d['site_nMAE_pct']['B']:.4f}%  C={d['site_nMAE_pct']['C']:.4f}%")

    print("\n=== Q3 run.py December 12-case local check ===")
    for m in models:
        d = summary_dec[m]
        print(f"{m:16s}  overall={d['nMAE_pct']:.4f}%  A={d['site_nMAE_pct']['A']:.4f}%  B={d['site_nMAE_pct']['B']:.4f}%  C={d['site_nMAE_pct']['C']:.4f}%")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
