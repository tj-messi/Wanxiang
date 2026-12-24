"""Verify packaged Spectral-Bayes HMM solution.py and dump stage2_spectral_bayes_result.json.

Sets single-thread BLAS env vars before importing numpy/scipy/sklearn so runtime is measured cleanly.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STU = ROOT / "Wanxiang_PV_Student"
OUT_PATH = Path(__file__).resolve().parent / "stage2_spectral_bayes_result.json"

sys.path.insert(0, str(STU))
import solution  # noqa: E402
import run as course_run  # noqa: E402


def _check_monotonic_21grid(mdl: dict) -> int:
    ghi_grid = np.linspace(0.0, 1000.0, 21)
    t_grid = np.full_like(ghi_grid, 25.0)
    violations = 0
    for beta in mdl["betas"].values():
        p = solution._apply_phys(beta, ghi_grid, t_grid)
        violations += int((np.diff(p) < -1e-12).sum())
    return violations


def main() -> None:
    train = course_run.load(STU / "train.csv")
    cutoff = train.time.min() + pd.Timedelta(days=365 - 32)
    cases, labels = [], []
    for site, d in train[train.time >= cutoff].groupby("site"):
        for i in range(4):
            c = d.iloc[i * 768:(i + 1) * 768]
            cid = f"{site}{i + 1:02d}"
            cases.append((cid, c.iloc[:-96], c.iloc[-96:, :5]))
            labels.append((cid, c.iloc[-96:]))

    tr_sub = train[train.time < cutoff].copy()
    mdl_sub = solution.fit(tr_sub)

    dec_cases = []
    by_site: dict[str, dict] = {s: {"cases": []} for s in ("A", "B", "C")}
    for (cid, h, f), (_, lab) in zip(cases, labels):
        p_nv = h.power_mw.to_numpy()[-96:]
        p_sb = np.asarray(solution.predict(mdl_sub, h.copy(), f.copy()), dtype=float)
        if p_sb.shape != (96,) or not np.isfinite(p_sb).all():
            raise ValueError(f"Invalid prediction shape/values for {cid}")
        y = lab.power_mw.to_numpy()
        cap = float(lab.capacity_mw.iloc[0])
        dt = str(lab.time.iloc[0])[:10]
        rec = {
            "case_id": cid,
            "site": cid[0],
            "date": dt,
            "naive_nMAE_pct": float(np.mean(np.abs(p_nv - y)) / cap * 100.0),
            "solution_nMAE_pct": float(np.mean(np.abs(p_sb - y)) / cap * 100.0),
            "solution_bias_pct": float(np.mean(p_sb - y) / cap * 100.0),
        }
        dec_cases.append(rec)
        by_site[cid[0]]["cases"].append(
            {
                "case_id": cid,
                "date": dt,
                "naive_nMAE_pct": rec["naive_nMAE_pct"],
                "solution_nMAE_pct": rec["solution_nMAE_pct"],
                "solution_bias_pct": rec["solution_bias_pct"],
            }
        )

    dec_by_site = {}
    for s in ("A", "B", "C"):
        cs = by_site[s]["cases"]
        dec_by_site[s] = {
            "naive_nMAE_pct": float(np.mean([x["naive_nMAE_pct"] for x in cs])),
            "solution_nMAE_pct": float(np.mean([x["solution_nMAE_pct"] for x in cs])),
            "cases": cs,
        }

    # Full 365-day single-thread fit + 36 simulated blind-like predictions
    t0 = time.perf_counter()
    mdl_full = solution.fit(train.copy())
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    neg_v = bound_v = night_v = 0
    for _ in range(3):
        for cid, h, f in cases:
            p = np.asarray(solution.predict(mdl_full, h.copy(), f.copy()), dtype=float)
            if p.shape != (96,) or not np.isfinite(p).all():
                raise ValueError(f"Non-finite or wrong shape for {cid}")
            cap = float(f.capacity_mw.iloc[0])
            neg_v += int((p < -1e-12).sum())
            bound_v += int((p > cap + 1e-12).sum())
            night_v += int((p[f.nwp_ghi.to_numpy() <= 0.0] > 1e-12).sum())
    t_pred = time.perf_counter() - t1

    # Shuffle & anti-leakage checks
    _, h0, f0 = cases[0]
    p_ref = np.asarray(solution.predict(mdl_full, h0.copy(), f0.copy()), dtype=float)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(f0))
    f_shuf = f0.iloc[perm].copy()
    p_shuf = np.asarray(solution.predict(mdl_full, h0.copy(), f_shuf), dtype=float)
    inv = np.argsort(perm)
    shuf_diff = float(np.max(np.abs(p_shuf[inv] - p_ref)))

    h_leak = pd.concat(
        [h0, f0.assign(lmd_ghi=9999.0, lmd_temp=99.0, power_mw=999.0)],
        ignore_index=True,
    )
    p_leak = np.asarray(solution.predict(mdl_full, h_leak, f0.copy()), dtype=float)
    leak_diff = float(np.max(np.abs(p_leak - p_ref)))

    pkl_bytes = len(pickle.dumps(mdl_full))
    mono_v = _check_monotonic_21grid(mdl_full)

    # Transition matrix diagnostics
    t_pool = np.asarray(mdl_full["T_pool"], float)
    t_site = {
        s: np.asarray(mdl_full["T_site"][s], float).tolist()
        for s in mdl_full["sites"]
    }
    eigs = np.linalg.eigvals(t_pool)
    min_eig = float(np.min(np.abs(eigs)))
    max_cond = float(np.linalg.cond(t_pool))

    result = {
        "model_name": mdl_full.get("model_name", "SpectralBayes_HMM_OUWiener"),
        "seeds": {
            "gmm_random_state": 42,
            "mlp_seeds": list(solution.MLP_SEEDS),
        },
        "full_365_T_pool": t_pool.tolist(),
        "full_365_T_site": t_site,
        "full_365_pi_emp": np.asarray(mdl_full["pi_emp"], float).tolist(),
        "full_365_mult_sd": float(mdl_full["mult_sd"]),
        "full_365_t_pool_min_eig_abs": min_eig,
        "full_365_t_pool_cond": max_cond,
        "mono_violations_21grid": mono_v,
        "neg_violations": neg_v,
        "bound_violations": bound_v,
        "night_violations": night_v,
        "future_leak_max_diff_mw": leak_diff,
        "forecast_shuffle_max_diff_mw": shuf_diff,
        "runtime_single_thread": {
            "full_365_fit_s": round(t_fit, 3),
            "full_36_pred_s": round(t_pred, 3),
            "full_total_s": round(t_fit + t_pred, 3),
            "pickle_bytes": pkl_bytes,
        },
        "dec_overall_naive_pct": float(np.mean([r["naive_nMAE_pct"] for r in dec_cases])),
        "dec_overall_solution_pct": float(np.mean([r["solution_nMAE_pct"] for r in dec_cases])),
        "dec_by_site": dec_by_site,
        "dec_cases": dec_cases,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"OK: wrote {OUT_PATH.name} | dec_naive={result['dec_overall_naive_pct']:.4f}% "
        f"| dec_sol={result['dec_overall_solution_pct']:.4f}% | fit={t_fit:.2f}s pred36={t_pred:.2f}s "
        f"| mono={mono_v} neg={neg_v} bound={bound_v} night={night_v} leak={leak_diff} shuf={shuf_diff}"
    )


if __name__ == "__main__":
    main()
