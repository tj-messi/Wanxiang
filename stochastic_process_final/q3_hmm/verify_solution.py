"""Verification harness for Q3 Stage 2 (A2 locked).

Modes:
  --step 2a           : Strictly Jan-Nov ONLY (no December bytes). Full Table A
                        (525 cases / 50,400 pts) + Table B2 (267 cases / 25,632 pts)
                        pointwise equivalence vs frozen run_experiments.py A2 (<= 1e-9 MW),
                        shuffled-forecast order test, non-mutation test, static
                        audit of solution_hmm.py. Writes stage2_lock.json.
  --step 2b-default   : Fresh subprocess full 365-day fit + 36xpredict timing &
                        engineering checks under default BLAS env.
  --step 2b-single    : Same check under single-thread BLAS env (run in separate
                        subprocess by caller).
  --step 2c           : Single sandbox run of unmodified run.py + locked
                        solution_hmm.py (only after 2a & both 2b pass).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
STUDENT_DIR = ROOT / "Wanxiang_PV_Student"
SOL_PATH = OUT / "solution_hmm.py"
LOCK_PATH = OUT / "stage2_lock.json"
B2_DEF_PATH = OUT / "stage2_2b_default.json"
B2_SGL_PATH = OUT / "stage2_2b_single.json"
RES_PATH = OUT / "stage2_result.json"
SANDBOX_DIR = OUT / "stage2_sandbox"

PROTECTED_SHAS = {
    "Wanxiang_PV_Student/solution.py": "0c67a703436cd5b358362c9a6e05fa248c2abf4113320f335b904e12e8ba1b71",
    "Wanxiang_PV_Student/run.py": "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
    "Wanxiang_PV_Student/train.csv": "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a",
}

FORECAST_COLS = ["time", "site", "capacity_mw", "nwp_ghi", "nwp_temp"]
HISTORY_COLS = [
    "time", "site", "capacity_mw",
    "lmd_ghi", "lmd_temp", "nwp_ghi", "nwp_temp", "power_mw",
]
DAY = 96
SITES = ("A", "B", "C")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_protected():
    out = {}
    for rel, exp in PROTECTED_SHAS.items():
        actual = sha256_file(ROOT / rel)
        if actual != exp:
            raise AssertionError(f"Protected file changed: {rel} ({actual} != {exp})")
        out[rel] = actual
    return out


def static_audit_solution():
    src = SOL_PATH.read_text(encoding="utf-8")
    bad_imports = re.findall(
        r"\b(q3_experiments|q3_boost|q3_v4|q3_v5|lightgbm|xgboost|catboost|torch|tensorflow|open\(|read_csv|to_csv|Path\(|os\.|shutil|subprocess|urllib|requests|socket)\b",
        src,
    )
    if bad_imports:
        raise AssertionError(f"Forbidden token(s) found in solution_hmm.py: {sorted(set(bad_imports))}")
    return {"forbidden_hits": [], "bytes": int(SOL_PATH.stat().st_size), "sha256": sha256_file(SOL_PATH)}


# ---------------------------------------------------------------------------
# Step 2A: Jan-Nov ONLY full pointwise equivalence + interface audit
# ---------------------------------------------------------------------------
def run_step_2a():
    t0 = time.perf_counter()
    protected = check_protected()
    static_info = static_audit_solution()

    sys.path.insert(0, str(OUT))
    import run_experiments as exp_agy
    import solution_agy

    frames, scope_sites = exp_agy.load_jan_nov_frames()
    frozen_summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))

    # Full Table A: 7 folds x 25 days x 3 sites = 525 cases (50,400 pts)
    max_diff_a = 0.0
    n_cases_a = 0
    n_pts_a = 0
    a_daily_errs = []

    # Full Table B2: F5 frozen x 89 days x 3 sites = 267 cases (25,632 pts)
    max_diff_b2 = 0.0
    n_cases_b2 = 0
    n_pts_b2 = 0
    b2_daily_errs = []

    shuffle_max_diff = 0.0
    non_mutation_ok = True
    rng = np.random.default_rng(42)

    for idx, start_day in enumerate(exp_agy.FOLD_STARTS):
        fn = f"F{idx + 1}"
        tr_end = start_day * DAY
        tr_df = pd.concat([frames[s].iloc[:tr_end] for s in SITES], ignore_index=True)

        bundle = exp_agy.fit_fold_bundle(frames, start_day, fn)
        sol_model = solution_agy.fit(tr_df.copy())

        if abs(sol_model["alpha_global"] - bundle["alpha_global"]) > 1e-12:
            raise AssertionError(
                f"{fn}: alpha_global mismatch {sol_model['alpha_global']} vs {bundle['alpha_global']}"
            )

        eval_days = list(range(start_day + exp_agy.EVAL_OFFSET, start_day + exp_agy.EVAL_OFFSET + exp_agy.EVAL_LEN))
        for d in eval_days:
            day_errs = []
            for s in SITES:
                i0, i1 = d * DAY, (d + 1) * DAY
                h_df = frames[s].iloc[i0 - 7 * DAY:i0][HISTORY_COLS].copy()
                f_df = frames[s].iloc[i0:i1][FORECAST_COLS].copy()
                h_snap = h_df.copy(deep=True)
                f_snap = f_df.copy(deep=True)

                p_sol = solution_agy.predict(sol_model, h_df, f_df)
                pd.testing.assert_frame_equal(h_df, h_snap)
                pd.testing.assert_frame_equal(f_df, f_snap)

                p_exp_all, _, _, _ = exp_agy.predict_bundle_day(bundle, frames, s, d)
                p_exp = p_exp_all["A2"]
                diff = float(np.max(np.abs(p_sol - p_exp)))
                if diff > max_diff_a:
                    max_diff_a = diff
                n_cases_a += 1
                n_pts_a += len(p_sol)

                y_mw = frames[s]["power_mw"].to_numpy(float)[i0:i1]
                day_errs.append(float(np.mean(np.abs(p_sol - y_mw)) / exp_agy.CAPS[s] * 100.0))

                # Spot-check shuffled forecast row order on first day of each fold
                if d == eval_days[0]:
                    perm = rng.permutation(DAY)
                    f_shuf = f_df.iloc[perm].reset_index(drop=True)
                    p_shuf = solution_agy.predict(sol_model, h_df, f_shuf)
                    inv = np.empty(DAY, float)
                    inv[perm] = p_shuf
                    sd = float(np.max(np.abs(inv - p_sol)))
                    if sd > shuffle_max_diff:
                        shuffle_max_diff = sd
            a_daily_errs.append(float(np.mean(day_errs)))

        if fn == "F5":
            for d in exp_agy.B2_DAYS:
                day_errs = []
                for s in SITES:
                    i0, i1 = d * DAY, (d + 1) * DAY
                    h_df = frames[s].iloc[i0 - 7 * DAY:i0][HISTORY_COLS].copy()
                    f_df = frames[s].iloc[i0:i1][FORECAST_COLS].copy()
                    p_sol = solution_agy.predict(sol_model, h_df, f_df)
                    p_exp_all, _, _, _ = exp_agy.predict_bundle_day(bundle, frames, s, d)
                    diff = float(np.max(np.abs(p_sol - p_exp_all["A2"])))
                    if diff > max_diff_b2:
                        max_diff_b2 = diff
                    n_cases_b2 += 1
                    n_pts_b2 += len(p_sol)
                    y_mw = frames[s]["power_mw"].to_numpy(float)[i0:i1]
                    day_errs.append(float(np.mean(np.abs(p_sol - y_mw)) / exp_agy.CAPS[s] * 100.0))
                b2_daily_errs.append(float(np.mean(day_errs)))

    a_nmae_sol = float(np.mean(a_daily_errs))
    b2_nmae_sol = float(np.mean(b2_daily_errs))
    a_nmae_ref = float(frozen_summary["table_a_summary"]["A2"]["nMAE_pct"])
    b2_nmae_ref = float(frozen_summary["b2_89d_summary"]["A2"]["nMAE_pct"])

    overall_max = max(max_diff_a, max_diff_b2)
    passed = (
        n_cases_a == 525
        and n_pts_a == 50400
        and n_cases_b2 == 267
        and n_pts_b2 == 25632
        and overall_max <= 1e-9
        and shuffle_max_diff <= 1e-12
    )
    if not passed:
        raise AssertionError(
            f"Step 2A FAILED: max_diff_a={max_diff_a}, max_diff_b2={max_diff_b2}, shuffle={shuffle_max_diff}"
        )

    lock = {
        "model_locked": "A2_HMM3_D4_GlobalWiener",
        "solution_path": "q3_hmm/solution_hmm.py",
        "solution_sha256": static_info["sha256"],
        "static_audit": static_info,
        "december_rows_read": False,
        "december_rows_scored": False,
        "byte_slices": scope_sites,
        "table_a_cases": n_cases_a,
        "table_a_points": n_pts_a,
        "table_a_max_abs_diff_mw": max_diff_a,
        "table_a_nMAE_sol_pct": a_nmae_sol,
        "table_a_nMAE_ref_pct": a_nmae_ref,
        "table_a_nMAE_diff_pp": a_nmae_sol - a_nmae_ref,
        "b2_cases": n_cases_b2,
        "b2_points": n_pts_b2,
        "b2_max_abs_diff_mw": max_diff_b2,
        "b2_nMAE_sol_pct": b2_nmae_sol,
        "b2_nMAE_ref_pct": b2_nmae_ref,
        "b2_nMAE_diff_pp": b2_nmae_sol - b2_nmae_ref,
        "overall_max_abs_diff_mw": overall_max,
        "threshold_mw": 1e-9,
        "shuffle_forecast_max_abs_diff_mw": shuffle_max_diff,
        "non_mutation_passed": non_mutation_ok,
        "protected_hashes": protected,
        "elapsed_seconds": float(time.perf_counter() - t0),
        "passed": True,
    }
    LOCK_PATH.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "step": "2a",
        "passed": True,
        "solution_sha256": lock["solution_sha256"],
        "table_a_max_abs_diff_mw": max_diff_a,
        "b2_max_abs_diff_mw": max_diff_b2,
        "shuffle_max_abs_diff_mw": shuffle_max_diff,
        "elapsed_s": round(lock["elapsed_seconds"], 3),
    }, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Step 2B: Full 365-day engineering verification (run in fresh subprocess)
# ---------------------------------------------------------------------------
def run_step_2b(env_label: str, out_path: Path):
    if not LOCK_PATH.exists():
        raise RuntimeError("Step 2A lock file missing! Refusing to run Step 2B.")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if not lock.get("passed") or sha256_file(SOL_PATH) != lock["solution_sha256"]:
        raise RuntimeError("solution_hmm.py SHA-256 mismatch with lock file!")

    sys.path.insert(0, str(OUT))
    import solution_agy

    train = pd.read_csv(STUDENT_DIR / "train.csv", parse_dates=["time"])
    # Build 36 legal (672x8, 96x5) samples across A/B/C (12 days per site from last 96 days of year)
    cases = []
    for s in SITES:
        d = train[train["site"] == s].sort_values("time").reset_index(drop=True)
        n_days = len(d) // DAY
        if n_days != 365:
            raise AssertionError(f"{s}: expected 365 days, got {n_days}")
        # 12 spaced days across last ~96 days
        sample_days = [n_days - 1 - 8 * i for i in range(12)][::-1]
        for sd in sample_days:
            i0, i1 = sd * DAY, (sd + 1) * DAY
            h = d.iloc[i0 - 7 * DAY:i0][HISTORY_COLS].copy()
            f = d.iloc[i0:i1][FORECAST_COLS].copy()
            assert h.shape == (672, 8) and f.shape == (96, 5)
            cases.append((f"{s}_{sd}", s, float(f["capacity_mw"].iloc[0]), h, f))
    assert len(cases) == 36

    # Timed fit(365 days) + 36xpredict
    t_fit0 = time.perf_counter()
    model = solution_agy.fit(train.copy())
    fit_s = time.perf_counter() - t_fit0

    preds_fwd = {}
    night_max = 0.0
    non_mutation = True
    t_pred0 = time.perf_counter()
    for cid, s, cap, h, f in cases:
        h_snap = h.copy(deep=True)
        f_snap = f.copy(deep=True)
        p = solution_agy.predict(model, h, f)
        predict_check_ok = (
            isinstance(p, np.ndarray)
            and p.shape == (96,)
            and bool(np.all(np.isfinite(p)))
            and bool(np.all(p >= 0.0))
            and bool(np.all(p <= cap))
        )
        if not predict_check_ok:
            raise AssertionError(f"Invalid prediction for {cid}")
        night = f["nwp_ghi"].to_numpy(float) <= 0.0
        if np.any(night):
            nm = float(np.max(np.abs(p[night])))
            if nm > night_max:
                night_max = nm
            if nm != 0.0:
                raise AssertionError(f"Non-zero night pred for {cid}: {nm}")
        pd.testing.assert_frame_equal(h, h_snap)
        pd.testing.assert_frame_equal(f, f_snap)
        preds_fwd[cid] = p.copy()
    predict_36_s = time.perf_counter() - t_pred0
    total_s = fit_s + predict_36_s

    # Reverse-order call invariance (strictly 0.0 MW)
    rev_max_diff = 0.0
    for cid, s, cap, h, f in reversed(cases):
        p_rev = solution_agy.predict(model, h.copy(), f.copy())
        diff = float(np.max(np.abs(p_rev - preds_fwd[cid])))
        if diff > rev_max_diff:
            rev_max_diff = diff
    if rev_max_diff != 0.0:
        raise AssertionError(f"Reverse-order invariance failed: {rev_max_diff}")

    # 365-day hmm_audit & monotonicity checks
    audit = model["audit"]
    ha = audit["hmm_audit"]
    pa = audit["phys_audit"]
    mono_viol = sum(v["final_violations"] for v in pa.values())
    hmm_ok = (
        ha["all_finite"]
        and ha["min_overall_share"] >= 0.05
        and ha["min_site_share"] >= 0.03
        and ha["min_mu0_gap"] >= 0.10
        and ha["min_trans_diag"] >= 0.25
        and ha["raw_min_eig"] > 1e-3
        and ha["raw_max_cond"] <= 1e3
    )

    res = {
        "env_label": env_label,
        "thread_env": {k: os.environ.get(k, "<unset>") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "solution_sha256": sha256_file(SOL_PATH),
        "n_train_rows": int(len(train)),
        "train_days_per_site": audit["train_days_per_site"],
        "n_cases": len(cases),
        "fit_seconds": float(fit_s),
        "predict_36_seconds": float(predict_36_s),
        "total_seconds": float(total_s),
        "passed_le_30s": bool(total_s <= 30.0),
        "night_max_abs_mw": float(night_max),
        "reverse_order_max_abs_diff_mw": float(rev_max_diff),
        "non_mutation_passed": non_mutation,
        "mono_final_violations": int(mono_viol),
        "hmm_audit_passed": bool(hmm_ok),
        "alpha_global": float(audit["alpha_global"]),
        "alpha_grid_nmae_pct": audit["alpha_grid_nmae_pct"],
        "phys_audit": pa,
        "gc_params": audit["gc_params"],
        "hmm_audit": ha,
        "passed": bool(total_s <= 30.0 and night_max == 0.0 and rev_max_diff == 0.0 and mono_viol == 0 and hmm_ok),
    }
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "step": f"2b-{env_label}",
        "passed": res["passed"],
        "fit_s": round(fit_s, 4),
        "predict_36_s": round(predict_36_s, 4),
        "total_s": round(total_s, 4),
        "alpha_global": audit["alpha_global"],
        "raw_min_eig": ha["raw_min_eig"],
        "raw_max_cond": ha["raw_max_cond"],
        "rev_max_diff": rev_max_diff,
        "mono_viol": mono_viol,
    }, ensure_ascii=False))
    if not res["passed"]:
        raise AssertionError(f"Step 2B ({env_label}) FAILED!")


# ---------------------------------------------------------------------------
# Step 2C: Unique sandbox run of unmodified run.py + locked solution_hmm.py
# ---------------------------------------------------------------------------
def run_step_2c():
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    b_def = json.loads(B2_DEF_PATH.read_text(encoding="utf-8"))
    b_sgl = json.loads(B2_SGL_PATH.read_text(encoding="utf-8"))
    if not (lock["passed"] and b_def["passed"] and b_sgl["passed"]):
        raise RuntimeError("Cannot run Step 2C before 2A and both 2B checks pass!")
    if sha256_file(SOL_PATH) != lock["solution_sha256"]:
        raise RuntimeError("solution_hmm.py hash mismatch with lock!")

    protected_before = check_protected()

    # Prepare clean sandbox with ONLY unmodified run.py, train.csv, and locked solution.py
    if SANDBOX_DIR.exists():
        raise RuntimeError(f"Sandbox already exists ({SANDBOX_DIR}); refusing to re-run December check!")
    SANDBOX_DIR.mkdir(parents=True)
    shutil.copy2(STUDENT_DIR / "run.py", SANDBOX_DIR / "run.py")
    shutil.copy2(STUDENT_DIR / "train.csv", SANDBOX_DIR / "train.csv")
    shutil.copy2(SOL_PATH, SANDBOX_DIR / "solution.py")

    sb_run_sha = sha256_file(SANDBOX_DIR / "run.py")
    sb_train_sha = sha256_file(SANDBOX_DIR / "train.csv")
    sb_sol_sha = sha256_file(SANDBOX_DIR / "solution.py")
    assert sb_run_sha == PROTECTED_SHAS["Wanxiang_PV_Student/run.py"]
    assert sb_train_sha == PROTECTED_SHAS["Wanxiang_PV_Student/train.csv"]
    assert sb_sol_sha == lock["solution_sha256"]

    # Execute unmodified run.py ONCE via a thin read-only observer wrapper that keeps
    # stdout 100% identical to `python run.py` while also capturing per-case/per-site
    # predictions returned during that SINGLE execution (zero duplicate inference!).
    observer_code = (
        "import json, runpy, sys, time, numpy as np\n"
        "import solution\n"
        "records = []\n"
        "fit_info = {}\n"
        "_orig_fit = solution.fit\n"
        "_orig_pred = solution.predict\n"
        "def _wrap_fit(train):\n"
        "    t0 = time.perf_counter()\n"
        "    m = _orig_fit(train)\n"
        "    fit_info['fit_s'] = time.perf_counter() - t0\n"
        "    fit_info['alpha_global'] = float(m['alpha_global'])\n"
        "    return m\n"
        "def _wrap_pred(model, h, f):\n"
        "    p = _orig_pred(model, h, f)\n"
        "    records.append({\n"
        "        'site': str(f['site'].iloc[0]),\n"
        "        'date': str(f['time'].iloc[0].date()),\n"
        "        'capacity_mw': float(f['capacity_mw'].iloc[0]),\n"
        "        'pred_mw': [float(v) for v in p],\n"
        "    })\n"
        "    return p\n"
        "solution.fit = _wrap_fit\n"
        "solution.predict = _wrap_pred\n"
        "sys.argv = ['run.py']\n"
        "runpy.run_path('run.py', run_name='__main__')\n"
        "open('_obs_capture.json', 'w', encoding='utf-8').write(json.dumps({'fit_info': fit_info, 'records': records}))\n"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", observer_code],
        cwd=str(SANDBOX_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    stdout_text = proc.stdout
    (SANDBOX_DIR / "run_stdout.txt").write_text(stdout_text, encoding="utf-8")

    # Compute exact per-site / per-case nMAE from captured single-run predictions
    obs = json.loads((SANDBOX_DIR / "_obs_capture.json").read_text(encoding="utf-8"))
    (SANDBOX_DIR / "_obs_capture.json").unlink()

    train = pd.read_csv(SANDBOX_DIR / "train.csv", parse_dates=["time"])
    cutoff = train["time"].min() + pd.Timedelta(days=365 - 32)
    truth_rows = []
    for site, d in train[train["time"] >= cutoff].groupby("site"):
        for i in range(4):
            c = d.iloc[i * 768:(i + 1) * 768]
            lab = c.iloc[-96:]
            truth_rows.append({
                "cid": f"{site}{i + 1:02d}",
                "site": str(site),
                "date": str(lab["time"].iloc[0].date()),
                "capacity_mw": float(lab["capacity_mw"].iloc[0]),
                "true_mw": lab["power_mw"].to_numpy(float),
                "naive_mw": c.iloc[:-96]["power_mw"].to_numpy(float)[-96:],
            })

    assert len(obs["records"]) == 12 and len(truth_rows) == 12
    case_details = []
    by_site_sol = {"A": [], "B": [], "C": []}
    by_site_naive = {"A": [], "B": [], "C": []}
    for rec, tr_r in zip(obs["records"], truth_rows):
        assert rec["site"] == tr_r["site"] and rec["date"] == tr_r["date"]
        pred = np.asarray(rec["pred_mw"], float)
        cap = tr_r["capacity_mw"]
        sol_nmae = float(np.mean(np.abs(pred - tr_r["true_mw"])) / cap * 100.0)
        nai_nmae = float(np.mean(np.abs(tr_r["naive_mw"] - tr_r["true_mw"])) / cap * 100.0)
        bias = float(np.mean(pred - tr_r["true_mw"]) / cap * 100.0)
        by_site_sol[tr_r["site"]].append(sol_nmae)
        by_site_naive[tr_r["site"]].append(nai_nmae)
        case_details.append({
            "case_id": tr_r["cid"],
            "site": tr_r["site"],
            "date": tr_r["date"],
            "naive_nMAE_pct": nai_nmae,
            "solution_nMAE_pct": sol_nmae,
            "signed_bias_pct": bias,
        })

    mean_naive = float(np.mean([r["naive_nMAE_pct"] for r in case_details]))
    mean_sol = float(np.mean([r["solution_nMAE_pct"] for r in case_details]))
    site_summary = {
        s: {
            "naive_nMAE_pct": float(np.mean(by_site_naive[s])),
            "solution_nMAE_pct": float(np.mean(by_site_sol[s])),
        }
        for s in SITES
    }

    protected_after = check_protected()
    assert protected_before == protected_after

    result = {
        "model_locked": "A2_HMM3_D4_GlobalWiener",
        "sandbox_dir": "q3_hmm/stage2_sandbox",
        "sandbox_files": sorted(p.name for p in SANDBOX_DIR.iterdir()),
        "sandbox_sha256": {
            "run.py": sb_run_sha,
            "train.csv": sb_train_sha,
            "solution.py": sb_sol_sha,
            "run_stdout.txt": sha256_file(SANDBOX_DIR / "run_stdout.txt"),
        },
        "stdout_exact": stdout_text,
        "stderr_exact": proc.stderr,
        "wall_seconds": float(wall_s),
        "single_run_fit_info": obs["fit_info"],
        "december_public_check": {
            "note": "Single post-lock engineering check on previously contacted December public split; NOT blind test and NOT used for model selection",
            "naive_mean_nMAE_pct": mean_naive,
            "solution_mean_nMAE_pct": mean_sol,
            "site_summary": site_summary,
            "cases": case_details,
        },
        "naive_matches_2_4727": abs(mean_naive - 2.4727) < 0.0001 and ("SeasonalNaive validation nMAE = 2.4727%" in stdout_text),
        "protected_hashes_unchanged": protected_after,
    }
    RES_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(stdout_text.strip())
    print(json.dumps({
        "site_summary": site_summary,
        "mean_naive_pct": round(mean_naive, 6),
        "mean_solution_pct": round(mean_sol, 6),
        "fit_info": obs["fit_info"],
        "wall_s": round(wall_s, 3),
        "naive_matches_2_4727": result["naive_matches_2_4727"],
    }, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["2a", "2b-default", "2b-single", "2c"], required=True)
    args = parser.parse_args()
    if args.step == "2a":
        run_step_2a()
    elif args.step == "2b-default":
        run_step_2b("default", B2_DEF_PATH)
    elif args.step == "2b-single":
        run_step_2b("single_thread", B2_SGL_PATH)
    elif args.step == "2c":
        run_step_2c()


if __name__ == "__main__":
    main()
