"""第三题 TimeXer-HMM 打包接口全套工程自测脚本。

检查项目：
  1. 数值一致性：在 F5 冻结划分（B2 89 天 × 3 站 = 267 例）上对比 solution.py 与 exp_q3_joint_timexer.py。
  2. 防未来信息泄漏：篡改 history 中的未来行及非本样本列，确认输出差严格为 0.0 MW。
  3. 物理单调性（21 点导数）与输出合法性（(96,) 有限值、夜间归零、容量上限）。
  4. 单线程 CPU 耗时：fit(全年 365 天) + 36 次 predict。
  5. 原版 run.py 本地 12 月 12 例自测结果与分站/单日剖析（严禁据此回调超参！）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STUDENT_DIR = ROOT / "Wanxiang_PV_Student"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(STUDENT_DIR))
sys.path.insert(0, str(OUT))

import solution  # noqa: E402
import exp_agy as ea  # noqa: E402
import exp_q3_joint_timexer as ej  # noqa: E402


def main() -> None:
    frames, _ = ea.load_jan_nov_frames()
    tr_f5 = pd.concat([frames[s].iloc[: 237 * 96] for s in ea.SITES], ignore_index=True)

    # 1. F5 冻结划分：与实验脚本逐点一致性核对
    t_fit_f5 = time.perf_counter()
    model_f5 = solution.fit(tr_f5.copy())
    fit_f5_s = time.perf_counter() - t_fit_f5

    # 重算实验脚本 F5 预测
    phys_beta, data_s, d4_w = {}, {}, {}
    for s in ea.SITES:
        df = frames[s]
        df_tr = df.iloc[: 237 * 96]
        beta, _ = ea.fit_phys_3p_site(
            df_tr["lmd_ghi"].to_numpy(float),
            df_tr["lmd_temp"].to_numpy(float),
            df_tr["power_mw"].to_numpy(float) / ea.CAPS[s],
        )
        gcp = ea.fit_clear_sky_site(df_tr)
        phys_beta[s] = beta
        n_d = len(df) // 96
        gc = ea.gclear_values(gcp, df["time"]).reshape(n_d, 96)
        lmd = df["lmd_ghi"].to_numpy(float).reshape(n_d, 96)
        nwp = df["nwp_ghi"].to_numpy(float).reshape(n_d, 96)
        tmp = df["nwp_temp"].to_numpy(float).reshape(n_d, 96)
        pf = (df["power_mw"].to_numpy(float) / ea.CAPS[s]).reshape(n_d, 96)
        p_clr = ea.apply_phys_3p_frac(beta, gc.ravel(), tmp.ravel()).reshape(n_d, 96)
        p_nwp = ea.apply_phys_3p_frac(beta, nwp.ravel(), tmp.ravel()).reshape(n_d, 96)
        dg = np.maximum(gc.sum(1), 1000.0)
        drg = np.maximum(gc.mean(1), 100.0)
        k_nwp = nwp.sum(1) / dg
        d4_w[s] = np.column_stack([lmd.sum(1) / dg, np.std(np.diff(lmd, axis=1), axis=1) / drg, k_nwp, np.std(np.diff(nwp, axis=1), axis=1) / drg])
        data_s[s] = (gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp)

    pool = np.vstack([d4_w[s][:237] for s in ea.SITES])
    mz = pool.mean(0)
    sz = pool.std(0)
    z4 = {s: (d4_w[s] - mz) / sz for s in ea.SITES}
    pi, A, mu, cov = ej.fit_shared_hmm_nd(z4, 237, K=3, n_iter=30)

    idx_tr = np.arange(7, 237)
    Xs, ys = [], []
    for s in ea.SITES:
        gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp = data_s[s]
        win = idx_tr[:, None] - np.arange(7, 0, -1)[None, :]
        km, kmn, w, _, _ = ej.filter_hmm(pi, A, mu, cov, z4[s][win], z4[s][idx_tr, 2:4], mz[0], sz[0])
        sc = np.clip(km / np.maximum(k_nwp[idx_tr], 0.15), 0.35, 2.2)[:, None]
        gb = np.where(nwp[idx_tr] <= 0.0, 0.0, np.clip(sc * nwp[idx_tr], 0.0, 1.25 * np.maximum(gc[idx_tr], 100.0)))
        p0 = ea.apply_phys_3p_frac(phys_beta[s], gb.ravel(), tmp[idx_tr].ravel()).reshape(len(idx_tr), 96)
        F = ej.build_cross_tokens(km, kmn, w, p_nwp[idx_tr], p_clr[idx_tr], k_nwp[idx_tr], mode="proposed_10")
        m = nwp[idx_tr] > 0.0
        Xs.append(F[m])
        ys.append((pf[idx_tr] - p0)[m])
    theta_ref = ej.fit_l1_resid(np.vstack(Xs), np.concatenate(ys), l2=ej.L1_L2_REG, eps=ej.L1_EPS)

    max_abs_diff = 0.0
    night_viol = 0
    bound_viol = 0
    t_pred_b2 = time.perf_counter()
    for s in ea.SITES:
        gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp = data_s[s]
        idx_b2 = np.array(ea.B2_DAYS)
        win = idx_b2[:, None] - np.arange(7, 0, -1)[None, :]
        km, kmn, w, _, _ = ej.filter_hmm(pi, A, mu, cov, z4[s][win], z4[s][idx_b2, 2:4], mz[0], sz[0])
        sc = np.clip(km / np.maximum(k_nwp[idx_b2], 0.15), 0.35, 2.2)[:, None]
        gb = np.where(nwp[idx_b2] <= 0.0, 0.0, np.clip(sc * nwp[idx_b2], 0.0, 1.25 * np.maximum(gc[idx_b2], 100.0)))
        p0 = ea.apply_phys_3p_frac(phys_beta[s], gb.ravel(), tmp[idx_b2].ravel()).reshape(len(idx_b2), 96)
        F = ej.build_cross_tokens(km, kmn, w, p_nwp[idx_b2], p_clr[idx_b2], k_nwp[idx_b2], mode="proposed_10")
        ref_mw = np.where(nwp[idx_b2] <= 0.0, 0.0, np.clip(p0 + F @ theta_ref, 0.0, 1.0)) * ea.CAPS[s]

        df = frames[s]
        for j, d_idx in enumerate(ea.B2_DAYS):
            h = df.iloc[(d_idx - 7) * 96 : d_idx * 96].copy()
            f = df.iloc[d_idx * 96 : (d_idx + 1) * 96, :5].copy()
            pred = solution.predict(model_f5, h, f)
            assert pred.shape == (96,) and np.all(np.isfinite(pred))
            diff = float(np.max(np.abs(pred - ref_mw[j])))
            max_abs_diff = max(max_abs_diff, diff)
            night_viol += int(np.sum(np.abs(pred[f["nwp_ghi"].to_numpy() <= 0.0]) > 0.0))
            bound_viol += int(np.sum((pred < 0.0) | (pred > ea.CAPS[s])))
    pred_b2_s = time.perf_counter() - t_pred_b2

    # 2. 防未来信息泄漏校验（在 history 末尾拼接假未来行 + 打乱 forecast 顺序）
    s_test = "A"
    df_a = frames[s_test]
    h_base = df_a.iloc[250 * 96 : 257 * 96].copy()
    f_base = df_a.iloc[257 * 96 : 258 * 96, :5].copy()
    p_base = solution.predict(model_f5, h_base, f_base)

    # 拼接预测日假实测行
    h_leak = pd.concat([h_base, df_a.iloc[257 * 96 : 258 * 96].assign(lmd_ghi=999.0, power_mw=8.0)], ignore_index=True)
    p_leak = solution.predict(model_f5, h_leak, f_base)
    leak_diff = float(np.max(np.abs(p_leak - p_base)))

    # 打乱 forecast 行序检验还原性
    perm = np.random.default_rng(42).permutation(96)
    f_shuf = f_base.iloc[perm].reset_index(drop=True)
    p_shuf = solution.predict(model_f5, h_base, f_shuf)
    inv_diff = float(np.max(np.abs(p_shuf - p_base[perm])))

    # 3. 全年 365 天拟合 + 36 次预测单线程耗时基准
    full_train = pd.read_csv(STUDENT_DIR / "train.csv", parse_dates=["time"])
    t_full0 = time.perf_counter()
    model_full = solution.fit(full_train.copy())
    fit_365_s = time.perf_counter() - t_full0

    t_p36 = time.perf_counter()
    for s in ea.SITES:
        ds = full_train[full_train["site"] == s].reset_index(drop=True)
        for i in range(12):
            d_end = 365 - i
            h = ds.iloc[(d_end - 8) * 96 : (d_end - 1) * 96].copy()
            f = ds.iloc[(d_end - 1) * 96 : d_end * 96, :5].copy()
            out = solution.predict(model_full, h, f)
            assert out.shape == (96,) and np.all(np.isfinite(out))
    pred_36_s = time.perf_counter() - t_p36

    # 4. 物理单调性 21 点检查（3 站 × 7 个光照点 × 5 温度? 使用 solution 内 10 边界点 + 细网格 21 点）
    mono_viol_21 = 0
    g_grid = np.linspace(0.0, 1.1, 21)
    for s in ea.SITES:
        b = model_full["phys_beta"][s]
        for T in (-5.0, 15.0, 25.0, 35.0):
            deriv = b[0] + b[1] * (T - 25.0) + 2.0 * b[2] * g_grid
            mono_viol_21 += int(np.sum(deriv < 0.0))

    # 5. 运行原版 run.py 本地 12 月 12 例自测 + 记录分站与单日明细
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "run.py"],
        cwd=str(STUDENT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    run_py_out = proc.stdout.strip()

    cutoff = full_train["time"].min() + pd.Timedelta(days=365 - 32)
    m_dec = solution.fit(full_train[full_train["time"] < cutoff].copy())
    dec_detail = {}
    site_naive, site_sol = {}, {}
    for site, d in full_train[full_train["time"] >= cutoff].groupby("site"):
        cap = float(d["capacity_mw"].iloc[0])
        naive_errs, sol_errs, sol_biases = [], [], []
        days_info = []
        for i in range(4):
            c = d.iloc[i * 768 : (i + 1) * 768]
            h, f, truth = c.iloc[:-96], c.iloc[-96:, :5], c.iloc[-96:]
            y = truth["power_mw"].to_numpy(float)
            p_n = h["power_mw"].to_numpy(float)[-96:]
            p_s = solution.predict(m_dec, h.copy(), f.copy())
            en = float(np.mean(np.abs(p_n - y)) / cap * 100.0)
            es = float(np.mean(np.abs(p_s - y)) / cap * 100.0)
            bs = float(np.mean(p_s - y) / cap * 100.0)
            naive_errs.append(en)
            sol_errs.append(es)
            sol_biases.append(bs)
            days_info.append({
                "case_id": f"{site}{i + 1:02d}",
                "date": str(truth["time"].iloc[0].date()),
                "naive_nMAE_pct": en,
                "solution_nMAE_pct": es,
                "solution_bias_pct": bs,
            })
        site_naive[site] = float(np.mean(naive_errs))
        site_sol[site] = float(np.mean(sol_errs))
        dec_detail[site] = {
            "naive_nMAE_pct": site_naive[site],
            "solution_nMAE_pct": site_sol[site],
            "cases": days_info,
        }

    result = {
        "model_name": model_full["model_name"],
        "parity_b2_max_abs_diff_mw": max_abs_diff,
        "night_violations": night_viol,
        "bound_violations": bound_viol,
        "future_leak_max_diff_mw": leak_diff,
        "forecast_shuffle_max_diff_mw": inv_diff,
        "mono_violations_21grid": mono_viol_21,
        "runtime_single_thread": {
            "f5_fit_s": fit_f5_s,
            "b2_267_pred_s": pred_b2_s,
            "full_365_fit_s": fit_365_s,
            "full_36_pred_s": pred_36_s,
            "full_total_s": fit_365_s + pred_36_s,
        },
        "full_365_hmm_audit": model_full["audit"]["hmm_audit"],
        "full_365_A": model_full["hmm"]["A"].tolist(),
        "full_365_mu0_orig": model_full["audit"]["hmm_audit"]["mu0_orig"],
        "full_365_theta_l2": model_full["audit"]["theta_l2_norm"],
        "dec_run_py_stdout": run_py_out,
        "dec_overall_naive_pct": float(np.mean(list(site_naive.values()))),
        "dec_overall_solution_pct": float(np.mean(list(site_sol.values()))),
        "dec_by_site": dec_detail,
    }
    out_path = OUT / "stage2_joint_result.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 第三题 TimeXer-HMM 打包接口全套工程自测 ===")
    print(f"F5 B2(267例) 逐点最大差     : {max_abs_diff:.3e} MW")
    print(f"防未来泄漏篡改最大差         : {leak_diff:.3e} MW")
    print(f"预测行序打乱还原最大差       : {inv_diff:.3e} MW")
    print(f"夜间归零/容量越界/单调违背   : {night_viol} / {bound_viol} / {mono_viol_21}")
    print(f"单线程耗时 (365d fit + 36例) : {fit_365_s:.2f}s + {pred_36_s:.2f}s = {fit_365_s + pred_36_s:.2f}s")
    print(f"原版 run.py 输出:\n{run_py_out}")
    for s in ea.SITES:
        print(f"  12月 {s}站: Naive={dec_detail[s]['naive_nMAE_pct']:.4f}% -> Solution={dec_detail[s]['solution_nMAE_pct']:.4f}% | "
              + ", ".join(f"{c['date'][-5:]}({c['solution_bias_pct']:+.2f}%)" for c in dec_detail[s]["cases"]))
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
