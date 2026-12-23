"""第三题跨模态联合预测实验脚本（TimeXer-HMM）。

严格仅读取 2025 年 1–11 月字节切片（<= 2025-11-29 23:45:00），绝不读取或评估 12 月数据。
完全复用 exp_agy.py 的 7 折扩窗主验证（175 天 × 3 站 = 525 站日）及 F5 冻结检查 B1（12 天）/ B2（89 天）。
纯 CPU 单线程 BLAS，numpy/pandas/scipy/sklearn，seed=42。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf, logsumexp
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import exp_agy as ea  # noqa: E402

SEED = 42
DAY = 96
SITES = ea.SITES
CAPS = ea.CAPS
ALPHAS = ea.ALPHAS
BOOTSTRAP_B = 2000
BLOCK_LEN = 7
L1_EPS = 2e-4
L1_L2_REG = 1e-3

MODELS = [
    "B0_Naive",
    "B1_Ridge",
    "M1_TwoStage_CondHMM",
    "Abl_RawPowerHMM",
    "Abl_ConcatNoGate",
    "Abl_PatchOnlyGated",
    "Abl_TempHistDrift",
    "Proposed_TimeXerHMM",
]


def ma_slots(arr2d: np.ndarray, win: int) -> np.ndarray:
    """沿日内 96 时刻做边界填充滑动平均（严格单日内部操作，零跨日泄漏）。"""
    pad = win // 2
    p = np.pad(arr2d, ((0, 0), (pad, pad)), mode="edge")
    cs = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    return (cs[:, win:] - cs[:, :-win]) / float(win)


def fit_shared_hmm_nd(
    z_seqs: dict[str, np.ndarray],
    n_train_days: int,
    K: int = 3,
    n_iter: int = 30,
    reg: float = 1e-2,
    smooth_a: float = 0.1,
):
    """三站独立序列共享转移矩阵的多维高斯 HMM（确定性分位数初始化 + Baum-Welch EM）。"""
    seqs = [z_seqs[s][:n_train_days] for s in SITES]
    pooled = np.vstack(seqs)
    dim = pooled.shape[1]

    q33, q67 = np.quantile(pooled[:, 0], [1.0 / 3.0, 2.0 / 3.0])
    labels = np.where(pooled[:, 0] <= q33, 0, np.where(pooled[:, 0] <= q67, 1, 2))
    mu = np.zeros((K, dim), float)
    cov = np.zeros((K, dim, dim), float)
    eye_d = np.eye(dim, dtype=float)
    for k in range(K):
        idx = labels == k
        if idx.sum() < 5:
            idx = np.ones(len(pooled), dtype=bool)
        mu[k] = pooled[idx].mean(axis=0)
        c = np.cov(pooled[idx], rowvar=False)
        cov[k] = 0.5 * (c + c.T) + reg * eye_d

    pi = np.full(K, 1.0 / K, float)
    A = np.full((K, K), 0.30 / (K - 1), float)
    np.fill_diagonal(A, 0.70)

    for _ in range(n_iter):
        gammas = []
        xi_sum = np.zeros((K, K), float)
        pi_sum = np.zeros(K, float)
        log_pi = np.log(np.maximum(pi, 1e-15))
        log_A = np.log(np.maximum(A, 1e-15))
        for X in seqs:
            T = len(X)
            logB = np.column_stack([ea._log_mvnorm(X, mu[k], cov[k]) for k in range(K)])
            la = np.empty((T, K), float)
            la[0] = log_pi + logB[0]
            for t in range(1, T):
                la[t] = logsumexp(la[t - 1][:, None] + log_A, axis=0) + logB[t]
            ll = float(logsumexp(la[-1]))
            lb = np.zeros((T, K), float)
            for t in range(T - 2, -1, -1):
                lb[t] = logsumexp(log_A + logB[t + 1][None, :] + lb[t + 1][None, :], axis=1)
            g = np.exp(la + lb - ll)
            g /= g.sum(axis=1, keepdims=True)
            gammas.append(g)
            pi_sum += g[0]
            if T > 1:
                lxi = la[:-1, :, None] + log_A[None, :, :] + logB[1:, None, :] + lb[1:, None, :] - ll
                xi_sum += np.exp(lxi).sum(axis=0)
        G = np.vstack(gammas)
        nk = G.sum(axis=0) + 1e-12
        pi = (pi_sum + smooth_a) / float(np.sum(pi_sum + smooth_a))
        A = xi_sum + smooth_a
        A /= A.sum(axis=1, keepdims=True)
        for k in range(K):
            wk = G[:, k]
            mu[k] = (wk[:, None] * pooled).sum(axis=0) / nk[k]
            diff = pooled - mu[k]
            c = (diff.T * wk) @ diff / nk[k]
            cov[k] = 0.5 * (c + c.T) + reg * eye_d

    order = np.argsort(mu[:, 0])
    return pi[order], A[np.ix_(order, order)], mu[order], cov[order]


def filter_hmm(
    pi: np.ndarray,
    A: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    z_hist: np.ndarray,
    f_targ: np.ndarray,
    mz0: float,
    sz0: float,
):
    """因果 7 步前向滤波 + 目标日 2D 预报似然 → 后验权重 w、中位数 k_med 与均值 k_mean。"""
    N, L, D = z_hist.shape
    K = len(pi)
    log_pi = np.log(np.maximum(pi, 1e-15))
    log_A = np.log(np.maximum(A, 1e-15))
    flat = z_hist.reshape(N * L, D)
    logB = np.column_stack([ea._log_mvnorm(flat, mu[k], cov[k]) for k in range(K)]).reshape(N, L, K)
    la = log_pi[None, :] + logB[:, 0, :]
    la -= logsumexp(la, axis=1, keepdims=True)
    for t in range(1, L):
        la = logsumexp(la[:, :, None] + log_A[None, :, :], axis=1) + logB[:, t, :]
        la -= logsumexp(la, axis=1, keepdims=True)
    lpred = logsumexp(la[:, :, None] + log_A[None, :, :], axis=1)

    llik = np.empty((N, K), float)
    m_orig = np.empty((N, K), float)
    s_orig = np.empty((N, K), float)
    for k in range(K):
        s_ff = 0.5 * (cov[k, 2:4, 2:4] + cov[k, 2:4, 2:4].T)
        llik[:, k] = ea._log_mvnorm(f_targ, mu[k, 2:4], s_ff)
        s_yf = cov[k, 0, 2:4]
        gain = np.linalg.solve(s_ff, s_yf)
        vz = max(float(cov[k, 0, 0] - np.dot(s_yf, gain)), 1e-9)
        m_orig[:, k] = mz0 + sz0 * (mu[k, 0] + (f_targ - mu[k, 2:4]) @ gain)
        s_orig[:, k] = sz0 * math.sqrt(vz)

    lw = lpred + llik
    lw -= logsumexp(lw, axis=1, keepdims=True)
    w = np.exp(lw)
    w /= w.sum(axis=1, keepdims=True)

    lo = np.full(N, -0.5, float)
    hi = np.full(N, 2.0, float)
    s_safe = np.maximum(s_orig, 1e-6) * math.sqrt(2.0)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        cdf = np.sum(w * 0.5 * (1.0 + erf((mid[:, None] - m_orig) / s_safe)), axis=1)
        lo = np.where(cdf < 0.5, mid, lo)
        hi = np.where(cdf < 0.5, hi, mid)
    k_med = 0.5 * (lo + hi)
    k_mean = np.sum(w * m_orig, axis=1)
    return k_med, k_mean, w, m_orig, s_orig


def fit_l1_resid(X: np.ndarray, y_res: np.ndarray, l2: float = L1_L2_REG, eps: float = L1_EPS) -> np.ndarray:
    """Charbonnier 光滑 L1 + L2 正则优化（L-BFGS-B 解析梯度）。"""
    d = X.shape[1]
    inv_n = 1.0 / float(len(y_res))

    def fun_grad(theta: np.ndarray):
        r = X @ theta - y_res
        sq = np.sqrt(r * r + eps * eps)
        loss = float(np.mean(sq) + 0.5 * l2 * np.dot(theta, theta))
        grad = (X.T @ (r / sq)) * inv_n + l2 * theta
        return loss, grad

    res = minimize(fun_grad, np.zeros(d, float), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x.astype(float)


BASE_TOKEN_NAMES_10 = [
    "d_ma5", "d_ma13", "d_ma25", "d_sm", "p_vol",
    "s_noon", "s_am", "s_pm", "skew_tok", "ent_tok",
]


def build_cross_tokens(
    k_med: np.ndarray,
    k_mean: np.ndarray,
    w: np.ndarray,
    p_nwp: np.ndarray,
    p_clr: np.ndarray,
    k_nwp: np.ndarray,
    mode: str = "proposed_10",
    tmp_nwp: np.ndarray | None = None,
    y_prev_day: np.ndarray | None = None,
    y_prev_pm: np.ndarray | None = None,
) -> np.ndarray:
    """构造跨模态交互张量 (N, 96, D)。"""
    sc = np.clip(k_med / np.maximum(k_nwp, 0.15), 0.35, 2.2)[:, None]
    p_raw = sc * p_nwp
    p_ma5 = sc * ma_slots(p_nwp, 5)
    p_ma13 = sc * ma_slots(p_nwp, 13)
    p_ma25 = sc * ma_slots(p_nwp, 25)
    p_sm = k_med[:, None] * p_clr

    d_ma5 = p_ma5 - p_raw
    d_ma13 = p_ma13 - p_raw
    d_ma25 = p_ma25 - p_raw
    d_sm = p_sm - p_raw
    p_vol = np.abs(p_raw - p_ma13)

    slot = np.linspace(-1.0, 1.0, DAY)[None, :]
    s_noon = np.exp(-((slot - 0.0) / 0.25) ** 2) * p_clr
    s_am = np.exp(-((slot + 0.30) / 0.22) ** 2) * p_clr
    s_pm = np.exp(-((slot - 0.30) / 0.22) ** 2) * p_clr

    ent = (-np.sum(w * np.log(np.maximum(w, 1e-15)), axis=1))[:, None]
    skew_tok = (k_mean - k_med)[:, None] * p_clr
    ent_tok = ent * d_sm

    if mode == "patch_only_5":
        base = np.stack([d_ma5, d_ma13, d_ma25, d_sm, p_vol], axis=-1)
        return np.concatenate([base] + [w[:, k : k + 1, None] * base for k in range(3)], axis=-1)

    chans = [d_ma5, d_ma13, d_ma25, d_sm, p_vol, s_noon, s_am, s_pm, skew_tok, ent_tok]
    if mode == "temp_hist_drift":
        assert tmp_nwp is not None and y_prev_day is not None and y_prev_pm is not None
        t_tok = ((tmp_nwp - 20.0) / 15.0) * p_clr
        am_decay = np.exp(-np.maximum(slot + 0.5, 0.0) * 2.5)
        h_prev_am = (y_prev_pm[:, None] - k_med[:, None]) * p_clr * am_decay
        h_prev_day = (y_prev_day[:, None] - k_med[:, None]) * p_clr
        chans += [t_tok, h_prev_am, h_prev_day]

    base = np.stack(chans, axis=-1)
    if mode == "concat_nogate_10":
        return base
    # 分层 FiLM 门控：共享基 + 三态后验权重调制（10 × (1+3) = 40 维）
    return np.concatenate([base] + [w[:, k : k + 1, None] * base for k in range(3)], axis=-1)


def block_bootstrap_pair(diff_days: np.ndarray, B: int = BOOTSTRAP_B, block_len: int = BLOCK_LEN, seed: int = SEED) -> dict:
    """按 7 天连续时间块做自助法配对 95% 置信区间（175 天 = 25 个 7 天块）。"""
    rng = np.random.default_rng(seed)
    n_days = len(diff_days)
    n_blocks = n_days // block_len
    blocks = diff_days[: n_blocks * block_len].reshape(n_blocks, block_len).mean(axis=1)
    idx = rng.integers(0, n_blocks, size=(B, n_blocks))
    boots = blocks[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_diff_pp": float(diff_days.mean()),
        "ci95_lo_pp": float(lo),
        "ci95_hi_pp": float(hi),
        "spans_zero": bool(lo <= 0.0 <= hi),
        "p_two_sided_approx": float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0))),
    }


def summarize_slice(preds: dict[str, np.ndarray], trues: dict[str, np.ndarray], nwp_map: dict[str, np.ndarray]) -> dict:
    site_nmae = {s: float(np.mean(np.abs(preds[s] - trues[s])) * 100.0) for s in SITES}
    overall = float(np.mean([site_nmae[s] for s in SITES]))
    day_nmae = float(np.mean([np.mean(np.abs(preds[s] - trues[s])[nwp_map[s] > 0.0]) * 100.0 for s in SITES]))
    bias = float(np.mean([np.mean(preds[s] - trues[s]) * 100.0 for s in SITES]))
    # 正午 12:00–14:00（槽位 48..55，共 8 个点）
    noon_bias = float(np.mean([np.mean(preds[s][:, 48:56] - trues[s][:, 48:56]) * 100.0 for s in SITES]))
    noon_nmae = float(np.mean([np.mean(np.abs(preds[s][:, 48:56] - trues[s][:, 48:56])) * 100.0 for s in SITES]))
    return {
        "n_days": int(trues["A"].shape[0]),
        "nMAE_pct": overall,
        "daytime_nMAE_pct": day_nmae,
        "site_nMAE_pct": site_nmae,
        "signed_bias_pct": bias,
        "noon_12_14_bias_pct": noon_bias,
        "noon_12_14_nMAE_pct": noon_nmae,
    }


def main() -> None:
    t0 = time.perf_counter()
    frames, scope_sites = ea.load_jan_nov_frames()

    fold_preds = {m: {s: [] for s in SITES} for m in MODELS}
    fold_trues = {s: [] for s in SITES}
    fold_nwp = {s: [] for s in SITES}
    fold_states = {s: [] for s in SITES}
    fold_w_props = []
    fold_params = {}

    b1_preds = {m: {s: None for s in SITES} for m in MODELS}
    b2_preds = {m: {s: None for s in SITES} for m in MODELS}
    b1_trues, b2_trues = {}, {}
    b1_nwp, b2_nwp = {}, {}
    b2_dates = None

    for fi, fs in enumerate(ea.FOLD_STARTS):
        e0 = fs + ea.EVAL_OFFSET
        e1 = e0 + ea.EVAL_LEN
        idx_tr = np.arange(7, fs)
        idx_ev = np.arange(e0, e1)

        phys_beta = {}
        gc_p = {}
        data_s = {}
        d4_w = {}
        d4_p = {}
        ridge_b1 = {}

        for s in SITES:
            df = frames[s]
            df_tr = df.iloc[: fs * DAY]
            cap = CAPS[s]
            beta, _ = ea.fit_phys_3p_site(
                df_tr["lmd_ghi"].to_numpy(float),
                df_tr["lmd_temp"].to_numpy(float),
                df_tr["power_mw"].to_numpy(float) / cap,
            )
            gcp = ea.fit_clear_sky_site(df_tr)
            phys_beta[s] = beta
            gc_p[s] = gcp

            # 学生包 B1_Ridge：按场站用 nwp_ghi 拟合岭回归预测 power_mw / cap
            r_model = Ridge(alpha=1.0).fit(
                df_tr[["nwp_ghi"]].to_numpy(float),
                df_tr["power_mw"].to_numpy(float) / cap,
            )
            ridge_b1[s] = r_model

            n_d = len(df) // DAY
            gc = ea.gclear_values(gcp, df["time"]).reshape(n_d, DAY)
            lmd = df["lmd_ghi"].to_numpy(float).reshape(n_d, DAY)
            nwp = df["nwp_ghi"].to_numpy(float).reshape(n_d, DAY)
            tmp = df["nwp_temp"].to_numpy(float).reshape(n_d, DAY)
            pf = (df["power_mw"].to_numpy(float) / cap).reshape(n_d, DAY)
            p_clr = ea.apply_phys_3p_frac(beta, gc.ravel(), tmp.ravel()).reshape(n_d, DAY)
            p_nwp = ea.apply_phys_3p_frac(beta, nwp.ravel(), tmp.ravel()).reshape(n_d, DAY)

            dg = np.maximum(gc.sum(axis=1), 1000.0)
            drg = np.maximum(gc.mean(axis=1), 100.0)
            dp = np.maximum(p_clr.sum(axis=1), 1.0)
            drp = np.maximum(p_clr.mean(axis=1), 0.05)

            k_lmd = lmd.sum(axis=1) / dg
            r_lmd = np.std(np.diff(lmd, axis=1), axis=1) / drg
            k_nwp = nwp.sum(axis=1) / dg
            r_nwp = np.std(np.diff(nwp, axis=1), axis=1) / drg
            k_pwr = pf.sum(axis=1) / dp
            r_pwr = np.std(np.diff(pf, axis=1), axis=1) / drp
            k_pnwp = p_nwp.sum(axis=1) / dp
            r_pnwp = np.std(np.diff(p_nwp, axis=1), axis=1) / drp
            p_pm = pf[:, 52:76].sum(axis=1) / np.maximum(p_clr[:, 52:76].sum(axis=1), 0.3)

            d4_w[s] = np.column_stack([k_lmd, r_lmd, k_nwp, r_nwp])
            d4_p[s] = np.column_stack([k_pwr, r_pwr, k_pnwp, r_pnwp])
            data_s[s] = (gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm)

            fold_trues[s].append(pf[e0:e1])
            fold_nwp[s].append(nwp[e0:e1])
            if fs == 237:
                b1_trues[s] = pf[ea.B1_DAYS]
                b2_trues[s] = pf[ea.B2_DAYS]
                b1_nwp[s] = nwp[ea.B1_DAYS]
                b2_nwp[s] = nwp[ea.B2_DAYS]
                if s == "A":
                    b2_dates = df["time"].iloc[::DAY].iloc[ea.B2_DAYS].dt.strftime("%Y-%m-%d").tolist()

        # 折内 z-score 标准化
        def std_map(d_map):
            pool = np.vstack([d_map[s][:fs] for s in SITES])
            mz = pool.mean(axis=0)
            sz = pool.std(axis=0)
            if np.any(sz <= 1e-12):
                raise AssertionError(f"Degenerate std: {sz}")
            return {s: (d_map[s] - mz) / sz for s in SITES}, mz, sz

        z4w, mzw, szw = std_map(d4_w)
        z4p, mzp, szp = std_map(d4_p)

        piw, Aw, muw, covw = fit_shared_hmm_nd(z4w, fs, K=3, n_iter=30)
        pip, Ap, mup, covp = fit_shared_hmm_nd(z4p, fs, K=3, n_iter=30)

        def run_fw(s, idx):
            win = idx[:, None] - np.arange(7, 0, -1)[None, :]
            return filter_hmm(piw, Aw, muw, covw, z4w[s][win], z4w[s][idx, 2:4], mzw[0], szw[0])

        def run_fp(s, idx):
            win = idx[:, None] - np.arange(7, 0, -1)[None, :]
            return filter_hmm(pip, Ap, mup, covp, z4p[s][win], z4p[s][idx, 2:4], mzp[0], szp[0])

        # 计算 A2 (两阶段) 与 RawPowerHMM 全局 alpha
        tr_w, tr_p = {}, {}
        c_a2, c_rawp = [], []
        for s in SITES:
            gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
            tr_w[s] = run_fw(s, idx_tr)
            tr_p[s] = run_fp(s, idx_tr)
            night = nwp[idx_tr] <= 0.0

            kw = tr_w[s][0]
            sc = np.clip(kw / np.maximum(k_nwp[idx_tr], 0.15), 0.35, 2.2)[:, None]
            gs = sc * nwp[idx_tr]
            gm = kw[:, None] * gc[idx_tr]
            gcap = 1.25 * np.maximum(gc[idx_tr], 100.0)
            c_a2.append([
                float(np.mean(np.abs(
                    ea.apply_phys_3p_frac(
                        phys_beta[s],
                        np.where(night, 0.0, np.clip(a * gs + (1.0 - a) * gm, 0.0, gcap)).ravel(),
                        tmp[idx_tr].ravel(),
                    ).reshape(len(idx_tr), DAY) - pf[idx_tr]
                )))
                for a in ALPHAS
            ])

            kp = tr_p[s][0]
            scp = np.clip(kp / np.maximum(k_pnwp[idx_tr], 0.15), 0.35, 2.2)[:, None]
            pr = scp * p_nwp[idx_tr]
            ps = kp[:, None] * p_clr[idx_tr]
            c_rawp.append([
                float(np.mean(np.abs(np.where(night, 0.0, np.clip(a * pr + (1.0 - a) * ps, 0.0, 1.0)) - pf[idx_tr])))
                for a in ALPHAS
            ])

        a2_g = float(ALPHAS[int(np.argmin(np.mean(c_a2, axis=0)))])
        rawp_g = float(ALPHAS[int(np.argmin(np.mean(c_rawp, axis=0)))])

        def prior_a2(s, idx, kw):
            gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
            sc = np.clip(kw / np.maximum(k_nwp[idx], 0.15), 0.35, 2.2)[:, None]
            gb = np.where(nwp[idx] <= 0.0, 0.0, np.clip(a2_g * sc * nwp[idx] + (1.0 - a2_g) * kw[:, None] * gc[idx], 0.0, 1.25 * np.maximum(gc[idx], 100.0)))
            return ea.apply_phys_3p_frac(phys_beta[s], gb.ravel(), tmp[idx].ravel()).reshape(len(idx), DAY)

        def prior_e2e_raw(s, idx, kw):
            gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
            sc = np.clip(kw / np.maximum(k_nwp[idx], 0.15), 0.35, 2.2)[:, None]
            gb = np.where(nwp[idx] <= 0.0, 0.0, np.clip(sc * nwp[idx], 0.0, 1.25 * np.maximum(gc[idx], 100.0)))
            return ea.apply_phys_3p_frac(phys_beta[s], gb.ravel(), tmp[idx].ravel()).reshape(len(idx), DAY)

        def prior_rawp(s, idx, kp):
            gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
            sc = np.clip(kp / np.maximum(k_pnwp[idx], 0.15), 0.35, 2.2)[:, None]
            return np.where(nwp[idx] <= 0.0, 0.0, np.clip(rawp_g * sc * p_nwp[idx] + (1.0 - rawp_g) * kp[:, None] * p_clr[idx], 0.0, 1.0))

        # 训练 4 个端到端光滑 L1 跨模态交互头（统一先验 prior_e2e_raw，统一 l2=1e-3）
        def train_head(mode: str):
            Xs, ys = [], []
            for s in SITES:
                gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
                km, kmn, w, _, _ = tr_w[s]
                p0 = prior_e2e_raw(s, idx_tr, km)
                F = build_cross_tokens(
                    km, kmn, w, p_nwp[idx_tr], p_clr[idx_tr], k_nwp[idx_tr],
                    mode=mode,
                    tmp_nwp=tmp[idx_tr],
                    y_prev_day=k_pwr[idx_tr - 1],
                    y_prev_pm=p_pm[idx_tr - 1],
                )
                m = nwp[idx_tr] > 0.0
                Xs.append(F[m])
                ys.append((pf[idx_tr] - p0)[m])
            return fit_l1_resid(np.vstack(Xs), np.concatenate(ys), l2=L1_L2_REG, eps=L1_EPS)

        theta_nogate = train_head("concat_nogate_10")
        theta_patch5 = train_head("patch_only_5")
        theta_drift = train_head("temp_hist_drift")
        theta_prop = train_head("proposed_10")
        fold_w_props.append(theta_prop)
        fold_params[f"F{fi + 1}"] = {
            "train_days": int(fs),
            "eval_range": [int(e0), int(e1 - 1)],
            "a2_alpha_global": a2_g,
            "rawp_alpha_global": rawp_g,
            "mu0_orig": [float(mzw[0] + szw[0] * muw[k, 0]) for k in range(3)],
            "trans_diag": [float(Aw[k, k]) for k in range(3)],
        }

        def predict_all(s, idx, record_states=False):
            gc, nwp, tmp, pf, p_clr, p_nwp, k_nwp, k_pnwp, k_pwr, p_pm = data_s[s]
            night = nwp[idx] <= 0.0
            km, kmn, w, _, _ = run_fw(s, idx)
            kp, _, _, _, _ = run_fp(s, idx)
            if record_states:
                fold_states[s].append(np.argmax(w, axis=1))

            p0_e2e = prior_e2e_raw(s, idx, km)
            out = {}
            out["B0_Naive"] = pf[idx - 1].copy()
            r_pred = ridge_b1[s].predict(nwp[idx].reshape(-1, 1)).reshape(len(idx), DAY)
            out["B1_Ridge"] = np.where(night, 0.0, np.clip(r_pred, 0.0, 1.0))
            out["M1_TwoStage_CondHMM"] = prior_a2(s, idx, km)
            out["Abl_RawPowerHMM"] = prior_rawp(s, idx, kp)

            F_ng = build_cross_tokens(km, kmn, w, p_nwp[idx], p_clr[idx], k_nwp[idx], mode="concat_nogate_10")
            out["Abl_ConcatNoGate"] = np.where(night, 0.0, np.clip(p0_e2e + F_ng @ theta_nogate, 0.0, 1.0))

            F_p5 = build_cross_tokens(km, kmn, w, p_nwp[idx], p_clr[idx], k_nwp[idx], mode="patch_only_5")
            out["Abl_PatchOnlyGated"] = np.where(night, 0.0, np.clip(p0_e2e + F_p5 @ theta_patch5, 0.0, 1.0))

            F_dr = build_cross_tokens(
                km, kmn, w, p_nwp[idx], p_clr[idx], k_nwp[idx],
                mode="temp_hist_drift", tmp_nwp=tmp[idx], y_prev_day=k_pwr[idx - 1], y_prev_pm=p_pm[idx - 1],
            )
            out["Abl_TempHistDrift"] = np.where(night, 0.0, np.clip(p0_e2e + F_dr @ theta_drift, 0.0, 1.0))

            F_pr = build_cross_tokens(km, kmn, w, p_nwp[idx], p_clr[idx], k_nwp[idx], mode="proposed_10")
            out["Proposed_TimeXerHMM"] = np.where(night, 0.0, np.clip(p0_e2e + F_pr @ theta_prop, 0.0, 1.0))
            return out

        for s in SITES:
            res_ev = predict_all(s, idx_ev, record_states=True)
            for m in MODELS:
                fold_preds[m][s].append(res_ev[m])
            if fs == 237:
                res_b1 = predict_all(s, np.array(ea.B1_DAYS))
                res_b2 = predict_all(s, np.array(ea.B2_DAYS))
                for m in MODELS:
                    b1_preds[m][s] = res_b1[m]
                    b2_preds[m][s] = res_b2[m]

    # 汇总主表、副表、逐折表、天气状态分组、10-11 月偏置与自助法置信区间
    trues_cat = {s: np.vstack(fold_trues[s]) for s in SITES}
    nwp_cat = {s: np.vstack(fold_nwp[s]) for s in SITES}
    states_cat = {s: np.concatenate(fold_states[s]) for s in SITES}

    # 从 B2 (89天，起点 2025-09-02..2025-11-29) 中取 10-11 月子集
    oct_nov_mask = np.array([d >= "2025-10-01" for d in b2_dates])

    table_175 = {}
    table_b1 = {}
    table_b2 = {}
    oct_nov_bias = {}
    per_fold_nmae = {}

    for m in MODELS:
        pc = {s: np.vstack(fold_preds[m][s]) for s in SITES}
        table_175[m] = summarize_slice(pc, trues_cat, nwp_cat)
        table_b1[m] = summarize_slice(b1_preds[m], b1_trues, b1_nwp)
        table_b2[m] = summarize_slice(b2_preds[m], b2_trues, b2_nwp)
        oct_nov_bias[m] = float(np.mean([
            np.mean(b2_preds[m][s][oct_nov_mask] - b2_trues[s][oct_nov_mask]) * 100.0 for s in SITES
        ]))
        per_fold_nmae[m] = [
            float(np.mean([np.mean(np.abs(fold_preds[m][s][fi] - fold_trues[s][fi])) for s in SITES]) * 100.0)
            for fi in range(len(ea.FOLD_STARTS))
        ]

    # 按隐天气状态（阴=0、多云=1、晴=2）对比 Proposed vs TwoStage
    state_breakdown = {}
    state_names = {0: "overcast", 1: "cloudy", 2: "sunny"}
    for k, sname in state_names.items():
        n_sdays = int(sum(np.sum(states_cat[s] == k) for s in SITES))
        ts_e = float(np.mean([
            np.mean(np.abs(np.vstack(fold_preds["M1_TwoStage_CondHMM"][s])[states_cat[s] == k] - trues_cat[s][states_cat[s] == k])) * 100.0
            for s in SITES if np.any(states_cat[s] == k)
        ]))
        pr_e = float(np.mean([
            np.mean(np.abs(np.vstack(fold_preds["Proposed_TimeXerHMM"][s])[states_cat[s] == k] - trues_cat[s][states_cat[s] == k])) * 100.0
            for s in SITES if np.any(states_cat[s] == k)
        ]))
        state_breakdown[sname] = {
            "n_site_days": n_sdays,
            "two_stage_nMAE_pct": ts_e,
            "proposed_nMAE_pct": pr_e,
            "diff_pp": float(pr_e - ts_e),
        }

    # 按天气状态汇总正午 12:00-14:00 偏置对比（全 175 天）
    # 配对 7 日块自助法 CI
    def daily_err(m: str) -> np.ndarray:
        pc = {s: np.vstack(fold_preds[m][s]) for s in SITES}
        return np.mean([np.mean(np.abs(pc[s] - trues_cat[s]), axis=1) for s in SITES], axis=0) * 100.0

    err_map = {m: daily_err(m) for m in MODELS}
    # 同时对齐旧汇总中的 Diag_T_pool（历史+预报树模型）与 B3_F_Only
    old_sum = json.loads((OUT / "summary_agy.json").read_text(encoding="utf-8"))

    pair_specs = [
        ("Proposed_TimeXerHMM", "M1_TwoStage_CondHMM", "联合跨模态 TimeXer-HMM vs 两阶段条件 HMM"),
        ("Abl_ConcatNoGate", "M1_TwoStage_CondHMM", "无门控拼接 vs 两阶段条件 HMM"),
        ("Proposed_TimeXerHMM", "Abl_ConcatNoGate", "状态门控调制 vs 无门控拼接"),
        ("Proposed_TimeXerHMM", "Abl_PatchOnlyGated", "含日内与不确定性令牌 vs 仅多尺度片元"),
        ("Proposed_TimeXerHMM", "Abl_RawPowerHMM", "隐气象令牌交互 vs 原始功率直接入 HMM"),
        ("Proposed_TimeXerHMM", "Abl_TempHistDrift", "季节不变令牌 vs 含温度与滞后功率"),
        ("Proposed_TimeXerHMM", "B1_Ridge", "联合跨模态 TimeXer-HMM vs 岭回归基线"),
    ]
    pairwise = {}
    for lhs, rhs, desc in pair_specs:
        key = f"{lhs} - {rhs}"
        ci = block_bootstrap_pair(err_map[lhs] - err_map[rhs])
        wins = int(sum(1 for fi in range(7) if per_fold_nmae[lhs][fi] < per_fold_nmae[rhs][fi]))
        pairwise[key] = {
            "lhs": lhs,
            "rhs": rhs,
            "desc": desc,
            "fold_wins_of_7": wins,
            **ci,
        }

    # 平均跨模态门控权重（7 折均值）：shape (4, 10) -> [shared, state0, state1, state2]
    w_mean = np.mean(fold_w_props, axis=0).reshape(4, 10)
    gate_weights = {
        row_name: {tok: float(w_mean[ri, ti]) for ti, tok in enumerate(BASE_TOKEN_NAMES_10)}
        for ri, row_name in enumerate(["shared_base", "state_overcast", "state_cloudy", "state_sunny"])
    }

    # 读取天气三态下预报波动特征的差异（供 EDA 图 c）
    w_std_by_state = {}
    for k, sname in state_names.items():
        r_vals = []
        for s in SITES:
            nwps = nwp_cat[s][states_cat[s] == k]
            # 日内归一化爬坡波动率
            day_max = np.maximum(nwps.max(axis=1), 100.0)
            r_vals.append(np.std(np.diff(nwps, axis=1), axis=1) / day_max)
        all_r = np.concatenate(r_vals)
        w_std_by_state[sname] = {
            "mean_norm_ramp": float(all_r.mean()),
            "median_norm_ramp": float(np.median(all_r)),
            "n_site_days": int(len(all_r)),
        }

    # 计算两阶段与联合方案在全天 96 个时刻的平均有符号偏置（供 EDA 图 a / 正午诊断）
    noon_profile_two_stage = np.mean([np.mean(np.vstack(fold_preds["M1_TwoStage_CondHMM"][s]) - trues_cat[s], axis=0) * 100.0 for s in SITES], axis=0)
    noon_profile_proposed = np.mean([np.mean(np.vstack(fold_preds["Proposed_TimeXerHMM"][s]) - trues_cat[s], axis=0) * 100.0 for s in SITES], axis=0)
    noon_profile_ridge = np.mean([np.mean(np.vstack(fold_preds["B1_Ridge"][s]) - trues_cat[s], axis=0) * 100.0 for s in SITES], axis=0)

    summary = {
        "contract": "q3_joint_timexer_v1",
        "seed": SEED,
        "december_rows_read": False,
        "runtime_seconds": float(time.perf_counter() - t0),
        "hyperparams": {
            "K": 3,
            "hmm_iter": 30,
            "hmm_reg": 1e-2,
            "l1_eps": L1_EPS,
            "l1_l2_reg": L1_L2_REG,
            "tokens_10": BASE_TOKEN_NAMES_10,
            "total_dim_gated": 40,
        },
        "scope_sites": scope_sites,
        "fold_starts": list(ea.FOLD_STARTS),
        "table_175d": table_175,
        "table_b1_12d": table_b1,
        "table_b2_89d": table_b2,
        "oct_nov_bias_pct": oct_nov_bias,
        "per_fold_nmae_pct": per_fold_nmae,
        "fold_params": fold_params,
        "state_breakdown_175d": state_breakdown,
        "nwp_ramp_by_state_175d": w_std_by_state,
        "pairwise_bootstrap": pairwise,
        "gate_weights_7fold_mean": gate_weights,
        "diurnal_bias_profile_pct": {
            "two_stage": [float(v) for v in noon_profile_two_stage],
            "proposed": [float(v) for v in noon_profile_proposed],
            "ridge": [float(v) for v in noon_profile_ridge],
        },
        "legacy_reference": {
            "B2_PhysOnly_175d": old_sum["table_a_summary"]["B2_PhysOnly"]["nMAE_pct"],
            "B3_F_Only_175d": old_sum["table_a_summary"]["B3_F_Only"]["nMAE_pct"],
            "Diag_T_pool_175d": old_sum["table_a_summary"]["Diag_T_pool"]["nMAE_pct"],
            "A2_old_175d": old_sum["table_a_summary"]["A2"]["nMAE_pct"],
            "A2_old_B1": old_sum["b1_12d_summary"]["A2"]["nMAE_pct"],
            "A2_old_B2": old_sum["b2_89d_summary"]["A2"]["nMAE_pct"],
        },
    }

    out_path = OUT / "summary_q3_joint.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 控制台打印核心结果
    print(f"=== Q3 跨模态联合预测实验完成（耗时 {summary['runtime_seconds']:.2f}s）===")
    for m in MODELS:
        t = table_175[m]
        b1 = table_b1[m]["nMAE_pct"]
        b2 = table_b2[m]["nMAE_pct"]
        diff = t["nMAE_pct"] - table_175["M1_TwoStage_CondHMM"]["nMAE_pct"]
        print(
            f"{m:22s} | 175d={t['nMAE_pct']:.4f}% (d={diff:+.4f}) | "
            f"day={t['daytime_nMAE_pct']:.4f}% | "
            f"A={t['site_nMAE_pct']['A']:.4f}% B={t['site_nMAE_pct']['B']:.4f}% C={t['site_nMAE_pct']['C']:.4f}% | "
            f"B1={b1:.4f}% B2={b2:.4f}% | noon_bias={t['noon_12_14_bias_pct']:+.4f}%"
        )
    print("\n--- 配对 7 日块自助法 95% CI ---")
    for k, v in pairwise.items():
        print(
            f"{k:44s} | diff={v['mean_diff_pp']:+.4f} pp | "
            f"95% CI=[{v['ci95_lo_pp']:+.4f}, {v['ci95_hi_pp']:+.4f}] | "
            f"wins={v['fold_wins_of_7']}/7 | spans_zero={v['spans_zero']}"
        )
    print("\n--- 分天气状态对比 (Proposed vs TwoStage) ---")
    for sname, v in state_breakdown.items():
        print(f"{sname:10s} (n={v['n_site_days']:3d}): TwoStage={v['two_stage_nMAE_pct']:.4f}% -> Proposed={v['proposed_nMAE_pct']:.4f}% ({v['diff_pp']:+.4f} pp)")
    print(f"\n已保存: {out_path}")


if __name__ == "__main__":
    main()
