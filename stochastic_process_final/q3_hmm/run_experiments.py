"""Q3 Stage 1 Experiment (v1_agy-rev1 frozen contract).

Strictly ZERO imports from legacy q3_* directories.
Reads ONLY validated Jan-Nov 2025 byte slices (<= 2025-11-29 23:45:00).
December rows are NEVER read, parsed, or scored.
Pure CPU, single-threaded BLAS, numpy/pandas/scipy/sklearn only, seed=42.
"""
from __future__ import annotations

import hashlib
import io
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
from scipy.optimize import least_squares, minimize
from scipy.special import erf, logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Wanxiang_PV_Student" / "train.csv"

SEED = 42
DAY = 96
SITES = ("A", "B", "C")
SITE_IDX = {s: i for i, s in enumerate(SITES)}
CAPS = {"A": 8.0, "B": 15.0, "C": 25.0}
CUTOFF = pd.Timestamp("2025-11-30 00:00:00")
EXPECTED_END = pd.Timestamp("2025-11-29 23:45:00")
EXPECTED_DAYS = 333  # 2025-01-01 .. 2025-11-29 inclusive
EXPECTED_ROWS_PER_SITE = EXPECTED_DAYS * DAY  # 31968

BYTE_SLICES = {
    "A": (65, 1951559),
    "B": (2132604, 4113201),
    "C": (4297690, 6279924),
}

FOLD_STARTS = [109, 141, 173, 205, 237, 269, 301]  # F1..F7; F7 eval 308..332
EVAL_OFFSET = 7
EVAL_LEN = 25
B1_DAYS = list(range(244, EXPECTED_DAYS, 8))  # 12 days
B2_DAYS = list(range(244, EXPECTED_DAYS))     # 89 days
F5_COMMON_DAYS = list(range(244, 269))        # 25 days
F67_COMMON_DAYS = list(range(276, 301)) + list(range(308, 333))  # 50 days

ALPHAS = [round(0.05 * i, 2) for i in range(21)]
KNWP_BINS = [("low", -1e9, 0.45), ("mid", 0.45, 0.75), ("high", 0.75, 1e9)]
MIN_BIN_SAMPLES = 30
BOOTSTRAP_B = 2000
BLOCK_LEN = 7

BASELINES = ["B0_Naive", "B1_Ridge", "B2_PhysOnly", "B3_F_Only"]
ELIGIBLE = ["A1", "A2", "A3", "A4", "A5", "A6"]
DIAGNOSTICS = [
    "Diag_T_pool",
    "Diag_L_pool",
    "Diag_Alpha05",
    "Diag_StateWiener",
    "Diag_Blend_A1_TL",
    "Diag_SemiPoolTrans",
    "Diag_T_pool_rho05",
]
ALL_MODELS = BASELINES + ELIGIBLE + DIAGNOSTICS

PAIRWISE_SPECS = [
    ("A2", "A1", "Global causal Wiener vs pure Scale (D4 HMM3)"),
    ("A2", "Diag_Alpha05", "Learned alpha_global vs fixed neutral 0.5"),
    ("A3", "A2", "Observable k_day_nwp 3-bin Wiener vs global Wiener"),
    ("A3", "Diag_StateWiener", "Observable k_day_nwp Wiener vs HMM state-weighted Wiener"),
    ("A5", "Diag_Blend_A1_TL", "Wiener incremental inside 3-way blend vs Scale 3-way blend"),
    ("A6", "A5", "k_day_nwp Wiener vs global Wiener inside 3-way blend"),
    ("A5", "Diag_T_pool", "3-way blend (A2+T+L) vs standalone T_pool"),
]

PLATEAU_A4 = [0.4, 0.5, 0.6]
PLATEAU_3WAY = [
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.4, 0.3, 0.3),
    (0.3, 0.4, 0.3),
    (0.3, 0.3, 0.4),
]


# ---------------------------------------------------------------------------
# Data loading (strictly pre-December byte slices)
# ---------------------------------------------------------------------------
def load_jan_nov_frames():
    if DATA_PATH.stat().st_size != 6464878:
        raise ValueError(f"Unexpected train.csv size: {DATA_PATH.stat().st_size}")
    frames = {}
    scope_sites = {}
    expected_grid = pd.date_range("2025-01-01 00:00:00", EXPECTED_END, freq="15min")
    with DATA_PATH.open("rb", buffering=0) as f:
        header = f.read(65)
        for site in SITES:
            b0, b1 = BYTE_SLICES[site]
            f.seek(b0)
            raw = f.read(b1 - b0)
            sha = hashlib.sha256(raw).hexdigest()
            df = pd.read_csv(io.BytesIO(header + raw), parse_dates=["time"])
            if len(df) != EXPECTED_ROWS_PER_SITE:
                raise AssertionError(f"{site}: {len(df)} != {EXPECTED_ROWS_PER_SITE}")
            if not pd.DatetimeIndex(df["time"]).equals(expected_grid):
                raise AssertionError(f"{site}: time grid mismatch")
            if df["time"].max() >= CUTOFF:
                raise AssertionError(f"{site}: December row detected!")
            if not df["site"].eq(site).all() or not df["capacity_mw"].eq(CAPS[site]).all():
                raise AssertionError(f"{site}: site/capacity mismatch")
            if df.isna().any().any():
                raise AssertionError(f"{site}: NaN values detected")
            frames[site] = df
            scope_sites[site] = {
                "byte_start": b0,
                "byte_stop": b1,
                "byte_sha256": sha,
                "rows": int(len(df)),
                "days": int(len(df) // DAY),
                "min_time": str(df["time"].min()),
                "max_time": str(df["time"].max()),
                "capacity_mw": CAPS[site],
            }
    return frames, scope_sites


# ---------------------------------------------------------------------------
# Physical 3-parameter conversion law + monotonic audit
# ---------------------------------------------------------------------------
def phys_design_3p(ghi, temp):
    g = np.asarray(ghi, float) / 1000.0
    t = np.asarray(temp, float) - 25.0
    return np.column_stack([g, g * t, g * g])


def _mono_violations(beta):
    temps = np.array([-5.0, 5.0, 15.0, 25.0, 35.0])
    gs = np.array([0.0, 1.1])
    bad = 0
    min_deriv = float("inf")
    for T in temps:
        for g in gs:
            d = float(beta[0] + beta[1] * (T - 25.0) + 2.0 * beta[2] * g)
            if d < min_deriv:
                min_deriv = d
            if d < 0.0:
                bad += 1
    return bad, min_deriv


def fit_phys_3p_site(ghi, temp, power_frac, alpha=1e-4):
    X = phys_design_3p(ghi, temp)
    y = np.asarray(power_frac, float)
    reg = Ridge(alpha=alpha, fit_intercept=False).fit(X, y)
    beta = reg.coef_.astype(float).copy()
    init_viol, init_min_d = _mono_violations(beta)
    used_fallback = False
    if init_viol > 0:
        used_fallback = True
        temps = np.array([-5.0, 5.0, 15.0, 25.0, 35.0])
        gs = np.array([0.0, 1.1])
        A_con = np.array([[1.0, T - 25.0, 2.0 * g] for T in temps for g in gs], float)
        XtX = X.T @ X + alpha * np.eye(3)
        Xty = X.T @ y

        def obj(b):
            return float(b @ XtX @ b - 2.0 * b @ Xty)

        def jac(b):
            return 2.0 * (XtX @ b - Xty)

        cons = {"type": "ineq", "fun": lambda b: A_con @ b, "jac": lambda b: A_con}
        b0 = np.array([max(beta[0], 0.5), 0.0, 0.0], float)
        res = minimize(obj, b0, jac=jac, method="SLSQP", constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 500})
        if not res.success:
            raise RuntimeError(f"SLSQP monotonic fallback failed: {res.message}")
        beta = res.x.astype(float)
    final_viol, final_min_d = _mono_violations(beta)
    if final_viol != 0:
        raise AssertionError(f"Monotonicity fallback failed: final_violations={final_viol}")
    audit = {
        "beta": [float(v) for v in beta],
        "initial_violations": int(init_viol),
        "initial_min_deriv": float(init_min_d),
        "used_fallback": bool(used_fallback),
        "final_violations": int(final_viol),
        "final_min_deriv": float(final_min_d),
    }
    return beta, audit


def apply_phys_3p_frac(beta, ghi, temp):
    X = phys_design_3p(ghi, temp)
    p = np.clip(X @ beta, 0.0, 1.0)
    p[np.asarray(ghi, float) <= 0.0] = 0.0
    return p


# ---------------------------------------------------------------------------
# Astronomical clear-sky envelope G_clear
# ---------------------------------------------------------------------------
def _cosz(phi, offset, doy, slot):
    lat = np.deg2rad(phi)
    decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (np.asarray(doy, float) - 81.0) / 365.25)
    solar_h = np.asarray(slot, float) / 4.0 + offset
    ha = np.deg2rad(15.0 * (solar_h - 12.0))
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)


def fit_clear_sky_site(df_tr):
    slots = (df_tr["time"].dt.hour * 4 + df_tr["time"].dt.minute // 15).to_numpy()
    doy = df_tr["time"].dt.dayofyear.to_numpy()
    nwp = df_tr["nwp_ghi"].to_numpy(float)
    lmd = df_tr["lmd_ghi"].to_numpy(float)
    dates = df_tr["time"].dt.date

    tmp = pd.DataFrame({"date": dates, "doy": doy, "slot": slots, "nwp": nwp})
    edges = tmp[tmp["nwp"] > 0.0].groupby("date").agg(
        doy=("doy", "first"), s0=("slot", "min"), s1=("slot", "max")
    )

    def resid(theta):
        phi, off = theta
        return np.r_[
            _cosz(phi, off, edges["doy"].to_numpy(), edges["s0"].to_numpy()),
            _cosz(phi, off, edges["doy"].to_numpy(), edges["s1"].to_numpy()),
        ]

    ls = least_squares(resid, x0=[30.0, 0.0], bounds=([1.0, -4.0], [60.0, 4.0]))
    phi, off = float(ls.x[0]), float(ls.x[1])
    u = np.maximum(_cosz(phi, off, doy, slots), 0.0)
    use = (nwp > 0.0) & (lmd > 0.0) & (u > 0.05)

    def pinball(theta):
        a, b = theta
        if a < 400.0 or a > 1800.0 or b < 0.8 or b > 1.5:
            return 1e30
        r = lmd[use] - a * (u[use] ** b)
        return float(np.where(r >= 0.0, 0.95 * r, -0.05 * r).sum())

    res = minimize(
        pinball,
        x0=[950.0, 1.0],
        bounds=[(400.0, 1800.0), (0.8, 1.5)],
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-3},
    )
    a95 = float(np.clip(res.x[0], 400.0, 1800.0))
    b95 = float(np.clip(res.x[1], 0.8, 1.5))
    return {"phi": phi, "offset": off, "a": a95, "b": b95}


def gclear_values(params, times):
    acc = times.dt if isinstance(times, pd.Series) else times
    slots = (acc.hour * 4 + acc.minute // 15).to_numpy()
    doy = acc.dayofyear.to_numpy()
    u = np.maximum(_cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * (u ** params["b"])


def build_daily_d4(df_site, gc_params):
    n_days = len(df_site) // DAY
    gc = gclear_values(gc_params, df_site["time"]).reshape(n_days, DAY)
    lmd = df_site["lmd_ghi"].to_numpy(float).reshape(n_days, DAY)
    nwp = df_site["nwp_ghi"].to_numpy(float).reshape(n_days, DAY)
    denom_day = np.maximum(gc.sum(axis=1), 1000.0)
    denom_ramp = np.maximum(gc.mean(axis=1), 100.0)
    k_day_lmd = lmd.sum(axis=1) / denom_day
    k_day_nwp = nwp.sum(axis=1) / denom_day
    ramp_lmd = np.std(np.diff(lmd, axis=1), axis=1) / denom_ramp
    ramp_nwp = np.std(np.diff(nwp, axis=1), axis=1) / denom_ramp
    return np.column_stack([k_day_lmd, ramp_lmd, k_day_nwp, ramp_nwp])


def standardize_d4(d4_by_site, n_train_days):
    pooled = np.vstack([d4_by_site[s][:n_train_days] for s in SITES])
    mu_z = pooled.mean(axis=0)
    sd_z = pooled.std(axis=0)
    if np.any(sd_z <= 1e-12):
        raise AssertionError(f"Degenerate D4 std: {sd_z}")
    z_by_site = {s: (d4_by_site[s] - mu_z) / sd_z for s in SITES}
    return z_by_site, mu_z, sd_z


# ---------------------------------------------------------------------------
# Standardized D4 K=3 Shared 1st-Order HMM (NO cross-site concatenation)
# ---------------------------------------------------------------------------
def _log_mvnorm(X, mu, cov):
    d = mu.shape[0]
    cov_sym = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov_sym)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    diff = (X - mu).T  # (d, n)
    sol = np.linalg.solve(L, diff)
    quad = np.sum(sol * sol, axis=0)
    return -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)


def _norm_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _gmm_median(weights, means, stds, lo=-0.5, hi=2.0, steps=70):
    w = np.asarray(weights, float)
    m = np.asarray(means, float)
    s = np.maximum(np.asarray(stds, float), 1e-6)
    # Expand brackets defensively if needed
    while float(np.sum(w * _norm_cdf((lo - m) / s))) > 0.5 and lo > -5.0:
        lo -= 1.0
    while float(np.sum(w * _norm_cdf((hi - m) / s))) < 0.5 and hi < 5.0:
        hi += 1.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        cdf = float(np.sum(w * _norm_cdf((mid - m) / s)))
        if cdf < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_shared_hmm_d4(z_by_site, n_train_days, mu_z, sd_z, K=3, n_iter=30, reg=1e-2, smooth_a=0.1):
    seqs = [z_by_site[s][:n_train_days] for s in SITES]
    pooled = np.vstack(seqs)
    dim = pooled.shape[1]

    # Deterministic 33%/67% quantile initialization on dim 0 (k_day_lmd_z)
    q33, q67 = np.quantile(pooled[:, 0], [1.0 / 3.0, 2.0 / 3.0])
    labels = np.where(pooled[:, 0] <= q33, 0, np.where(pooled[:, 0] <= q67, 1, 2))
    mu = np.zeros((K, dim), float)
    cov_reg = np.zeros((K, dim, dim), float)
    cov_raw = np.zeros((K, dim, dim), float)
    for k in range(K):
        idx = labels == k
        if idx.sum() < 5:
            idx = np.ones(len(pooled), dtype=bool)
        mu[k] = pooled[idx].mean(axis=0)
        c = np.cov(pooled[idx], rowvar=False)
        cov_raw[k] = 0.5 * (c + c.T)
        cov_reg[k] = cov_raw[k] + reg * np.eye(dim)
    pi = np.full(K, 1.0 / K, float)
    A = np.full((K, K), 0.30 / (K - 1), float)
    np.fill_diagonal(A, 0.70)

    ll_hist = []
    for _ in range(n_iter):
        gamma_list = []
        xi_sum = np.zeros((K, K), float)
        xi_by_site = {}
        pi_sum = np.zeros(K, float)
        pi_by_site = {}
        total_ll = 0.0
        for s, X in zip(SITES, seqs):
            T = X.shape[0]
            logB = np.column_stack([_log_mvnorm(X, mu[k], cov_reg[k]) for k in range(K)])
            log_pi = np.log(np.maximum(pi, 1e-15))
            log_A = np.log(np.maximum(A, 1e-15))

            log_alpha = np.zeros((T, K), float)
            log_alpha[0] = log_pi + logB[0]
            for t in range(1, T):
                log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + logB[t]
            seq_ll = float(logsumexp(log_alpha[-1]))
            total_ll += seq_ll

            log_beta = np.zeros((T, K), float)
            for t in range(T - 2, -1, -1):
                log_beta[t] = logsumexp(log_A + logB[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)

            log_gamma = log_alpha + log_beta - seq_ll
            gamma = np.exp(log_gamma)
            gamma /= gamma.sum(axis=1, keepdims=True)
            gamma_list.append(gamma)
            pi_sum += gamma[0]
            pi_by_site[s] = gamma[0].copy()

            xi_s = np.zeros((K, K), float)
            for t in range(T - 1):
                log_xi = (
                    log_alpha[t][:, None]
                    + log_A
                    + logB[t + 1][None, :]
                    + log_beta[t + 1][None, :]
                    - seq_ll
                )
                xi_s += np.exp(log_xi)
            xi_sum += xi_s
            xi_by_site[s] = xi_s

        ll_hist.append(total_ll)
        gammas = np.vstack(gamma_list)
        nk = gammas.sum(axis=0) + 1e-12
        pi = (pi_sum + smooth_a) / float(np.sum(pi_sum + smooth_a))
        A_num = xi_sum + smooth_a
        A = A_num / A_num.sum(axis=1, keepdims=True)
        for k in range(K):
            wk = gammas[:, k]
            mu[k] = (wk[:, None] * pooled).sum(axis=0) / nk[k]
            diff = pooled - mu[k]
            cr = (diff.T * wk) @ diff / nk[k]
            cov_raw[k] = 0.5 * (cr + cr.T)
            cov_reg[k] = cov_raw[k] + reg * np.eye(dim)

    # Sort ascending by unstandardized mu_k[0]
    mu_orig_0 = mu_z[0] + sd_z[0] * mu[:, 0]
    order = np.argsort(mu_orig_0)
    pi = pi[order]
    A = A[np.ix_(order, order)]
    mu = mu[order]
    cov_reg = cov_reg[order]
    cov_raw = cov_raw[order]
    gamma_by_site = {s: g[:, order] for s, g in zip(SITES, gamma_list)}
    xi_by_site = {s: xi_by_site[s][np.ix_(order, order)] for s in SITES}
    pi_by_site = {s: pi_by_site[s][order] for s in SITES}

    # Semi-pooled site transitions (diagnostic only)
    A_semi = {}
    pi_semi = {}
    for s in SITES:
        num_s = xi_by_site[s] + smooth_a
        A_emp = num_s / num_s.sum(axis=1, keepdims=True)
        A_s = 0.75 * A_emp + 0.25 * A
        A_s /= A_s.sum(axis=1, keepdims=True)
        A_semi[s] = A_s
        p_emp = (pi_by_site[s] + smooth_a) / float(np.sum(pi_by_site[s] + smooth_a))
        p_s = 0.75 * p_emp + 0.25 * pi
        p_s /= p_s.sum()
        pi_semi[s] = p_s

    # Site-conditioned emission means on original k_day_lmd scale
    gammas_all = np.vstack([gamma_by_site[s] for s in SITES])
    overall_share = gammas_all.mean(axis=0)
    site_share = {s: gamma_by_site[s].mean(axis=0) for s in SITES}
    site_cond_mean_kday = {}
    for s in SITES:
        gs = gamma_by_site[s]
        orig_k = mu_z[0] + sd_z[0] * z_by_site[s][:n_train_days, 0]
        site_cond_mean_kday[s] = [
            float(np.sum(gs[:, k] * orig_k) / max(float(gs[:, k].sum()), 1e-12))
            for k in range(K)
        ]

    # Audit metrics on UNREGULARIZED standardized covariances
    raw_min_eigs = []
    raw_conds = []
    for k in range(K):
        vals = np.linalg.eigvalsh(cov_raw[k])
        min_e = float(vals[0])
        max_e = float(vals[-1])
        raw_min_eigs.append(min_e)
        raw_conds.append(float(max_e / min_e) if min_e > 0 else float("inf"))

    mu_orig_0_sorted = mu_z[0] + sd_z[0] * mu[:, 0]
    mu_gaps = np.diff(mu_orig_0_sorted)

    return {
        "K": K,
        "pi": pi,
        "A": A,
        "mu": mu,
        "cov_reg": cov_reg,
        "cov_raw": cov_raw,
        "mu_z": mu_z,
        "sd_z": sd_z,
        "A_semi": A_semi,
        "pi_semi": pi_semi,
        "mu_orig_0": mu_orig_0_sorted,
        "mu_gaps": mu_gaps,
        "overall_share": overall_share,
        "site_share": site_share,
        "site_cond_mean_kday": site_cond_mean_kday,
        "raw_min_eigs": raw_min_eigs,
        "raw_conds": raw_conds,
        "ll_first": float(ll_hist[0]),
        "ll_last": float(ll_hist[-1]),
        "n_iter": int(n_iter),
    }


def hmm_filter_day(hmm, z_hist_7, f_target_2d, site=None, use_semi_pool=False):
    K = hmm["K"]
    pi = hmm["pi_semi"][site] if use_semi_pool else hmm["pi"]
    A = hmm["A_semi"][site] if use_semi_pool else hmm["A"]
    mu = hmm["mu"]
    cov = hmm["cov_reg"]

    # 7-step causal forward filter from pi using z_{d-7 .. d-1}
    log_pi = np.log(np.maximum(pi, 1e-15))
    log_A = np.log(np.maximum(A, 1e-15))
    logB0 = np.array([_log_mvnorm(z_hist_7[0:1], mu[k], cov[k])[0] for k in range(K)])
    log_a = log_pi + logB0
    log_a -= logsumexp(log_a)
    for t in range(1, z_hist_7.shape[0]):
        logBt = np.array([_log_mvnorm(z_hist_7[t:t + 1], mu[k], cov[k])[0] for k in range(K)])
        log_a = logsumexp(log_a[:, None] + log_A, axis=0) + logBt
        log_a -= logsumexp(log_a)
    log_pred = logsumexp(log_a[:, None] + log_A, axis=0)

    # Target-day 2-D standardized NWP marginal likelihood (dims 2, 3)
    log_lik_f = np.array([
        _log_mvnorm(f_target_2d[None, :], mu[k, 2:4], cov[k, 2:4, 2:4])[0]
        for k in range(K)
    ])
    log_w = log_pred + log_lik_f
    log_w -= logsumexp(log_w)
    w = np.exp(log_w)
    w /= w.sum()

    # Conditional Gaussian of dim 0 (k_day_lmd_z) given f_target_2d
    m_orig = np.zeros(K, float)
    s_orig = np.zeros(K, float)
    mu_z0 = float(hmm["mu_z"][0])
    sd_z0 = float(hmm["sd_z"][0])
    for k in range(K):
        s_ff = cov[k, 2:4, 2:4]
        s_yf = cov[k, 0:1, 2:4]
        s_yy = float(cov[k, 0, 0])
        diff_f = f_target_2d - mu[k, 2:4]
        sol = np.linalg.solve(s_ff, diff_f)
        m_z = float(mu[k, 0] + (s_yf @ sol)[0])
        v_z = max(float(s_yy - (s_yf @ np.linalg.solve(s_ff, s_yf.T))[0, 0]), 1e-9)
        m_orig[k] = mu_z0 + sd_z0 * m_z
        s_orig[k] = sd_z0 * math.sqrt(v_z)

    k_med = _gmm_median(w, m_orig, s_orig)
    ent = float(-np.sum(w * np.log(np.maximum(w, 1e-15))))
    return k_med, w, ent


def compute_hmm_audit_row(fold_name, hmm, eval_entropies, eval_max_w):
    all_finite = bool(
        np.all(np.isfinite(hmm["pi"]))
        and np.all(np.isfinite(hmm["A"]))
        and np.all(np.isfinite(hmm["mu"]))
        and np.all(np.isfinite(hmm["cov_reg"]))
        and np.all(np.isfinite(hmm["cov_raw"]))
    )
    min_overall = float(hmm["overall_share"].min())
    min_site = float(min(hmm["site_share"][s].min() for s in SITES))
    min_gap = float(hmm["mu_gaps"].min())
    min_diag = float(np.diag(hmm["A"]).min())
    min_eig = float(min(hmm["raw_min_eigs"]))
    max_cond = float(max(hmm["raw_conds"]))
    mean_ent = float(np.mean(eval_entropies))
    high_conf = float(np.mean(np.asarray(eval_max_w) >= 0.60))
    ent_cap = 0.85 * math.log(3.0)

    checks = {
        "all_finite": all_finite,
        "overall_share_ge_0.05": min_overall >= 0.05,
        "site_share_ge_0.03": min_site >= 0.03,
        "mu0_gap_ge_0.10": min_gap >= 0.10,
        "trans_diag_ge_0.25": min_diag >= 0.25,
        "raw_min_eig_gt_1e-3": min_eig > 1e-3,
        "raw_cond_le_1e3": max_cond <= 1e3,
        "mean_entropy_le_0.85ln3": mean_ent <= ent_cap,
        "high_conf_ge_0.50": high_conf >= 0.50,
    }
    passed = all(checks.values())
    return {
        "fold": fold_name,
        "passed": bool(passed),
        "all_finite": all_finite,
        "overall_share_s0": float(hmm["overall_share"][0]),
        "overall_share_s1": float(hmm["overall_share"][1]),
        "overall_share_s2": float(hmm["overall_share"][2]),
        "min_overall_share": min_overall,
        "min_site_share": min_site,
        "mu0_s0": float(hmm["mu_orig_0"][0]),
        "mu0_s1": float(hmm["mu_orig_0"][1]),
        "mu0_s2": float(hmm["mu_orig_0"][2]),
        "min_mu0_gap": min_gap,
        "diag_s0": float(hmm["A"][0, 0]),
        "diag_s1": float(hmm["A"][1, 1]),
        "diag_s2": float(hmm["A"][2, 2]),
        "min_trans_diag": min_diag,
        "raw_min_eig": min_eig,
        "raw_max_cond": max_cond,
        "mean_entropy": mean_ent,
        "entropy_cap": float(ent_cap),
        "high_conf_frac_ge_060": high_conf,
        "ll_first": hmm["ll_first"],
        "ll_last": hmm["ll_last"],
        "site_cond_mean_A": "|".join(f"{v:.4f}" for v in hmm["site_cond_mean_kday"]["A"]),
        "site_cond_mean_B": "|".join(f"{v:.4f}" for v in hmm["site_cond_mean_kday"]["B"]),
        "site_cond_mean_C": "|".join(f"{v:.4f}" for v in hmm["site_cond_mean_kday"]["C"]),
        "failed_checks": "|".join(k for k, v in checks.items() if not v),
    }


def blend_ghi_profile(k_med, k_day_nwp, nwp_ghi, gc, gc_eff, alpha):
    scale = float(np.clip(k_med / max(k_day_nwp, 0.15), 0.35, 2.2))
    g_scale = scale * nwp_ghi
    g_smooth = k_med * gc
    g_blend = np.clip(alpha * g_scale + (1.0 - alpha) * g_smooth, 0.0, 1.25 * gc_eff)
    g_blend[nwp_ghi <= 0.0] = 0.0
    return g_blend


# ---------------------------------------------------------------------------
# Supervised zero-HMM features (T_pool, L_pool, B3_F_Only)
# ---------------------------------------------------------------------------
def estimate_rho_hat(d4_by_site, n_train_days):
    vals = [d4_by_site[s][:n_train_days, 0] for s in SITES]
    mean_k = float(np.mean(np.concatenate(vals)))
    num = 0.0
    den = 0.0
    for arr in vals:
        c = arr - mean_k
        num += float(np.dot(c[1:], c[:-1]))
        den += float(np.dot(c, c))
    raw = num / den if den > 1e-18 else 0.5
    return float(np.clip(raw, 0.1, 0.9)), float(raw)


def _ewm7_weights(rho):
    w = rho ** np.array([6, 5, 4, 3, 2, 1, 0], float)
    return w / w.sum()


def _smooth5_day(g_day):
    out = np.empty_like(g_day)
    n = len(g_day)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        out[i] = g_day[lo:hi].mean()
    return out


def build_day_features_f_full(nwp_ghi_96, nwp_temp_96, times_96, gc_96, gc_eff_96, k_day_nwp, phys_beta):
    p_nwp = apply_phys_3p_frac(phys_beta, nwp_ghi_96, nwp_temp_96)
    g = nwp_ghi_96 / 1000.0
    sm5 = _smooth5_day(g)
    ramp = np.r_[0.0, np.diff(g)]
    mean_rough = np.full(DAY, float(np.mean(np.abs(np.diff(g)))), float)
    acc = times_96.dt if isinstance(times_96, pd.Series) else times_96
    hr = (acc.hour + acc.minute / 60.0).to_numpy(float)
    ang = 2.0 * np.pi * hr / 24.0
    k_nwp = np.where(gc_96 < 50.0, 0.0, np.clip(nwp_ghi_96 / gc_eff_96, 0.0, 1.25))
    gc_eff_kw = gc_eff_96 / 1000.0
    k_day_arr = np.full(DAY, k_day_nwp, float)
    return np.column_stack([
        p_nwp,
        g,
        sm5 - g,
        ramp,
        mean_rough,
        np.sin(ang),
        np.cos(ang),
        k_day_arr,
        gc_eff_kw * k_day_arr,
        k_nwp,
        np.maximum(0.0, g - 0.20),
        np.maximum(0.0, g - 0.45),
        np.maximum(0.0, g - 0.70),
        np.maximum(0.0, k_nwp - 0.40),
        np.maximum(0.0, k_nwp - 0.75),
    ]), p_nwp


def build_h_markov(k_hist_7, k_day_nwp, gc_eff_96, rho):
    k_lag1 = float(k_hist_7[-1])
    k_ewm = float(np.dot(_ewm7_weights(rho), k_hist_7))
    delta = k_lag1 - k_day_nwp
    gc_eff_kw = gc_eff_96 / 1000.0
    return np.column_stack([
        np.full(DAY, k_lag1, float),
        np.full(DAY, k_ewm, float),
        np.full(DAY, delta, float),
        gc_eff_kw * delta,
    ])


def fit_smooth_l1_irls(X, y, delta=1e-4, alpha=1e-4, n_iter=25):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu) / sd_safe
    n, p = Xs.shape
    Xd = np.column_stack([np.ones(n, float), Xs])
    reg = np.diag(np.r_[0.0, np.full(p, alpha, float)])
    w = np.ones(n, float)
    coef = np.zeros(p + 1, float)
    for _ in range(n_iter):
        Xw = Xd * w[:, None]
        A = Xw.T @ Xd + reg
        b = Xw.T @ y
        coef = np.linalg.solve(A, b)
        r = y - Xd @ coef
        w = 1.0 / np.sqrt(r * r + delta * delta)
    return {"mu": mu, "sd": sd_safe, "coef": coef}


def predict_smooth_l1_irls(model, X):
    Xs = (np.asarray(X, float) - model["mu"]) / model["sd"]
    Xd = np.column_stack([np.ones(Xs.shape[0], float), Xs])
    return Xd @ model["coef"]


# ---------------------------------------------------------------------------
# Postprocess and metrics
# ---------------------------------------------------------------------------
def postprocess_mw(pred_frac, nwp_ghi, cap):
    raw = np.asarray(pred_frac, float)
    raw_clipped = np.clip(raw, 0.0, 1.0)
    night = np.asarray(nwp_ghi, float) <= 0.0
    raw_clipped[night] = 0.0
    mw = raw_clipped * cap
    n_clip_lo = int(np.sum((~night) & (raw < 0.0)))
    n_clip_hi = int(np.sum((~night) & (raw > 1.0)))
    return mw, n_clip_lo, n_clip_hi


def evaluate_subset(daily_df, model_names):
    out = {}
    for m in model_names:
        sub = daily_df[daily_df["model"] == m]
        out[m] = {
            "n_days": int(len(sub)),
            "nMAE_pct": float(sub["nMAE_pct"].mean()),
            "daytime_nMAE_pct": float(sub["daytime_nMAE_pct"].mean()),
            "daily_sum_power_mae_mw": float(sub["daily_sum_power_mae_mw"].mean()),
            "signed_bias_pct": float(sub["signed_bias_pct"].mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Fold fitting (single clean object reused across eval windows & audits)
# ---------------------------------------------------------------------------
def fit_fold_bundle(frames, start_day, fold_name, timing_out=None):
    t_fold0 = time.perf_counter()
    tr_end = start_day * DAY

    # 1. Physics & Clear Sky (strictly training days 0..start_day-1)
    t0 = time.perf_counter()
    phys_beta = {}
    mono_rows = []
    gc_params = {}
    gc_all = {}
    d4_by_site = {}
    ridge_coef = {}

    for s in SITES:
        df_tr = frames[s].iloc[:tr_end]
        beta, maudit = fit_phys_3p_site(
            df_tr["lmd_ghi"].to_numpy(float),
            df_tr["lmd_temp"].to_numpy(float),
            (df_tr["power_mw"] / CAPS[s]).to_numpy(float),
            alpha=1e-4,
        )
        phys_beta[s] = beta
        mono_rows.append({"fold": fold_name, "site": s, **maudit})

        gcp = fit_clear_sky_site(df_tr)
        gc_params[s] = gcp
        gc_all[s] = gclear_values(gcp, frames[s]["time"])
        d4_by_site[s] = build_daily_d4(frames[s], gcp)

        # Official baseline B1_Ridge: per-site no-intercept Ridge(alpha=1.0) on nwp_ghi/1000
        g_tr = (df_tr["nwp_ghi"].to_numpy(float) / 1000.0)[:, None]
        y_tr = (df_tr["power_mw"] / CAPS[s]).to_numpy(float)
        r_mdl = Ridge(alpha=1.0, fit_intercept=False).fit(g_tr, y_tr)
        ridge_coef[s] = float(r_mdl.coef_[0])
    t_phys = time.perf_counter() - t0

    # 2. Standardized D4 K=3 Shared HMM
    t0 = time.perf_counter()
    z_by_site, mu_z, sd_z = standardize_d4(d4_by_site, start_day)
    hmm = fit_shared_hmm_d4(z_by_site, start_day, mu_z, sd_z, K=3, n_iter=30, reg=1e-2, smooth_a=0.1)
    t_hmm = time.perf_counter() - t0

    # 3. Causal Power-Domain Wiener alpha fitting (training days d = 7..start_day-1)
    t0 = time.perf_counter()
    g_scale_list = []
    g_smooth_list = []
    temp_list = []
    nwp_list = []
    true_pf_list = []
    site_list = []
    knwp_list = []
    w_list = []
    gc_eff_list = []

    for s in SITES:
        df_s = frames[s]
        gc_s = gc_all[s]
        z_s = z_by_site[s]
        d4_s = d4_by_site[s]
        for d in range(7, start_day):
            i0, i1 = d * DAY, (d + 1) * DAY
            nwp_d = df_s["nwp_ghi"].to_numpy(float)[i0:i1]
            temp_d = df_s["nwp_temp"].to_numpy(float)[i0:i1]
            pf_d = (df_s["power_mw"].to_numpy(float)[i0:i1]) / CAPS[s]
            gc_d = gc_s[i0:i1]
            gc_eff_d = np.maximum(gc_d, 100.0)
            k_day_nwp = float(d4_s[d, 2])
            k_med, w_k, _ = hmm_filter_day(hmm, z_s[d - 7:d], z_s[d, 2:4], site=s, use_semi_pool=False)
            scale = float(np.clip(k_med / max(k_day_nwp, 0.15), 0.35, 2.2))
            g_scale_list.append(scale * nwp_d)
            g_smooth_list.append(k_med * gc_d)
            temp_list.append(temp_d)
            nwp_list.append(nwp_d)
            true_pf_list.append(pf_d)
            site_list.append(s)
            knwp_list.append(k_day_nwp)
            w_list.append(w_k)
            gc_eff_list.append(gc_eff_d)

    # Precompute nMAE matrix shape (n_train_site_days, len(ALPHAS))
    n_sd = len(site_list)
    nmae_mat = np.zeros((n_sd, len(ALPHAS)), float)
    for idx in range(n_sd):
        s = site_list[idx]
        beta = phys_beta[s]
        gs = g_scale_list[idx]
        gm = g_smooth_list[idx]
        td = temp_list[idx]
        nd = nwp_list[idx]
        yd = true_pf_list[idx]
        gce = gc_eff_list[idx]
        night = nd <= 0.0
        for ai, a in enumerate(ALPHAS):
            gb = np.clip(a * gs + (1.0 - a) * gm, 0.0, 1.25 * gce)
            gb[night] = 0.0
            pf_hat = apply_phys_3p_frac(beta, gb, td)
            nmae_mat[idx, ai] = float(np.mean(np.abs(pf_hat - yd)))

    site_arr = np.array(site_list)
    knwp_arr = np.array(knwp_list, float)
    w_arr = np.vstack(w_list)
    dom_state = np.argmax(w_arr, axis=1)

    def _equal_site_nmae_by_alpha(mask):
        # Equal weight across sites present in mask
        site_scores = []
        for s in SITES:
            ms = mask & (site_arr == s)
            if np.any(ms):
                site_scores.append(nmae_mat[ms].mean(axis=0))
        return np.mean(site_scores, axis=0)

    all_mask = np.ones(n_sd, dtype=bool)
    glob_curve = _equal_site_nmae_by_alpha(all_mask)
    best_gi = int(np.argmin(glob_curve))
    alpha_global = float(ALPHAS[best_gi])

    alpha_knwp = {}
    knwp_counts = {}
    knwp_fallbacks = {}
    for bname, lo, hi in KNWP_BINS:
        mb = (knwp_arr >= lo) & (knwp_arr < hi)
        cnt = int(mb.sum())
        knwp_counts[bname] = cnt
        if cnt < MIN_BIN_SAMPLES:
            alpha_knwp[bname] = alpha_global
            knwp_fallbacks[bname] = True
        else:
            curve = _equal_site_nmae_by_alpha(mb)
            alpha_knwp[bname] = float(ALPHAS[int(np.argmin(curve))])
            knwp_fallbacks[bname] = False

    alpha_state = {}
    state_counts = {}
    state_fallbacks = {}
    for k in range(3):
        mk = dom_state == k
        cnt = int(mk.sum())
        state_counts[f"s{k}"] = cnt
        if cnt < MIN_BIN_SAMPLES:
            alpha_state[k] = alpha_global
            state_fallbacks[f"s{k}"] = True
        else:
            curve = _equal_site_nmae_by_alpha(mk)
            alpha_state[k] = float(ALPHAS[int(np.argmin(curve))])
            state_fallbacks[f"s{k}"] = False

    t_wiener = time.perf_counter() - t0

    # 4. Zero-HMM supervised base (T_pool, L_pool, B3_F_Only, Diag_T_pool_rho05)
    t0 = time.perf_counter()
    rho_hat, rho_raw = estimate_rho_hat(d4_by_site, start_day)
    X_f_list = []
    X_h_list = []
    X_h05_list = []
    X_s_list = []
    y_pow_res = []
    y_ghi_res = []

    for s in SITES:
        df_s = frames[s]
        gc_s = gc_all[s]
        d4_s = d4_by_site[s]
        oh = np.zeros(3, float)
        oh[SITE_IDX[s]] = 1.0
        for d in range(7, start_day):
            i0, i1 = d * DAY, (d + 1) * DAY
            nwp_d = df_s["nwp_ghi"].to_numpy(float)[i0:i1]
            live = nwp_d > 0.0
            if not np.any(live):
                continue
            temp_d = df_s["nwp_temp"].to_numpy(float)[i0:i1]
            times_d = df_s["time"].iloc[i0:i1]
            gc_d = gc_s[i0:i1]
            gc_eff_d = np.maximum(gc_d, 100.0)
            k_day_nwp = float(d4_s[d, 2])
            k_hist = d4_s[d - 7:d, 0]

            F_d, p_nwp_d = build_day_features_f_full(nwp_d, temp_d, times_d, gc_d, gc_eff_d, k_day_nwp, phys_beta[s])
            H_d = build_h_markov(k_hist, k_day_nwp, gc_eff_d, rho_hat)
            H05_d = build_h_markov(k_hist, k_day_nwp, gc_eff_d, 0.5)
            OH_d = np.broadcast_to(oh, (DAY, 3))

            X_f_list.append(F_d[live])
            X_h_list.append(H_d[live])
            X_h05_list.append(H05_d[live])
            X_s_list.append(OH_d[live])

            pf_true = df_s["power_mw"].to_numpy(float)[i0:i1] / CAPS[s]
            lmd_d = df_s["lmd_ghi"].to_numpy(float)[i0:i1]
            y_pow_res.append((pf_true - p_nwp_d)[live])
            y_ghi_res.append(((lmd_d - nwp_d) / 1000.0)[live])

    X_f = np.vstack(X_f_list)
    X_h = np.vstack(X_h_list)
    X_h05 = np.vstack(X_h05_list)
    X_s = np.vstack(X_s_list)
    y_pr = np.concatenate(y_pow_res)
    y_gr = np.concatenate(y_ghi_res)

    X_fonly = np.hstack([X_f, X_s])
    X_pool = np.hstack([X_f, X_h, X_s])
    X_pool05 = np.hstack([X_f, X_h05, X_s])
    t_feat = time.perf_counter() - t0

    def _fit_hgb(X, y):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=120,
            max_leaf_nodes=12,
            min_samples_leaf=45,
            learning_rate=0.06,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        ).fit(X, y)

    t0 = time.perf_counter()
    mdl_fonly = _fit_hgb(X_fonly, y_pr)
    t_b3 = time.perf_counter() - t0

    t0 = time.perf_counter()
    mdl_tpool = _fit_hgb(X_pool, y_pr)
    t_tpool = time.perf_counter() - t0

    t0 = time.perf_counter()
    mdl_tpool05 = _fit_hgb(X_pool05, y_pr)
    t_tpool05 = time.perf_counter() - t0

    t0 = time.perf_counter()
    mdl_lpool = fit_smooth_l1_irls(X_pool, y_gr, delta=1e-4, alpha=1e-4, n_iter=25)
    t_lpool = time.perf_counter() - t0

    t_total = time.perf_counter() - t_fold0
    if timing_out is not None:
        timing_out.update({
            "phys_and_clearsky_s": float(t_phys),
            "hmm_em_s": float(t_hmm),
            "wiener_alpha_fit_s": float(t_wiener),
            "supervised_feature_build_s": float(t_feat),
            "B3_F_Only_fit_s": float(t_b3),
            "T_pool_fit_s": float(t_tpool),
            "T_pool_rho05_fit_s": float(t_tpool05),
            "L_pool_fit_s": float(t_lpool),
            "fold_total_fit_s": float(t_total),
        })

    return {
        "fold": fold_name,
        "start_day": int(start_day),
        "phys_beta": phys_beta,
        "mono_rows": mono_rows,
        "gc_params": gc_params,
        "gc_all": gc_all,
        "d4_by_site": d4_by_site,
        "z_by_site": z_by_site,
        "ridge_coef": ridge_coef,
        "hmm": hmm,
        "alpha_global": alpha_global,
        "alpha_knwp": alpha_knwp,
        "knwp_counts": knwp_counts,
        "knwp_fallbacks": knwp_fallbacks,
        "alpha_state": alpha_state,
        "state_counts": state_counts,
        "state_fallbacks": state_fallbacks,
        "rho_hat": rho_hat,
        "rho_raw": rho_raw,
        "mdl_fonly": mdl_fonly,
        "mdl_tpool": mdl_tpool,
        "mdl_tpool05": mdl_tpool05,
        "mdl_lpool": mdl_lpool,
        "fold_total_fit_s": float(t_total),
    }


def _select_knwp_alpha(k_day_nwp, alpha_knwp):
    for bname, lo, hi in KNWP_BINS:
        if lo <= k_day_nwp < hi:
            return alpha_knwp[bname]
    return alpha_knwp["high"]


def predict_bundle_day(bundle, frames, site, day_idx, override_z_by_site=None, override_d4_by_site=None):
    df_s = frames[site]
    i0, i1 = day_idx * DAY, (day_idx + 1) * DAY
    nwp_d = df_s["nwp_ghi"].to_numpy(float)[i0:i1]
    temp_d = df_s["nwp_temp"].to_numpy(float)[i0:i1]
    times_d = df_s["time"].iloc[i0:i1]
    cap = CAPS[site]
    beta = bundle["phys_beta"][site]
    gc_d = bundle["gc_all"][site][i0:i1]
    gc_eff_d = np.maximum(gc_d, 100.0)

    z_s = (override_z_by_site if override_z_by_site is not None else bundle["z_by_site"])[site]
    d4_s = (override_d4_by_site if override_d4_by_site is not None else bundle["d4_by_site"])[site]
    k_day_nwp = float(d4_s[day_idx, 2])
    k_hist_7 = d4_s[day_idx - 7:day_idx, 0]

    # Baselines
    p0_frac = df_s["power_mw"].to_numpy(float)[i0 - DAY:i1 - DAY] / cap
    p1_frac = bundle["ridge_coef"][site] * (nwp_d / 1000.0)
    p2_frac = apply_phys_3p_frac(beta, nwp_d, temp_d)

    # Zero-HMM supervised features
    F_d, p_nwp_d = build_day_features_f_full(nwp_d, temp_d, times_d, gc_d, gc_eff_d, k_day_nwp, beta)
    H_d = build_h_markov(k_hist_7, k_day_nwp, gc_eff_d, bundle["rho_hat"])
    H05_d = build_h_markov(k_hist_7, k_day_nwp, gc_eff_d, 0.5)
    oh = np.zeros((DAY, 3), float)
    oh[:, SITE_IDX[site]] = 1.0

    X_fonly = np.hstack([F_d, oh])
    X_pool = np.hstack([F_d, H_d, oh])
    X_pool05 = np.hstack([F_d, H05_d, oh])

    p3_frac = p_nwp_d + bundle["mdl_fonly"].predict(X_fonly)
    pt_frac = p_nwp_d + bundle["mdl_tpool"].predict(X_pool)
    pt05_frac = p_nwp_d + bundle["mdl_tpool05"].predict(X_pool05)
    l_pred_g = predict_smooth_l1_irls(bundle["mdl_lpool"], X_pool)
    l_ghi_hat = np.clip(nwp_d + 1000.0 * l_pred_g, 0.0, None)
    pl_frac = apply_phys_3p_frac(beta, l_ghi_hat, temp_d)

    # HMM causal inference (shared & semi-pooled)
    k_med, w_k, ent = hmm_filter_day(bundle["hmm"], z_s[day_idx - 7:day_idx], z_s[day_idx, 2:4], site=site, use_semi_pool=False)
    k_med_sp, _, _ = hmm_filter_day(bundle["hmm"], z_s[day_idx - 7:day_idx], z_s[day_idx, 2:4], site=site, use_semi_pool=True)

    a_glob = bundle["alpha_global"]
    a_knwp = _select_knwp_alpha(k_day_nwp, bundle["alpha_knwp"])
    a_sw = float(sum(w_k[k] * bundle["alpha_state"][k] for k in range(3)))

    def _hmm_frac(km, a):
        gb = blend_ghi_profile(km, k_day_nwp, nwp_d, gc_d, gc_eff_d, a)
        return apply_phys_3p_frac(beta, gb, temp_d)

    pa1 = _hmm_frac(k_med, 1.0)
    pa2 = _hmm_frac(k_med, a_glob)
    pa3 = _hmm_frac(k_med, a_knwp)
    pa05 = _hmm_frac(k_med, 0.5)
    pasw = _hmm_frac(k_med, a_sw)
    psemi = _hmm_frac(k_med_sp, a_glob)

    # Postprocess components FIRST to keep exact [0, 1] / night=0 before convex blends
    raw_fracs = {
        "B0_Naive": p0_frac,
        "B1_Ridge": p1_frac,
        "B2_PhysOnly": p2_frac,
        "B3_F_Only": p3_frac,
        "A1": pa1,
        "A2": pa2,
        "A3": pa3,
        "Diag_T_pool": pt_frac,
        "Diag_L_pool": pl_frac,
        "Diag_Alpha05": pa05,
        "Diag_StateWiener": pasw,
        "Diag_SemiPoolTrans": psemi,
        "Diag_T_pool_rho05": pt05_frac,
    }
    preds_mw = {}
    clips = {}
    for m, pf in raw_fracs.items():
        mw, clo, chi = postprocess_mw(pf, nwp_d, cap)
        preds_mw[m] = mw
        clips[m] = (clo, chi)

    # Convex blends of postprocessed component MW predictions (guaranteed in [0, cap] and night=0)
    def _blend_mw(items):
        acc = np.zeros(DAY, float)
        for wt, name in items:
            acc += wt * preds_mw[name]
        # Defensive night=0 & clip check
        mw, clo, chi = postprocess_mw(acc / cap, nwp_d, cap)
        return mw, (clo, chi)

    preds_mw["A4"], clips["A4"] = _blend_mw([(0.5, "A2"), (0.5, "Diag_T_pool")])
    preds_mw["A5"], clips["A5"] = _blend_mw([(1.0 / 3.0, "A2"), (1.0 / 3.0, "Diag_T_pool"), (1.0 / 3.0, "Diag_L_pool")])
    preds_mw["A6"], clips["A6"] = _blend_mw([(1.0 / 3.0, "A3"), (1.0 / 3.0, "Diag_T_pool"), (1.0 / 3.0, "Diag_L_pool")])
    preds_mw["Diag_Blend_A1_TL"], clips["Diag_Blend_A1_TL"] = _blend_mw(
        [(1.0 / 3.0, "A1"), (1.0 / 3.0, "Diag_T_pool"), (1.0 / 3.0, "Diag_L_pool")]
    )

    # Plateau weight variants (Gate 6)
    plateau_mw = {}
    for w in PLATEAU_A4:
        plateau_mw[f"A4_w{w:.1f}"], _ = _blend_mw([(w, "A2"), (1.0 - w, "Diag_T_pool")])
    for w1, w2, w3 in PLATEAU_3WAY:
        tag = f"{w1:.2f}_{w2:.2f}_{w3:.2f}"
        plateau_mw[f"A5_{tag}"], _ = _blend_mw([(w1, "A2"), (w2, "Diag_T_pool"), (w3, "Diag_L_pool")])
        plateau_mw[f"A6_{tag}"], _ = _blend_mw([(w1, "A3"), (w2, "Diag_T_pool"), (w3, "Diag_L_pool")])

    return preds_mw, clips, plateau_mw, {"entropy": ent, "max_w": float(w_k.max()), "k_med": float(k_med)}


def run_eval_window(bundle, frames, days, table_name, collect_points=False):
    case_rows = []
    plateau_case_rows = []
    points = {}
    night_max_abs = {m: 0.0 for m in ALL_MODELS}
    night_slots_total = 0
    clip_totals = {m: {"lo": 0, "hi": 0} for m in ALL_MODELS}
    entropies = []
    max_ws = []

    for d in days:
        for s in SITES:
            df_s = frames[s]
            i0, i1 = d * DAY, (d + 1) * DAY
            nwp_d = df_s["nwp_ghi"].to_numpy(float)[i0:i1]
            y_mw = df_s["power_mw"].to_numpy(float)[i0:i1]
            date_str = str(df_s["time"].iloc[i0].date())
            month = int(df_s["time"].iloc[i0].month)
            night = nwp_d <= 0.0
            live = nwp_d > 0.0
            night_slots_total += int(night.sum())
            cap = CAPS[s]

            preds_mw, clips, plateau_mw, hinfo = predict_bundle_day(bundle, frames, s, d)
            entropies.append(hinfo["entropy"])
            max_ws.append(hinfo["max_w"])

            for m in ALL_MODELS:
                pmw = preds_mw[m]
                if np.any(night):
                    nm = float(np.max(np.abs(pmw[night])))
                    if nm > night_max_abs[m]:
                        night_max_abs[m] = nm
                clip_totals[m]["lo"] += clips[m][0]
                clip_totals[m]["hi"] += clips[m][1]
                err = pmw - y_mw
                case_rows.append({
                    "table": table_name,
                    "fold": bundle["fold"],
                    "day_idx": int(d),
                    "date": date_str,
                    "month": month,
                    "site": s,
                    "model": m,
                    "nMAE_pct": float(np.mean(np.abs(err)) / cap * 100.0),
                    "daytime_nMAE_pct": float(np.mean(np.abs(err[live])) / cap * 100.0) if np.any(live) else 0.0,
                    "daily_sum_power_mae_mw": float(abs(np.sum(err))),
                    "signed_bias_pct": float(np.mean(err) / cap * 100.0),
                })
                if collect_points:
                    points[(d, s, m)] = pmw.copy()

            for pname, pmw in plateau_mw.items():
                err = pmw - y_mw
                plateau_case_rows.append({
                    "table": table_name,
                    "fold": bundle["fold"],
                    "day_idx": int(d),
                    "date": date_str,
                    "site": s,
                    "variant": pname,
                    "nMAE_pct": float(np.mean(np.abs(err)) / cap * 100.0),
                })

    case_df = pd.DataFrame(case_rows)
    daily_df = case_df.groupby(
        ["table", "fold", "day_idx", "date", "month", "model"], as_index=False
    )[["nMAE_pct", "daytime_nMAE_pct", "daily_sum_power_mae_mw", "signed_bias_pct"]].mean()

    plat_df = pd.DataFrame(plateau_case_rows).groupby(
        ["table", "fold", "day_idx", "date", "variant"], as_index=False
    )["nMAE_pct"].mean()

    return case_df, daily_df, plat_df, points, night_slots_total, night_max_abs, clip_totals, entropies, max_ws


# ---------------------------------------------------------------------------
# Synchronized within-fold 7-day moving block bootstrap
# ---------------------------------------------------------------------------
def build_sync_boot_indices(fold_day_counts, B=BOOTSTRAP_B, block_len=BLOCK_LEN, seed=SEED):
    rng = np.random.default_rng(seed)
    # Build (B, total_days) global index array by sampling circular blocks inside each fold
    parts = []
    offset = 0
    for n_d in fold_day_counts:
        n_blocks = int(math.ceil(n_d / block_len))
        starts = rng.integers(0, n_d, size=(B, n_blocks))
        offs = np.arange(block_len)[None, None, :]
        idx = ((starts[:, :, None] + offs) % n_d).reshape(B, n_blocks * block_len)[:, :n_d]
        parts.append(idx + offset)
        offset += n_d
    return np.hstack(parts)


def daily_vector_table_a(daily_a, model_name):
    sub = daily_a[daily_a["model"] == model_name].sort_values(["fold", "day_idx"])
    return sub["nMAE_pct"].to_numpy(float)


def compute_bootstrap_and_pairwise(daily_a, daily_b1, daily_b2):
    fold_order = [f"F{i + 1}" for i in range(len(FOLD_STARTS))]
    fold_counts = [
        int(len(daily_a[(daily_a["fold"] == fn) & (daily_a["model"] == "A1")]))
        for fn in fold_order
    ]
    assert sum(fold_counts) == 175 and all(c == 25 for c in fold_counts)
    boot_idx = build_sync_boot_indices(fold_counts, B=BOOTSTRAP_B, block_len=BLOCK_LEN, seed=SEED)

    # 1. Eligible A1..A6 vs Diag_T_pool (Bonferroni + simultaneous upper bounds)
    ref_vec = daily_vector_table_a(daily_a, "Diag_T_pool")
    diffs = {}
    boot_diffs = {}
    d_bars = {}
    for m in ELIGIBLE:
        v = daily_vector_table_a(daily_a, m) - ref_vec
        diffs[m] = v
        d_bars[m] = float(v.mean())
        boot_diffs[m] = v[boot_idx].mean(axis=1)

    M = len(ELIGIBLE)
    q_bonf_level = 1.0 - 0.05 / M
    max_centered = np.max(np.column_stack([d_bars[m] - boot_diffs[m] for m in ELIGIBLE]), axis=1)
    q_sim = float(np.quantile(max_centered, 0.95))

    gate1_boot = {}
    for m in ELIGIBLE:
        centered = d_bars[m] - boot_diffs[m]
        q_bonf = float(np.quantile(centered, q_bonf_level))
        gate1_boot[m] = {
            "d_bar_pp": d_bars[m],
            "U_bonf_pp": float(d_bars[m] + q_bonf),
            "U_sim_pp": float(d_bars[m] + q_sim),
            "p_boot_ge_0": float(np.mean(boot_diffs[m] >= 0.0)),
            "note": "Internal screening criterion on reused Jan-Nov data; NOT blind-test FWER guarantee",
        }

    # 2. Seven required pairwise net effects + 95% synchronized 7-day block bootstrap CI
    pairwise_rows = []
    for lhs, rhs, desc in PAIRWISE_SPECS:
        v_a = daily_vector_table_a(daily_a, lhs) - daily_vector_table_a(daily_a, rhs)
        d_bar = float(v_a.mean())
        b_means = v_a[boot_idx].mean(axis=1)
        ci_pct_lo, ci_pct_hi = np.quantile(b_means, [0.025, 0.975])
        piv_lo = float(d_bar + np.quantile(d_bar - b_means, 0.025))
        piv_hi = float(d_bar + np.quantile(d_bar - b_means, 0.975))
        b1_l = float(daily_b1[daily_b1["model"] == lhs]["nMAE_pct"].mean())
        b1_r = float(daily_b1[daily_b1["model"] == rhs]["nMAE_pct"].mean())
        b2_l = float(daily_b2[daily_b2["model"] == lhs]["nMAE_pct"].mean())
        b2_r = float(daily_b2[daily_b2["model"] == rhs]["nMAE_pct"].mean())
        # Fold win count
        fold_wins = 0
        for fn in fold_order:
            dl = float(daily_a[(daily_a["fold"] == fn) & (daily_a["model"] == lhs)]["nMAE_pct"].mean())
            dr = float(daily_a[(daily_a["fold"] == fn) & (daily_a["model"] == rhs)]["nMAE_pct"].mean())
            if dl < dr:
                fold_wins += 1
        pairwise_rows.append({
            "pair": f"{lhs} - {rhs}",
            "lhs": lhs,
            "rhs": rhs,
            "description": desc,
            "table_a_diff_pp": d_bar,
            "pct_ci95_lo_pp": float(ci_pct_lo),
            "pct_ci95_hi_pp": float(ci_pct_hi),
            "piv_ci95_lo_pp": piv_lo,
            "piv_ci95_hi_pp": piv_hi,
            "spans_zero_pct": bool(ci_pct_lo <= 0.0 <= ci_pct_hi),
            "spans_zero_piv": bool(piv_lo <= 0.0 <= piv_hi),
            "b1_12d_diff_pp": b1_l - b1_r,
            "b2_89d_diff_pp": b2_l - b2_r,
            "fold_wins_of_7": int(fold_wins),
        })

    return gate1_boot, pairwise_rows


# ---------------------------------------------------------------------------
# Target-day mutation causal audit (recomputes d4 and z_by_site!)
# ---------------------------------------------------------------------------
def run_target_day_mutation_audit(bundle, frames, test_day=320):
    diffs_by_site = {}
    for s in SITES:
        orig_preds, _, _, _ = predict_bundle_day(bundle, frames, s, test_day)
        mut_frames = {k: v.copy() for k, v in frames.items()}
        i0, i1 = test_day * DAY, (test_day + 1) * DAY
        df_m = mut_frames[s]
        df_m.loc[i0:i1 - 1, "lmd_ghi"] = df_m.loc[i0:i1 - 1, "lmd_ghi"] * 0.17 + 123.4
        df_m.loc[i0:i1 - 1, "lmd_temp"] = df_m.loc[i0:i1 - 1, "lmd_temp"] + 18.5
        df_m.loc[i0:i1 - 1, "power_mw"] = np.clip(df_m.loc[i0:i1 - 1, "power_mw"] * 0.23 + 1.5, 0.0, CAPS[s])

        # Recompute d4_by_site and z_by_site from mutated frames using same fold's mu_z/sd_z
        mut_d4 = {k: build_daily_d4(mut_frames[k], bundle["gc_params"][k]) for k in SITES}
        mu_z = bundle["hmm"]["mu_z"]
        sd_z = bundle["hmm"]["sd_z"]
        mut_z = {k: (mut_d4[k] - mu_z) / sd_z for k in SITES}

        mut_preds, _, _, _ = predict_bundle_day(
            bundle, mut_frames, s, test_day, override_z_by_site=mut_z, override_d4_by_site=mut_d4
        )
        max_diff = max(float(np.max(np.abs(orig_preds[m] - mut_preds[m]))) for m in ALL_MODELS)
        diffs_by_site[s] = max_diff
        if max_diff != 0.0:
            raise AssertionError(f"Target-day leakage detected on site {s}: max_diff={max_diff}")
    return {"test_day_idx": int(test_day), "max_abs_diff_mw_by_site": diffs_by_site, "passed": True}


# ---------------------------------------------------------------------------
# Gate 1..6 evaluation & selection
# ---------------------------------------------------------------------------
def evaluate_gates(case_a, daily_a, case_b2, daily_b1, daily_b2, plat_a, plat_b1, plat_b2,
                   gate1_boot, f5_max_diff, hmm_audit_rows, mono_rows, night_audits, mut_audit):
    sum_a = evaluate_subset(daily_a, ALL_MODELS)
    sum_b1 = evaluate_subset(daily_b1, ALL_MODELS)
    sum_b2 = evaluate_subset(daily_b2, ALL_MODELS)

    hmm_all_pass = (len(hmm_audit_rows) == 7) and all(r["passed"] for r in hmm_audit_rows)
    mono_all_pass = (len(mono_rows) == 21) and all(r["final_violations"] == 0 for r in mono_rows)
    night_all_pass = (
        night_audits["table_a"]["slots"] == 23885
        and night_audits["b1_12d"]["slots"] == 1843
        and night_audits["b2_89d"]["slots"] == 13683
        and all(v == 0.0 for v in night_audits["table_a"]["max_abs_mw"].values())
        and all(v == 0.0 for v in night_audits["b1_12d"]["max_abs_mw"].values())
        and all(v == 0.0 for v in night_audits["b2_89d"]["max_abs_mw"].values())
    )
    f5_sync_pass = f5_max_diff <= 1e-12
    mut_pass = bool(mut_audit["passed"])

    f14_folds = ["F1", "F2", "F3", "F4"]
    f57_folds = ["F5", "F6", "F7"]

    def _fold_mean(df, fn_list, m):
        return float(df[(df["fold"].isin(fn_list)) & (df["model"] == m)]["nMAE_pct"].mean())

    def _site_mean(cdf, s, m):
        return float(cdf[(cdf["site"] == s) & (cdf["model"] == m)]["nMAE_pct"].mean())

    gate_rows = []
    eligible_pass = []
    for m in ELIGIBLE:
        a_m = sum_a[m]["nMAE_pct"]
        b1_m = sum_b1[m]["nMAE_pct"]
        b2_m = sum_b2[m]["nMAE_pct"]
        gb = gate1_boot[m]

        # Gate 1
        g1_drop = sum_a["B1_Ridge"]["nMAE_pct"] - a_m
        g1 = (
            g1_drop >= 0.35
            and a_m < sum_a["B3_F_Only"]["nMAE_pct"]
            and a_m < sum_a["Diag_T_pool"]["nMAE_pct"]
            and gb["U_bonf_pp"] < 0.0
            and gb["U_sim_pp"] < 0.0
        )

        # Gate 2
        g2 = (
            b1_m < sum_b1["B1_Ridge"]["nMAE_pct"]
            and b1_m < sum_b1["B3_F_Only"]["nMAE_pct"]
            and b2_m < sum_b2["B1_Ridge"]["nMAE_pct"]
            and b2_m < sum_b2["B3_F_Only"]["nMAE_pct"]
            and f5_sync_pass
        )

        # Gate 3
        wins_b1 = sum(
            _fold_mean(daily_a, [fn], m) < _fold_mean(daily_a, [fn], "B1_Ridge")
            for fn in [f"F{i}" for i in range(1, 8)]
        )
        wins_b3 = sum(
            _fold_mean(daily_a, [fn], m) < _fold_mean(daily_a, [fn], "B3_F_Only")
            for fn in [f"F{i}" for i in range(1, 8)]
        )
        f14_ok = (
            _fold_mean(daily_a, f14_folds, m) < _fold_mean(daily_a, f14_folds, "B1_Ridge")
            and _fold_mean(daily_a, f14_folds, m) < _fold_mean(daily_a, f14_folds, "B3_F_Only")
        )
        f57_ok = (
            _fold_mean(daily_a, f57_folds, m) < _fold_mean(daily_a, f57_folds, "B1_Ridge")
            and _fold_mean(daily_a, f57_folds, m) < _fold_mean(daily_a, f57_folds, "B3_F_Only")
        )
        g3 = (wins_b1 >= 6) and (wins_b3 >= 5) and f14_ok and f57_ok

        # Gate 4
        site_b1_ok = all(
            _site_mean(case_a, s, m) < _site_mean(case_a, s, "B1_Ridge")
            and _site_mean(case_b2, s, m) < _site_mean(case_b2, s, "B1_Ridge")
            for s in SITES
        )
        max_site_deg_a = max(_site_mean(case_a, s, m) - _site_mean(case_a, s, "Diag_T_pool") for s in SITES)
        max_site_deg_b2 = max(_site_mean(case_b2, s, m) - _site_mean(case_b2, s, "Diag_T_pool") for s in SITES)
        site_tpool_ok = (max_site_deg_a <= 0.03) and (max_site_deg_b2 <= 0.03)
        day_a_ok = (
            sum_a[m]["daytime_nMAE_pct"] < sum_a["B1_Ridge"]["daytime_nMAE_pct"]
            and sum_a[m]["daytime_nMAE_pct"] < sum_a["B3_F_Only"]["daytime_nMAE_pct"]
            and sum_a[m]["daytime_nMAE_pct"] < sum_a["Diag_T_pool"]["daytime_nMAE_pct"]
        )
        day_b2_ok = (
            sum_b2[m]["daytime_nMAE_pct"] < sum_b2["B1_Ridge"]["daytime_nMAE_pct"]
            and sum_b2[m]["daytime_nMAE_pct"] < sum_b2["B3_F_Only"]["daytime_nMAE_pct"]
            and sum_b2[m]["daytime_nMAE_pct"] < sum_b2["Diag_T_pool"]["daytime_nMAE_pct"]
        )
        g4 = site_b1_ok and site_tpool_ok and day_a_ok and day_b2_ok

        # Gate 5
        g5 = hmm_all_pass and mono_all_pass and night_all_pass and mut_pass

        # Gate 6 (symmetric weight plateau)
        if m in ("A1", "A2", "A3"):
            g6 = True
            plateau_detail = "auto_pass_single_model"
        else:
            prefix = f"{m}_"
            variants = sorted(v for v in plat_a["variant"].unique() if v.startswith(prefix))
            ok_v = True
            for v in variants:
                va = float(plat_a[plat_a["variant"] == v]["nMAE_pct"].mean())
                vb1 = float(plat_b1[plat_b1["variant"] == v]["nMAE_pct"].mean())
                vb2 = float(plat_b2[plat_b2["variant"] == v]["nMAE_pct"].mean())
                if not (
                    va < sum_a["B1_Ridge"]["nMAE_pct"]
                    and va < sum_a["B3_F_Only"]["nMAE_pct"]
                    and va < sum_a["Diag_T_pool"]["nMAE_pct"]
                    and vb1 < sum_b1["B1_Ridge"]["nMAE_pct"]
                    and vb1 < sum_b1["B3_F_Only"]["nMAE_pct"]
                    and vb2 < sum_b2["B1_Ridge"]["nMAE_pct"]
                    and vb2 < sum_b2["B3_F_Only"]["nMAE_pct"]
                ):
                    ok_v = False
            g6 = ok_v
            plateau_detail = f"{len(variants)}_variants_all_{'pass' if ok_v else 'fail'}"

        all_pass = g1 and g2 and g3 and g4 and g5 and g6
        if all_pass:
            eligible_pass.append(m)
        gate_rows.append({
            "model": m,
            "table_a_nMAE_pct": a_m,
            "b1_12d_nMAE_pct": b1_m,
            "b2_89d_nMAE_pct": b2_m,
            "drop_vs_B1_pp": g1_drop,
            "diff_vs_Tpool_pp": gb["d_bar_pp"],
            "U_bonf_pp": gb["U_bonf_pp"],
            "U_sim_pp": gb["U_sim_pp"],
            "fold_wins_vs_B1": int(wins_b1),
            "fold_wins_vs_B3": int(wins_b3),
            "f14_ok": bool(f14_ok),
            "f57_ok": bool(f57_ok),
            "max_site_deg_a_vs_Tpool_pp": float(max_site_deg_a),
            "max_site_deg_b2_vs_Tpool_pp": float(max_site_deg_b2),
            "daytime_a_ok": bool(day_a_ok),
            "daytime_b2_ok": bool(day_b2_ok),
            "gate1": bool(g1),
            "gate2": bool(g2),
            "gate3": bool(g3),
            "gate4": bool(g4),
            "gate5": bool(g5),
            "gate6": bool(g6),
            "plateau_detail": plateau_detail,
            "all_gates_pass": bool(all_pass),
        })

    # Tie-break: lowest Table A -> within 0.005 pp prefer lower B1_12d -> lower complexity (A1..A6)
    if eligible_pass:
        min_a = min(sum_a[m]["nMAE_pct"] for m in eligible_pass)
        near = [m for m in eligible_pass if (sum_a[m]["nMAE_pct"] - min_a) < 0.005]
        near.sort(key=lambda m: (sum_b1[m]["nMAE_pct"], ELIGIBLE.index(m)))
        winner = near[0]
        tie_break_note = f"eligible={eligible_pass}, near_within_0.005pp={near}, selected_by_B1_then_complexity={winner}"
    else:
        singles = ["A1", "A2", "A3", "Diag_T_pool", "Diag_L_pool", "B3_F_Only"]
        singles.sort(key=lambda m: sum_a[m]["nMAE_pct"])
        winner = singles[0]
        tie_break_note = f"no_candidate_passed_all_gates; fallback_best_single={winner}"

    return gate_rows, eligible_pass, winner, tie_break_note


# ---------------------------------------------------------------------------
# JSON sanitization check
# ---------------------------------------------------------------------------
def assert_no_nonfinite(obj, path="root"):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, f"{path}[{i}]")


def main():
    t_start = time.perf_counter()
    frames, scope_sites = load_jan_nov_frames()

    bundles = {}
    fold_fit_seconds = {}
    f5_timing = {}
    hmm_audit_rows = []
    mono_rows = []
    per_fold_params = {}

    case_a_parts = []
    daily_a_parts = []
    plat_a_parts = []
    f5_points_a = {}
    f67_points_a = {}
    a_night_slots = 0
    a_night_max = {m: 0.0 for m in ALL_MODELS}
    a_clips = {m: {"lo": 0, "hi": 0} for m in ALL_MODELS}

    # Table A: F1..F7 expanding causal folds
    for idx, start_day in enumerate(FOLD_STARTS):
        fn = f"F{idx + 1}"
        t_out = f5_timing if fn == "F5" else None
        bundle = fit_fold_bundle(frames, start_day, fn, timing_out=t_out)
        bundles[fn] = bundle
        fold_fit_seconds[fn] = bundle["fold_total_fit_s"]
        mono_rows.extend(bundle["mono_rows"])
        per_fold_params[fn] = {
            "start_day": int(start_day),
            "train_end_date": str(frames["A"]["time"].iloc[start_day * DAY - 1]),
            "eval_start_date": str(frames["A"]["time"].iloc[(start_day + EVAL_OFFSET) * DAY]),
            "eval_end_date": str(frames["A"]["time"].iloc[(start_day + EVAL_OFFSET + EVAL_LEN) * DAY - 1]),
            "alpha_global": bundle["alpha_global"],
            "alpha_knwp": bundle["alpha_knwp"],
            "knwp_counts": bundle["knwp_counts"],
            "knwp_fallbacks": bundle["knwp_fallbacks"],
            "alpha_state": {f"s{k}": v for k, v in bundle["alpha_state"].items()},
            "state_counts": bundle["state_counts"],
            "state_fallbacks": bundle["state_fallbacks"],
            "rho_hat": bundle["rho_hat"],
            "rho_raw": bundle["rho_raw"],
            "ridge_coef": bundle["ridge_coef"],
        }

        eval_days = list(range(start_day + EVAL_OFFSET, start_day + EVAL_OFFSET + EVAL_LEN))
        collect = fn in ("F5", "F6", "F7")
        c_df, d_df, p_df, pts, ns, nmax, cl, ents, mws = run_eval_window(
            bundle, frames, eval_days, "table_a", collect_points=collect
        )
        case_a_parts.append(c_df)
        daily_a_parts.append(d_df)
        plat_a_parts.append(p_df)
        a_night_slots += ns
        for m in ALL_MODELS:
            if nmax[m] > a_night_max[m]:
                a_night_max[m] = nmax[m]
            a_clips[m]["lo"] += cl[m]["lo"]
            a_clips[m]["hi"] += cl[m]["hi"]
        if fn == "F5":
            f5_points_a = pts
        elif fn in ("F6", "F7"):
            f67_points_a.update(pts)

        hmm_audit_rows.append(compute_hmm_audit_row(fn, bundle["hmm"], ents, mws))

    case_a = pd.concat(case_a_parts, ignore_index=True)
    daily_a = pd.concat(daily_a_parts, ignore_index=True)
    plat_a = pd.concat(plat_a_parts, ignore_index=True)

    # Table B: F5 single frozen model on B2_89d (B1_12d is exact subset)
    t_b_pred0 = time.perf_counter()
    case_b2, daily_b2, plat_b2, pts_b2, b2_night_slots, b2_night_max, b2_clips, _, _ = run_eval_window(
        bundles["F5"], frames, B2_DAYS, "b2_89d", collect_points=True
    )
    b2_predict_seconds = time.perf_counter() - t_b_pred0

    case_b1 = case_b2[case_b2["day_idx"].isin(B1_DAYS)].copy()
    case_b1["table"] = "b1_12d"
    daily_b1 = daily_b2[daily_b2["day_idx"].isin(B1_DAYS)].copy()
    daily_b1["table"] = "b1_12d"
    plat_b1 = plat_b2[plat_b2["day_idx"].isin(B1_DAYS)].copy()
    plat_b1["table"] = "b1_12d"

    # Exact B1_12d night zero check
    b1_night_slots = 0
    b1_night_max = {m: 0.0 for m in ALL_MODELS}
    for d in B1_DAYS:
        for s in SITES:
            nwp_d = frames[s]["nwp_ghi"].to_numpy(float)[d * DAY:(d + 1) * DAY]
            night = nwp_d <= 0.0
            b1_night_slots += int(night.sum())
            for m in ALL_MODELS:
                if np.any(night):
                    nm = float(np.max(np.abs(pts_b2[(d, s, m)][night])))
                    if nm > b1_night_max[m]:
                        b1_night_max[m] = nm

    night_audits = {
        "table_a": {"slots": int(a_night_slots), "max_abs_mw": a_night_max},
        "b1_12d": {"slots": int(b1_night_slots), "max_abs_mw": b1_night_max},
        "b2_89d": {"slots": int(b2_night_slots), "max_abs_mw": b2_night_max},
    }

    # F5 common 25-day pointwise hard assertion (Table A F5 vs B2_89d)
    f5_max_diff = 0.0
    f5_max_by_model = {}
    for m in ALL_MODELS:
        md = max(
            float(np.max(np.abs(f5_points_a[(d, s, m)] - pts_b2[(d, s, m)])))
            for d in F5_COMMON_DAYS for s in SITES
        )
        f5_max_by_model[m] = md
        if md > f5_max_diff:
            f5_max_diff = md
    if f5_max_diff > 1e-12:
        raise AssertionError(f"F5 common 25-day sync check failed: {f5_max_diff}")

    # F6 union F7 common 50-day drift (frozen F5 - refit F6/F7)
    drift_f67 = {}
    for m in ALL_MODELS:
        df_frz = daily_b2[(daily_b2["day_idx"].isin(F67_COMMON_DAYS)) & (daily_b2["model"] == m)]
        df_ref = daily_a[(daily_a["day_idx"].isin(F67_COMMON_DAYS)) & (daily_a["model"] == m)]
        frz = float(df_frz["nMAE_pct"].mean())
        ref = float(df_ref["nMAE_pct"].mean())
        drift_f67[m] = {"frozen_nMAE_pct": frz, "refit_nMAE_pct": ref, "frozen_minus_refit_pp": frz - ref}

    # Target-day mutation audit on F7 (day 320, Nov)
    mut_audit = run_target_day_mutation_audit(bundles["F7"], frames, test_day=320)

    # Monthly drift slice on B2_89d (M09, M10, M11, and M10-M11 combined)
    drift_rows = []
    for m in ALL_MODELS:
        sub_all = daily_b2[daily_b2["model"] == m]
        for label, mask in [
            ("M09", sub_all["month"] == 9),
            ("M10", sub_all["month"] == 10),
            ("M11", sub_all["month"] == 11),
            ("M10_M11", sub_all["month"].isin([10, 11])),
            ("B2_ALL", np.ones(len(sub_all), dtype=bool)),
        ]:
            s = sub_all[mask]
            drift_rows.append({
                "model": m,
                "slice": label,
                "n_days": int(len(s)),
                "nMAE_pct": float(s["nMAE_pct"].mean()),
                "daytime_nMAE_pct": float(s["daytime_nMAE_pct"].mean()),
                "daily_sum_power_mae_mw": float(s["daily_sum_power_mae_mw"].mean()),
                "signed_bias_pct": float(s["signed_bias_pct"].mean()),
            })
    drift_df = pd.DataFrame(drift_rows)

    # Fold scores table (all 7 folds, explicitly exposing F7 Nov)
    fold_df = daily_a.groupby(["fold", "model"], as_index=False)[
        ["nMAE_pct", "daytime_nMAE_pct", "daily_sum_power_mae_mw", "signed_bias_pct"]
    ].mean()

    # Site breakdown tables
    site_a_df = case_a.groupby(["site", "model"], as_index=False)[
        ["nMAE_pct", "daytime_nMAE_pct", "daily_sum_power_mae_mw", "signed_bias_pct"]
    ].mean()
    site_b2_df = case_b2.groupby(["site", "model"], as_index=False)[
        ["nMAE_pct", "daytime_nMAE_pct", "daily_sum_power_mae_mw", "signed_bias_pct"]
    ].mean()

    # Bootstrap & pairwise attributions
    gate1_boot, pairwise_rows = compute_bootstrap_and_pairwise(daily_a, daily_b1, daily_b2)

    # Gates 1..6 & winner
    gate_rows, eligible_pass, winner, tie_break_note = evaluate_gates(
        case_a, daily_a, case_b2, daily_b1, daily_b2, plat_a, plat_b1, plat_b2,
        gate1_boot, f5_max_diff, hmm_audit_rows, mono_rows, night_audits, mut_audit,
    )

    # Plateau summary table
    plat_summary_rows = []
    for v in sorted(plat_a["variant"].unique()):
        plat_summary_rows.append({
            "variant": v,
            "table_a_nMAE_pct": float(plat_a[plat_a["variant"] == v]["nMAE_pct"].mean()),
            "b1_12d_nMAE_pct": float(plat_b1[plat_b1["variant"] == v]["nMAE_pct"].mean()),
            "b2_89d_nMAE_pct": float(plat_b2[plat_b2["variant"] == v]["nMAE_pct"].mean()),
        })

    # Write companion CSVs
    case_all = pd.concat([case_a, case_b1, case_b2], ignore_index=True)
    daily_all = pd.concat([daily_a, daily_b1, daily_b2], ignore_index=True)
    case_all.to_csv(OUT / "case_scores.csv", index=False)
    daily_all.to_csv(OUT / "daily_scores.csv", index=False)
    fold_df.to_csv(OUT / "fold_scores.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(OUT / "gate_table.csv", index=False)
    pd.DataFrame(pairwise_rows).to_csv(OUT / "pairwise.csv", index=False)
    pd.DataFrame(hmm_audit_rows).to_csv(OUT / "hmm_audit.csv", index=False)
    pd.DataFrame(mono_rows).to_csv(OUT / "monotonic_audit.csv", index=False)
    drift_df.to_csv(OUT / "monthly_drift.csv", index=False)
    pd.DataFrame(plat_summary_rows).to_csv(OUT / "plateau.csv", index=False)

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    total_runtime_s = time.perf_counter() - t_start

    summary = {
        "contract": "v1_agy-rev1",
        "script_sha256": script_sha,
        "seed": SEED,
        "total_runtime_seconds": float(total_runtime_s),
        "scope": {
            "december_rows_read": False,
            "december_rows_scored": False,
            "train_csv_size_bytes": int(DATA_PATH.stat().st_size),
            "sites": scope_sites,
            "fold_starts": FOLD_STARTS,
            "eval_offset": EVAL_OFFSET,
            "eval_len": EVAL_LEN,
            "b1_days_count": len(B1_DAYS),
            "b2_days_count": len(B2_DAYS),
            "f5_common_days_count": len(F5_COMMON_DAYS),
            "f67_common_days_count": len(F67_COMMON_DAYS),
            "fold_fit_seconds": fold_fit_seconds,
            "f5_single_model_fit_seconds": f5_timing,
            "b2_predict_seconds": float(b2_predict_seconds),
        },
        "table_a_summary": evaluate_subset(daily_a, ALL_MODELS),
        "b1_12d_summary": evaluate_subset(daily_b1, ALL_MODELS),
        "b2_89d_summary": evaluate_subset(daily_b2, ALL_MODELS),
        "site_breakdown": {
            "table_a": {
                s: {m: float(site_a_df[(site_a_df["site"] == s) & (site_a_df["model"] == m)]["nMAE_pct"].iloc[0])
                    for m in ALL_MODELS}
                for s in SITES
            },
            "b2_89d": {
                s: {m: float(site_b2_df[(site_b2_df["site"] == s) & (site_b2_df["model"] == m)]["nMAE_pct"].iloc[0])
                    for m in ALL_MODELS}
                for s in SITES
            },
        },
        "per_fold_params": per_fold_params,
        "fold_scores_nMAE_pct": {
            fn: {m: float(fold_df[(fold_df["fold"] == fn) & (fold_df["model"] == m)]["nMAE_pct"].iloc[0])
                 for m in ALL_MODELS}
            for fn in [f"F{i}" for i in range(1, 8)]
        },
        "b2_monthly_drift": drift_rows,
        "f5_common_25d_audit": {
            "max_abs_diff_mw": float(f5_max_diff),
            "max_abs_diff_mw_by_model": f5_max_by_model,
            "passed_le_1e-12": bool(f5_max_diff <= 1e-12),
        },
        "f67_common_50d_drift": drift_f67,
        "hmm_audit": {
            "all_7_folds_passed": bool(all(r["passed"] for r in hmm_audit_rows)),
            "folds": hmm_audit_rows,
        },
        "monotonic_audit": {
            "all_21_passed": bool(all(r["final_violations"] == 0 for r in mono_rows)),
            "rows": mono_rows,
        },
        "night_zero_audit": night_audits,
        "clip_audit": {"table_a": a_clips, "b2_89d": b2_clips},
        "target_day_mutation_audit": mut_audit,
        "gate1_bootstrap_vs_T_pool": gate1_boot,
        "pairwise_attributions": pairwise_rows,
        "plateau_summary": plat_summary_rows,
    }

    decision = {
        "contract": "v1_agy-rev1",
        "script_sha256": script_sha,
        "eligible_passed": eligible_pass,
        "winner": winner,
        "tie_break_note": tie_break_note,
        "december_rows_read": False,
        "december_rows_scored": False,
        "gate_table": gate_rows,
    }

    assert_no_nonfinite(summary, "summary")
    assert_no_nonfinite(decision, "decision")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"DONE in {total_runtime_s:.2f}s | script_sha256={script_sha}")
    print(f"eligible_passed={eligible_pass} | winner={winner}")
    print(f"hmm_audit all 7 passed: {summary['hmm_audit']['all_7_folds_passed']}")
    print(f"monotonic_audit all 21 passed: {summary['monotonic_audit']['all_21_passed']}")
    print(f"f5_common_25d max_abs_diff_mw: {f5_max_diff}")
    print(f"target_day_mutation_audit: {mut_audit['max_abs_diff_mw_by_site']}")
    print(f"night_slots: A={a_night_slots}, B1={b1_night_slots}, B2={b2_night_slots}")
    print("\n--- Table A / B1_12d / B2_89d nMAE (%) ---")
    for m in ALL_MODELS:
        print(
            f"{m:20s} | A={summary['table_a_summary'][m]['nMAE_pct']:.4f} "
            f"(day={summary['table_a_summary'][m]['daytime_nMAE_pct']:.4f}, "
            f"sumMW={summary['table_a_summary'][m]['daily_sum_power_mae_mw']:.2f}) "
            f"| B1={summary['b1_12d_summary'][m]['nMAE_pct']:.4f} "
            f"| B2={summary['b2_89d_summary'][m]['nMAE_pct']:.4f}"
        )


if __name__ == "__main__":
    main()
