"""Locked Pure-Antigravity Q3 Solution: A2 (HMM3_D4_GlobalWiener).

Model summary:
  1. Per-site 3-parameter photovoltaic thermophysical law (P_phys_3p) with
     derivative monotonicity check and SLSQP constrained fallback.
  2. Per-site astronomical clear-sky envelope G_clear(doy, slot) via daylight
     edges and 0.95 pinball regression on training observed irradiance.
  3. Standardized 4-D (D4) K=3 shared-parameter 1st-order Gaussian HMM fitted
     across independent per-site daily series (no cross-site concatenation).
  4. Causal 7-day forward filter + target-day 2-D NWP marginal likelihood to
     obtain mixture posterior median k_bayes_med on the original k_day scale.
  5. Single power-domain causal global Wiener blending weight alpha_global
     fitted on training days (day >= 7) minimizing equal-site-weight nMAE.

Strict contract:
  - numpy / pandas / scipy / sklearn + stdlib only; ZERO legacy imports.
  - ZERO disk I/O; ZERO mutable cross-call state.
  - predict() reads ONLY the 5 forecast columns (time, site, capacity_mw,
    nwp_ghi, nwp_temp) and 8 history columns; never mutates caller inputs;
    handles arbitrary row ordering and returns shape (96,) in caller order.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.special import erf, logsumexp
from sklearn.linear_model import Ridge

DAY = 96
FORECAST_COLS = ["time", "site", "capacity_mw", "nwp_ghi", "nwp_temp"]
HISTORY_COLS = [
    "time", "site", "capacity_mw",
    "lmd_ghi", "lmd_temp", "nwp_ghi", "nwp_temp", "power_mw",
]
ALPHAS = np.array([round(0.05 * i, 2) for i in range(21)], dtype=float)
_MONO_TEMPS = np.array([-5.0, 5.0, 15.0, 25.0, 35.0], dtype=float)
_MONO_GS = np.array([0.0, 1.1], dtype=float)
_MONO_CON = np.array([[1.0, T - 25.0, 2.0 * g] for T in _MONO_TEMPS for g in _MONO_GS], dtype=float)
_LOG_2PI = math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Physical 3-parameter conversion law + monotonicity audit
# ---------------------------------------------------------------------------
def _phys_design_3p(ghi: np.ndarray, temp: np.ndarray) -> np.ndarray:
    g = np.asarray(ghi, float) / 1000.0
    t = np.asarray(temp, float) - 25.0
    return np.column_stack([g, g * t, g * g])


def _mono_violations(beta: np.ndarray) -> tuple[int, float]:
    derivs = _MONO_CON @ beta
    return int(np.sum(derivs < 0.0)), float(np.min(derivs))


def _fit_phys_3p_site(ghi: np.ndarray, temp: np.ndarray, power_frac: np.ndarray, alpha: float = 1e-4):
    X = _phys_design_3p(ghi, temp)
    y = np.asarray(power_frac, float)
    reg = Ridge(alpha=alpha, fit_intercept=False).fit(X, y)
    beta = reg.coef_.astype(float).copy()
    init_viol, init_min_d = _mono_violations(beta)
    used_fallback = False
    if init_viol > 0:
        used_fallback = True
        XtX = X.T @ X + alpha * np.eye(3)
        Xty = X.T @ y

        def obj(b):
            return float(b @ XtX @ b - 2.0 * b @ Xty)

        def jac(b):
            return 2.0 * (XtX @ b - Xty)

        cons = {"type": "ineq", "fun": lambda b: _MONO_CON @ b, "jac": lambda b: _MONO_CON}
        b0 = np.array([max(beta[0], 0.5), 0.0, 0.0], float)
        res = minimize(
            obj, b0, jac=jac, method="SLSQP", constraints=cons,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if not res.success:
            raise RuntimeError(f"SLSQP monotonic fallback failed: {res.message}")
        beta = res.x.astype(float)
    final_viol, final_min_d = _mono_violations(beta)
    if final_viol != 0:
        raise RuntimeError(f"Monotonicity check failed: final_violations={final_viol}")
    audit = {
        "beta": [float(v) for v in beta],
        "initial_violations": init_viol,
        "initial_min_deriv": init_min_d,
        "used_fallback": used_fallback,
        "final_violations": final_viol,
        "final_min_deriv": final_min_d,
    }
    return beta, audit


def _apply_phys_3p_frac(beta: np.ndarray, ghi: np.ndarray, temp: np.ndarray) -> np.ndarray:
    g = np.asarray(ghi, float) / 1000.0
    t = np.asarray(temp, float) - 25.0
    p = beta[0] * g + beta[1] * g * t + beta[2] * g * g
    p = np.clip(p, 0.0, 1.0)
    return np.where(ghi <= 0.0, 0.0, p)


# ---------------------------------------------------------------------------
# Astronomical clear-sky envelope G_clear
# ---------------------------------------------------------------------------
def _cosz(phi: float, offset: float, doy: np.ndarray, slot: np.ndarray) -> np.ndarray:
    lat = math.radians(phi)
    decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (np.asarray(doy, float) - 81.0) / 365.25)
    solar_h = np.asarray(slot, float) / 4.0 + offset
    ha = np.deg2rad(15.0 * (solar_h - 12.0))
    return math.sin(lat) * np.sin(decl) + math.cos(lat) * np.cos(decl) * np.cos(ha)


def _fit_clear_sky_site(df_tr: pd.DataFrame) -> dict[str, float]:
    times = pd.to_datetime(df_tr["time"])
    slots = (times.dt.hour * 4 + times.dt.minute // 15).to_numpy()
    doy = times.dt.dayofyear.to_numpy()
    nwp = df_tr["nwp_ghi"].to_numpy(float)
    lmd = df_tr["lmd_ghi"].to_numpy(float)
    dates = times.dt.normalize()

    tmp = pd.DataFrame({"date": dates, "doy": doy, "slot": slots, "nwp": nwp})
    edges = tmp[tmp["nwp"] > 0.0].groupby("date", sort=True).agg(
        doy=("doy", "first"), s0=("slot", "min"), s1=("slot", "max")
    )
    e_doy = edges["doy"].to_numpy()
    e_s0 = edges["s0"].to_numpy()
    e_s1 = edges["s1"].to_numpy()

    def resid(theta):
        phi, off = theta
        return np.r_[_cosz(phi, off, e_doy, e_s0), _cosz(phi, off, e_doy, e_s1)]

    ls = least_squares(resid, x0=[30.0, 0.0], bounds=([1.0, -4.0], [60.0, 4.0]))
    phi, off = float(ls.x[0]), float(ls.x[1])
    u = np.maximum(_cosz(phi, off, doy, slots), 0.0)
    use = (nwp > 0.0) & (lmd > 0.0) & (u > 0.05)
    u_use = u[use]
    lmd_use = lmd[use]

    def pinball(theta):
        a, b = theta
        if a < 400.0 or a > 1800.0 or b < 0.8 or b > 1.5:
            return 1e30
        r = lmd_use - a * (u_use ** b)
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


def _gclear_values(params: dict[str, float], times: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(times)
    slots = (ts.dt.hour * 4 + ts.dt.minute // 15).to_numpy()
    doy = ts.dt.dayofyear.to_numpy()
    u = np.maximum(_cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * (u ** params["b"])


def _compute_daily_d4_arrays(lmd_2d: np.ndarray, nwp_2d: np.ndarray, gc_2d: np.ndarray) -> np.ndarray:
    denom_day = np.maximum(gc_2d.sum(axis=1), 1000.0)
    denom_ramp = np.maximum(gc_2d.mean(axis=1), 100.0)
    k_day_lmd = lmd_2d.sum(axis=1) / denom_day
    k_day_nwp = nwp_2d.sum(axis=1) / denom_day
    ramp_lmd = np.std(np.diff(lmd_2d, axis=1), axis=1) / denom_ramp
    ramp_nwp = np.std(np.diff(nwp_2d, axis=1), axis=1) / denom_ramp
    return np.column_stack([k_day_lmd, ramp_lmd, k_day_nwp, ramp_nwp])


# ---------------------------------------------------------------------------
# Standardized D4 K=3 Shared 1st-Order HMM (exact vectorized Baum-Welch)
# ---------------------------------------------------------------------------
def _log_mvnorm_batch(X: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = mu.shape[0]
    cov_sym = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov_sym)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    sol = np.linalg.solve(L, (X - mu).T)
    quad = np.sum(sol * sol, axis=0)
    return -0.5 * (d * _LOG_2PI + logdet + quad)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / _SQRT2))


def _gmm_median_vec(w: np.ndarray, m: np.ndarray, s: np.ndarray, lo: float = -0.5, hi: float = 2.0, steps: int = 70) -> np.ndarray:
    """Exact vectorized 70-step bisection for 3-component Gaussian mixture median."""
    n = w.shape[0]
    s_safe = np.maximum(s, 1e-6)
    lo_a = np.full(n, lo, float)
    hi_a = np.full(n, hi, float)
    for _ in range(5):
        cdf_lo = np.sum(w * _norm_cdf((lo_a[:, None] - m) / s_safe), axis=1)
        need_lo = (cdf_lo > 0.5) & (lo_a > -5.0)
        if not np.any(need_lo):
            break
        lo_a = np.where(need_lo, lo_a - 1.0, lo_a)
    for _ in range(5):
        cdf_hi = np.sum(w * _norm_cdf((hi_a[:, None] - m) / s_safe), axis=1)
        need_hi = (cdf_hi < 0.5) & (hi_a < 5.0)
        if not np.any(need_hi):
            break
        hi_a = np.where(need_hi, hi_a + 1.0, hi_a)
    for _ in range(steps):
        mid = 0.5 * (lo_a + hi_a)
        cdf = np.sum(w * _norm_cdf((mid[:, None] - m) / s_safe), axis=1)
        go_right = cdf < 0.5
        lo_a = np.where(go_right, mid, lo_a)
        hi_a = np.where(go_right, hi_a, mid)
    return 0.5 * (lo_a + hi_a)


def _fit_shared_hmm_d4(
    z_seqs: dict[str, np.ndarray],
    sites: tuple[str, ...],
    mu_z: np.ndarray,
    sd_z: np.ndarray,
    K: int = 3,
    n_iter: int = 30,
    reg: float = 1e-2,
    smooth_a: float = 0.1,
):
    seq_list = [z_seqs[s] for s in sites]
    pooled = np.vstack(seq_list)
    dim = pooled.shape[1]

    # Deterministic 33%/67% quantile initialization on dim 0 (k_day_lmd_z)
    q33, q67 = np.quantile(pooled[:, 0], [1.0 / 3.0, 2.0 / 3.0])
    labels = np.where(pooled[:, 0] <= q33, 0, np.where(pooled[:, 0] <= q67, 1, 2))
    mu = np.zeros((K, dim), float)
    cov_reg = np.zeros((K, dim, dim), float)
    cov_raw = np.zeros((K, dim, dim), float)
    eye_d = np.eye(dim, dtype=float)
    for k in range(K):
        idx = labels == k
        if idx.sum() < 5:
            idx = np.ones(len(pooled), dtype=bool)
        mu[k] = pooled[idx].mean(axis=0)
        c = np.cov(pooled[idx], rowvar=False)
        cov_raw[k] = 0.5 * (c + c.T)
        cov_reg[k] = cov_raw[k] + reg * eye_d

    pi = np.full(K, 1.0 / K, float)
    A = np.full((K, K), 0.30 / (K - 1), float)
    np.fill_diagonal(A, 0.70)

    ll_first = 0.0
    ll_last = 0.0
    gamma_list = []

    for it in range(n_iter):
        gamma_list = []
        xi_sum = np.zeros((K, K), float)
        pi_sum = np.zeros(K, float)
        total_ll = 0.0
        log_pi = np.log(np.maximum(pi, 1e-15))
        log_A = np.log(np.maximum(A, 1e-15))

        for X in seq_list:
            T = X.shape[0]
            logB = np.column_stack([_log_mvnorm_batch(X, mu[k], cov_reg[k]) for k in range(K)])
            log_alpha = np.empty((T, K), float)
            log_alpha[0] = log_pi + logB[0]
            for t in range(1, T):
                log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + logB[t]
            seq_ll = float(logsumexp(log_alpha[-1]))
            total_ll += seq_ll

            log_beta = np.zeros((T, K), float)
            for t in range(T - 2, -1, -1):
                log_beta[t] = logsumexp(log_A + logB[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)

            gamma = np.exp(log_alpha + log_beta - seq_ll)
            gamma /= gamma.sum(axis=1, keepdims=True)
            gamma_list.append(gamma)
            pi_sum += gamma[0]

            # Vectorized expected transition counts across t = 0..T-2
            if T > 1:
                log_xi_all = (
                    log_alpha[:-1, :, None]
                    + log_A[None, :, :]
                    + logB[1:, None, :]
                    + log_beta[1:, None, :]
                    - seq_ll
                )
                xi_sum += np.exp(log_xi_all).sum(axis=0)

        if it == 0:
            ll_first = total_ll
        ll_last = total_ll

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
            cov_reg[k] = cov_raw[k] + reg * eye_d

    # Sort ascending by unstandardized mu_k[0]
    mu_orig_0 = mu_z[0] + sd_z[0] * mu[:, 0]
    order = np.argsort(mu_orig_0)
    pi = pi[order]
    A = A[np.ix_(order, order)]
    mu = mu[order]
    cov_reg = cov_reg[order]
    cov_raw = cov_raw[order]
    gamma_by_site = {s: g[:, order] for s, g in zip(sites, gamma_list)}

    # Precompute Cholesky factors for fast causal filtering
    chol_4d = []
    logdet_4d = []
    chol_2d = []
    logdet_2d = []
    cond_gain = []
    cond_std_orig = []
    for k in range(K):
        L4 = np.linalg.cholesky(0.5 * (cov_reg[k] + cov_reg[k].T))
        chol_4d.append(L4)
        logdet_4d.append(2.0 * float(np.sum(np.log(np.diag(L4)))))

        s_ff = 0.5 * (cov_reg[k, 2:4, 2:4] + cov_reg[k, 2:4, 2:4].T)
        L2 = np.linalg.cholesky(s_ff)
        chol_2d.append(L2)
        logdet_2d.append(2.0 * float(np.sum(np.log(np.diag(L2)))))

        s_yf = cov_reg[k, 0:1, 2:4]
        s_yy = float(cov_reg[k, 0, 0])
        gain = np.linalg.solve(s_ff, s_yf.T).ravel()
        v_z = max(float(s_yy - np.dot(s_yf.ravel(), gain)), 1e-9)
        cond_gain.append(gain)
        cond_std_orig.append(float(sd_z[0]) * math.sqrt(v_z))

    # Diagnostics on UNREGULARIZED standardized covariances
    gammas_all = np.vstack([gamma_by_site[s] for s in sites])
    overall_share = gammas_all.mean(axis=0)
    site_share = {s: [float(v) for v in gamma_by_site[s].mean(axis=0)] for s in sites}
    site_cond_mean = {}
    for s in sites:
        gs = gamma_by_site[s]
        orig_k = mu_z[0] + sd_z[0] * z_seqs[s][:, 0]
        site_cond_mean[s] = [
            float(np.sum(gs[:, k] * orig_k) / max(float(gs[:, k].sum()), 1e-12))
            for k in range(K)
        ]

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

    hmm = {
        "K": K,
        "pi": pi,
        "A": A,
        "log_pi": np.log(np.maximum(pi, 1e-15)),
        "log_A": np.log(np.maximum(A, 1e-15)),
        "mu": mu,
        "cov_reg": cov_reg,
        "mu_z": mu_z,
        "sd_z": sd_z,
        "chol_4d": chol_4d,
        "logdet_4d": logdet_4d,
        "chol_2d": chol_2d,
        "logdet_2d": logdet_2d,
        "cond_gain": np.vstack(cond_gain),
        "cond_std_orig": np.array(cond_std_orig, float),
    }

    all_finite = bool(
        np.all(np.isfinite(pi))
        and np.all(np.isfinite(A))
        and np.all(np.isfinite(mu))
        and np.all(np.isfinite(cov_reg))
        and np.all(np.isfinite(cov_raw))
    )
    audit = {
        "all_finite": all_finite,
        "overall_share": [float(v) for v in overall_share],
        "min_overall_share": float(overall_share.min()),
        "site_share": site_share,
        "min_site_share": float(min(min(v) for v in site_share.values())),
        "mu0_orig": [float(v) for v in mu_orig_0_sorted],
        "min_mu0_gap": float(mu_gaps.min()),
        "trans_diag": [float(v) for v in np.diag(A)],
        "min_trans_diag": float(np.diag(A).min()),
        "raw_min_eigs": raw_min_eigs,
        "raw_min_eig": float(min(raw_min_eigs)),
        "raw_conds": raw_conds,
        "raw_max_cond": float(max(raw_conds)),
        "site_cond_mean_kday": site_cond_mean,
        "ll_first": float(ll_first),
        "ll_last": float(ll_last),
        "n_iter": int(n_iter),
    }
    return hmm, audit


def _hmm_filter_batch(hmm: dict, z_hist_batch: np.ndarray, f_target_batch: np.ndarray):
    """Causal 7-step forward filter for N days simultaneously.

    z_hist_batch: (N, L, 4) strictly preceding target day (typically L=7).
    f_target_batch: (N, 2) target-day standardized [k_day_nwp_z, ramp_nwp_z].
    """
    N, L, _ = z_hist_batch.shape
    K = hmm["K"]
    mu = hmm["mu"]
    log_pi = hmm["log_pi"]
    log_A = hmm["log_A"]

    # Compute 4-D log emissions for all (N, L, K)
    flat = z_hist_batch.reshape(N * L, 4)
    logB = np.empty((N * L, K), float)
    for k in range(K):
        sol = np.linalg.solve(hmm["chol_4d"][k], (flat - mu[k]).T)
        quad = np.sum(sol * sol, axis=0)
        logB[:, k] = -0.5 * (4.0 * _LOG_2PI + hmm["logdet_4d"][k] + quad)
    logB = logB.reshape(N, L, K)

    # Forward recursion across history length L (<= 7 steps)
    log_a = log_pi[None, :] + logB[:, 0, :]
    log_a -= logsumexp(log_a, axis=1, keepdims=True)
    for t in range(1, L):
        # (N, K, 1) + (1, K, K) -> logsumexp axis=1 -> (N, K)
        log_a = logsumexp(log_a[:, :, None] + log_A[None, :, :], axis=1) + logB[:, t, :]
        log_a -= logsumexp(log_a, axis=1, keepdims=True)
    log_pred = logsumexp(log_a[:, :, None] + log_A[None, :, :], axis=1)

    # Target-day 2-D standardized NWP marginal likelihood
    log_lik_f = np.empty((N, K), float)
    for k in range(K):
        sol = np.linalg.solve(hmm["chol_2d"][k], (f_target_batch - mu[k, 2:4]).T)
        quad = np.sum(sol * sol, axis=0)
        log_lik_f[:, k] = -0.5 * (2.0 * _LOG_2PI + hmm["logdet_2d"][k] + quad)

    log_w = log_pred + log_lik_f
    log_w -= logsumexp(log_w, axis=1, keepdims=True)
    w = np.exp(log_w)
    w /= w.sum(axis=1, keepdims=True)

    # Conditional Gaussian of dim 0 given f_target_batch, mapped to original k_day_lmd scale
    mu_z0 = float(hmm["mu_z"][0])
    sd_z0 = float(hmm["sd_z"][0])
    m_orig = np.empty((N, K), float)
    for k in range(K):
        m_z = mu[k, 0] + (f_target_batch - mu[k, 2:4]) @ hmm["cond_gain"][k]
        m_orig[:, k] = mu_z0 + sd_z0 * m_z
    s_orig = np.broadcast_to(hmm["cond_std_orig"][None, :], (N, K))
    k_med = _gmm_median_vec(w, m_orig, s_orig)
    ent = -np.sum(w * np.log(np.maximum(w, 1e-15)), axis=1)
    return k_med, w, ent


def _blend_ghi_batch(k_med: np.ndarray, k_day_nwp: np.ndarray, nwp_2d: np.ndarray, gc_2d: np.ndarray, alpha: float) -> np.ndarray:
    scale = np.clip(k_med / np.maximum(k_day_nwp, 0.15), 0.35, 2.2)[:, None]
    g_scale = scale * nwp_2d
    g_smooth = k_med[:, None] * gc_2d
    gc_eff = np.maximum(gc_2d, 100.0)
    g_blend = np.clip(alpha * g_scale + (1.0 - alpha) * g_smooth, 0.0, 1.25 * gc_eff)
    return np.where(nwp_2d <= 0.0, 0.0, g_blend)


def _group_complete_days(df: pd.DataFrame) -> tuple[list[pd.Timestamp], np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Sort copy of site DataFrame by time and reshape complete 96-slot days."""
    d = df.sort_values("time", kind="mergesort").reset_index(drop=True)
    ts = pd.to_datetime(d["time"])
    dates = ts.dt.normalize()
    counts = dates.value_counts()
    full_dates = sorted(counts[counts == DAY].index)
    if len(full_dates) * DAY != len(d):
        d = d[dates.isin(full_dates)].reset_index(drop=True)
        ts = pd.to_datetime(d["time"])
    n_days = len(full_dates)
    lmd = d["lmd_ghi"].to_numpy(float).reshape(n_days, DAY)
    nwp = d["nwp_ghi"].to_numpy(float).reshape(n_days, DAY)
    temp = d["nwp_temp"].to_numpy(float).reshape(n_days, DAY)
    cap = float(d["capacity_mw"].iloc[0])
    pf = (d["power_mw"].to_numpy(float) / cap).reshape(n_days, DAY)
    return full_dates, lmd, nwp, temp, pf, ts


# ---------------------------------------------------------------------------
# Public competition interface: fit(train) and predict(model, history, forecast)
# ---------------------------------------------------------------------------
def fit(train: pd.DataFrame) -> dict:
    """Fit pure generative A2 (HMM3_D4_GlobalWiener) strictly from train DataFrame."""
    req = HISTORY_COLS
    tr = train[req].copy()
    sites = tuple(sorted(tr["site"].unique().tolist()))

    phys_beta: dict[str, np.ndarray] = {}
    phys_audit: dict[str, dict] = {}
    gc_params: dict[str, dict[str, float]] = {}
    site_data = {}
    d4_by_site: dict[str, np.ndarray] = {}

    for s in sites:
        df_s = tr[tr["site"] == s].sort_values("time", kind="mergesort").reset_index(drop=True)
        cap = float(df_s["capacity_mw"].iloc[0])
        beta, maudit = _fit_phys_3p_site(
            df_s["lmd_ghi"].to_numpy(float),
            df_s["lmd_temp"].to_numpy(float),
            df_s["power_mw"].to_numpy(float) / cap,
            alpha=1e-4,
        )
        phys_beta[s] = beta
        phys_audit[s] = maudit

        gcp = _fit_clear_sky_site(df_s)
        gc_params[s] = gcp

        full_dates, lmd_2d, nwp_2d, temp_2d, pf_2d, ts = _group_complete_days(df_s)
        gc_2d = _gclear_values(gcp, ts).reshape(len(full_dates), DAY)
        d4 = _compute_daily_d4_arrays(lmd_2d, nwp_2d, gc_2d)
        d4_by_site[s] = d4
        site_data[s] = (full_dates, lmd_2d, nwp_2d, temp_2d, pf_2d, gc_2d)

    # Fold/training-only z-score standardization across all sites' daily D4 rows
    pooled_d4 = np.vstack([d4_by_site[s] for s in sites])
    mu_z = pooled_d4.mean(axis=0)
    sd_z = pooled_d4.std(axis=0)
    if np.any(sd_z <= 1e-12):
        raise RuntimeError(f"Degenerate D4 feature std: {sd_z}")
    z_by_site = {s: (d4_by_site[s] - mu_z) / sd_z for s in sites}

    # Shared-parameter D4 K=3 HMM across independent site sequences
    hmm, hmm_audit = _fit_shared_hmm_d4(
        z_by_site, sites, mu_z, sd_z, K=3, n_iter=30, reg=1e-2, smooth_a=0.1
    )

    # Vectorized power-domain causal global Wiener alpha_global fitting (day >= 7)
    site_curves = []
    train_entropies = []
    train_max_w = []
    for s in sites:
        full_dates, _, nwp_2d, temp_2d, pf_2d, gc_2d = site_data[s]
        n_days = len(full_dates)
        if n_days <= 7:
            continue
        z_s = z_by_site[s]
        d4_s = d4_by_site[s]
        idx = np.arange(7, n_days)
        # Build (N, 7, 4) causal history window tensor
        win_idx = idx[:, None] - np.arange(7, 0, -1)[None, :]
        z_hist = z_s[win_idx]
        f_targ = z_s[idx, 2:4]
        k_med, w_k, ent = _hmm_filter_batch(hmm, z_hist, f_targ)
        train_entropies.append(ent)
        train_max_w.append(w_k.max(axis=1))

        nwp_e = nwp_2d[idx]
        temp_e = temp_2d[idx]
        pf_e = pf_2d[idx]
        gc_e = gc_2d[idx]
        k_day_nwp = d4_s[idx, 2]
        beta = phys_beta[s]

        scale = np.clip(k_med / np.maximum(k_day_nwp, 0.15), 0.35, 2.2)[:, None]
        g_scale = scale * nwp_e
        g_smooth = k_med[:, None] * gc_e
        gc_cap = 1.25 * np.maximum(gc_e, 100.0)
        night = nwp_e <= 0.0
        t_shift = temp_e - 25.0

        curve = np.empty(len(ALPHAS), float)
        for ai, a in enumerate(ALPHAS):
            g_b = np.clip(a * g_scale + (1.0 - a) * g_smooth, 0.0, gc_cap)
            g_b = np.where(night, 0.0, g_b)
            g_kw = g_b / 1000.0
            p_hat = beta[0] * g_kw + beta[1] * g_kw * t_shift + beta[2] * g_kw * g_kw
            p_hat = np.clip(p_hat, 0.0, 1.0)
            p_hat = np.where(night, 0.0, p_hat)
            curve[ai] = float(np.mean(np.abs(p_hat - pf_e)))
        site_curves.append(curve)

    if site_curves:
        glob_curve = np.mean(site_curves, axis=0)
        alpha_global = float(ALPHAS[int(np.argmin(glob_curve))])
        all_ent = np.concatenate(train_entropies)
        all_mw = np.concatenate(train_max_w)
        hmm_audit["train_causal_mean_entropy"] = float(all_ent.mean())
        hmm_audit["train_causal_high_conf_ge_060"] = float(np.mean(all_mw >= 0.60))
    else:
        alpha_global = 1.0
        glob_curve = np.zeros(len(ALPHAS), float)

    return {
        "model_name": "A2_HMM3_D4_GlobalWiener",
        "sites": sites,
        "phys_beta": phys_beta,
        "gc_params": gc_params,
        "hmm": hmm,
        "alpha_global": alpha_global,
        "audit": {
            "alpha_global": alpha_global,
            "alpha_grid_nmae_pct": [float(v * 100.0) for v in glob_curve],
            "train_days_per_site": {s: int(len(site_data[s][0])) for s in sites},
            "phys_audit": phys_audit,
            "gc_params": gc_params,
            "hmm_audit": hmm_audit,
        },
    }


def predict(model: dict, history: pd.DataFrame, forecast: pd.DataFrame) -> np.ndarray:
    """Predict 96-slot power (MW) for one target day without mutating inputs.

    Reads strictly HISTORY_COLS from history and FORECAST_COLS from forecast.
    """
    fc_raw = forecast[FORECAST_COLS].copy()
    if len(fc_raw) != DAY:
        raise ValueError(f"Expected forecast length {DAY}, got {len(fc_raw)}")
    fc_raw["_orig_pos"] = np.arange(DAY, dtype=int)
    fc_sorted = fc_raw.sort_values("time", kind="mergesort").reset_index(drop=True)

    site = str(fc_sorted["site"].iloc[0])
    cap = float(fc_sorted["capacity_mw"].iloc[0])
    nwp_f = fc_sorted["nwp_ghi"].to_numpy(float)
    temp_f = fc_sorted["nwp_temp"].to_numpy(float)
    ts_f = pd.to_datetime(fc_sorted["time"])

    gc_p = model["gc_params"][site]
    beta = model["phys_beta"][site]
    hmm = model["hmm"]
    mu_z = hmm["mu_z"]
    sd_z = hmm["sd_z"]

    gc_f = _gclear_values(gc_p, ts_f)
    denom_day_f = max(float(gc_f.sum()), 1000.0)
    denom_ramp_f = max(float(gc_f.mean()), 100.0)
    k_day_nwp_f = float(nwp_f.sum() / denom_day_f)
    ramp_nwp_f = float(np.std(np.diff(nwp_f)) / denom_ramp_f)
    f_target_z = (np.array([k_day_nwp_f, ramp_nwp_f], float) - mu_z[2:4]) / sd_z[2:4]

    # Build history daily D4 strictly from the 7 days immediately prior to forecast
    h_raw = history[HISTORY_COLS].copy()
    if "site" in h_raw.columns:
        h_raw = h_raw[h_raw["site"].astype(str) == site]
    h_sorted = h_raw.sort_values("time", kind="mergesort").reset_index(drop=True)
    h_ts = pd.to_datetime(h_sorted["time"])
    t_fc_start = ts_f.iloc[0]
    h_sorted = h_sorted[h_ts < t_fc_start].reset_index(drop=True)
    h_ts = pd.to_datetime(h_sorted["time"])

    h_dates = h_ts.dt.normalize()
    counts = h_dates.value_counts()
    full_dates = sorted(counts[counts == DAY].index)
    if len(full_dates) < 1:
        # Defensive fallback if history has no complete day
        p_frac = _apply_phys_3p_frac(beta, nwp_f, temp_f)
        mw_sorted = np.where(nwp_f <= 0.0, 0.0, np.clip(p_frac, 0.0, 1.0) * cap)
    else:
        use_dates = full_dates[-7:]
        h_use = h_sorted[h_dates.isin(use_dates)].reset_index(drop=True)
        n_h = len(use_dates)
        lmd_h = h_use["lmd_ghi"].to_numpy(float).reshape(n_h, DAY)
        nwp_h = h_use["nwp_ghi"].to_numpy(float).reshape(n_h, DAY)
        gc_h = _gclear_values(gc_p, h_use["time"]).reshape(n_h, DAY)
        d4_h = _compute_daily_d4_arrays(lmd_h, nwp_h, gc_h)
        z_hist = (d4_h - mu_z) / sd_z

        k_med_arr, _, _ = _hmm_filter_batch(hmm, z_hist[None, :, :], f_target_z[None, :])
        k_med = float(k_med_arr[0])

        g_blend = _blend_ghi_batch(
            np.array([k_med], float),
            np.array([k_day_nwp_f], float),
            nwp_f[None, :],
            gc_f[None, :],
            float(model["alpha_global"]),
        )[0]
        p_frac = _apply_phys_3p_frac(beta, g_blend, temp_f)
        mw_sorted = np.where(nwp_f <= 0.0, 0.0, np.clip(p_frac, 0.0, 1.0) * cap)

    # Restore caller's original forecast row ordering
    out = np.empty(DAY, float)
    out[fc_sorted["_orig_pos"].to_numpy(int)] = mw_sorted
    return out
