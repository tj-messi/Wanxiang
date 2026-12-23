"""From-scratch forensic EDA for Q3 (Jan-Nov 2025 ONLY).

Strictly zero imports from legacy q3_* directories.
Reads ONLY validated byte ranges strictly prior to 2025-11-30 00:00:00.
December rows are NEVER read, parsed, or scored.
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

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2, kurtosis, pearsonr, skew, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Wanxiang_PV_Student" / "train.csv"
SEED = 42
DAY = 96
SITES = ("A", "B", "C")
CAPS = {"A": 8.0, "B": 15.0, "C": 25.0}
CUTOFF = pd.Timestamp("2025-11-30 00:00:00")
EXPECTED_END = pd.Timestamp("2025-11-29 23:45:00")
EXPECTED_DAYS = 333  # 2025-01-01 .. 2025-11-29 inclusive
EXPECTED_ROWS_PER_SITE = EXPECTED_DAYS * DAY  # 31968

# Whitelisted pre-December byte ranges (verified below via SHA-256 + timestamp assert).
# Note: only these byte spans are read; December bytes are never loaded.
BYTE_SLICES = {
    "A": (65, 1951559),
    "B": (2132604, 4113201),
    "C": (4297690, 6279924),
}


def load_jan_nov_frames():
    if DATA_PATH.stat().st_size != 6464878:
        raise ValueError("Unexpected train.csv size")
    frames = {}
    scope = {}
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
                raise AssertionError(f"{site}: got {len(df)} rows != {EXPECTED_ROWS_PER_SITE}")
            if not pd.DatetimeIndex(df["time"]).equals(expected_grid):
                raise AssertionError(f"{site}: time grid mismatch")
            if df["time"].max() >= CUTOFF:
                raise AssertionError(f"{site}: December row leaked!")
            if not df["site"].eq(site).all() or not df["capacity_mw"].eq(CAPS[site]).all():
                raise AssertionError(f"{site}: site/capacity mismatch")
            if df.isna().any().any():
                raise AssertionError(f"{site}: missing values present")
            frames[site] = df
            scope[site] = {
                "byte_start": b0,
                "byte_stop": b1,
                "byte_sha256": sha,
                "rows": int(len(df)),
                "days": int(len(df) // DAY),
                "min_time": str(df["time"].min()),
                "max_time": str(df["time"].max()),
                "capacity_mw": CAPS[site],
            }
    return frames, scope


# ---------------------------------------------------------------------------
# 1. Photovoltaic thermophysical conversion law
# ---------------------------------------------------------------------------
def _phys_design(ghi, temp, times, mode):
    g = np.asarray(ghi, float) / 1000.0
    t = np.asarray(temp, float) - 25.0
    acc = times.dt if isinstance(times, pd.Series) else times
    hour = acc.hour.to_numpy() + acc.minute.to_numpy() / 60.0
    doy = acc.dayofyear.to_numpy()
    cols = [g, g * t, g * g]
    if mode in ("5p", "7p"):
        ang_d = 2.0 * np.pi * hour / 24.0
        cols.extend([g * np.sin(ang_d), g * np.cos(ang_d)])
    if mode == "7p":
        ang_y = 2.0 * np.pi * doy / 365.25
        cols.extend([g * np.sin(ang_y), g * np.cos(ang_y)])
    return np.column_stack(cols)


def _autocorr(x, lag):
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 1e-18:
        return 0.0
    return float(np.dot(x[lag:], x[:-lag]) / denom)


def analyze_physics(frames):
    out = {}
    phys_params = {}
    for site in SITES:
        df = frames[site]
        y = (df["power_mw"] / df["capacity_mw"]).to_numpy(float)
        ghi = df["lmd_ghi"].to_numpy(float)
        nwp = df["nwp_ghi"].to_numpy(float)
        temp = df["lmd_temp"].to_numpy(float)
        times = df["time"]
        zero_lmd_nz_pow = int(np.sum((ghi <= 0) & (np.abs(y) > 1e-9)))
        zero_nwp_nz_pow = int(np.sum((nwp <= 0) & (np.abs(y) > 1e-9)))
        zero_lmd_pos_nwp = int(np.sum((ghi <= 0) & (nwp > 0)))
        pos_lmd_zero_nwp = int(np.sum((ghi > 0) & (nwp <= 0)))
        clip_high = int(np.sum(y >= 0.999))
        clip_low = int(np.sum(y <= 0.0))
        max_pf = float(y.max())

        models = {}
        for mode in ("3p", "5p", "7p"):
            X = _phys_design(ghi, temp, times, mode)
            reg = Ridge(alpha=1.0, fit_intercept=False).fit(X, y)
            beta = reg.coef_.astype(float)
            pred = np.clip(X @ beta, 0.0, 1.0)
            res = y - pred
            nmae = float(np.mean(np.abs(res)) * 100.0)
            rmse = float(np.sqrt(np.mean(res * res)) * 100.0)
            live = ghi > 0
            day_nmae = float(np.mean(np.abs(res[live])) * 100.0)
            r2 = float(1.0 - np.sum(res * res) / np.sum((y - y.mean()) ** 2))
            entry = {
                "beta": [float(v) for v in beta],
                "nMAE_pct": nmae,
                "RMSE_pct": rmse,
                "daytime_nMAE_pct": day_nmae,
                "R2": r2,
                "resid_mean_pct": float(res.mean() * 100.0),
                "resid_std_pct": float(res.std() * 100.0),
                "resid_skew_live": float(skew(res[live])),
                "resid_excess_kurtosis_live": float(kurtosis(res[live])),
                "resid_ac_lag1": _autocorr(res, 1),
                "resid_ac_lag4": _autocorr(res, 4),
                "resid_ac_lag96": _autocorr(res, 96),
                "resid_live_ac_lag1": _autocorr(res[live], 1),
            }
            if mode == "3p":
                eta = beta[0]
                gamma = beta[1] / eta if abs(eta) > 1e-12 else 0.0
                c_noct = beta[2] / beta[1] if abs(beta[1]) > 1e-12 else 0.0
                entry["recovered_eta"] = float(eta)
                entry["recovered_gamma_per_C"] = float(gamma)
                entry["recovered_c_C_per_kWm2"] = float(c_noct)
            if mode == "5p":
                phys_params[site] = beta
            models[mode] = entry

        # Nonparametric upper-bound check using HGBDT on observed (lmd_ghi, lmd_temp, hour, doy)
        hour = (times.dt.hour + times.dt.minute / 60.0).to_numpy()
        doy = times.dt.dayofyear.to_numpy()
        live = ghi > 0
        # Evaluate 5-fold blocked CV (chronological chunks) so we don't overfit noise
        X_np = np.column_stack([ghi / 1000.0, temp, hour, doy])
        n = len(df)
        preds_np = np.zeros(n)
        for k in range(5):
            va = np.zeros(n, dtype=bool)
            va[k * (n // 5):(k + 1) * (n // 5) if k < 4 else n] = True
            tr = (~va) & live
            mdl = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=50, learning_rate=0.05, random_state=SEED
            ).fit(X_np[tr], y[tr])
            p_va = np.clip(mdl.predict(X_np[va]), 0.0, 1.0)
            p_va[ghi[va] <= 0] = 0.0
            preds_np[va] = p_va
        res_np = y - preds_np

        # Heteroskedasticity by GHI bin (using 5p model)
        X5 = _phys_design(ghi, temp, times, "5p")
        res5 = y - np.clip(X5 @ phys_params[site], 0.0, 1.0)
        bins = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1200)]
        het = {}
        for lo, hi in bins:
            m = (ghi > lo) & (ghi <= hi)
            if m.sum() > 20:
                het[f"{lo}-{hi}"] = {
                    "n": int(m.sum()),
                    "mean_pct": float(res5[m].mean() * 100.0),
                    "std_pct": float(res5[m].std() * 100.0),
                    "mae_pct": float(np.mean(np.abs(res5[m])) * 100.0),
                    "ratio_std_to_g": float(res5[m].std() / np.mean(ghi[m] / 1000.0)),
                }

        # Monthly efficiency drift (bright slots ghi > 400)
        bright = ghi > 400.0
        months = times.dt.month.to_numpy()
        monthly_eff = {}
        for mo in range(1, 12):
            m = bright & (months == mo)
            if m.sum() > 10:
                monthly_eff[str(mo)] = {
                    "eff_ratio_P_over_g": float(np.mean(y[m] / (ghi[m] / 1000.0))),
                    "mean_temp": float(np.mean(temp[m])),
                    "resid5p_mean_pct": float(np.mean(res5[m]) * 100.0),
                    "resid5p_std_pct": float(np.std(res5[m]) * 100.0),
                }

        # Check linear multiplicative noise vs additive noise in 5p residual
        # Also check autocorrelation of normalized residual res5 / g on bright slots
        norm_res = res5[bright] / (ghi[bright] / 1000.0)

        out[site] = {
            "capacity_mw": CAPS[site],
            "max_power_frac": max_pf,
            "zero_lmd_nonzero_power": zero_lmd_nz_pow,
            "zero_nwp_nonzero_power": zero_nwp_nz_pow,
            "zero_lmd_pos_nwp": zero_lmd_pos_nwp,
            "pos_lmd_zero_nwp": pos_lmd_zero_nwp,
            "clip_high_ge_0.999": clip_high,
            "clip_low_le_0": clip_low,
            "models": models,
            "nonparametric_hgb_5fold_nMAE_pct": float(np.mean(np.abs(res_np)) * 100.0),
            "nonparametric_hgb_5fold_RMSE_pct": float(np.sqrt(np.mean(res_np * res_np)) * 100.0),
            "nonparametric_hgb_5fold_day_nMAE_pct": float(np.mean(np.abs(res_np[live])) * 100.0),
            "resid5p_by_ghi_bin": het,
            "resid5p_bright_norm_std": float(norm_res.std()),
            "resid5p_bright_norm_ac1": _autocorr(norm_res, 1),
            "monthly_efficiency_bright": monthly_eff,
        }
    return out, phys_params


# ---------------------------------------------------------------------------
# 2. Astronomical clear-sky envelope G_clear(site, doy, slot)
# ---------------------------------------------------------------------------
def _cosz(phi, offset, doy, slot):
    lat = np.deg2rad(phi)
    decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (np.asarray(doy) - 81.0) / 365.25)
    solar_h = np.asarray(slot) / 4.0 + offset
    ha = np.deg2rad(15.0 * (solar_h - 12.0))
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)


def fit_clear_sky(frames):
    astro = {}
    summary = {}
    for site in SITES:
        df = frames[site]
        slots = (df["time"].dt.hour * 4 + df["time"].dt.minute // 15).to_numpy()
        doy = df["time"].dt.dayofyear.to_numpy()
        nwp = df["nwp_ghi"].to_numpy(float)
        lmd = df["lmd_ghi"].to_numpy(float)
        dates = df["time"].dt.date

        # Compare daylight edge slots between lmd_ghi > 0 and nwp_ghi > 0
        tmp = pd.DataFrame({"date": dates, "doy": doy, "slot": slots, "nwp": nwp, "lmd": lmd})
        e_nwp = tmp[tmp.nwp > 0].groupby("date").agg(doy=("doy", "first"), s0=("slot", "min"), s1=("slot", "max"))
        e_lmd = tmp[tmp.lmd > 0].groupby("date").agg(doy=("doy", "first"), s0=("slot", "min"), s1=("slot", "max"))
        edge_same_first = int((e_nwp["s0"] == e_lmd["s0"]).sum())
        edge_same_last = int((e_nwp["s1"] == e_lmd["s1"]).sum())

        def resid(theta):
            phi, off = theta
            return np.r_[
                _cosz(phi, off, e_nwp["doy"].to_numpy(), e_nwp["s0"].to_numpy()),
                _cosz(phi, off, e_nwp["doy"].to_numpy(), e_nwp["s1"].to_numpy()),
            ]

        ls = least_squares(resid, x0=[30.0, 0.0], bounds=([1.0, -4.0], [60.0, 4.0]))
        phi, off = float(ls.x[0]), float(ls.x[1])
        u = np.maximum(_cosz(phi, off, doy, slots), 0.0)
        # Check cosz edge residual
        u_edge_rms = float(np.sqrt(np.mean(ls.fun ** 2)))

        # Fit 95th and 98th percentile pinball envelopes: a * u^b
        use = (nwp > 0) & (lmd > 0) & (u > 0.05)
        fits_q = {}
        for q in (0.95, 0.98):
            def pinball(theta):
                a, b = theta
                r = lmd[use] - a * (u[use] ** b)
                return float(np.where(r >= 0, q * r, (q - 1.0) * r).sum())
            res = minimize(pinball, [1000.0, 1.0], bounds=[(400.0, 1800.0), (0.6, 1.6)],
                           method="Nelder-Mead", options={"maxiter": 2000})
            fits_q[q] = (float(res.x[0]), float(res.x[1]))

        a95, b95 = fits_q[0.95]
        gc = a95 * (u ** b95)
        # Over-envelope checks
        noon = (df["time"].dt.hour >= 11) & (df["time"].dt.hour < 13)
        twilight = (gc > 0) & (gc < 100.0)
        live = nwp > 0
        # Also compute daily totals
        gc_d = gc.reshape(EXPECTED_DAYS, DAY)
        lmd_d = lmd.reshape(EXPECTED_DAYS, DAY)
        nwp_d = nwp.reshape(EXPECTED_DAYS, DAY)
        kday_lmd = lmd_d.sum(1) / np.maximum(gc_d.sum(1), 1000.0)
        kday_nwp = nwp_d.sum(1) / np.maximum(gc_d.sum(1), 1000.0)

        astro[site] = {"phi": phi, "offset": off, "a": a95, "b": b95}
        summary[site] = {
            "phi_deg": phi,
            "solar_offset_hr": off,
            "edge_rmse_cosz": u_edge_rms,
            "edges_identical_first_days": edge_same_first,
            "edges_identical_last_days": edge_same_last,
            "total_days": EXPECTED_DAYS,
            "q95_a": a95,
            "q95_b": b95,
            "q98_a": fits_q[0.98][0],
            "q98_b": fits_q[0.98][1],
            "max_lmd_ghi": float(lmd.max()),
            "max_nwp_ghi": float(nwp.max()),
            "max_gclear": float(gc.max()),
            "twilight_frac_of_daylight": float(twilight[live].mean()),
            "noon_lmd_over_gc95_frac": float((lmd[noon] > gc[noon]).mean()),
            "noon_lmd_over_115gc95_frac": float((lmd[noon] > 1.15 * gc[noon]).mean()),
            "noon_nwp_over_gc95_frac": float((nwp[noon] > gc[noon]).mean()),
            "k_day_lmd_mean": float(kday_lmd.mean()),
            "k_day_lmd_std": float(kday_lmd.std()),
            "k_day_lmd_min_max": [float(kday_lmd.min()), float(kday_lmd.max())],
            "k_day_nwp_mean": float(kday_nwp.mean()),
            "k_day_nwp_std": float(kday_nwp.std()),
            "k_day_lmd_minus_nwp_mean": float((kday_lmd - kday_nwp).mean()),
            "k_day_lmd_minus_nwp_std": float((kday_lmd - kday_nwp).std()),
            "k_day_lmd_minus_nwp_skew": float(skew(kday_lmd - kday_nwp)),
            "k_day_lmd_minus_nwp_kurtosis": float(kurtosis(kday_lmd - kday_nwp)),
            "k_day_err_mean_minus_median": float((kday_lmd - kday_nwp).mean() - np.median(kday_lmd - kday_nwp)),
        }
    return astro, summary


def gclear_series(params, times):
    acc = times.dt if isinstance(times, pd.Series) else times
    slots = acc.hour.to_numpy() * 4 + acc.minute.to_numpy() // 15
    doy = acc.dayofyear.to_numpy()
    u = np.maximum(_cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * (u ** params["b"])


def build_daily_panel(frames, astro, phys_params):
    """Build per-site slot arrays & daily feature panels (1-11m only)."""
    panel = {}
    daily_dfs = {}
    for site in SITES:
        df = frames[site]
        gc = gclear_series(astro[site], df["time"])
        eff = np.maximum(gc, 100.0)
        lmd = df["lmd_ghi"].to_numpy(float)
        nwp = df["nwp_ghi"].to_numpy(float)
        tlmd = df["lmd_temp"].to_numpy(float)
        tnwp = df["nwp_temp"].to_numpy(float)
        pf = (df["power_mw"] / df["capacity_mw"]).to_numpy(float)
        cap = CAPS[site]
        X5 = _phys_design(nwp, tnwp, df["time"], "5p")
        p_nwp = np.clip(X5 @ phys_params[site], 0.0, 1.0)
        p_nwp[nwp <= 0] = 0.0

        gc_d = gc.reshape(EXPECTED_DAYS, DAY)
        eff_d = eff.reshape(EXPECTED_DAYS, DAY)
        lmd_d = lmd.reshape(EXPECTED_DAYS, DAY)
        nwp_d = nwp.reshape(EXPECTED_DAYS, DAY)
        tlmd_d = tlmd.reshape(EXPECTED_DAYS, DAY)
        tnwp_d = tnwp.reshape(EXPECTED_DAYS, DAY)
        pf_d = pf.reshape(EXPECTED_DAYS, DAY)
        pnwp_d = p_nwp.reshape(EXPECTED_DAYS, DAY)
        times_d = df["time"].to_numpy().reshape(EXPECTED_DAYS, DAY)
        hours = (df["time"].dt.hour + df["time"].dt.minute / 60.0).to_numpy()[:DAY]
        months = df["time"].dt.month.to_numpy().reshape(EXPECTED_DAYS, DAY)[:, 0]
        doys = df["time"].dt.dayofyear.to_numpy().reshape(EXPECTED_DAYS, DAY)[:, 0]
        dates = pd.to_datetime(times_d[:, 0]).strftime("%Y-%m-%d").to_numpy()

        kday_lmd = lmd_d.sum(1) / np.maximum(gc_d.sum(1), 1000.0)
        kday_nwp = nwp_d.sum(1) / np.maximum(gc_d.sum(1), 1000.0)
        denom_mean = np.maximum(gc_d.mean(1), 100.0)
        ramp_lmd = np.std(np.diff(lmd_d, axis=1), axis=1) / denom_mean
        ramp_nwp = np.std(np.diff(nwp_d, axis=1), axis=1) / denom_mean

        def seg_k(arr_d, h0, h1):
            m = (hours >= h0) & (hours < h1)
            return arr_d[:, m].sum(1) / np.maximum(gc_d[:, m].sum(1), 200.0)

        m_morn = seg_k(lmd_d, 6, 11)
        m_mid = seg_k(lmd_d, 11, 14)
        m_aft = seg_k(lmd_d, 12, 15)
        m_eve = seg_k(lmd_d, 15, 18)
        mn_morn = seg_k(nwp_d, 6, 11)
        mn_mid = seg_k(nwp_d, 11, 14)
        mn_aft = seg_k(nwp_d, 12, 15)
        mn_eve = seg_k(nwp_d, 15, 18)
        m_early = seg_k(lmd_d, 6, 10)
        e_T = (tlmd_d - tnwp_d).mean(1)
        e_T_night = (tlmd_d[:, hours >= 21] - tnwp_d[:, hours >= 21]).mean(1)
        t_lmd_mean = tlmd_d.mean(1)
        t_nwp_mean = tnwp_d.mean(1)
        pow_res_mean = (pf_d - pnwp_d).mean(1) * 100.0  # signed %
        pow_mae = np.mean(np.abs(pf_d - pnwp_d), axis=1) * 100.0

        panel[site] = {
            "gc_d": gc_d, "eff_d": eff_d, "lmd_d": lmd_d, "nwp_d": nwp_d,
            "tlmd_d": tlmd_d, "tnwp_d": tnwp_d, "pf_d": pf_d, "pnwp_d": pnwp_d,
            "hours": hours, "months": months, "doys": doys, "dates": dates,
            "kday_lmd": kday_lmd, "kday_nwp": kday_nwp,
            "ramp_lmd": ramp_lmd, "ramp_nwp": ramp_nwp,
            "k_morn_lmd": m_morn, "k_aft_lmd": m_aft,
            "k_morn_nwp": mn_morn, "k_aft_nwp": mn_aft,
            "times_all": df["time"],
        }
        daily_dfs[site] = pd.DataFrame({
            "site": site, "date": dates, "day": np.arange(EXPECTED_DAYS),
            "month": months, "doy": doys,
            "k_day_lmd": kday_lmd, "k_day_nwp": kday_nwp,
            "e_k": kday_lmd - kday_nwp,
            "ramp_lmd": ramp_lmd, "ramp_nwp": ramp_nwp,
            "e_ramp": ramp_lmd - ramp_nwp,
            "k_morn_lmd": m_morn, "k_mid_lmd": m_mid,
            "k_aft_lmd": m_aft, "k_eve_lmd": m_eve,
            "k_morn_nwp": mn_morn, "k_mid_nwp": mn_mid,
            "k_aft_nwp": mn_aft, "k_eve_nwp": mn_eve,
            "e_k_eve": m_eve - mn_eve,
            "k_early_lmd": m_early,
            "e_T": e_T, "e_T_night": e_T_night,
            "t_lmd_mean": t_lmd_mean, "t_nwp_mean": t_nwp_mean,
            "pow_res_mean_pct": pow_res_mean, "pow_mae_pct": pow_mae,
        })
    return panel, daily_dfs


# ---------------------------------------------------------------------------
# 3. Within-day NWP error generation & EXACT-UNIT Wiener shrinkage potential
# ---------------------------------------------------------------------------
def _eval_ghi_to_nmae(ghi_d, site, p_site, beta, times_all):
    nwp_d = p_site["nwp_d"]
    tnwp_d = p_site["tnwp_d"]
    pf_d = p_site["pf_d"]
    ghi_flat = np.clip(ghi_d, 0.0, 1.25 * p_site["eff_d"]).ravel()
    X5 = _phys_design(ghi_flat, tnwp_d.ravel(), times_all, "5p")
    pred = np.clip(X5 @ beta, 0.0, 1.0)
    pred[nwp_d.ravel() <= 0] = 0.0
    return float(np.mean(np.abs(pred - pf_d.ravel())) * 100.0)


def _eval_ghi_to_slot_err(ghi_d, p_site, beta, times_all):
    nwp_d = p_site["nwp_d"]
    tnwp_d = p_site["tnwp_d"]
    pf_d = p_site["pf_d"]
    ghi_flat = np.clip(ghi_d, 0.0, 1.25 * p_site["eff_d"]).ravel()
    X5 = _phys_design(ghi_flat, tnwp_d.ravel(), times_all, "5p")
    pred = np.clip(X5 @ beta, 0.0, 1.0)
    pred[nwp_d.ravel() <= 0] = 0.0
    return np.abs(pred - pf_d.ravel()).reshape(EXPECTED_DAYS, DAY) * 100.0


def analyze_within_day_and_wiener(panel, phys_params):
    res = {"within_day_stats": {}, "wiener_exact_unit_oracle": {}, "raw_nwp_baseline_nMAE_pct": {}}
    all_dk_lmd, all_dk_nwp, all_kn_day, all_kl_day = [], [], [], []
    all_e_slot = []
    all_err_morn, all_err_aft = [], []

    # Per-site within-day stats + exact-unit Oracle evaluations
    oracle_err_scale, oracle_err_smooth = [], []
    oracle_scale_by_site, oracle_smooth_by_site = {}, {}
    site_grid_loss = {}
    alphas = np.linspace(0.0, 1.0, 21)

    for site in SITES:
        ps = panel[site]
        beta = phys_params[site]
        t_all = ps["times_all"]
        gc_d, eff_d, lmd_d, nwp_d = ps["gc_d"], ps["eff_d"], ps["lmd_d"], ps["nwp_d"]
        kdl, kdn = ps["kday_lmd"], ps["kday_nwp"]

        # Raw P_phys(nwp) baseline
        res["raw_nwp_baseline_nMAE_pct"][site] = _eval_ghi_to_nmae(nwp_d, site, ps, beta, t_all)

        # Within-day deviations on bright clear-sky slots (gc >= 100 W/m^2)
        bright = gc_d >= 100.0
        kl_s = lmd_d / eff_d
        kn_s = nwp_d / eff_d
        dk_lmd = kl_s - kdl[:, None]
        dk_nwp = kn_s - kdn[:, None]

        def stats_pair(mask):
            x = dk_nwp[mask]
            y = dk_lmd[mask]
            if len(x) < 30:
                return None
            r = float(np.corrcoef(x, y)[0, 1])
            slope = float(np.cov(x, y, ddof=0)[0, 1] / max(np.var(x), 1e-12))
            return {
                "n_slots": int(len(x)),
                "r_within": r,
                "beta_within": slope,
                "std_dk_lmd": float(np.std(y)),
                "std_dk_nwp": float(np.std(x)),
                "std_diff": float(np.std(y - x)),
                "mae_diff": float(np.mean(np.abs(y - x))),
                "mae_smooth_zero": float(np.mean(np.abs(y))),
            }

        regimes = {
            "all_bright": bright,
            "k_lmd_low_lt045": bright & (kdl[:, None] < 0.45),
            "k_lmd_mid_045_078": bright & (kdl[:, None] >= 0.45) & (kdl[:, None] < 0.78),
            "k_lmd_high_ge078": bright & (kdl[:, None] >= 0.78),
            "k_nwp_low_lt045": bright & (kdn[:, None] < 0.45),
            "k_nwp_mid_045_078": bright & (kdn[:, None] >= 0.45) & (kdn[:, None] < 0.78),
            "k_nwp_high_ge078": bright & (kdn[:, None] >= 0.78),
        }
        # Slot-level residual autocorrelation inside days (lags 1..8)
        e_d = kl_s - kn_s
        lags_raw = {}
        lags_demeaned = {}
        for lag in range(1, 9):
            xs_r, ys_r = [], []
            xs_m, ys_m = [], []
            for d in range(EXPECTED_DAYS):
                mb = bright[d]
                idx = np.where(mb)[0]
                if len(idx) > lag:
                    v_r = e_d[d, idx]
                    v_m = (dk_lmd[d, idx] - dk_nwp[d, idx])
                    xs_r.append(v_r[lag:]); ys_r.append(v_r[:-lag])
                    xs_m.append(v_m[lag:]); ys_m.append(v_m[:-lag])
            lags_raw[f"lag{lag}"] = float(np.corrcoef(np.concatenate(xs_r), np.concatenate(ys_r))[0, 1])
            lags_demeaned[f"lag{lag}"] = float(np.corrcoef(np.concatenate(xs_m), np.concatenate(ys_m))[0, 1])

        # Cross-slot phase-shift correlation for tau in -4..+4
        phase_corr = {}
        for tau in range(-4, 5):
            xs, ys = [], []
            for d in range(EXPECTED_DAYS):
                mb = bright[d]
                for s in range(DAY):
                    sp = s + tau
                    if 0 <= sp < DAY and mb[s] and mb[sp]:
                        xs.append(dk_nwp[d, sp])
                        ys.append(dk_lmd[d, s])
            phase_corr[f"tau_{tau:+d}"] = float(np.corrcoef(xs, ys)[0, 1])

        # Morning vs afternoon error correlation (low-freq cloud drift?)
        hrs = ps["hours"]
        mm = (hrs >= 7) & (hrs < 11)
        ma = (hrs >= 13) & (hrs < 17)
        em = (lmd_d[:, mm] - nwp_d[:, mm]).sum(1) / np.maximum(gc_d[:, mm].sum(1), 200.0)
        ea = (lmd_d[:, ma] - nwp_d[:, ma]).sum(1) / np.maximum(gc_d[:, ma].sum(1), 200.0)
        all_err_morn.append(em); all_err_aft.append(ea)

        res["within_day_stats"][site] = {
            "regimes": {k: stats_pair(v) for k, v in regimes.items()},
            "ac_residual_k_lmd_minus_k_nwp": lags_raw,
            "ac_within_day_demeaned_diff": lags_demeaned,
            "phase_shift_corr_dk": phase_corr,
            "morning_afternoon_err_corr": float(np.corrcoef(em, ea)[0, 1]),
            "morning_afternoon_err_spearman": float(spearmanr(em, ea)[0]),
        }

        all_dk_lmd.append(dk_lmd[bright]); all_dk_nwp.append(dk_nwp[bright])
        all_kn_day.append(np.broadcast_to(kdn[:, None], bright.shape)[bright])
        all_kl_day.append(np.broadcast_to(kdl[:, None], bright.shape)[bright])

        # EXACT-UNIT Wiener Oracle curves (ALL IN W/m^2!)
        scale_factor = np.clip(kdl / np.maximum(kdn, 0.15), 0.35, 2.2)[:, None]
        G_scale = np.clip(scale_factor * nwp_d, 0.0, 1.25 * eff_d)
        G_smooth = np.clip(kdl[:, None] * gc_d, 0.0, 1.25 * eff_d)
        err_sc = _eval_ghi_to_slot_err(G_scale, ps, beta, t_all)
        err_sm = _eval_ghi_to_slot_err(G_smooth, ps, beta, t_all)
        oracle_scale_by_site[site] = float(err_sc.mean())
        oracle_smooth_by_site[site] = float(err_sm.mean())
        oracle_err_scale.append(err_sc.mean(1))
        oracle_err_smooth.append(err_sm.mean(1))

        # Global alpha sweep (exact W/m^2 convex combination)
        loss_a = [_eval_ghi_to_nmae(a * G_scale + (1.0 - a) * G_smooth, site, ps, beta, t_all) for a in alphas]
        site_grid_loss[site] = loss_a

        # Regime-specific optimal alpha (both by k_nwp tertile & k_lmd regime)
        regime_opt = {}
        for rname, rmask_d in [
            ("k_lmd_low", kdl < 0.45),
            ("k_lmd_mid", (kdl >= 0.45) & (kdl < 0.78)),
            ("k_lmd_high", kdl >= 0.78),
            ("k_nwp_low", kdn < 0.45),
            ("k_nwp_mid", (kdn >= 0.45) & (kdn < 0.78)),
            ("k_nwp_high", kdn >= 0.78),
        ]:
            best_a, best_l = 1.0, float("inf")
            l_sc, l_sm = float(err_sc[rmask_d].mean()), float(err_sm[rmask_d].mean())
            for a in alphas:
                ea_mat = _eval_ghi_to_slot_err(a * G_scale + (1.0 - a) * G_smooth, ps, beta, t_all)
                lv = float(ea_mat[rmask_d].mean())
                if lv < best_l:
                    best_l, best_a = lv, float(a)
            regime_opt[rname] = {
                "n_days": int(rmask_d.sum()),
                "alpha_opt": best_a,
                "nMAE_scale": l_sc,
                "nMAE_smooth": l_sm,
                "nMAE_opt": best_l,
                "gain_vs_scale_pp": float(best_l - l_sc),
            }

        # Linear within-day shrinkage in dimensionless k -> back to W/m^2
        # k_hat(t) = k_day_lmd + beta_w * (k_nwp(t) - k_day_nwp)
        lin_opt = {"best_beta": None, "nMAE": float("inf")}
        for bw in np.linspace(0.0, 1.2, 13):
            G_lin = np.clip((kdl[:, None] + bw * (kn_s - kdn[:, None])) * gc_d, 0.0, 1.25 * eff_d)
            lv = _eval_ghi_to_nmae(G_lin, site, ps, beta, t_all)
            if lv < lin_opt["nMAE"]:
                lin_opt = {"best_beta": float(bw), "nMAE": lv}

        # Symmetric smoothing of nwp shape under Oracle scale
        smooth_shape = {}
        for w in (3, 5, 7, 9):
            pad = np.pad(kn_s, ((0, 0), (w // 2, w // 2)), mode="edge")
            ks = np.apply_along_axis(lambda r: np.convolve(r, np.ones(w) / w, mode="valid"), 1, pad)
            G_ws = np.clip((kdl / np.maximum(kdn, 0.15))[:, None] * (ks * gc_d), 0.0, 1.25 * eff_d)
            smooth_shape[f"w{w}"] = _eval_ghi_to_nmae(G_ws, site, ps, beta, t_all)

        # Whole-day phase shift Oracle on G_scale
        shift_opt = {}
        best_tau, best_sl = 0, float("inf")
        for tau in range(-3, 4):
            Gs_sh = np.roll(G_scale, tau, axis=1)
            if tau > 0:
                Gs_sh[:, :tau] = 0.0
            elif tau < 0:
                Gs_sh[:, tau:] = 0.0
            lv = _eval_ghi_to_nmae(Gs_sh, site, ps, beta, t_all)
            shift_opt[f"tau_{tau:+d}"] = lv
            if lv < best_sl:
                best_sl, best_tau = lv, tau

        res["wiener_exact_unit_oracle"][site] = {
            "Oracle_Scale_nMAE_pct": oracle_scale_by_site[site],
            "Oracle_Smooth_nMAE_pct": oracle_smooth_by_site[site],
            "global_alpha_opt": float(alphas[int(np.argmin(loss_a))]),
            "global_opt_nMAE_pct": float(min(loss_a)),
            "global_gain_vs_scale_pp": float(min(loss_a) - oracle_scale_by_site[site]),
            "alpha_curve_0_to_1_step_01": {f"{a:.1f}": float(loss_a[2 * i]) for i, a in enumerate(np.linspace(0, 1, 11))},
            "regime_opt": regime_opt,
            "linear_within_k_opt": lin_opt,
            "linear_within_gain_vs_scale_pp": float(lin_opt["nMAE"] - oracle_scale_by_site[site]),
            "smooth_shape_oracle_nMAE_pct": smooth_shape,
            "phase_shift_oracle": {"best_tau": int(best_tau), "best_nMAE_pct": float(best_sl), "by_tau": shift_opt},
        }

    # Pooled summary
    avg_loss = np.mean([site_grid_loss[s] for s in SITES], axis=0)
    sc_mean = float(np.mean(list(oracle_scale_by_site.values())))
    sm_mean = float(np.mean(list(oracle_smooth_by_site.values())))
    dk_l = np.concatenate(all_dk_lmd); dk_n = np.concatenate(all_dk_nwp)
    res["pooled_raw_nwp_nMAE_pct"] = float(np.mean(list(res["raw_nwp_baseline_nMAE_pct"].values())))
    res["pooled_within_day"] = {
        "r_within": float(np.corrcoef(dk_n, dk_l)[0, 1]),
        "beta_within": float(np.cov(dk_n, dk_l, ddof=0)[0, 1] / max(np.var(dk_n), 1e-12)),
        "std_dk_lmd": float(np.std(dk_l)),
        "std_dk_nwp": float(np.std(dk_n)),
        "std_diff": float(np.std(dk_l - dk_n)),
        "morning_afternoon_err_corr": float(np.corrcoef(np.concatenate(all_err_morn), np.concatenate(all_err_aft))[0, 1]),
    }
    res["pooled_wiener_summary"] = {
        "Oracle_Scale_nMAE_pct": sc_mean,
        "Oracle_Smooth_nMAE_pct": sm_mean,
        "global_alpha_opt": float(alphas[int(np.argmin(avg_loss))]),
        "global_opt_nMAE_pct": float(min(avg_loss)),
        "global_gain_vs_scale_pp": float(min(avg_loss) - sc_mean),
        "global_gain_vs_smooth_pp": float(min(avg_loss) - sm_mean),
    }
    return res


# ---------------------------------------------------------------------------
# 4. Multi-site Gaussian HMM (strictly independent sequences!) & Markov tests
# ---------------------------------------------------------------------------
def _log_gauss_batch(seq, mu, cov):
    T, D = seq.shape
    K = len(mu)
    logs = np.empty((T, K))
    for k in range(K):
        c = 0.5 * (cov[k] + cov[k].T)
        sign, logdet = np.linalg.slogdet(c)
        if sign <= 0:
            raise ValueError("Non-PD covariance")
        d = seq - mu[k]
        sol = np.linalg.solve(c, d.T).T
        quad = np.sum(d * sol, axis=1)
        logs[:, k] = -0.5 * (D * math.log(2.0 * math.pi) + logdet + quad)
    return logs


def _fb_one(seq, pi, A, mu, cov):
    logs = _log_gauss_batch(seq, mu, cov)
    T, K = logs.shape
    alpha = np.zeros((T, K))
    scales = np.zeros(T)
    m0 = logs[0].max()
    alpha[0] = pi * np.exp(logs[0] - m0)
    scales[0] = max(alpha[0].sum(), 1e-300)
    alpha[0] /= scales[0]
    for t in range(1, T):
        mt = logs[t].max()
        alpha[t] = (alpha[t - 1] @ A) * np.exp(logs[t] - mt)
        scales[t] = max(alpha[t].sum(), 1e-300)
        alpha[t] /= scales[t]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        mt1 = logs[t + 1].max()
        v = A @ (np.exp(logs[t + 1] - mt1) * beta[t + 1])
        beta[t] = v / scales[t + 1]
    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(1, keepdims=True), 1e-300)
    xi_sum = np.zeros((K, K))
    for t in range(T - 1):
        mt1 = logs[t + 1].max()
        xi = alpha[t][:, None] * A * (np.exp(logs[t + 1] - mt1) * beta[t + 1])[None, :]
        xi_sum += xi / max(xi.sum(), 1e-300)
    ll = float(np.sum(np.log(scales)) + np.sum(np.max(logs, axis=1)))
    return gamma, xi_sum, ll


def fit_hmm_multisite(seqs, K, max_iter=50, reg=1e-4, site_specific_trans=False):
    """Strictly independent sequences: ZERO cross-site concatenation in transitions."""
    all_x = np.vstack(seqs)
    N, D = all_x.shape
    qs = np.quantile(all_x[:, 0], np.linspace(0, 1, K + 1)[1:-1])
    labs = np.digitize(all_x[:, 0], qs)
    mu = np.vstack([all_x[labs == k].mean(0) if np.any(labs == k) else all_x.mean(0) for k in range(K)])
    cov = []
    for k in range(K):
        part = all_x[labs == k]
        c = np.cov(part, rowvar=False) if len(part) > D + 2 else np.cov(all_x, rowvar=False)
        c = np.atleast_2d(c).astype(float) + reg * np.eye(D)
        cov.append(c)
    cov = np.asarray(cov)
    A_shared = np.full((K, K), 0.1)
    for seq in seqs:
        ls = np.digitize(seq[:, 0], qs)
        for a, b in zip(ls[:-1], ls[1:]):
            A_shared[a, b] += 1.0
    A_shared /= A_shared.sum(1, keepdims=True)
    As = [A_shared.copy() for _ in seqs] if site_specific_trans else [A_shared] * len(seqs)
    pis = [np.full(K, 1.0 / K) for _ in seqs] if site_specific_trans else [np.full(K, 1.0 / K)] * len(seqs)

    ll_trace = []
    for _ in range(max_iter):
        gammas, xi_sums, ll_tot = [], [], 0.0
        for s_idx, seq in enumerate(seqs):
            g, xs, ll = _fb_one(seq, pis[s_idx], As[s_idx], mu, cov)
            gammas.append(g); xi_sums.append(xs); ll_tot += ll
        ll_trace.append(ll_tot)
        if len(ll_trace) > 3 and abs(ll_trace[-1] - ll_trace[-2]) < 1e-5:
            break
        if site_specific_trans:
            pis = [np.maximum(g[0], 1e-6) / np.maximum(g[0], 1e-6).sum() for g in gammas]
            As = [(xs + 0.05) / (xs + 0.05).sum(1, keepdims=True) for xs in xi_sums]
        else:
            pi_new = np.mean([g[0] for g in gammas], axis=0)
            pi_new = np.maximum(pi_new, 1e-6); pi_new /= pi_new.sum()
            A_new = (sum(xi_sums) + 0.05)
            A_new /= A_new.sum(1, keepdims=True)
            pis = [pi_new] * len(seqs)
            As = [A_new] * len(seqs)
        W = np.vstack(gammas)
        wsum = np.maximum(W.sum(0), 1e-12)
        mu = (W.T @ all_x) / wsum[:, None]
        raw_cov = []
        for k in range(K):
            d = all_x - mu[k]
            raw_cov.append((W[:, k, None] * d).T @ d / wsum[k])
        cov = np.asarray(raw_cov) + reg * np.eye(D)[None, :, :]
        cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))

    order = np.argsort(mu[:, 0])
    mu = mu[order]
    cov = cov[order]
    raw_cov = np.asarray(raw_cov)[order]
    pis = [p[order] for p in pis]
    As = [A[np.ix_(order, order)] for A in As]
    gammas = [g[:, order] for g in gammas]

    # Parameter count
    n_emit = K * D + K * (D * (D + 1) // 2)
    n_trans = (len(seqs) if site_specific_trans else 1) * (K * (K - 1) + (K - 1))
    p_cnt = n_emit + n_trans
    ll_final = ll_trace[-1]
    bic = -2.0 * ll_final + p_cnt * math.log(N)
    aic = -2.0 * ll_final + 2.0 * p_cnt

    # Final Viterbi-like MAP state sequences
    states = [np.argmax(g, axis=1) for g in gammas]
    all_st = np.concatenate(states)
    raw_min_eig = [float(np.linalg.eigvalsh(c).min()) for c in raw_cov]
    raw_cond = [float(np.linalg.cond(c)) for c in raw_cov]
    return {
        "K": K, "D": D, "N": N, "params": p_cnt,
        "loglik": float(ll_final), "BIC": float(bic), "AIC": float(aic),
        "iters": len(ll_trace),
        "ll_delta": float(ll_trace[-1] - ll_trace[0]),
        "mu": mu.tolist(),
        "std_diag": [np.sqrt(np.maximum(np.diag(c), 0)).tolist() for c in cov],
        "overall_share": (np.bincount(all_st, minlength=K) / len(all_st)).tolist(),
        "site_share": {SITES[i]: (np.bincount(states[i], minlength=K) / len(states[i])).tolist() for i in range(3)},
        "A_shared_or_per_site": ([A.tolist() for A in As] if site_specific_trans else As[0].tolist()),
        "diag_persistence": ([[float(x) for x in np.diag(A)] for A in As] if site_specific_trans else [float(x) for x in np.diag(As[0])]),
        "raw_cov_min_eig": raw_min_eig,
        "raw_cov_max_cond": max(raw_cond),
        "states": states,
        "gammas": gammas,
        "cov": cov,
        "mu_arr": mu,
    }


def _pacf(x, max_lag=7):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    acfs = [1.0] + [float(np.dot(x[k:], x[:-k]) / np.dot(x, x)) for k in range(1, max_lag + 1)]
    # Durbin-Levinson recursion
    pacf = {}
    phi = np.zeros((max_lag + 1, max_lag + 1))
    v = np.zeros(max_lag + 1)
    v[0] = acfs[0]
    for k in range(1, max_lag + 1):
        s = sum(phi[k - 1, j] * acfs[k - j] for j in range(1, k))
        phi[k, k] = (acfs[k] - s) / max(v[k - 1], 1e-12)
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        v[k] = v[k - 1] * (1.0 - phi[k, k] ** 2)
        pacf[f"lag{k}"] = float(phi[k, k])
    return pacf


def _markov_order2_test(state_seqs, K=3):
    # G^2 test: H0 = 1st-order P(s_t | s_{t-1}) vs H1 = 2nd-order P(s_t | s_{t-1}, s_{t-2})
    c2 = np.zeros((K, K, K))
    for seq in state_seqs:
        for t in range(2, len(seq)):
            c2[seq[t - 2], seq[t - 1], seq[t]] += 1.0
    c1 = c2.sum(axis=0)  # (s_{t-1}, s_t)
    p1 = c1 / np.maximum(c1.sum(1, keepdims=True), 1e-12)
    c2_tot = c2.sum(axis=2, keepdims=True)  # (s_{t-2}, s_{t-1}, 1)
    p2 = c2 / np.maximum(c2_tot, 1e-12)
    g2 = 0.0
    for i in range(K):
        for j in range(K):
            for k in range(K):
                if c2[i, j, k] > 0:
                    g2 += 2.0 * c2[i, j, k] * math.log(max(p2[i, j, k], 1e-12) / max(p1[j, k], 1e-12))
    df = K * (K - 1) ** 2
    pval = float(chi2.sf(g2, df))
    # Also compute log-loss per step for 1st vs 2nd order (empirical)
    return {"G2_stat": float(g2), "df": int(df), "p_value": pval, "counts_sum": int(c2.sum())}


def analyze_hmm_and_markov(panel, daily_dfs):
    feat_sets = {
        "D2": [np.column_stack([panel[s]["kday_lmd"], panel[s]["kday_nwp"]]) for s in SITES],
        "D4": [np.column_stack([panel[s]["kday_lmd"], panel[s]["ramp_lmd"],
                                panel[s]["kday_nwp"], panel[s]["ramp_nwp"]]) for s in SITES],
        "D6": [np.column_stack([panel[s]["kday_lmd"], panel[s]["ramp_lmd"],
                                panel[s]["k_morn_lmd"], panel[s]["k_aft_lmd"],
                                panel[s]["kday_nwp"], panel[s]["ramp_nwp"]]) for s in SITES],
    }
    models_out = {}
    hmm_d4_k3 = None
    for fname, seqs in feat_sets.items():
        models_out[fname] = {}
        for K in (2, 3, 4, 5):
            fit = fit_hmm_multisite(seqs, K, max_iter=50, reg=1e-4, site_specific_trans=False)
            keep = {k: v for k, v in fit.items() if k not in ("states", "gammas", "cov", "mu_arr")}
            models_out[fname][f"K{K}"] = keep
            if fname == "D4" and K == 3:
                hmm_d4_k3 = fit

    # LRT: Shared transition A vs Site-specific transitions A_site (D4 K=3 and D2 K=3)
    lrt = {}
    for fname in ("D2", "D4", "D6"):
        sh = fit_hmm_multisite(feat_sets[fname], 3, max_iter=50, reg=1e-4, site_specific_trans=False)
        sp = fit_hmm_multisite(feat_sets[fname], 3, max_iter=50, reg=1e-4, site_specific_trans=True)
        stat = 2.0 * (sp["loglik"] - sh["loglik"])
        df = sp["params"] - sh["params"]
        lrt[fname] = {
            "ll_shared": sh["loglik"], "ll_site_trans": sp["loglik"],
            "LRT_2dll": float(stat), "df": int(df),
            "p_value": float(chi2.sf(max(stat, 0.0), df)),
            "BIC_shared": sh["BIC"], "BIC_site_trans": sp["BIC"],
            "shared_diag": sh["diag_persistence"],
            "site_diags": sp["diag_persistence"],
        }

    # Within-state emission & calibration check on D4 K=3
    k3_diag = {}
    all_st = np.concatenate(hmm_d4_k3["states"])
    all_kl = np.concatenate([panel[s]["kday_lmd"] for s in SITES])
    all_kn = np.concatenate([panel[s]["kday_nwp"] for s in SITES])
    all_et = np.concatenate([daily_dfs[s]["e_T"].to_numpy() for s in SITES])
    for k in range(3):
        m = all_st == k
        ek = all_kl[m] - all_kn[m]
        k3_diag[f"state{k}"] = {
            "n_days": int(m.sum()),
            "k_lmd_mean": float(all_kl[m].mean()),
            "k_lmd_std": float(all_kl[m].std()),
            "k_nwp_mean": float(all_kn[m].mean()),
            "k_nwp_std": float(all_kn[m].std()),
            "corr_lmd_nwp": float(np.corrcoef(all_kl[m], all_kn[m])[0, 1]),
            "bias_lmd_minus_nwp": float(ek.mean()),
            "bias_median": float(np.median(ek)),
            "e_T_mean": float(all_et[m].mean()),
            "e_T_std": float(all_et[m].std()),
        }
    # Site-conditioned emission means on D4 K=3 (check state != site!)
    site_em_means = {}
    for i, s in enumerate(SITES):
        st = hmm_d4_k3["states"][i]
        kl = panel[s]["kday_lmd"]
        site_em_means[s] = {f"state{k}": float(kl[st == k].mean()) if np.any(st == k) else None for k in range(3)}

    # PACF of k_day_lmd & 2nd-order Markov test on D4 K=3 states
    pacf_k = {s: _pacf(panel[s]["kday_lmd"], 7) for s in SITES}
    pacf_k["pooled_mean"] = {f"lag{l}": float(np.mean([pacf_k[s][f"lag{l}"] for s in SITES])) for l in range(1, 8)}
    markov2 = {
        "D4_K3_pooled": _markov_order2_test(hmm_d4_k3["states"], 3),
        "D4_K3_by_site": {SITES[i]: _markov_order2_test([hmm_d4_k3["states"][i]], 3) for i in range(3)},
    }

    # Cross-site contemporaneous correlations
    cross = {}
    for col, label in [
        ("k_day_lmd", "k_day_lmd"),
        ("k_day_nwp", "k_day_nwp"),
        ("e_k", "k_day_lmd_minus_nwp"),
        ("e_T", "temp_lmd_minus_nwp"),
    ]:
        mat = np.column_stack([daily_dfs[s][col].to_numpy() for s in SITES])
        cross[label] = {
            "AB_pearson": float(pearsonr(mat[:, 0], mat[:, 1])[0]),
            "AC_pearson": float(pearsonr(mat[:, 0], mat[:, 2])[0]),
            "BC_pearson": float(pearsonr(mat[:, 1], mat[:, 2])[0]),
            "AB_p": float(pearsonr(mat[:, 0], mat[:, 1])[1]),
            "AC_p": float(pearsonr(mat[:, 0], mat[:, 2])[1]),
            "BC_p": float(pearsonr(mat[:, 1], mat[:, 2])[1]),
        }
    st_mat = np.column_stack(hmm_d4_k3["states"])
    cross["D4_K3_state_match_rate"] = {
        "AB": float(np.mean(st_mat[:, 0] == st_mat[:, 1])),
        "AC": float(np.mean(st_mat[:, 0] == st_mat[:, 2])),
        "BC": float(np.mean(st_mat[:, 1] == st_mat[:, 2])),
        "expected_if_indep_uniform": 1.0 / 3.0,
    }
    return {
        "hmm_bic_aic": models_out,
        "lrt_shared_vs_site_trans": lrt,
        "D4_K3_state_diagnostics": k3_diag,
        "D4_K3_site_emission_means": site_em_means,
        "pacf_k_day_lmd": pacf_k,
        "markov_order2_test": markov2,
        "cross_site_contemporaneous": cross,
    }


# ---------------------------------------------------------------------------
# 5. Cross-day memory of NWP error, temperature error & partial correlations
# ---------------------------------------------------------------------------
def _partial_corr(x, y, Z):
    # Residualize x and y on [1, Z] via OLS
    A = np.column_stack([np.ones(len(x)), Z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    r, p = pearsonr(rx, ry)
    return float(r), float(p)


def analyze_cross_day_memory(panel, daily_dfs):
    df_all = pd.concat([daily_dfs[s] for s in SITES], ignore_index=True)

    # Autocorrelations lag 1..7 (computed strictly within each site, averaged or pooled pairs!)
    ac_out = {}
    for col in ("k_day_lmd", "e_k", "e_T", "e_ramp"):
        pooled = {}
        by_site = {}
        for s in SITES:
            v = daily_dfs[s][col].to_numpy(float)
            by_site[s] = {f"lag{l}": _autocorr(v, l) for l in range(1, 8)}
        for l in range(1, 8):
            xs = np.concatenate([daily_dfs[s][col].to_numpy(float)[l:] for s in SITES])
            ys = np.concatenate([daily_dfs[s][col].to_numpy(float)[:-l] for s in SITES])
            pooled[f"lag{l}"] = float(np.corrcoef(xs, ys)[0, 1])
        ac_out[col] = {"pooled": pooled, "by_site": by_site}

    # 15-min temperature error autocorrelation (lags 1, 2, 4, 8, 96)
    temp_slot_ac = {}
    for lag in (1, 2, 4, 8, 96):
        xs, ys = [], []
        for s in SITES:
            e = (panel[s]["tlmd_d"] - panel[s]["tnwp_d"]).ravel()
            xs.append(e[lag:]); ys.append(e[:-lag])
        temp_slot_ac[f"lag{lag}"] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])

    # Partial correlations controlling for ALL target-day F features
    rows = []
    for s in SITES:
        d = daily_dfs[s].copy()
        for l in range(1, 8):
            d[f"k_day_lag{l}"] = d["k_day_lmd"].shift(l)
        d["e_k_lag1"] = d["e_k"].shift(1)
        d["e_k_lag2"] = d["e_k"].shift(2)
        d["k_morn_lag1"] = d["k_morn_lmd"].shift(1)
        d["k_mid_lag1"] = d["k_mid_lmd"].shift(1)
        d["k_aft_lag1"] = d["k_aft_lmd"].shift(1)
        d["k_eve_lag1"] = d["k_eve_lmd"].shift(1)
        d["e_k_eve_lag1"] = d["e_k_eve"].shift(1)
        d["ramp_lmd_lag1"] = d["ramp_lmd"].shift(1)
        d["ramp_nwp_lag1"] = d["ramp_nwp"].shift(1)
        d["e_T_lag1"] = d["e_T"].shift(1)
        d["e_T_night_lag1"] = d["e_T_night"].shift(1)
        d["t_lmd_lag1"] = d["t_lmd_mean"].shift(1)
        rows.append(d.iloc[7:])
    P = pd.concat(rows, ignore_index=True)

    site_oh = pd.get_dummies(P["site"], drop_first=True).to_numpy(float)
    ang_y = 2.0 * np.pi * P["doy"].to_numpy() / 365.25
    Z_F = np.column_stack([
        P["k_day_nwp"].to_numpy(), P["ramp_nwp"].to_numpy(),
        P["k_morn_nwp"].to_numpy(), P["k_mid_nwp"].to_numpy(),
        P["k_aft_nwp"].to_numpy(), P["k_eve_nwp"].to_numpy(),
        P["t_nwp_mean"].to_numpy(),
        np.sin(ang_y), np.cos(ang_y), site_oh,
    ])
    candidates = [
        "k_day_lag1", "k_day_lag2", "k_day_lag3", "k_day_lag4", "k_day_lag5", "k_day_lag6", "k_day_lag7",
        "e_k_lag1", "e_k_lag2",
        "k_morn_lag1", "k_mid_lag1", "k_aft_lag1", "k_eve_lag1", "e_k_eve_lag1",
        "ramp_lmd_lag1", "ramp_nwp_lag1",
        "e_T_lag1", "e_T_night_lag1", "t_lmd_lag1",
    ]
    pcorrs = {}
    for c in candidates:
        x = P[c].to_numpy(float)
        r_k, p_k = _partial_corr(x, P["k_day_lmd"].to_numpy(float), Z_F)
        r_p, p_p = _partial_corr(x, P["pow_res_mean_pct"].to_numpy(float), Z_F)
        r_e, p_e = _partial_corr(x, P["k_early_lmd"].to_numpy(float), Z_F)
        pcorrs[c] = {
            "vs_k_day_lmd": {"r": r_k, "p": p_k},
            "vs_pow_res_mean_pct": {"r": r_p, "p": p_p},
            "vs_k_early_06_10": {"r": r_e, "p": p_e},
        }

    # Monthly non-stationarity / NWP seasonal bias
    monthly = {}
    for mo in range(1, 12):
        sub = df_all[df_all["month"] == mo]
        monthly[str(mo)] = {
            "k_day_lmd_mean": float(sub["k_day_lmd"].mean()),
            "k_day_nwp_mean": float(sub["k_day_nwp"].mean()),
            "e_k_mean": float(sub["e_k"].mean()),
            "e_k_std": float(sub["e_k"].std()),
            "e_T_mean": float(sub["e_T"].mean()),
            "e_T_std": float(sub["e_T"].std()),
            "pow_mae_pct": float(sub["pow_mae_pct"].mean()),
        }

    return {
        "n_paired_days_total": int(len(P)),
        "daily_autocorr_lag1_7": ac_out,
        "temp_error_slot_autocorr": temp_slot_ac,
        "partial_corr_controlling_F": pcorrs,
        "monthly_bias_nonstationarity": monthly,
    }


def main():
    t0 = time.perf_counter()
    np.random.seed(SEED)
    frames, scope = load_jan_nov_frames()
    print("[q3_hmm EDA] Loaded Jan-Nov frames:", {s: v["rows"] for s, v in scope.items()}, flush=True)

    physics, phys_params = analyze_physics(frames)
    print("[q3_hmm EDA] Q1 physics done", flush=True)

    astro, astro_summary = fit_clear_sky(frames)
    print("[q3_hmm EDA] Q2 clear-sky done", flush=True)

    panel, daily_dfs = build_daily_panel(frames, astro, phys_params)
    wiener = analyze_within_day_and_wiener(panel, phys_params)
    print("[q3_hmm EDA] Q3 within-day & exact-unit Wiener done", flush=True)

    hmm_res = analyze_hmm_and_markov(panel, daily_dfs)
    print("[q3_hmm EDA] Q4 multi-site HMM & Markov order done", flush=True)

    mem_res = analyze_cross_day_memory(panel, daily_dfs)
    print("[q3_hmm EDA] Q5 cross-day memory & partial corrs done", flush=True)

    elapsed = float(time.perf_counter() - t0)
    summary = {
        "scope": {
            "first": "2025-01-01 00:00:00",
            "last": str(EXPECTED_END),
            "december_rows_read": False,
            "december_rows_scored": False,
            "legacy_code_imported": False,
            "seed": SEED,
            "python": sys.version.split()[0],
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_seconds": elapsed,
            "stations": scope,
        },
        "q1_photovoltaic_physics": physics,
        "q2_clear_sky_envelope": astro_summary,
        "q3_within_day_and_wiener": wiener,
        "q4_multisite_hmm_and_markov": hmm_res,
        "q5_cross_day_memory": mem_res,
    }
    out_path = OUT / "eda_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[q3_hmm EDA] Saved {out_path} in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
