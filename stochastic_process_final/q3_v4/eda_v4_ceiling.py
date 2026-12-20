"""V4 read-only diagnostics for the 2025-01-01..2025-11-29 PV data.

The script deliberately reuses the frozen v3 feature and scoring routines but
opens train.csv only through the three validated byte ranges in v3_experiment.
No December row is parsed, scored, or copied.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BOOST = ROOT / "q3_boost"
OUT = HERE
sys.path.insert(0, str(BOOST))
import v3_experiment as v3

SEED = 42
DAY = v3.DAY
SITES = v3.SITES
CAPS = v3.CAPS
END = v3.END
GRID = v3.GRID
FOLD_STARTS = v3.FOLD_STARTS
F5_START = v3.F5_START

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
    LIGHTGBM_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    LIGHTGBM_AVAILABLE = False
    LIGHTGBM_ERROR = repr(exc)


def checked_frames():
    """Read only the validated station byte ranges, never the full CSV."""
    train_path = ROOT / "Wanxiang_PV_Student" / "train.csv"
    if train_path.stat().st_size != 6464878:
        raise ValueError("unexpected train.csv size; refusing to widen read scope")
    frames = {}
    scope = {}
    with train_path.open("rb", buffering=0) as handle:
        header = handle.read(65)
        for site in SITES:
            start, stop, digest = v3.SLICES[site]
            handle.seek(start)
            raw = handle.read(stop - start)
            got = hashlib.sha256(raw).hexdigest()
            if got != digest:
                raise ValueError(f"{site}: validated byte range changed")
            frame = pd.read_csv(io.BytesIO(header + raw), parse_dates=["time"])
            if not pd.DatetimeIndex(frame.time).equals(GRID):
                raise ValueError(f"{site}: date grid mismatch")
            if not frame.site.eq(site).all() or not frame.capacity_mw.eq(CAPS[site]).all():
                raise ValueError(f"{site}: station/capacity mismatch")
            if frame.time.max() > END or frame.time.min() < GRID[0]:
                raise ValueError(f"{site}: scope escaped the 1-11 month boundary")
            if frame.isna().any().any():
                raise ValueError(f"{site}: missing value in allowed range")
            frames[site] = frame
            scope[site] = {
                "byte_start": start,
                "byte_stop": stop,
                "byte_sha256": got,
                "rows": int(len(frame)),
                "min_time": str(frame.time.min()),
                "max_time": str(frame.time.max()),
            }
    return frames, scope


def day_frame(frame, day):
    return frame.iloc[day * DAY:(day + 1) * DAY].copy()


def history_frame(frame, day):
    return frame.iloc[(day - 7) * DAY:day * DAY].copy()


def daily_record(frame, astro, day):
    cur = day_frame(frame, day)
    ghi = cur.lmd_ghi.to_numpy(float)
    nwp = cur.nwp_ghi.to_numpy(float)
    clear = v3.astro_grid(astro, cur.time)
    clear_sum = max(float(clear.sum()), 1000.0)
    nwp_sum = float(nwp.sum())
    return {
        "site": str(cur.site.iloc[0]),
        "date": str(cur.time.iloc[0].date()),
        "day": int(day),
        "doy": int(cur.time.iloc[0].dayofyear),
        "k_lmd": float(ghi.sum() / clear_sum),
        "k_nwp": float(nwp_sum / clear_sum),
        "lmd_sum": float(ghi.sum()),
        "nwp_sum": nwp_sum,
        "lmd_temp_mean": float(cur.lmd_temp.mean()),
        "nwp_temp_mean": float(cur.nwp_temp.mean()),
        "temp_err": float((cur.lmd_temp - cur.nwp_temp).mean()),
        "ramp_lmd": float(np.std(np.diff(ghi)) / 1000.0),
        "ramp_nwp": float(np.std(np.diff(nwp)) / 1000.0),
        "ghi_err_sum": float((ghi - nwp).sum() / 1000.0),
        "ghi_err_mean": float((ghi - nwp).mean() / 1000.0),
        "clear_sum": float(clear.sum()),
        "low_temp_slots": int((cur.lmd_temp < 5.0).sum()),
        "low_temp_day": bool((cur.lmd_temp < 5.0).any()),
    }


def daily_table(frames, astros):
    rows = []
    for site, frame in frames.items():
        for day in range(len(frame) // DAY):
            rows.append(daily_record(frame, astros[site], day))
    return pd.DataFrame(rows)


def score(pred, truth, cap):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))) / cap * 100.0)


def oracle_predictions(fit, frame, day, phase=False):
    cur = day_frame(frame, day)
    ghi = cur.nwp_ghi.to_numpy(float)
    truth_ghi = cur.lmd_ghi.to_numpy(float)
    ratio = float(truth_ghi.sum() / max(ghi.sum(), 1.0))
    candidates = {}
    if not phase:
        scaled = ghi * ratio
        pred = v3.pphys(fit["beta"], scaled, cur.nwp_temp, cur.time)
        pred *= cur.capacity_mw.to_numpy(float)
        pred[ghi <= 0] = 0.0
        return pred, ratio, 0
    best = None
    for shift in range(-4, 5):
        shifted = np.roll(ghi, shift) * ratio
        pred = v3.pphys(fit["beta"], shifted, cur.nwp_temp, cur.time)
        pred *= cur.capacity_mw.to_numpy(float)
        pred[ghi <= 0] = 0.0
        metric = score(pred, cur.power_mw.to_numpy(float), float(cur.capacity_mw.iloc[0]))
        if best is None or metric < best[0]:
            best = (metric, pred, shift)
    return best[1], ratio, int(best[2])


def fit_v3_folds(frames):
    folds = {}
    for name, start in FOLD_STARTS.items():
        print(f"[v3] fitting {name}", flush=True)
        folds[name] = v3.fit_fold(start, frames)
    return folds


def evaluate_oracles(folds, frames):
    records = []
    for fold_name, fold in folds.items():
        for day in range(fold["start"] + 7, fold["start"] + 32):
            for site in SITES:
                frame = frames[site]
                fit = fold["fitted"][site]
                cur = day_frame(frame, day)
                p_scale, ratio, _ = oracle_predictions(fit, frame, day, False)
                p_phase, _, shift = oracle_predictions(fit, frame, day, True)
                cap = float(cur.capacity_mw.iloc[0])
                records.append({
                    "split": "table_A",
                    "fold": fold_name,
                    "site": site,
                    "date": str(cur.time.iloc[0].date()),
                    "daily_scale_oracle_nMAE": score(p_scale, cur.power_mw, cap),
                    "phase_shift_oracle_nMAE": score(p_phase, cur.power_mw, cap),
                    "phase_best_shift_slots": shift,
                    "daily_ratio": ratio,
                })
    f5 = folds["F5"]
    for day in range(F5_START + 7, F5_START + 96):
        for site in SITES:
            frame = frames[site]
            fit = f5["fitted"][site]
            cur = day_frame(frame, day)
            p_scale, ratio, _ = oracle_predictions(fit, frame, day, False)
            p_phase, _, shift = oracle_predictions(fit, frame, day, True)
            cap = float(cur.capacity_mw.iloc[0])
            records.append({
                "split": "B2_all89",
                "fold": "F5",
                "site": site,
                "date": str(cur.time.iloc[0].date()),
                "daily_scale_oracle_nMAE": score(p_scale, cur.power_mw, cap),
                "phase_shift_oracle_nMAE": score(p_phase, cur.power_mw, cap),
                "phase_best_shift_slots": shift,
                "daily_ratio": ratio,
            })
    raw = pd.DataFrame(records)
    summary = {}
    for split, group in raw.groupby("split"):
        summary[split] = {
            "n_days_station_cases": int(len(group)),
            "daily_scale_oracle_nMAE_percent": float(group.daily_scale_oracle_nMAE.mean()),
            "phase_shift_oracle_nMAE_percent": float(group.phase_shift_oracle_nMAE.mean()),
            "mean_phase_gain_pp": float(
                (group.daily_scale_oracle_nMAE - group.phase_shift_oracle_nMAE).mean()),
            "phase_shift_slots": {
                str(int(k)): int(v)
                for k, v in group.phase_best_shift_slots.value_counts().sort_index().items()
            },
        }
    raw.to_csv(OUT / "eda_v4_oracle_daily.csv", index=False)
    return summary


def c6_records(folds, frames):
    rows = []
    slot_rows = []
    for fold_name, fold in folds.items():
        for day in range(fold["start"] + 7, fold["start"] + 32):
            for site in SITES:
                frame = frames[site]
                history = history_frame(frame, day)
                forecast = day_frame(frame, day)[v3.old_c.FORECAST].copy()
                truth = day_frame(frame, day)
                pred = v3.predict_one(
                    fold["fitted"][site], history, forecast, site, fold["pool"])
                c6 = pred["C6"]
                c5 = pred["C5"]
                d4 = pred["D4_PhysHGB_Pooled"]
                cap = float(truth.capacity_mw.iloc[0])
                norm_err = (c6 - truth.power_mw.to_numpy(float)) / cap
                row = {
                    "split": "table_A",
                    "fold": fold_name,
                    "site": site,
                    "date": str(truth.time.iloc[0].date()),
                    "c6_nMAE": score(c6, truth.power_mw, cap),
                    "c5_nMAE": score(c5, truth.power_mw, cap),
                    "d4_nMAE": score(d4, truth.power_mw, cap),
                    "c6_bias_pp": float(norm_err.mean() * 100),
                    "c6_l1_bias_fraction": float(
                        np.abs(norm_err.mean()) * len(norm_err) /
                        max(np.abs(norm_err).sum(), 1e-15)),
                    "c6_l1_within_fraction": float(
                        np.abs(norm_err - norm_err.mean()).sum() /
                        max(np.abs(norm_err).sum(), 1e-15)),
                    "c6_l2_bias_fraction": float(
                        len(norm_err) * norm_err.mean() ** 2 /
                        max(np.square(norm_err).sum(), 1e-15)),
                    "c6_l2_within_fraction": float(
                        np.square(norm_err - norm_err.mean()).sum() /
                        max(np.square(norm_err).sum(), 1e-15)),
                }
                rows.append(row)
                for slot in range(DAY):
                    slot_rows.append({
                        "split": "table_A",
                        "fold": fold_name,
                        "site": site,
                        "date": row["date"],
                        "slot": slot,
                        "time": str(truth.time.iloc[slot]),
                        "resid_norm": float(norm_err[slot]),
                        "truth_norm": float(truth.power_mw.iloc[slot] / cap),
                        "pred_norm": float(c6[slot] / cap),
                    })
    f5 = folds["F5"]
    for day in range(F5_START + 7, F5_START + 96):
        for site in SITES:
            frame = frames[site]
            history = history_frame(frame, day)
            forecast = day_frame(frame, day)[v3.old_c.FORECAST].copy()
            truth = day_frame(frame, day)
            pred = v3.predict_one(
                f5["fitted"][site], history, forecast, site, f5["pool"])
            cap = float(truth.capacity_mw.iloc[0])
            c6 = pred["C6"]
            c5 = pred["C5"]
            d4 = pred["D4_PhysHGB_Pooled"]
            norm_err = (c6 - truth.power_mw.to_numpy(float)) / cap
            rows.append({
                "split": "B2_all89",
                "fold": "F5",
                "site": site,
                "date": str(truth.time.iloc[0].date()),
                "c6_nMAE": score(c6, truth.power_mw, cap),
                "c5_nMAE": score(c5, truth.power_mw, cap),
                "d4_nMAE": score(d4, truth.power_mw, cap),
                "c6_bias_pp": float(norm_err.mean() * 100),
                "c6_l1_bias_fraction": float(
                    np.abs(norm_err.mean()) * len(norm_err) /
                    max(np.abs(norm_err).sum(), 1e-15)),
                "c6_l1_within_fraction": float(
                    np.abs(norm_err - norm_err.mean()).sum() /
                    max(np.abs(norm_err).sum(), 1e-15)),
                "c6_l2_bias_fraction": float(
                    len(norm_err) * norm_err.mean() ** 2 /
                    max(np.square(norm_err).sum(), 1e-15)),
                "c6_l2_within_fraction": float(
                    np.square(norm_err - norm_err.mean()).sum() /
                    max(np.square(norm_err).sum(), 1e-15)),
            })
            for slot in range(DAY):
                slot_rows.append({
                    "split": "B2_all89",
                    "fold": "F5",
                    "site": site,
                    "date": str(truth.time.iloc[0].date()),
                    "slot": slot,
                    "time": str(truth.time.iloc[slot]),
                    "resid_norm": float(norm_err[slot]),
                    "truth_norm": float(truth.power_mw.iloc[slot] / cap),
                    "pred_norm": float(c6[slot] / cap),
                })
    daily = pd.DataFrame(rows)
    slots = pd.DataFrame(slot_rows)
    daily.to_csv(OUT / "eda_v4_c6_daily.csv", index=False)
    slots.to_csv(OUT / "eda_v4_c6_slots.csv", index=False)
    return daily, slots


def within_day_summary(daily):
    result = {}
    for split, group in daily.groupby("split"):
        result[split] = {
            "cases": int(len(group)),
            "weighted_l1_bias_fraction": float(
                np.average(group.c6_l1_bias_fraction, weights=group.c6_nMAE)),
            "weighted_l1_within_fraction": float(
                np.average(group.c6_l1_within_fraction, weights=group.c6_nMAE)),
            "weighted_l2_bias_fraction": float(
                np.average(group.c6_l2_bias_fraction)),
            "weighted_l2_within_fraction": float(
                np.average(group.c6_l2_within_fraction)),
            "mean_abs_daily_bias_pp": float(group.c6_bias_pp.abs().mean()),
            "mean_c6_nMAE_percent": float(group.c6_nMAE.mean()),
        }
    return result


def gmm_summary(daily):
    daily = daily.copy()
    out = {}
    for space_name, cols in {
        "lmd_space": ["k_lmd", "ramp_lmd", "lmd_temp_anom"],
        "nwp_space": ["k_nwp", "ramp_nwp", "nwp_temp_anom"],
    }.items():
        x = daily[cols].to_numpy(float)
        x = StandardScaler().fit_transform(x)
        entries = {}
        for k in (2, 3, 4, 5):
            # random initialization avoids a broken local threadpoolctl build
            # seen in this Windows environment during sklearn's k-means init.
            gm = GaussianMixture(
                n_components=k, covariance_type="full", random_state=SEED,
                n_init=5, init_params="random")
            labels = gm.fit_predict(x)
            daily[f"label_{space_name}_{k}"] = labels
            trans_diag = []
            for site in SITES:
                seq = daily[daily.site == site].sort_values("day")[f"label_{space_name}_{k}"]
                counts = np.zeros((k, k), dtype=float)
                vals = seq.to_numpy(int)
                for a, b in zip(vals[:-1], vals[1:]):
                    counts[a, b] += 1
                trans = counts / np.maximum(counts.sum(1, keepdims=True), 1.0)
                trans_diag.extend(np.diag(trans).tolist())
            state_stats = {}
            for state in range(k):
                z = daily.iloc[labels == state]
                state_stats[str(state)] = {
                    "n": int(len(z)),
                    "k_day_lmd_mean": float(z.k_lmd.mean()),
                    "k_day_lmd_std": float(z.k_lmd.std(ddof=0)),
                    "k_day_nwp_mean": float(z.k_nwp.mean()),
                    "k_day_nwp_std": float(z.k_nwp.std(ddof=0)),
                }
            entries[str(k)] = {
                "bic": float(gm.bic(x)),
                "aic": float(gm.aic(x)),
                "mean_transition_diagonal": float(np.mean(trans_diag)),
                "min_transition_diagonal": float(np.min(trans_diag)),
                "max_transition_diagonal": float(np.max(trans_diag)),
                "state_stats": state_stats,
            }
        out[space_name] = entries
    return out


def daily_features(frames, astros):
    rows = []
    for site, frame in frames.items():
        for day in range(7, len(frame) // DAY):
            cur = day_frame(frame, day)
            hist = [daily_record(frame, astros[site], day - lag) for lag in range(1, 8)]
            now = daily_record(frame, astros[site], day)
            now["k_lag1"] = hist[0]["k_lmd"]
            now["nwp_lag1"] = hist[0]["k_nwp"]
            for lag, item in enumerate(hist, 1):
                now[f"k_lag{lag}"] = item["k_lmd"]
                now[f"nwp_lag{lag}"] = item["k_nwp"]
                now[f"temp_err_lag{lag}"] = item["temp_err"]
            now["lmd_temp_anom"] = now["lmd_temp_mean"]
            now["nwp_temp_anom"] = now["nwp_temp_mean"]
            rows.append(now)
    return pd.DataFrame(rows)


def conditional_shape(daily):
    cols = ["k_nwp", "k_lag1", "nwp_lag1"]
    z = daily.dropna(subset=cols).copy()
    x = np.column_stack([np.ones(len(z)), z[cols].to_numpy(float)])
    coef = np.linalg.lstsq(x, z.k_lmd.to_numpy(float), rcond=None)[0]
    resid = z.k_lmd.to_numpy(float) - x @ coef
    gms = {}
    for k in (1, 2, 3):
        gm = GaussianMixture(
            n_components=k, random_state=SEED, n_init=10, init_params="random")
        xx = resid.reshape(-1, 1)
        labels = gm.fit_predict(xx)
        gms[str(k)] = {
            "bic": float(gm.bic(xx)),
            "weights": gm.weights_.tolist(),
            "means": gm.means_.ravel().tolist(),
            "stds": np.sqrt(gm.covariances_.reshape(-1)).tolist(),
            "components": int(k),
            "label_counts": np.bincount(labels, minlength=k).tolist(),
        }
    z["conditional_resid"] = resid
    bins = pd.qcut(z.k_nwp, 4, duplicates="drop")
    hetero = z.groupby(bins, observed=True).conditional_resid.agg(
        ["count", "mean", "std", "median"]).reset_index()
    return {
        "n": int(len(z)),
        "linear_coefficients_intercept_k_nwp_k_lag1_nwp_lag1": coef.tolist(),
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std(ddof=0)),
        "gmm_bic": gms,
        "quartile_heteroscedasticity": hetero.to_dict(orient="records"),
        "bic_2_minus_1": float(gms["2"]["bic"] - gms["1"]["bic"]),
    }


def partial_corr(x, y, controls=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    if controls is not None:
        c = np.asarray(controls, float)
        mask &= np.isfinite(c).all(axis=1)
        c = c[mask]
    else:
        c = None
    x, y = x[mask], y[mask]
    if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": int(len(x)), "pearson": None, "p_value": None, "partial": None}
    r, p = pearsonr(x, y)
    if c is None or c.shape[1] == 0:
        return {"n": int(len(x)), "pearson": float(r), "p_value": float(p), "partial": float(r)}
    c = np.column_stack([np.ones(len(c)), c])
    rx = x - c @ np.linalg.lstsq(c, x, rcond=None)[0]
    ry = y - c @ np.linalg.lstsq(c, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        pr = None
    else:
        pr = float(np.corrcoef(rx, ry)[0, 1])
    return {"n": int(len(x)), "pearson": float(r), "p_value": float(p), "partial": pr}


def add_daily_signal_rows(frames, astros, slots, split):
    c6 = slots[slots.split == split].copy()
    rows = []
    for site, frame in frames.items():
        site_slots = c6[c6.site == site]
        for date, group in site_slots.groupby("date"):
            day = int(group.iloc[0].time[:10] and
                      (pd.Timestamp(date) - GRID[0].normalize()).days)
            if day <= 7:
                continue
            cur = day_frame(frame, day)
            prev = day_frame(frame, day - 1)
            clear_prev = v3.astro_grid(astros[site], prev.time)
            clear_cur = v3.astro_grid(astros[site], cur.time)
            k_prev = prev.lmd_ghi.to_numpy(float) / np.maximum(clear_prev, 100.0)
            k_cur = cur.lmd_ghi.to_numpy(float) / np.maximum(clear_cur, 100.0)
            err_prev = (prev.lmd_ghi.to_numpy(float) - prev.nwp_ghi.to_numpy(float)) / 1000.0
            err_cur = (cur.lmd_ghi.to_numpy(float) - cur.nwp_ghi.to_numpy(float)) / 1000.0
            resid = group.sort_values("slot").resid_norm.to_numpy(float)
            nwp_now = cur.nwp_ghi.sum() / max(clear_cur.sum(), 1000.0)
            temp_now = float(cur.nwp_temp.mean())
            doy = cur.time.iloc[0].dayofyear
            controls = np.array([
                nwp_now, temp_now, np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ])
            def band(v, lo, hi):
                m = (cur.time.dt.hour.to_numpy() >= lo) & (cur.time.dt.hour.to_numpy() < hi)
                return float(np.mean(v[m]))
            def target(lo, hi):
                m = (cur.time.dt.hour.to_numpy() >= lo) & (cur.time.dt.hour.to_numpy() < hi)
                return float(np.mean(resid[m]))
            rows.append({
                "site": site, "date": date, "day": day, "target_all": float(resid.mean()),
                "target_06_09": target(6, 9), "target_09_12": target(9, 12),
                "prev_k_12_15": band(k_prev, 12, 15),
                "prev_k_15_18": band(k_prev, 15, 18),
                "prev_err_12_15": band(err_prev, 12, 15),
                "prev_err_15_18": band(err_prev, 15, 18),
                "prev_k_day": float(
                    prev.lmd_ghi.sum() / max(clear_prev.sum(), 1000.0)),
                "prev_temp_err": float((prev.lmd_temp - prev.nwp_temp).mean()),
                "today_nwp_k": float(nwp_now), "today_nwp_temp": temp_now,
                "control_nwp_k": float(controls[0]), "control_temp": float(controls[1]),
                "control_sin": float(controls[2]), "control_cos": float(controls[3]),
            })
    return pd.DataFrame(rows)


def signal_summary(signal_rows):
    controls = ["control_nwp_k", "control_temp", "control_sin", "control_cos"]
    out = {}
    for target in ("target_06_09", "target_09_12", "target_all"):
        for name in ("prev_k_12_15", "prev_k_15_18", "prev_err_12_15",
                     "prev_err_15_18", "prev_k_day", "prev_temp_err"):
            out[f"{name}__{target}"] = partial_corr(
                signal_rows[name], signal_rows[target], signal_rows[controls])
    return out


def autocorr(values, lag):
    values = np.asarray(values, float)
    if len(values) <= lag or np.std(values[:-lag]) < 1e-12 or np.std(values[lag:]) < 1e-12:
        return None
    return float(np.corrcoef(values[:-lag], values[lag:])[0, 1])


def history_signal_summary(daily):
    acf = {}
    for name in ("temp_err", "k_lmd", "k_nwp", "ghi_err_sum"):
        acf[name] = {str(lag): autocorr(
            daily[daily.site == site].sort_values("day")[name].to_numpy(float), lag)
            for lag in range(1, 8)
            for site in []}
        acf[name] = {}
        for lag in range(1, 8):
            vals = []
            for site in SITES:
                arr = daily[daily.site == site].sort_values("day")[name].to_numpy(float)
                r = autocorr(arr, lag)
                if r is not None:
                    vals.append(r)
            acf[name][str(lag)] = float(np.mean(vals)) if vals else None
    return acf


def low_temp_summary(frames, astros):
    out = {}
    for site, frame in frames.items():
        fit = v3.fit_phys(frame)
        beta = fit[0]
        p = v3.pphys(beta, frame.lmd_ghi, frame.lmd_temp, frame.time)
        norm_truth = frame.power_mw.to_numpy(float) / frame.capacity_mw.to_numpy(float)
        residual = norm_truth - p
        mask = (frame.time.dt.month <= 3) & (frame.lmd_temp < 5.0)
        nwp_mask = frame.nwp_ghi.to_numpy(float) <= 0
        out[site] = {
            "low_temp_slots": int(mask.sum()),
            "low_temp_power_residual_mean_pp": float(residual[mask].mean() * 100) if mask.any() else None,
            "low_temp_power_residual_mae_pp": float(np.abs(residual[mask]).mean() * 100) if mask.any() else None,
            "low_temp_nwp_ghi_bias_mean_Wm2": float(
                (frame.lmd_ghi.to_numpy(float) - frame.nwp_ghi.to_numpy(float))[mask].mean())
                if mask.any() else None,
            "low_temp_nwp_zero_positive_power_rate": float(
                np.mean(frame.power_mw.to_numpy(float)[nwp_mask] > 0))
                if nwp_mask.any() else None,
            "phys_monotonic": fit[1],
        }
    return out


def d4_decomposition(daily, folds, frames):
    a = daily[daily.split == "table_A"].copy()
    a["d4_minus_c5_pp"] = a.d4_nMAE - a.c5_nMAE
    site = a.groupby("site").d4_minus_c5_pp.mean().to_dict()
    fold = a.groupby("fold").d4_minus_c5_pp.mean().to_dict()
    f5 = folds["F5"]
    rows = []
    for day in range(F5_START + 7, F5_START + 96, 8):
        for site_name in SITES:
            frame = frames[site_name]
            history = history_frame(frame, day)
            forecast = day_frame(frame, day)[v3.old_c.FORECAST].copy()
            truth = day_frame(frame, day)
            pred = v3.predict_one(
                f5["fitted"][site_name], history, forecast, site_name, f5["pool"])
            cap = float(truth.capacity_mw.iloc[0])
            rows.append({
                "date": str(truth.time.iloc[0].date()),
                "site": site_name,
                "d4_minus_c5_pp": score(pred["D4_PhysHGB_Pooled"], truth.power_mw, cap)
                - score(pred["C5"], truth.power_mw, cap),
                "d4_nMAE": score(pred["D4_PhysHGB_Pooled"], truth.power_mw, cap),
                "c5_nMAE": score(pred["C5"], truth.power_mw, cap),
            })
    b1 = pd.DataFrame(rows)
    b1.to_csv(OUT / "eda_v4_d4_b1_cases.csv", index=False)
    return {
        "table_A_d4_minus_c5_pp_by_site": {k: float(v) for k, v in site.items()},
        "table_A_d4_minus_c5_pp_by_fold": {k: float(v) for k, v in fold.items()},
        "B1_d4_minus_c5_pp": float(b1.d4_minus_c5_pp.mean()),
        "B1_d4_minus_c5_pp_by_site": {
            k: float(v) for k, v in b1.groupby("site").d4_minus_c5_pp.mean().items()
        },
        "B1_cases": int(len(b1)),
    }


def day_feature(forecast, history, astro):
    clear = v3.astro_grid(astro, forecast.time)
    nwp = forecast.nwp_ghi.to_numpy(float)
    hist_k = []
    for i in range(7):
        hday = history.iloc[i * DAY:(i + 1) * DAY]
        hc = v3.astro_grid(astro, hday.time)
        hist_k.append(float(hday.lmd_ghi.sum() / max(hc.sum(), 1000.0)))
    phase = forecast.time.iloc[0].dayofyear
    return np.array([
        nwp.sum() / 1000.0, nwp.max() / 1000.0, nwp.std() / 1000.0,
        nwp.sum() / max(clear.sum(), 1000.0), forecast.nwp_temp.mean(),
        forecast.nwp_temp.std(), *hist_k,
        np.sin(2 * np.pi * phase / 365.25),
        np.cos(2 * np.pi * phase / 365.25),
    ], dtype=float)


def family_matrix(frame, fit, start_day, end_day):
    xs, ys = [], []
    for day in range(7, end_day):
        f = day_frame(frame, day)[v3.old_c.FORECAST].copy()
        h = history_frame(frame, day)
        x = v3.make_x(f, h, fit["astro"], fit["beta"])
        one = np.zeros((DAY, 3))
        one[:, SITES.index(frame.site.iloc[0])] = 1.0
        xs.append(np.column_stack([x["c3"], one]))
        y = day_frame(frame, day).power_mw.to_numpy(float) / float(frame.capacity_mw.iloc[0])
        ys.append(y - x["c1"][:, 0])
    return np.vstack(xs), np.concatenate(ys)


def family_predict_features(frame, fit, day):
    cur = day_frame(frame, day)
    f = cur[v3.old_c.FORECAST].copy()
    h = history_frame(frame, day)
    x = v3.make_x(f, h, fit["astro"], fit["beta"])
    one = np.zeros((DAY, 3))
    one[:, SITES.index(frame.site.iloc[0])] = 1.0
    return np.column_stack([x["c3"], one]), x, cur


def fit_family(family, folds, frames):
    if family == "LightGBM_L1_Pooled" and not LIGHTGBM_AVAILABLE:
        return {"available": False, "error": LIGHTGBM_ERROR}
    predictions = {}
    for fold_name, fold in folds.items():
        x_all, y_all = [], []
        for site in SITES:
            x, y = family_matrix(frames[site], fold["fitted"][site], fold["start"], fold["start"])
            x_all.append(x)
            y_all.append(y)
        X, y = np.vstack(x_all), np.concatenate(y_all)
        if family == "LightGBM_L1_Pooled":
            model = LGBMRegressor(
                objective="regression_l1", n_estimators=120, learning_rate=.05,
                num_leaves=31, min_child_samples=40, random_state=SEED,
                n_jobs=1, verbosity=-1)
        elif family == "HGBDT_L1_Pooled":
            model = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=100, max_leaf_nodes=31,
                min_samples_leaf=45, learning_rate=.05,
                early_stopping=False, random_state=SEED)
        else:
            model = ExtraTreesRegressor(
                n_estimators=80, max_depth=14, min_samples_leaf=12,
                criterion="squared_error", random_state=SEED, n_jobs=1)
        model.fit(X, y)
        test_days = range(fold["start"] + 7, fold["start"] + 32)
        if fold_name == "F5":
            test_days = range(F5_START + 7, F5_START + 96)
        for day in test_days:
            for site in SITES:
                Xp, x, cur = family_predict_features(
                    frames[site], fold["fitted"][site], day)
                residual = model.predict(Xp)
                pred = np.clip(residual + x["c1"][:, 0], 0, 1)
                pred *= cur.capacity_mw.to_numpy(float)
                pred[cur.nwp_ghi.to_numpy(float) <= 0] = 0.0
                predictions[(fold_name, day, site)] = pred
    return {"available": True, "predictions": predictions}


def daily_to_slot(folds, frames):
    preds = {}
    for fold_name, fold in folds.items():
        x_all, y_all = [], []
        for site in SITES:
            frame = frames[site]
            fit = fold["fitted"][site]
            for day in range(7, fold["start"]):
                cur = day_frame(frame, day)
                f = cur[v3.old_c.FORECAST].copy()
                h = history_frame(frame, day)
                x_all.append(day_feature(f, h, fit["astro"]))
                clear = v3.astro_grid(fit["astro"], f.time)
                y_all.append(float(cur.lmd_ghi.sum() / max(clear.sum(), 1000.0)))
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=100, max_leaf_nodes=15,
            min_samples_leaf=15, learning_rate=.05, early_stopping=False,
            random_state=SEED).fit(np.asarray(x_all), np.asarray(y_all))
        test_days = range(fold["start"] + 7, fold["start"] + 32)
        if fold_name == "F5":
            test_days = range(F5_START + 7, F5_START + 96)
        for day in test_days:
            for site in SITES:
                frame = frames[site]
                fit = fold["fitted"][site]
                cur = day_frame(frame, day)
                f = cur[v3.old_c.FORECAST].copy()
                h = history_frame(frame, day)
                clear = v3.astro_grid(fit["astro"], f.time)
                k_pred = float(np.clip(model.predict(
                    day_feature(f, h, fit["astro"]).reshape(1, -1))[0], 0, 1.5))
                scale = k_pred / max(float(f.nwp_ghi.sum() / max(clear.sum(), 1000.0)), .05)
                pred = v3.pphys(fit["beta"], f.nwp_ghi.to_numpy(float) * scale,
                                f.nwp_temp, f.time)
                pred *= cur.capacity_mw.to_numpy(float)
                pred[cur.nwp_ghi.to_numpy(float) <= 0] = 0.0
                preds[(fold_name, day, site)] = pred
    return {"available": True, "predictions": preds}


def mlp_96(folds, frames):
    preds = {}
    for fold_name, fold in folds.items():
        x_all, y_all = [], []
        for site in SITES:
            frame = frames[site]
            fit = fold["fitted"][site]
            for day in range(7, fold["start"]):
                cur = day_frame(frame, day)
                f = cur[v3.old_c.FORECAST].copy()
                h = history_frame(frame, day)
                clear = v3.astro_grid(fit["astro"], f.time)
                base = np.r_[f.nwp_ghi.to_numpy(float) / 1000.0,
                             f.nwp_temp.to_numpy(float) / 30.0,
                             day_feature(f, h, fit["astro"])[3:],
                             [float(SITES.index(site)) / 2.0]]
                x_all.append(base)
                y_all.append(cur.power_mw.to_numpy(float) / float(cur.capacity_mw.iloc[0]))
        model = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64,), max_iter=250,
                         early_stopping=True, validation_fraction=.15,
                         n_iter_no_change=20, random_state=SEED))
        model.fit(np.asarray(x_all), np.asarray(y_all))
        test_days = range(fold["start"] + 7, fold["start"] + 32)
        if fold_name == "F5":
            test_days = range(F5_START + 7, F5_START + 96)
        for day in test_days:
            for site in SITES:
                frame = frames[site]
                fit = fold["fitted"][site]
                cur = day_frame(frame, day)
                f = cur[v3.old_c.FORECAST].copy()
                h = history_frame(frame, day)
                base = np.r_[f.nwp_ghi.to_numpy(float) / 1000.0,
                             f.nwp_temp.to_numpy(float) / 30.0,
                             day_feature(f, h, fit["astro"])[3:],
                             [float(SITES.index(site)) / 2.0]]
                pred = np.asarray(model.predict(base.reshape(1, -1))[0], float)
                pred = np.clip(pred, 0, 1) * cur.capacity_mw.to_numpy(float)
                pred[cur.nwp_ghi.to_numpy(float) <= 0] = 0.0
                preds[(fold_name, day, site)] = pred
    return {"available": True, "predictions": preds}


def score_family(predictions, folds, frames):
    if not predictions.get("available", False):
        return predictions
    rows = []
    for fold_name, fold in folds.items():
        days_b2 = range(fold["start"] + 7, fold["start"] + 32)
        if fold_name == "F5":
            days_b2 = range(F5_START + 7, F5_START + 96)
        for day in days_b2:
            for site in SITES:
                cur = day_frame(frames[site], day)
                cap = float(cur.capacity_mw.iloc[0])
                pred = predictions["predictions"][(fold_name, day, site)]
                rows.append({
                    "fold": fold_name, "day": day, "site": site,
                    "nMAE": score(pred, cur.power_mw, cap),
                    "date": str(cur.time.iloc[0].date()),
                    "split": (
                        "B2_all89" if fold_name == "F5" and day >= F5_START + 32
                        else "table_A"
                    ),
                })
    case = pd.DataFrame(rows)
    result = {
        "table_A": float(case[case.split == "table_A"].nMAE.mean()),
        "B2_all89": float(case[case.fold == "F5"].nMAE.mean()),
        "table_A_by_fold": {
            k: float(v) for k, v in
            case[case.split == "table_A"].groupby("fold").nMAE.mean().items()
        },
        "table_A_by_site": {
            k: float(v) for k, v in
            case[case.split == "table_A"].groupby("site").nMAE.mean().items()
        },
    }
    f5_b1_dates = set(sorted(case[case.fold == "F5"].date.unique())[::8])
    result["B1_12d"] = float(case[case.date.isin(f5_b1_dates)].nMAE.mean())
    return result


def main():
    started = time.perf_counter()
    frames, scope = checked_frames()
    astros = {site: v3.fit_astro(frame) for site, frame in frames.items()}
    daily = daily_table(frames, astros)
    daily.to_csv(OUT / "eda_v4_daily_features.csv", index=False)
    folds = fit_v3_folds(frames)
    oracle = evaluate_oracles(folds, frames)
    c6_daily, c6_slots = c6_records(folds, frames)
    daily_with_hist = daily_features(frames, astros)
    hmm = gmm_summary(daily_with_hist)
    conditional = conditional_shape(daily_with_hist)
    signal_rows = pd.concat([
        add_daily_signal_rows(frames, astros, c6_slots, "table_A").assign(split="table_A"),
        add_daily_signal_rows(frames, astros, c6_slots, "B2_all89").assign(split="B2_all89"),
    ], ignore_index=True)
    signal_rows.to_csv(OUT / "eda_v4_signal_rows.csv", index=False)
    signals = {
        split: signal_summary(signal_rows[signal_rows.split == split])
        for split in ("table_A", "B2_all89")
    }
    history_acf = history_signal_summary(daily_with_hist)
    low_temp = low_temp_summary(frames, astros)
    d4 = d4_decomposition(c6_daily, folds, frames)

    family_results = {}
    family_start = time.perf_counter()
    for name in ("LightGBM_L1_Pooled", "HGBDT_L1_Pooled", "ExtraTrees_Pooled"):
        print(f"[family] fitting {name}", flush=True)
        family_results[name] = score_family(fit_family(name, folds, frames), folds, frames)
    print("[family] fitting DailyToSlot", flush=True)
    family_results["DailyToSlot"] = score_family(
        daily_to_slot(folds, frames), folds, frames)
    print("[family] fitting MLP96_Pooled", flush=True)
    family_results["MLP96_Pooled"] = score_family(
        mlp_96(folds, frames), folds, frames)

    baseline = {
        "C6_recomputed_table_A_percent": float(
            c6_daily[c6_daily.split == "table_A"].c6_nMAE.mean()),
        "C6_recomputed_B2_all89_percent": float(
            c6_daily[c6_daily.split == "B2_all89"].c6_nMAE.mean()),
        "C6_recomputed_B1_12d_percent": float(
            c6_daily[c6_daily.split == "B2_all89"].iloc[
                c6_daily[c6_daily.split == "B2_all89"].date.unique()[::8].__len__() * 0:
            ].c6_nMAE.mean()) if False else None,
        "reference_expected_table_A_percent": 2.9134,
        "reference_expected_B1_percent": 2.8817,
        "reference_expected_B2_all89_percent": 2.4642,
    }
    # Use the actual F5 eight-day subset rather than the intentionally unused
    # placeholder above; the date set is deterministic from the frozen fold.
    f5_dates = sorted(c6_daily[c6_daily.split == "B2_all89"].date.unique())
    b1_dates = set(f5_dates[::8])
    baseline["C6_recomputed_B1_12d_percent"] = float(
        c6_daily[
            c6_daily.split.eq("B2_all89") &
            c6_daily.date.isin(b1_dates)
        ].c6_nMAE.mean())

    summary = {
        "scope": {
            "train_csv_only": True,
            "december_rows_read": False,
            "december_rows_scored": False,
            "max_time": str(END),
            "stations": scope,
            "seed": SEED,
            "single_thread_env": True,
            "run_seconds": float(time.perf_counter() - started),
        },
        "oracle_ceiling": oracle,
        "within_day_c6_residual_decomposition": within_day_summary(c6_daily),
        "hmm_gmm": {
            "daily_rows": int(len(daily_with_hist)),
            "method": (
                "GaussianMixture state partition for K=2..5 with empirical "
                "same-site label transition matrices; this is a diagnostic "
                "GMM/HMM proxy, not a fitted hidden-state selection."
            ),
            "spaces": hmm,
            "conditional_k_lmd_given_k_nwp_k_lag1": conditional,
        },
        "new_signal_partial_correlations": {
            "rows": int(len(signal_rows)),
            "controls": ["today_nwp_k", "today_nwp_temp", "season_sin", "season_cos"],
            "results": signals,
            "temperature_error_and_lag_acf": history_acf,
        },
        "early_spring_low_temperature_and_c_station": low_temp,
        "d4_phys_hgb_pooled_decomposition": d4,
        "model_family_fixed_baselines": {
            "lightgbm_available": LIGHTGBM_AVAILABLE,
            "lightgbm_import_error": LIGHTGBM_ERROR,
            "family_fit_seconds": float(time.perf_counter() - family_start),
            "C6_baseline": baseline,
            "scores_percent": family_results,
            "interpretation_guard": (
                "These are fixed zero-search 1-11 month diagnostics only; "
                "they are not a v4 selection or a December result."
            ),
        },
    }
    out_path = OUT / "eda_v4_summary.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print(json.dumps({
        "output": str(out_path),
        "run_seconds": summary["scope"]["run_seconds"],
        "oracle": oracle,
        "family_scores": family_results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
