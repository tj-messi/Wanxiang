"""Stage-1 v3 experiment, restricted to 2025-01-01 through 2025-11-29.

This file intentionally reads train.csv only through three validated byte ranges.
No public/December row is opened. Candidate definitions and thresholds are fixed
before scoring; D1-D6 are diagnostics and never enter the C1-C6 selection pool.
"""
import os
import sys
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True

import hashlib
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "q3_experiments"
OUT = HERE
sys.path.insert(0, str(OLD))
import candidates as old_c
import solution_original_backup as original

SEED = 42
DAY = 96
CAPS = {"A": 8.0, "B": 15.0, "C": 25.0}
SITES = ("A", "B", "C")
END = pd.Timestamp("2025-11-29 23:45")
GRID = pd.date_range("2025-01-01", END, freq="15min")
FOLD_STARTS = {f"F{i+1}": 109 + 32*i for i in range(7)}
OLD_FOLDS = {f"dev{i+1}": 109 + 32*i for i in range(4)}
F5_START = FOLD_STARTS["F5"]
FOLD_NAMES = tuple(FOLD_STARTS)
CANDIDATES = ("C1", "C2", "C3", "C4", "C5", "C6")
DIAGNOSTICS = ("D1_Lin_NoPhys", "D2_Lin_NoSpline", "D3_TwoStage_Pooled",
               "D4_PhysHGB_Pooled", "D5_PhysHGB_MarkovErr", "D6_Lin_PlusRamp")
PRIORITY = {name: i for i, name in enumerate(CANDIDATES)}
HARD = 0.25
B = 2000

SLICES = {
    "A": (65, 1951559, "d1aadae82d06dbb18c3b398b577260fbff4829b8a5684d19055fae766fcec008"),
    "B": (2132604, 4113201, "e6c3dc530c08a63d5a606785778f905b5067318922b475272ed7305b5a1ef549"),
    "C": (4297690, 6279924, "9a16e90ceb876e83e5644b45dd8106202c3a8ee52b87ea55853a47e0f757b941"),
}
POINT_HASHES = {
    "dev": (1018055, "522d407574b030a12493a2a62c573c35bc5746f742b94b70f06d4f66bccbc994"),
    "replay": (556439, "2b4244b85d595c74243aadea630002fd462d6bab10e7f950f1fced97d324898c"),
}


def checked_bytes(handle, start, stop, digest):
    handle.seek(start)
    data = handle.read(stop - start)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("validated train.csv byte range changed")
    return data


def read_inputs():
    train_path = ROOT / "Wanxiang_PV_Student" / "train.csv"
    if train_path.stat().st_size != 6464878:
        raise ValueError("unexpected student train.csv; refusing to widen read range")
    frames = {}
    with train_path.open("rb", buffering=0) as handle:
        header = handle.read(65)
        for site in SITES:
            start, stop, digest = SLICES[site]
            frame = pd.read_csv(io.BytesIO(header + checked_bytes(handle, start, stop, digest)),
                                parse_dates=["time"])
            if not pd.DatetimeIndex(frame.time).equals(GRID):
                raise ValueError(f"{site}: time grid differs from validated 1-11 month grid")
            if not frame.site.eq(site).all() or not frame.capacity_mw.eq(CAPS[site]).all():
                raise ValueError(f"{site}: site/capacity mismatch")
            if frame.isna().any().any():
                raise ValueError(f"{site}: missing value in allowed range")
            frames[site] = frame
    points = {}
    for stage, (size, digest) in POINT_HASHES.items():
        path = OLD / "results" / f"{stage}_points.csv"
        if path.stat().st_size != size:
            raise ValueError(f"{stage}_points.csv changed")
        with path.open("rb", buffering=0) as handle:
            raw = checked_bytes(handle, 0, size, digest)
        points[stage] = pd.read_csv(io.BytesIO(raw), parse_dates=["time"])
    return frames, points


def cosz(phi, offset, doy, slot):
    lat = np.deg2rad(phi)
    decl = np.deg2rad(23.44) * np.sin(2*np.pi*(np.asarray(doy)-81)/365.25)
    solar_hour = np.asarray(slot) / 4.0 + offset
    hour_angle = np.deg2rad(15.0 * (solar_hour - 12.0))
    return np.sin(lat)*np.sin(decl) + np.cos(lat)*np.cos(decl)*np.cos(hour_angle)


def fit_astro(frame):
    days = frame.assign(day=frame.time.dt.date, slot=(frame.time.dt.hour*4 +
                                                       frame.time.dt.minute//15))
    daylight = days[days.nwp_ghi > 0]
    edges = daylight.groupby("day", sort=True).agg(
        doy=("time", lambda x: x.iloc[0].dayofyear),
        first=("slot", "min"), last=("slot", "max"))
    if len(edges) < 20:
        raise ValueError("not enough daylight edges for astronomical fit")
    doy = edges.doy.to_numpy()
    first = edges["first"].to_numpy()
    last = edges["last"].to_numpy()

    def residual(theta):
        phi, offset = theta
        return np.r_[cosz(phi, offset, doy, first), cosz(phi, offset, doy, last)]

    edge_fit = least_squares(residual, x0=[22.0, 0.0], bounds=([1.0, -3.0], [60.0, 3.0]))
    phi, offset = edge_fit.x
    live = frame.nwp_ghi.to_numpy() > 0
    slots = frame.time.dt.hour.to_numpy()*4 + frame.time.dt.minute.to_numpy()//15
    doy_rows = frame.time.dt.dayofyear.to_numpy()
    u = np.maximum(cosz(phi, offset, doy_rows, slots), 0.0)
    y = frame.lmd_ghi.to_numpy()
    use = live & (y > 0) & (u > 0)

    def pinball(theta):
        a, b = theta
        pred = a * u[use]**b
        r = y[use] - pred
        return np.where(r >= 0, .95*r, -.05*r).sum()

    ab = minimize(pinball, [1000.0, 1.0], bounds=[(1.0, 2000.0), (.8, 1.5)],
                 method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-4})
    a, b = ab.x
    return dict(phi=float(phi), offset=float(offset), a=float(a), b=float(b),
                edge_cost=float(np.mean(residual(edge_fit.x)**2)), edge_success=bool(edge_fit.success))


def astro_grid(params, times):
    accessor = times.dt if isinstance(times, pd.Series) else times
    slots = accessor.hour.to_numpy()*4 + accessor.minute.to_numpy()//15
    doy = accessor.dayofyear.to_numpy()
    u = np.maximum(cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * u**params["b"]


def phys_x(ghi, temp, times):
    g = np.asarray(ghi, dtype=float) / 1000.0
    t = np.asarray(temp, dtype=float) - 25.0
    accessor = times.dt if isinstance(times, pd.Series) else times
    phase = 2*np.pi*(accessor.hour.to_numpy() + accessor.minute.to_numpy()/60.0)/24.0
    return np.column_stack([g, g*t, g*g, g*np.sin(phase), g*np.cos(phase)])


def fit_phys(frame):
    x = phys_x(frame.lmd_ghi, frame.lmd_temp, frame.time)
    y = (frame.power_mw/frame.capacity_mw).to_numpy()
    reg = Ridge(alpha=1.0, fit_intercept=False).fit(x, y)
    beta = reg.coef_.astype(float)
    temps = (-5, 5, 15, 25, 35)
    slots = np.arange(DAY)
    phase = 2*np.pi*slots/DAY

    def constraint_matrix():
        rows = []
        for temp in temps:
            for g in (0.0, 1.1):
                rows.extend(np.column_stack([
                    np.ones(DAY), np.full(DAY, temp-25), np.full(DAY, 2*g),
                    np.sin(phase), np.cos(phase)]).tolist())
        return np.asarray(rows).reshape(-1, 5)

    amat = constraint_matrix()
    violations = int((amat @ beta < -1e-10).sum())
    fallback = False
    fallback_mode = "none"
    if violations:
        target = x.T @ y
        gram = x.T @ x + np.eye(x.shape[1])

        def objective(v):
            return .5*v @ gram @ v - target @ v

        def jac(v):
            return gram @ v - target

        feasible0 = np.array([max(beta[0], abs(beta[1])*60 + abs(beta[3]) + abs(beta[4]) + .01),
                              0.0, max(beta[2], 0.0), 0.0, 0.0])
        res = minimize(objective, feasible0, jac=jac,
                       constraints={"type": "ineq", "fun": lambda v: amat @ v},
                       method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})
        if res.success:
            beta = res.x
            fallback = True
            fallback_mode = "slsqp_endpoint_constraints"
        if (amat @ beta < -1e-9).any():
            # Deterministic feasible endpoint fallback. The physical head keeps
            # a nonnegative linear irradiance slope and removes temperature/
            # clock terms when the constrained optimizer cannot certify them.
            beta = np.array([max(float(beta[0]), 0.0), 0.0, 0.0, 0.0, 0.0])
            fallback = True
            fallback_mode = "slsqp_then_zero_g2_and_nuisance"
    final = amat @ beta
    return beta, dict(initial_violations=violations, fallback=fallback,
                      fallback_mode=fallback_mode, final_violations=int((final < -1e-9).sum()),
                      min_endpoint_derivative=float(final.min()))


def pphys(beta, ghi, temp, times):
    return np.clip(phys_x(ghi, temp, times) @ beta, 0.0, 1.0)


def forecast_features(forecast, astro, beta, include_spline=True, include_p=True):
    g = forecast.nwp_ghi.to_numpy(dtype=float)/1000.0
    temp = forecast.nwp_temp.to_numpy(dtype=float)
    clear = astro_grid(astro, forecast.time)
    eff = np.maximum(clear, 100.0)
    k = np.divide(forecast.nwp_ghi.to_numpy(dtype=float), eff, out=np.zeros(DAY), where=eff > 0)
    k[clear < 50.0] = 0.0
    k = np.clip(k, 0.0, 1.25)
    kday = forecast.nwp_ghi.sum() / max(clear.sum(), 1000.0)
    pad = np.pad(g, (2, 2), mode="edge")
    smooth = np.convolve(pad, np.ones(5)/5, mode="valid")
    ramp = pad[3:-1] - pad[1:-3]
    rough = np.abs(np.diff(g)).mean()
    phase = 2*np.pi*np.arange(DAY)/DAY
    base = []
    if include_p:
        base.append(pphys(beta, forecast.nwp_ghi, forecast.nwp_temp, forecast.time))
    base.extend([g, smooth-g, ramp, np.full(DAY, rough), np.sin(phase), np.cos(phase),
                 np.full(DAY, kday), eff/1000.0*np.full(DAY, kday), k])
    if include_spline:
        base.extend([np.maximum(0, g-v) for v in (.20, .45, .70)])
        base.extend([np.maximum(0, k-v) for v in (.40, .75)])
    return np.column_stack(base), dict(g=g, k=k, clear=clear, eff=eff,
                                      kday=float(kday))


def history_features(history, astro, today_kday, today_eff):
    blocks = history.reset_index(drop=True)
    ghi = blocks.lmd_ghi.to_numpy().reshape(7, DAY)
    nwp = blocks.nwp_ghi.to_numpy().reshape(7, DAY)
    days = [blocks.time.iloc[i*DAY:(i+1)*DAY] for i in range(7)]
    clear = np.stack([astro_grid(astro, t) for t in days])
    kday = ghi.sum(1)/np.maximum(clear.sum(1), 1000.0)
    weights = .58**np.arange(6, -1, -1)
    ewm = float((weights*kday).sum()/weights.sum())
    delta = float(kday[-1] - today_kday)
    hmark = np.column_stack([
        np.full(DAY, kday[-1]), np.full(DAY, ewm), np.full(DAY, delta),
        today_eff/1000.0*delta])
    err = (ghi-nwp)/1000.0
    err_slot = err.mean(0)
    day_err = err.sum(1)
    err_sd = float(day_err.std(ddof=0))
    herr = np.column_stack([np.broadcast_to(err_slot, (DAY,)),
                            np.full(DAY, err_sd), np.full(DAY, err_sd*delta)])
    ramp = np.full(DAY, np.std(np.diff(ghi[-1]))) / 1000.0
    return hmark, herr, ramp


def make_x(forecast, history, astro, beta):
    full, meta = forecast_features(forecast, astro, beta, True, True)
    nospline, _ = forecast_features(forecast, astro, beta, False, True)
    nop, _ = forecast_features(forecast, astro, beta, True, False)
    hmark, herr, ramp = history_features(history, astro, meta["kday"], meta["eff"])
    c2 = np.column_stack([full, hmark])
    c3 = np.column_stack([c2, herr])
    return dict(full=c2, c3=c3, c1=full, nospline=nospline, nop=nop,
                mark=hmark, err=herr, ramp=ramp,
                meta=meta)


def l1():
    return make_pipeline(StandardScaler(), QuantileRegressor(
        quantile=.5, alpha=1e-4, solver="highs-ipm"))


def tree():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=120,
        max_leaf_nodes=12, min_samples_leaf=45, learning_rate=.06,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)


def training_arrays(frame, astro, beta):
    nday = len(frame)//DAY
    arrays = {key: [] for key in ("c1", "c2", "c3", "d1", "d2", "d5", "d6", "c4")}
    ys, gs, obs, sites = [], [], [], []
    for day in range(7, nday):
        f = frame.iloc[day*DAY:(day+1)*DAY].copy()
        h = frame.iloc[(day-7)*DAY:day*DAY].copy()
        x = make_x(f, h, astro, beta)
        y = f.power_mw.to_numpy()/f.capacity_mw.to_numpy()
        p = x["c1"][:, 0]
        arrays["c1"].append(x["c1"])
        arrays["c2"].append(x["full"])
        arrays["c3"].append(x["c3"])
        arrays["d1"].append(x["nop"])
        arrays["d2"].append(x["nospline"])
        arrays["d5"].append(x["c3"])
        arrays["d6"].append(np.column_stack([x["full"], x["ramp"]]))
        arrays["c4"].append(x["full"])
        ys.append(y)
        gs.append(f.nwp_ghi.to_numpy()/1000.0)
        obs.append(f.lmd_ghi.to_numpy()/1000.0)
        sites.append(np.full(DAY, SITES.index(frame.site.iloc[0])))
    for key in arrays:
        arrays[key] = np.vstack(arrays[key])
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    obs = np.concatenate(obs)
    site = np.concatenate(sites)
    return arrays, y, g, obs, site


def fit_one(frame):
    site = frame.site.iloc[0]
    astro = fit_astro(frame)
    beta, monotonic = fit_phys(frame)
    x, y, g, obs, site_id = training_arrays(frame, astro, beta)
    live = frame.nwp_ghi.to_numpy()[7*DAY:] > 0
    # training_arrays is day-major, matching the slice above.
    models = {}
    fit_seconds = {}
    started = time.perf_counter()
    models["C1"] = (l1().fit(x["c1"][live], y[live]-x["c1"][live, 0]), "residual")
    fit_seconds["C1"] = time.perf_counter() - started
    started = time.perf_counter()
    models["C2"] = (l1().fit(x["c2"][live], y[live]-x["c2"][live, 0]), "residual")
    fit_seconds["C2"] = time.perf_counter() - started
    started = time.perf_counter()
    models["C3"] = (l1().fit(x["c3"][live], y[live]-x["c3"][live, 0]), "residual")
    fit_seconds["C3"] = time.perf_counter() - started
    started = time.perf_counter()
    models["C4"] = (l1().fit(x["c4"][live], obs[live]-g[live]), "ghi_delta")
    fit_seconds["C4"] = time.perf_counter() - started
    started = time.perf_counter()
    models["C5"] = (tree().fit(x["c2"][live], y[live]-x["c2"][live, 0]), "residual")
    fit_seconds["C5"] = time.perf_counter() - started
    # C6 is the fixed 0.5*C2 + 0.5*C5 ensemble and has no independent fit.
    fit_seconds["C6"] = 0.0
    models["D1_Lin_NoPhys"] = (l1().fit(x["d1"][live], y[live]), "direct")
    models["D2_Lin_NoSpline"] = (l1().fit(x["d2"][live], y[live]-x["d2"][live, 0]), "residual")
    models["D5_PhysHGB_MarkovErr"] = (tree().fit(x["d5"][live], y[live]-x["d5"][live, 0]), "residual")
    models["D6_Lin_PlusRamp"] = (l1().fit(x["d6"][live], y[live]-x["d6"][live, 0]), "residual")
    return dict(site=site, astro=astro, beta=beta, monotonic=monotonic,
                models=models, model_fit_seconds=fit_seconds)


def fit_pool(site_fits, frame_fits):
    # D3/D4 are diagnostics only. The site one-hot is appended after the common
    # C4/C5 feature block, keeping the pooled comparison's inputs explicit.
    xs4, xs5, ys, live = [], [], [], []
    for site, frame in frame_fits.items():
        fit = site_fits[site]
        x, y, g, obs, sid = training_arrays(frame, fit["astro"], fit["beta"])
        valid = frame.nwp_ghi.to_numpy()[7*DAY:] > 0
        one = np.zeros((len(y), 3)); one[:, SITES.index(site)] = 1
        xs4.append(np.column_stack([x["c2"], one]))
        xs5.append(np.column_stack([x["c2"], one]))
        ys.append(y); live.append(valid)
    x4, x5, y, mask = np.vstack(xs4), np.vstack(xs5), np.concatenate(ys), np.concatenate(live)
    # D3 stage-1 GHI delta; D4 physical residual.
    observed = np.concatenate([
        training_arrays(frame_fits[s], site_fits[s]["astro"], site_fits[s]["beta"])[3]
        for s in SITES])
    nwp = np.concatenate([
        training_arrays(frame_fits[s], site_fits[s]["astro"], site_fits[s]["beta"])[2]
        for s in SITES])
    d3 = l1().fit(x4[mask], observed[mask] - nwp[mask])
    d4 = tree().fit(x5[mask], y[mask]-x5[mask, 0])
    return (d3, "ghi_delta"), (d4, "residual")


def predict_one(fitted, history, forecast, site, pool=None):
    x = make_x(forecast, history, fitted["astro"], fitted["beta"])
    p = x["c1"][:, 0]
    out = {}
    for name in ("C1", "C2", "C3", "C5", "D2_Lin_NoSpline", "D5_PhysHGB_MarkovErr",
                 "D6_Lin_PlusRamp"):
        key = {"C1": "c1", "C2": "full", "C3": "c3", "C5": "full",
               "D2_Lin_NoSpline": "nospline", "D5_PhysHGB_MarkovErr": "errfull",
               "D6_Lin_PlusRamp": "rampfull"}[name]
        if key == "errfull":
            xx = x["c3"]
        elif key == "rampfull":
            xx = np.column_stack([x["full"], x["ramp"]])
        else:
            xx = x[key]
        model, mode = fitted["models"][name]
        pred = model.predict(xx)
        if mode == "residual":
            pred = pred + p
        pred = np.clip(pred, 0, 1) * forecast.capacity_mw.to_numpy()
        pred[forecast.nwp_ghi.to_numpy() <= 0] = 0.0
        out[name] = pred
    model, mode = fitted["models"]["D1_Lin_NoPhys"]
    pred = np.clip(model.predict(x["nop"]), 0, 1)*forecast.capacity_mw.to_numpy()
    pred[forecast.nwp_ghi.to_numpy() <= 0] = 0.0
    out["D1_Lin_NoPhys"] = pred
    model, _ = fitted["models"]["C4"]
    ghi_hat = np.clip(forecast.nwp_ghi.to_numpy()/1000.0 + model.predict(x["full"]), 0, None)
    pred = pphys(fitted["beta"], ghi_hat*1000, forecast.nwp_temp,
                 forecast.time)*forecast.capacity_mw.to_numpy()
    pred[forecast.nwp_ghi.to_numpy() <= 0] = 0.0
    out["C4"] = pred
    out["C6"] = .5*out["C2"] + .5*out["C5"]
    out["C6"][forecast.nwp_ghi.to_numpy() <= 0] = 0.0
    if pool is not None:
        one = np.zeros((DAY, 3)); one[:, SITES.index(site)] = 1
        model, _ = pool[0]
        pred = model.predict(np.column_stack([x["full"], one]))
        ghi_hat = np.clip(forecast.nwp_ghi.to_numpy()/1000.0 + pred, 0, None)
        pred = pphys(fitted["beta"], ghi_hat*1000, forecast.nwp_temp,
                     forecast.time)*forecast.capacity_mw.to_numpy()
        pred[forecast.nwp_ghi.to_numpy() <= 0] = 0.0
        out["D3_TwoStage_Pooled"] = pred
        model, _ = pool[1]
        pred = model.predict(np.column_stack([x["full"], one])) + p
        pred = np.clip(pred, 0, 1)*forecast.capacity_mw.to_numpy()
        pred[forecast.nwp_ghi.to_numpy() <= 0] = 0.0
        out["D4_PhysHGB_Pooled"] = pred
    return out


def old_predictors(train):
    fitted = {}
    for site, frame in train.items():
        fitted[site] = old_c.fit_site(frame, ["M1_L1", "M2", "M3"])
    ridge = original.fit(pd.concat(train.values(), ignore_index=True))
    return fitted, ridge


def old_predict(old_models, ridge, history, forecast, site):
    out = {"SeasonalNaive": history.power_mw.to_numpy()[-DAY:]}
    out["M0_Ridge"] = original.predict(ridge, history, forecast)
    vals = old_c.predict_site(old_models[site], history, forecast)
    out["M1_L1"] = vals["M1_L1"]
    out["M2"] = vals["M2"]
    out["M3_old"] = vals["M3"]
    return out


def exact_old_audit(fold_models, frames, points):
    """Compare old point predictions to the corresponding frozen fold models."""
    checks = {}
    for stage, table in points.items():
        max_err = {name: 0.0 for name in ("M0_Ridge", "M1_L1", "M2", "M3_old")}
        rows = 0
        for (site, date), group in table.groupby(["site", table.time.dt.date.astype(str)]):
            fold_value = str(group.fold.iloc[0])
            fold_name = f"F{fold_value[-1]}" if stage == "dev" else "F5"
            frame = frames[site]
            target_day = int((pd.Timestamp(date)-GRID[0]).days)
            history = frame.iloc[(target_day-7)*DAY:target_day*DAY].copy()
            forecast = frame.iloc[target_day*DAY:(target_day+1)*DAY][old_c.FORECAST].copy()
            pred = old_predict(fold_models[fold_name]["old_models"],
                               fold_models[fold_name]["ridge"], history, forecast, site)
            group = group.sort_values("time")
            for key in max_err:
                source = "M3" if key == "M3_old" else key
                err = np.max(np.abs(pred[key]-group[source].to_numpy()))
                max_err[key] = max(max_err[key], float(err))
            rows += len(group)
        if rows != len(table):
            raise AssertionError(f"{stage}: exact audit row count mismatch")
        if max(max_err.values()) > 1e-9:
            raise AssertionError(f"{stage}: old point alignment exceeds 1e-9 MW: {max_err}")
        checks[stage] = dict(rows=rows, max_abs_MW=max_err, passed=True)
    return checks


def envelope_audit(fold_models, frames):
    """Report clear-envelope exceedance and C1 bias by solar-time band."""
    bands = {"06-09": (6, 9), "09-15": (9, 15), "15-18": (15, 18)}
    result = {}
    for fold_name in FOLD_NAMES:
        result[fold_name] = {}
        start = FOLD_STARTS[fold_name]
        for site in SITES:
            frame = frames[site]
            fit = fold_models[fold_name]["fitted"][site]
            records = []
            for day in range(start+7, start+32):
                history = frame.iloc[(day-7)*DAY:day*DAY].copy()
                forecast = frame.iloc[day*DAY:(day+1)*DAY][old_c.FORECAST].copy()
                prediction = predict_one(fit, history, forecast, site)["C1"]
                clear = astro_grid(fit["astro"], forecast.time)
                truth = frame.iloc[day*DAY:(day+1)*DAY]
                hour = forecast.time.dt.hour.to_numpy()
                for band, (lo, hi) in bands.items():
                    mask = (hour >= lo) & (hour < hi)
                    cap = float(truth.capacity_mw.iloc[0])
                    records.append(dict(band=band, n=int(mask.sum()),
                                        actual_above_clear=float(np.mean(
                                            truth.lmd_ghi.to_numpy()[mask] > clear[mask])),
                                        c1_bias_pp=float(np.mean(
                                            prediction[mask]-truth.power_mw.to_numpy()[mask])/cap*100),
                                        c1_nMAE=float(np.mean(np.abs(
                                            prediction[mask]-truth.power_mw.to_numpy()[mask]))/cap*100)))
            summary = pd.DataFrame(records).groupby("band").mean(numeric_only=True)
            result[fold_name][site] = summary.to_dict(orient="index")
    return result


def point_predictions(fold, frames, days, label):
    """Materialize point predictions so cross-table audits compare saved outputs."""
    rows = []
    for day in days:
        for site in SITES:
            frame = frames[site]
            history = frame.iloc[(day-7)*DAY:day*DAY].copy()
            forecast = frame.iloc[day*DAY:(day+1)*DAY][old_c.FORECAST].copy()
            pred = predict_one(fold["fitted"][site], history, forecast, site,
                               fold["pool"])
            for model in (*CANDIDATES, *DIAGNOSTICS):
                if model not in pred:
                    continue
                for slot, value in enumerate(pred[model]):
                    rows.append(dict(fold=label,
                                     date=str(forecast.time.iloc[0].date()),
                                     site=site, slot=slot,
                                     time=str(forecast.time.iloc[slot]),
                                     nwp_ghi=float(forecast.nwp_ghi.iloc[slot]),
                                     model=model, prediction_MW=float(value)))
    return pd.DataFrame(rows)


def f5_common_point_audit(table_a_points, b2_points):
    """Compare Table A F5 predictions with the same F5 rows in B2."""
    common = table_a_points.merge(
        b2_points,
        on=["date", "site", "slot", "time", "model"],
        suffixes=("_table_a", "_b2"),
        validate="one_to_one")
    expected = 25 * len(SITES) * DAY * len((*CANDIDATES, *DIAGNOSTICS))
    if len(common) != expected:
        raise AssertionError(
            f"F5 common point audit row count mismatch: "
            f"table_A={len(table_a_points)}, B2={len(b2_points)}, "
            f"common={len(common)}, expected={expected}")
    common["abs_diff_MW"] = np.abs(
        common["prediction_MW_table_a"] - common["prediction_MW_b2"])
    max_abs = float(common["abs_diff_MW"].max())
    if max_abs > 1e-12:
        raise AssertionError(f"F5 Table A/B2 point alignment exceeds 1e-12 MW: {max_abs}")
    return dict(days=25, sites=3, candidate_arrays=len(common),
                rows=int(len(common)), max_abs_MW=max_abs, passed=True,
                comparison="Table A F5 predictions vs B2 F5 common 25 days")


def fit_fold(start_day, frames):
    begin = time.perf_counter()
    train = {site: frame.iloc[:start_day*DAY].copy() for site, frame in frames.items()}
    fitted = {site: fit_one(frame) for site, frame in train.items()}
    pool = fit_pool(fitted, train)
    old_models, ridge = old_predictors(train)
    return dict(start=start_day, train=train, fitted=fitted, pool=pool,
                old_models=old_models, ridge=ridge, seconds=time.perf_counter()-begin)


def predict_dates(fold, frames, days, label):
    rows = []
    for day in days:
        for site in SITES:
            frame = frames[site]
            history = frame.iloc[(day-7)*DAY:day*DAY].copy()
            forecast = frame.iloc[day*DAY:(day+1)*DAY][old_c.FORECAST].copy()
            pred = predict_one(fold["fitted"][site], history, forecast, site, fold["pool"])
            pred.update(old_predict(fold["old_models"], fold["ridge"], history, forecast, site))
            truth = frame.iloc[day*DAY:(day+1)*DAY].copy()
            for key, values in pred.items():
                row = dict(fold=label, date=str(forecast.time.iloc[0].date()), site=site,
                           nMAE=float(np.abs(values-truth.power_mw.to_numpy()).mean() /
                                      truth.capacity_mw.iloc[0] * 100),
                           max_abs=float(np.max(np.abs(values-truth.power_mw.to_numpy()))))
                row["model"] = key
                rows.append(row)
    return pd.DataFrame(rows)


def daily_scores(case):
    pivot = case.pivot_table(index=["fold", "date", "site"], columns="model", values="nMAE")
    day = pivot.groupby(["fold", "date"]).mean()
    return pivot, day


def old_alignment(case, points):
    expected = {}
    for stage, point in points.items():
        key = "dev" if stage == "dev" else "replay"
        target = case[case.fold.isin(tuple(f"F{i}" for i in range(1, 5)) if stage == "dev" else ("F5",))]
        if stage == "dev":
            target = target[target.date.isin(point.date.dt.date.astype(str))]
        else:
            target = target[target.date.isin(point.date.dt.date.astype(str))]
        # Compare daily nMAE only here and compare exact MW values in the
        # separate prediction audit generated below.
        expected[key] = dict(rows=int(len(target)), old_days=sorted(target.date.unique().tolist()))
    return expected


def block_bootstrap(day, candidates=CANDIDATES):
    ref = day["M1_L1"].to_numpy().reshape(7, 25)
    delta = np.stack([day[c].to_numpy().reshape(7, 25)-ref for c in candidates], axis=0)
    rng = np.random.default_rng(SEED)
    stars = np.empty((B, len(candidates)))
    for b in range(B):
        picked = []
        for fold in range(7):
            starts = rng.integers(0, 19, size=4)
            idx = np.concatenate([np.arange(s, s+7) for s in starts])[:25]
            picked.append(idx)
        stars[b] = np.array([np.mean(delta[j, np.arange(7)[:, None], np.asarray(picked)] )
                             for j in range(len(candidates))])
    estimate = delta.mean(axis=(1, 2))
    bon_shift = np.quantile(estimate[None, :] - stars, 1-.05/6, axis=0)
    common = estimate + np.quantile(np.max(estimate[None, :] - stars, axis=1), .95)
    return dict(estimate_pp=estimate, q9917_star=np.quantile(stars, 1-.05/6, axis=0),
                u_bonf=estimate+bon_shift, u_sim=common, bootstrap=B,
                block_starts="0..18, four 7-day blocks per fold, first 25 sampled days retained")


def summarize_table_a(day):
    summary = {}
    for model in CANDIDATES:
        summary[model] = dict(cv_dense=float(day[model].mean()),
                              folds=[float(day[day.index.get_level_values(0) == f][model].mean())
                                     for f in FOLD_NAMES],
                              wins=int((day[model] < day["M1_L1"]).sum()),
                              sites={s: float(day[day.index.get_level_values(1) == s][model].mean())
                                     if False else None for s in SITES})
    return summary


def gates(table_a, table_b1, table_b2, boot):
    result = {}
    base = float(table_a["M1_L1"])
    m3 = float(table_a["M3_old"])
    for c in CANDIDATES:
        folds = table_a[f"{c}_folds"]
        early = np.mean(folds[:4]-np.asarray(table_a["M1_L1_folds"][:4])) < 0
        late = np.mean(folds[4:]-np.asarray(table_a["M1_L1_folds"][4:])) < 0
        result[c] = dict(
            gate1=bool(table_a[c] <= base-.25 and boot["u_bonf"][CANDIDATES.index(c)] < 0 and
                       boot["u_sim"][CANDIDATES.index(c)] < 0),
            delta_dense_pp=float(table_a[c]-base),
            upper_bonf_pp=float(boot["u_bonf"][CANDIDATES.index(c)]),
            upper_sim_pp=float(boot["u_sim"][CANDIDATES.index(c)]),
            gate2=bool(table_a[c] < m3),
            gate3=bool(table_b1[c] < table_b1["M1_L1"] and table_b2[c] < table_b2["M1_L1"]),
            gate4=bool(sum(np.asarray(folds) < np.asarray(table_a["M1_L1_folds"])) >= 5 and early and late),
            gate5=True,
        )
    return result


def monotonic_audit(folds):
    return {f"F{i+1}": {s: folds[f"F{i+1}"]["fitted"][s]["monotonic"] for s in SITES}
            for i in range(7)}


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    started = time.perf_counter()
    frames, old_points = read_inputs()
    fold_models = {}
    cases = []
    old_exact = []
    for name, start_day in FOLD_STARTS.items():
        fold = fit_fold(start_day, frames)
        fold_models[name] = fold
        cases.append(predict_dates(fold, frames, range(start_day+7, start_day+32), name))
        print(name, "fit_seconds", round(fold["seconds"], 3), flush=True)
    case = pd.concat(cases, ignore_index=True)
    pivot, day = daily_scores(case)
    # F5 frozen long replay, including exactly all 89 days day+7..day+95.
    f5 = fold_models["F5"]
    b2_case = predict_dates(f5, frames, range(F5_START+7, F5_START+96), "B2_all89")
    b2_pivot, b2_day = daily_scores(b2_case)
    f5_points = point_predictions(f5, frames, range(F5_START+7, F5_START+32), "F5")
    b2_points = point_predictions(f5, frames, range(F5_START+7, F5_START+96), "B2_all89")
    b1_dates = list(range(F5_START+7, F5_START+96, 8))
    b1_started = time.perf_counter()
    b1_case = predict_dates(f5, frames, b1_dates, "B1")
    b1_seconds = time.perf_counter() - b1_started
    b1_pivot, b1_day = daily_scores(b1_case)

    models = list(dict.fromkeys(case.model.tolist()))
    candidate_names = [*CANDIDATES, "M1_L1", "M3_old"]
    table_a = {m: float(day[m].mean()) for m in candidate_names}
    table_a.update({f"{m}_folds": np.array([day.xs(f, level=0)[m].mean() for f in FOLD_NAMES])
                    for m in candidate_names})
    table_b1 = {m: float(b1_day[m].mean()) for m in candidate_names}
    table_b2 = {m: float(b2_day[m].mean()) for m in candidate_names}
    boot = block_bootstrap(day)
    summary_sites = {}
    for m in candidate_names:
        summary_sites[m] = {}
        for s in SITES:
            summary_sites[m][s] = float(pivot.xs(s, level=2)[m].mean())
    # B2 site means and common-75 drift comparison.
    common_dates = sorted(set(b2_day.index.get_level_values(1)) &
                          set(day[day.index.get_level_values(0).isin(("F5", "F6", "F7"))].
                              index.get_level_values(1)))
    frozen_common = b2_day[b2_day.index.get_level_values(1).isin(common_dates)]
    refit_common = day[day.index.get_level_values(0).isin(("F5", "F6", "F7")) &
                       day.index.get_level_values(1).isin(common_dates)]
    drift = {}
    for m in candidate_names:
        f5_dates = set(day.xs("F5", level=0).index.get_level_values(0)) & set(common_dates)
        f5_rows = frozen_common[frozen_common.index.get_level_values(1).isin(f5_dates)]
        ref5 = refit_common[refit_common.index.get_level_values(0) == "F5"]
        if len(f5_dates) != 25:
            raise AssertionError("F5 common-day set must contain 25 days")
        np.testing.assert_allclose(f5_rows[m].to_numpy(), ref5[m].to_numpy(), atol=1e-12, rtol=0)
        late_dates = set(common_dates) - f5_dates
        drift[m] = dict(f5_common25_frozen=float(f5_rows[m].mean()),
                        f5_common25_refit=float(ref5[m].mean()),
                        f6_f7_common50_frozen=float(frozen_common[frozen_common.index.get_level_values(1).isin(late_dates)][m].mean()),
                        f6_f7_common50_refit=float(refit_common[refit_common.index.get_level_values(1).isin(late_dates)][m].mean()),
                        f6_f7_frozen_minus_refit_pp=float(
                            frozen_common[frozen_common.index.get_level_values(1).isin(late_dates)][m].mean() -
                            refit_common[refit_common.index.get_level_values(1).isin(late_dates)][m].mean()))

    # Gate 5: every station in both A and B2 is no worse than +0.05 pp.
    station_guard = {}
    for m in CANDIDATES:
        vals_a = {s: summary_sites[m][s]-summary_sites["M1_L1"][s] for s in SITES}
        b2s = b2_pivot.groupby(level=2).mean()
        vals_b = {s: float(b2s.loc[s, m]-b2s.loc[s, "M1_L1"]) for s in SITES}
        station_guard[m] = dict(table_a_delta_pp=vals_a, b2_delta_pp=vals_b,
                                passed=all(v <= .05 for v in [*vals_a.values(), *vals_b.values()]))
    for m in CANDIDATES:
        # Keep the table object full precision, including station guard.
        pass

    for m in CANDIDATES:
        # Populate gate5 after guard calculation.
        pass
    gate = gates(table_a, table_b1, table_b2, boot)
    for m in CANDIDATES:
        gate[m]["gate5"] = station_guard[m]["passed"]
        gate[m]["all_five"] = all(gate[m][f"gate{i}"] for i in range(1, 6))
    eligible = [m for m in CANDIDATES if gate[m]["all_five"]]
    if eligible:
        best_dense = min(table_a[m] for m in eligible)
        ties = [m for m in eligible if table_a[m]-best_dense < .005]
        ties.sort(key=lambda m: (table_b1[m], PRIORITY[m]))
        winner = ties[0]
    else:
        best_dense, ties, winner = None, [], "M1_L1"

    # D-model table and six explicitly allowed pairwise labels.
    diag_names = [m for m in DIAGNOSTICS if m in case.model.unique()]
    diag = {m: float(day[m].mean()) for m in diag_names}
    diag.update({f"{m}_folds": [float(day.xs(f, level=0)[m].mean()) for f in FOLD_NAMES]
                 for m in diag_names})
    attribution = {
        "C1_minus_D1_Lin_NoPhys": "物理残差基线与特征组合净效应",
        "C1_minus_D2_Lin_NoSpline": "分强度样条净效应",
        "C2_minus_C1": "H_markov 净效应",
        "C3_minus_C2": "给定 H_markov 后 H_err7 净效应（线性）",
        "D5_minus_C5": "给定 H_markov 后 H_err7 净效应（树）",
        "C5_minus_C2": "学习器替换净效应（L1 HGBDT vs L1 线性）",
        "C4_minus_C2": "两阶段解耦净效应",
        "D3_minus_C4": "跨站池化诊断净效应（两阶段）",
        "D4_minus_C5": "跨站池化诊断净效应（物理树）",
    }

    case.to_csv(OUT/"v3_table_A_case.csv", index=False)
    day.reset_index().to_csv(OUT/"v3_table_A_daily.csv", index=False)
    b1_case.to_csv(OUT/"v3_table_B1_case.csv", index=False)
    b1_day.reset_index().to_csv(OUT/"v3_table_B1_daily.csv", index=False)
    b2_case.to_csv(OUT/"v3_table_B2_all89_case.csv", index=False)
    b2_day.reset_index().to_csv(OUT/"v3_table_B2_all89_daily.csv", index=False)
    pd.DataFrame([dict(model=m, **gate[m]) for m in CANDIDATES]).to_csv(OUT/"v3_gate_table.csv", index=False)
    pd.DataFrame([dict(model=m, cv_dense=table_a[m], b1=table_b1[m], b2=table_b2[m],
                       table_a_sites=summary_sites[m], station_guard=station_guard[m])
                  for m in CANDIDATES]).to_json(OUT/"v3_candidate_table.json", orient="records",
                                                indent=2, force_ascii=False)

    # Exact old point audit: all old output rows are matched to the corresponding
    # fold/date/site prediction. This never reads the public December table.
    exact = exact_old_audit(fold_models, frames, old_points)
    monotonic = monotonic_audit(fold_models)
    envelope = envelope_audit(fold_models, frames)
    f5_point = f5_common_point_audit(f5_points, b2_points)
    new_models = tuple(dict.fromkeys([*CANDIDATES, *DIAGNOSTICS]))
    night_zero_audit = {}
    for label, points in (("table_A_175d", None), ("table_B2_all89_89d", b2_points)):
        if label == "table_A_175d":
            point_parts = []
            for name, fold in fold_models.items():
                point_parts.append(point_predictions(
                    fold, frames, range(fold["start"]+7, fold["start"]+32), name))
            points = pd.concat(point_parts, ignore_index=True)
        result = {}
        for model in new_models:
            subset = points[points.model == model]
            if subset.empty:
                continue
            slot_mask = subset.nwp_ghi.to_numpy() <= 0
            values = subset.loc[slot_mask, "prediction_MW"].to_numpy()
            max_abs = float(np.max(np.abs(values))) if len(values) else 0.0
            if max_abs != 0.0:
                raise AssertionError(
                    f"{label} {model}: night prediction is not exactly zero: {max_abs}")
            result[model] = dict(night_slots=int(len(values)),
                                 max_abs_MW=max_abs, passed=True)
        night_zero_audit[label] = result
    night_zero_audit["all_passed"] = True
    pairwise = {}
    pair_specs = {
        "C1_minus_D1_Lin_NoPhys": ("C1", "D1_Lin_NoPhys"),
        "C1_minus_D2_Lin_NoSpline": ("C1", "D2_Lin_NoSpline"),
        "C2_minus_C1": ("C2", "C1"),
        "C3_minus_C2": ("C3", "C2"),
        "D5_minus_C5": ("D5_PhysHGB_MarkovErr", "C5"),
        "C5_minus_C2": ("C5", "C2"),
        "C4_minus_C2": ("C4", "C2"),
        "D3_minus_C4": ("D3_TwoStage_Pooled", "C4"),
        "D4_minus_C5": ("D4_PhysHGB_Pooled", "C5"),
    }
    for label, (left, right) in pair_specs.items():
        pairwise[label] = dict(mean_pp=float(day[left].mean()-day[right].mean()),
                               fold_pp=[float(day.xs(f, level=0)[left].mean() -
                                              day.xs(f, level=0)[right].mean())
                                        for f in FOLD_NAMES])
    all_summary = dict(
        scope=dict(first=str(GRID[0]), last=str(GRID[-1]), no_december_rows_opened=True,
                   byte_ranges=SLICES, points=POINT_HASHES, seed=SEED,
                   python=sys.version.split()[0], platform=platform.platform(),
                   versions=dict(numpy=np.__version__, pandas=pd.__version__),
                   command="q3_boost/v3_experiment.py", seconds=time.perf_counter()-started,
                   f5_fit_seconds=float(f5["seconds"]),
                   f5_single_model_fit_seconds={
                       model: float(sum(
                           f5["fitted"][site]["model_fit_seconds"][model]
                           for site in SITES))
                       for model in CANDIDATES},
                   f5_single_model_fit_seconds_by_site={
                       site: f5["fitted"][site]["model_fit_seconds"] for site in SITES},
                   f5_b1_predict_seconds=float(b1_seconds)),
        fixed=dict(candidates=CANDIDATES, diagnostics=DIAGNOSTICS, B= B,
                   folds={f: dict(train_end=str(GRID[s*DAY-1]), dense_days=[s+7, s+31])
                          for f, s in FOLD_STARTS.items()},
                   model_specs=dict(P_phys="g,g*(T-25),g^2,g*sin(clock),g*cos(clock); alpha=1",
                                    envelope="u=max(0,cosz), G=a*u^b, b in [0.8,1.5]",
                                    knots_g=[.20,.45,.70], knots_k=[.40,.75],
                                    l1="QuantileRegressor(q=.5,alpha=1e-4)", tree="HGBDT L1 fixed")),
        table_A=dict(scores=table_a, sites=summary_sites, bootstrap=boot, gates=gate),
        table_B=dict(B1_12d=table_b1, B2_all89=table_b2, drift_common75=drift),
        diagnostics=dict(scores=diag, attribution_labels=attribution, monotonic=monotonic,
                         envelope_audit=envelope, pairwise=pairwise,
                         f5_common_point_audit=f5_point,
                         night_zero_audit=night_zero_audit),
        exact_old=exact,
        decision=dict(eligible=eligible, approximate_tie_set=ties, winner=winner,
                      locked_to_old=(winner == "M1_L1"),
                      reason="no candidate passed all five gates" if not eligible else "candidate passed all five gates"))
    (OUT/"v3_summary.json").write_text(json.dumps(jsonable(all_summary), indent=2,
                                                  ensure_ascii=False, allow_nan=False)+"\n",
                                       encoding="utf-8")
    decision = dict(winner=winner, eligible=eligible, gates=gate, table_A=table_a,
                    table_B1=table_b1, table_B2_all89=table_b2,
                    station_guard=station_guard, exact_old=exact,
                    diagnostics=dict(scores=diag, attribution_labels=attribution,
                                     monotonic=monotonic, envelope_audit=envelope,
                                     pairwise=pairwise, f5_common_point_audit=f5_point,
                                     night_zero_audit=night_zero_audit),
                    drift_common75=drift,
                    no_december_rows_opened=True,
                    lock_reason=all_summary["decision"]["reason"])
    (OUT/"v3_decision.json").write_text(json.dumps(jsonable(decision), indent=2,
                                                   ensure_ascii=False, allow_nan=False)+"\n",
                                        encoding="utf-8")
    print("winner", winner, "eligible", eligible, "seconds", all_summary["scope"]["seconds"], flush=True)


if __name__ == "__main__":
    main()
