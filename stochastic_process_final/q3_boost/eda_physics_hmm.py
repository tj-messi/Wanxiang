"""Read-only Q3 diagnostics. Run with the original .cpu Python; no public data."""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import signal, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "q3_experiments"
sys.path.insert(0, str(OLD))
import candidates as c

SLICES = {
    "A": (65, 1951559, "d1aadae82d06dbb18c3b398b577260fbff4829b8a5684d19055fae766fcec008"),
    "B": (2132604, 4113201, "e6c3dc530c08a63d5a606785778f905b5067318922b475272ed7305b5a1ef549"),
    "C": (4297690, 6279924, "9a16e90ceb876e83e5644b45dd8106202c3a8ee52b87ea55853a47e0f757b941"),
}
POINTS = {
    "dev": (1018055, "522d407574b030a12493a2a62c573c35bc5746f742b94b70f06d4f66bccbc994"),
    "replay": (556439, "2b4244b85d595c74243aadea630002fd462d6bab10e7f950f1fced97d324898c"),
}
GRID = pd.date_range("2025-01-01", "2025-11-29 23:45", freq="15min")
FOLDS = {f"dev{i+1}": (109 + 32*i, 32) for i in range(4)}
FOLDS["replay"] = (237, 96)
H = ["power_lag1", "power_mean7", "power_sd7", "ghi_lag1", "ghi_day_lag1",
     "eff7", "err_slot_mean7", "err_slot_sd7", "err_week_mean", "err_week_sd"]
GROUPS = {"both_ghi_lags": [3, 4], "yesterday_power_and_ghi": [0, 3, 4],
          "slot_mean_and_week_sd": [6, 9], "all_error_history": [6, 7, 8, 9]}
SEED = 42


def checked(f, a, b, sha):
    f.seek(a)
    buf = f.read(b-a)
    if hashlib.sha256(buf).hexdigest() != sha:
        raise ValueError("Unexpected input layout. Supply a validated time-restricted export.")
    return buf


def inputs():
    path = ROOT / "Wanxiang_PV_Student" / "train.csv"
    if path.stat().st_size != 6464878:
        raise ValueError("Byte ranges apply only to the original student pack.")
    frames = {}
    # Half-open whitelist, unbuffered: even the CSV parser sees only allowed bytes.
    with path.open("rb", buffering=0) as f:
        header = f.read(65)
        for (site, spec), cap in zip(SLICES.items(), (8, 15, 25)):
            d = pd.read_csv(io.BytesIO(header + checked(f, *spec)), parse_dates=["time"])
            assert pd.DatetimeIndex(d.time).equals(GRID) and not d.isna().any().any()
            assert d.site.eq(site).all() and d.capacity_mw.eq(cap).all()
            frames[site] = d
    points = {}
    for stage, (size, sha) in POINTS.items():
        p = OLD / "results" / f"{stage}_points.csv"
        assert p.stat().st_size == size
        with p.open("rb", buffering=0) as f:
            z = pd.read_csv(io.BytesIO(checked(f, 0, size, sha)), parse_dates=["time"])
        assert z.time.isin(GRID).all() and not z.duplicated(["site", "time"]).any()
        assert len(z) == (16 if stage == "dev" else 12)*96*3
        for site, d in frames.items():
            for fold, (start, n) in FOLDS.items():
                if not fold.startswith(stage):
                    continue
                sub = z[(z.site == site) & (z.fold == fold)].sort_values("time")
                idx = np.arange(start+7, start+n, 8)[:, None]*96 + np.arange(96)
                pd.testing.assert_frame_equal(sub[d.columns].reset_index(drop=True),
                                              d.iloc[idx.ravel()].reset_index(drop=True),
                                              check_exact=False, atol=1e-10, rtol=0)
        points[stage] = z
    return frames, points


def tree_test(d, stage_points, fold, start, length):
    """Exact v2 replication, then leave one feature out with identical tree settings."""
    cap = d.capacity_mw.iloc[0]
    idx = np.arange(start+7, start+length, 8)
    points = stage_points[(stage_points.fold == fold) & (stage_points.site == d.site.iloc[0])]
    points = points.sort_values("time")
    train = d.iloc[:start*96]
    forecast = train.iloc[672:][c.FORECAST]
    x = dict(c.design(forecast, train.iloc[:-96], ["M3"], {}))["M3"]
    live = x[:, 0] > 0
    y = (train.power_mw.to_numpy()[672:]/cap - x[:, 0])[live]
    f = points[c.FORECAST].reset_index(drop=True)
    hist = pd.concat([d.iloc[(i-7)*96:i*96] for i in idx])
    h = c.lag_features(hist)[::7]
    test = np.concatenate([c.forecast_features(f)[1], h], axis=2).reshape(len(points), -1)
    truth = points.power_mw.to_numpy()/cap

    def fit(drop):
        keep = np.ones(x.shape[1], bool)
        for j in drop:
            keep[18+j] = False
        head = HistGradientBoostingRegressor(**c.TREE).fit(x[live][:, keep], y)
        pred = np.clip(head.predict(test[:, keep]) + test[:, 0], 0, 1)
        pred[test[:, 0] <= 0] = 0
        return pred, head

    def score(pred):
        return np.abs(pred-truth).reshape(-1, 96).mean(1)*100

    full, head = fit([])
    base, _ = fit(range(10))
    for model, pred in [("M2", base), ("M3", full)]:
        np.testing.assert_allclose(pred*cap, points[model], atol=1e-9, rtol=0)
    delta = score(full) - score(base)
    shifts, drops = {}, {}
    for j, name in enumerate(H):
        # Move whole days within a site/fold; preserve clock alignment and all F.
        alt = np.tile(test, (len(idx)-1, 1))
        alt[:, 18+j] = np.concatenate([np.roll(h[:, :, j], k, axis=0).ravel()
                                       for k in range(1, len(idx))])
        p = np.clip(head.predict(alt)+alt[:, 0], 0, 1)
        p[alt[:, 0] <= 0] = 0
        shifts[name] = (np.abs(p.reshape(-1, len(test))-truth).mean()*100 - score(full).mean())
        if fold == "replay":
            loss = score(fit([j])[0]) - score(full)
            drops[name] = loss.tolist()
    if fold == "replay":
        for name, cols in GROUPS.items():
            drops[name] = (score(fit(cols)[0]) - score(full)).tolist()
    return dict(M3_minus_M2_pp=delta.tolist(), rotation_pp=shifts, remove_refit_pp=drops)


def attribution(frames, points):
    detail, stages = {}, {}
    for stage, z in points.items():
        rows = []
        for fold, (start, length) in FOLDS.items():
            if not fold.startswith(stage):
                continue
            detail[fold] = {}
            for site, d in frames.items():
                row = tree_test(d, z, fold, start, length)
                rows.append(row)
                detail[fold][site] = row
                print(fold, site, "replicated", flush=True)
        paired = np.array([r["M3_minus_M2_pp"] for r in rows]).reshape(-1, 3, len(rows[0]["M3_minus_M2_pp"])).mean(1).ravel()
        result = dict(delta_pp=paired.mean(), wins=int((paired < 0).sum()), days=len(paired),
                      rotation_pp={h: np.mean([r["rotation_pp"][h] for r in rows]) for h in H})
        if stage == "replay":
            result["remove_refit"] = {}
            for name in [*H, *GROUPS]:
                loss = np.array([r["remove_refit_pp"][name] for r in rows])
                result["remove_refit"][name] = dict(delta_pp=loss.mean(), ABC_pp=loss.mean(1).tolist(),
                                                     days_worse=int((loss.mean(0) > 0).sum()))
        stages[stage] = result
    return dict(stages=stages, by_fold_site=detail)


def bins(x):
    return pd.cut(x, [-np.inf, 0, 50, 200, 400, 600, 800, 1000, np.inf],
                  labels=["<=0", "0-50", "50-200", "200-400", "400-600", "600-800", "800-1000", ">1000"])


def clock(d):
    return pd.cut(d.time.dt.hour, [0, 6, 9, 12, 15, 18, 24], right=False,
                  labels=["00-06", "06-09", "09-12", "12-15", "15-18", "18-24"])


def group(d, by, fn):
    return {str(k): fn(g) for k, g in d.groupby(by, observed=True)}


def profile(x):
    x = np.asarray(x)
    if not len(x):
        return None
    return [len(x), x.mean(), np.median(x), stats.skew(x) if x.std() > 1e-9 else None,
            *np.quantile(x, [.1, .9])]


def biases(d):
    ratio = (d.lmd_ghi/d.nwp_ghi.where(d.nwp_ghi > 50)).dropna()
    return dict(ghi=profile(d.lmd_ghi-d.nwp_ghi), temp=profile(d.lmd_temp-d.nwp_temp),
                ratio=profile(ratio))


def scale(d):
    d = d[d.nwp_ghi > 50]
    fit = stats.linregress(d.nwp_ghi, d.lmd_ghi)
    ratio = d.lmd_ghi/d.nwp_ghi
    modes = {}
    if len(d) >= 200 and ratio.std() > 0:
        grid = np.linspace(-1, 4, 501)
        for bw in (.10, .16):
            density = stats.gaussian_kde(ratio, bw_method=bw/ratio.std())(grid)
            peaks = signal.find_peaks(density, prominence=.10*density.max(), distance=25)[0]
            modes[str(bw)] = grid[peaks].tolist()
    return dict(n=len(d), observed_on_forecast_slope=fit.slope, intercept=fit.intercept,
                sd_forecast_over_observed=d.nwp_ghi.std()/d.lmd_ghi.std(), ratio_modes=modes)


def response(d):
    p = d.power_mw/d.capacity_mw
    return [len(d), d.lmd_ghi.mean(), d.lmd_temp.mean(), d.nwp_ghi.mean(),
            p.mean(), p.median(), p.eq(0).mean(), d.power_mw.sum()*1000/(d.capacity_mw*d.lmd_ghi).sum()
            if d.lmd_ghi.sum() > 0 else None]


def physics(d):
    p = d.power_mw/d.capacity_mw
    zeros = {}
    for name in ["nwp_ghi", "lmd_ghi"]:
        z = d[d[name] == 0]
        nonzero = z[z.power_mw > 0]
        zeros[name] = dict(n=len(z), positive=len(nonzero), fraction=len(nonzero)/len(z),
                           max_MW=z.power_mw.max(),
                           example=nonzero.nlargest(1, "power_mw")[["time", "power_mw"]].astype(str).to_dict("records"))
    week = group(d, (d.time.dt.dayofyear-1)//7+1, lambda z: response(z)[-1])
    month = group(d, d.time.dt.month, lambda z: response(z)[-1])
    w = np.array(list(week.values())[:47])
    rho = stats.spearmanr(np.arange(len(w)), w).statistic
    g = d.lmd_ghi.to_numpy()/1000
    t = d.lmd_temp.to_numpy()-25
    # Estimate the slope of conversion with temperature, controlling irradiance and cyclic time.
    a = 2*np.pi*(d.time.dt.hour + d.time.dt.minute/60)/24
    b = 2*np.pi*(d.time.dt.dayofyear-1)/365.25
    x = np.column_stack([g, g*t, g**2, g**3, g*np.sin(a), g*np.cos(a), g*np.sin(b), g*np.cos(b)])
    temp = np.linalg.lstsq(x, p, rcond=None)[0][1]
    tb = pd.cut(d.lmd_temp, [-np.inf, 0, 10, 20, 30, np.inf])
    pos = d[d.nwp_ghi > 50]
    return dict(zero=zeros, at_or_above_cap=int((p >= 1).sum()), near_cap=int((p >= .99).sum()),
                max_p=p.max(), min_live_ghi=d.loc[p > 0, "lmd_ghi"].min(),
                monthly_eff=month, weekly_eff=week, weekly_spearman=rho,
                weekly_increases=int((np.diff(w) > 0).sum()), temp_coef=temp,
                response=dict(measured=group(d, bins(d.lmd_ghi), response),
                              forecast=group(d, bins(d.nwp_ghi), response),
                              temperature=group(d, tb, response),
                              measured_by_temperature=group(d, [bins(d.lmd_ghi), tb], response)),
                nwp=dict(month=group(d, d.time.dt.month, biases), time=group(d, clock(d), biases),
                         level=group(d, bins(d.nwp_ghi), biases), all_points=biases(d),
                         daylight=biases(pos), scale=scale(d), by_level=group(pos, bins(pos.nwp_ghi), scale)))


def oracle(frames):
    """Post-hoc metered-weather diagnostic, never a deployable forecast."""
    arrays, scores = {}, {s: {} for s in frames}
    for site, d in frames.items():
        g = d.lmd_ghi.to_numpy()/1000
        t = d.lmd_temp.to_numpy()-25
        a = 2*np.pi*np.arange(len(g))/96
        b = 2*np.pi*(d.time.dt.dayofyear-1)/365.25
        x = np.column_stack([g, g*t, g*g, np.sin(a), np.cos(a), np.sin(b), np.cos(b), t])
        arrays[site] = (x, (d.power_mw/d.capacity_mw).to_numpy())
    for fold, (start, length) in FOLDS.items():
        n = start*96
        test = slice(n, n+length*96)
        xp, yp = [np.concatenate([a[j][:n] for a in arrays.values()]) for j in range(2)]

        def fit(x, y):
            return HistGradientBoostingRegressor(**c.TREE).fit(x, y-x[:, 0])

        def predict(model, x):
            return (model.predict(x)+x[:, 0]).clip(0, 1)

        pooled = fit(xp, yp)
        for site, (x, y) in arrays.items():
            site_model = fit(x[:n], y[:n])
            raw = predict(pooled, x[test])
            fit_raw = predict(pooled, x[:n])
            slope = fit_raw @ y[:n] / (fit_raw @ fit_raw)
            estimates = dict(shared=raw, calibrated=(slope*raw).clip(0, 1),
                             separate=predict(site_model, x[test]))
            for j, key in enumerate(["ghi", "ghi_T", "ghi_T_quadratic"], 1):
                beta = np.linalg.lstsq(x[:n, :j], y[:n], rcond=None)[0]
                estimates[key] = (x[test, :j] @ beta).clip(0, 1)
            scores[site][fold] = {key: np.abs(v-y[test]).mean()*100 for key, v in estimates.items()}
    for site, table in scores.items():
        table["all_224_days"] = {k: np.average([v[k] for v in table.values()], weights=[32]*4+[96])
                                 for k in table["dev1"]}
    return scores


def daily(d):
    g, t, o, p = [np.array(x).reshape(-1, 96) for x in
                  (d.nwp_ghi, d.nwp_temp, d.lmd_ghi, d.power_mw/d.capacity_mw)]
    obs, nwp = o.sum(1), g.sum(1)
    assert np.all(obs > 0) and np.all(nwp > 0)
    envelope = pd.Series(obs).shift().rolling(30, min_periods=14).quantile(.95)
    y = pd.DataFrame(dict(k=obs/envelope, nwp=nwp, ghi_error=obs-nwp, ratio=obs/nwp,
                          ramp=np.diff(o, axis=1).std(1), eff=1000*p.sum(1)/obs,
                          ghi=obs, power=p.mean(1)*100))
    acf = {name: [z.autocorr(lag=j) for j in range(1, 8)] for name, z in y.items()}
    h = y[["k", "ghi", "power", "ramp", "ghi_error", "ratio"]].shift().add_suffix("_lag1")
    h["eff7"] = np.r_[np.full(7, np.nan), c.lag_features(d.iloc[:-96])[:, 0, 5]]
    h["power7"] = y.power.shift().rolling(7).mean()
    h["err7"] = y.ghi_error.shift().rolling(7).mean()
    h["sd7"] = y.ghi_error.shift().rolling(7).std()
    a = 2*np.pi*np.arange(len(g))/365.25
    # Residualize both targets and history with the same out-of-time forecast controls.
    x = np.column_stack([nwp, nwp**2, g.max(1), (g>0).sum(1), np.diff(g, axis=1).std(1),
                         t.mean(1), t.std(1), (g*t).sum(1), np.sin(a), np.cos(a),
                         g.reshape(-1, 6, 16).mean(2), t.reshape(-1, 6, 16).mean(2)])
    z = pd.concat([y.power, y.ghi/96, h], axis=1).iloc[15:]
    assert np.isfinite(z).all().all()
    residuals = []
    for start, length in FOLDS.values():
        model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
        model.fit(x[15:start], z.loc[:start-1])
        residuals.append(z.loc[start:start+length-1] - model.predict(x[start:start+length]))
    r = pd.concat(residuals)
    # Simultaneous partial correlation is descriptive only. Include fold fixed effects
    # to check for shared shifts of the two expanding-window residual series.
    controls = np.column_stack([x[109:], np.repeat(np.eye(5), [32, 32, 32, 32, 96], axis=0)])
    data = z.loc[109:].to_numpy()
    partial = data - controls @ np.linalg.lstsq(controls, data, rcond=None)[0]
    pc = pd.DataFrame(partial, columns=z.columns).corr()
    return dict(acf=acf, conditional={key: {col: dict(partial_r=pc.loc[col, key],
                                                   **association(r[col].to_numpy(), r[key].to_numpy()))
                                            for col in h} for key in ["power", "ghi"]})


def association(x, y):
    def corr(a, b):
        a = a - a.mean(axis=-1, keepdims=True)
        b = b - b.mean(axis=-1, keepdims=True)
        return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))

    rng = np.random.default_rng(SEED)
    # Moving blocks within each evaluation period, never treating slots as independent.
    idx = np.hstack([(rng.integers(lo, hi-6, size=(1000, (hi-lo+6)//7, 1))
                      + np.arange(7)).reshape(1000, -1)[:, :hi-lo] for lo, hi in [(0, 128), (128, 224)]])
    ci = np.quantile(corr(x[idx], y[idx]), [.025, .975])
    out = dict(r=corr(x, y), block95=ci.tolist())
    for label, part in [("all", slice(None)), ("dev", slice(128)), ("replay", slice(128, None))]:
        a, b = x[part], y[part]
        q1, q3 = np.quantile(a, [.25, .75])
        out[label] = dict(r=corr(a, b), median_top_minus_bottom=np.median(b[a >= q3])-np.median(b[a <= q1]))
    return out


def error_table(z):
    z = z.copy()
    for model in ("M1_L1", "M2", "M3"):
        z[model] = (z[model]-z.power_mw)/z.capacity_mw*100
    z["delta"] = z.M3.abs()-z.M2.abs()
    total = z.M1_L1.abs().sum()

    def metrics(sub):
        err = sub.M1_L1
        return dict(n=len(err), nMAE=err.abs().mean(), share_pct=err.abs().sum()/total*100,
                    bias=err.mean(), sd=err.std(ddof=0),
                    bias2_pct_mse=100*err.mean()**2/(err**2).mean() if err.abs().sum() else None,
                    M2=sub.M2.abs().mean(), M3=sub.M3.abs().mean(),
                    M3_minus_M2_contrib_pp=sub.delta.sum()/len(z))

    z["phase"] = np.select([z.nwp_ghi == 0, z.time.dt.hour < 9, z.time.dt.hour >= 15],
                           ["dark", "morning", "evening"], default="09-15")
    axes = dict(site=z.site, month=z.time.dt.month, clock=clock(z), phase=z.phase,
                level=bins(z.nwp_ghi), fold=z.fold, day=z.date)
    result = {k: group(z, v, metrics) for k, v in axes.items()}
    result["all"] = metrics(z)
    result["by_site"] = {s: {k: group(d, v.loc[d.index], metrics) for k, v in axes.items()
                             if k in ("month", "phase", "level")} for s, d in z.groupby("site")}
    return result


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 8)
    if isinstance(v, np.integer):
        return int(v)
    return v


def highlights(result):
    sites = result["sites"]
    replay = result["errors"]["replay"]
    daily_gain = np.array([v["M3"]-v["M2"] for v in replay["day"].values()])
    return dict(
        site_order=list(sites),
        metered_nMAE_pct={k: [x["all_224_days"][k] for x in result["oracle"].values()]
                          for k in ("ghi", "ghi_T", "ghi_T_quadratic", "separate", "shared", "calibrated")},
        zero_nwp_positive_over_total=[[x["zero"]["nwp_ghi"][k] for k in ("positive", "n")]
                                      for x in sites.values()],
        forecast_bias_Wm2={k: [x["nwp"]["level"][k]["ghi"][1] for x in sites.values()]
                           for k in ("50-200", "800-1000")},
        yesterday_ghi_vs_power=[x["conditional"]["power"]["ghi_lag1"] for x in sites.values()],
        M1_midday_absolute_error_share_pct={k: v["phase"]["09-15"]["share_pct"]
                                            for k, v in result["errors"].items()},
        M3_minus_M2_site_pp=[v["M3"]-v["M2"] for v in replay["site"].values()],
        M3_minus_M2_leave_one_date_out_range_pp=[
            fn((daily_gain.sum()-daily_gain)/(len(daily_gain)-1)) for fn in (min, max)],
        cautions=["Measured inputs diagnose conversion only; not available for target-day prediction.",
                  "Control for forecast shape before testing yesterday's level, not just yesterday's error.",
                  "Day rotation measures dependence; deletion allows substitutes. Do not sum effects.",
                  "Replay is exploratory for v3; no independent score claimed."])


def main():
    start = time.perf_counter()
    frames, points = inputs()
    result = dict(
        scope=dict(first=str(GRID[0]), last=str(GRID[-1]), rows_per_site=len(GRID),
                   allowed_bytes_half_open_sha256=SLICES, prior_points_bytes_sha256=POINTS,
                   folds_start_day_zero_based_and_length=FOLDS,
                   seed=SEED, python=sys.version.split()[0], numpy=np.__version__,
                   scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
                   command="q1_q2_pvod/.cpu/Scripts/python.exe -B -X utf8 q3_boost/eda_physics_hmm.py"),
        definitions=dict(
            scope="EDA only. Replay informs future design; it is no longer an unseen test for v3.",
            score="100*mean(abs(pred-actual)/capacity), all 96 slots. Differences in percentage points.",
            physics="g=measured GHI/1000; efficiency=sum(power/cap)/sum(g). Weeks start Jan 1; last partial week excluded from rank trend. temp_coef multiplies g*(T-25) with g,g^2,g^3 and g*clock/year harmonics.",
            response=["n", "mean_lmd_ghi", "mean_lmd_temp", "mean_nwp_ghi", "mean_power_fraction",
                      "median_power_fraction", "zero_power_fraction", "efficiency"],
            oracle="Expanding folds, all 224 evaluation days. Measured weather is retrospective only. OLS nested terms; tree fits fraction minus g using g, g*(T-25), g^2, clock/year harmonics, T. Shared calibration is a site-specific training-only multiplier.",
            profile=["n", "mean", "median", "skew", "p10", "p90"],
            nwp="Observed minus forecast. GHI in W/m2, temp in C. Ratio, scale and daylight restricted to forecast GHI >50. Bins (lo,hi], clock [lo,hi). Ratio KDE peaks: absolute bandwidth 0.10/0.16, prominence >=10% max, separation >=0.25; exploratory, not a state test.",
            acf="Pearson lags 1..7, daily sums except ramp=population sd of 95 GHI differences, eff and ratio=ratios of sums. k=observed daily GHI / previous 30 days' p95 (min 14), a proxy, not a physical clear-sky model.",
            conditional="224 days. Daily mean power in capacity pp, GHI in W/m2. Both target and H residualized by expanding standardized Ridge(2) on forecast GHI/temp levels, shape, 4h means and year harmonics. eff7 uses measured GHI>50. Median top minus bottom residual H quartiles. partial_r: descriptive joint linear projection including fold indicators. block95: 1000 moving 7-day re-samples of fixed OOF residual pairs within dev/replay, pointwise only; not adjusted for multiple comparisons.",
            errors="Original target days only: 16 dev, 12 replay. Bias=prediction minus observation. Dark=forecast GHI zero, morning/evening before 09/after or at 15 among others. Shares and delta contributions reference entire stage. Bias squared fraction refers to MSE only.",
            attribution="M2/M3 matched within 1e-9 MW on every old point. Rotation=all nonzero circular day shifts per feature/site/fold. Remove-refit=drop one H column or named group and refit replay tree. Positive pp means worse without intact feature; correlated predictors, non-additive. Ordered by evaluation date per fold.",
            groups={key: [H[j] for j in cols] for key, cols in GROUPS.items()}),
        sites={s: dict(**physics(d), **daily(d)) for s, d in frames.items()},
        oracle=oracle(frames), errors={stage: error_table(z) for stage, z in points.items()},
        attribution=attribution(frames, points))
    for stage, row in result["attribution"]["stages"].items():
        np.testing.assert_allclose(row["delta_pp"], result["errors"][stage]["all"]["M3_minus_M2_contrib_pp"],
                                   atol=1e-9, rtol=0)
    result["scope"]["seconds"] = time.perf_counter()-start
    text = json.dumps(clean(dict(highlights=highlights(result), **result)), indent=2,
                      allow_nan=False, ensure_ascii=False)
    (HERE / "eda_summary.json").write_text(text+"\n", encoding="utf-8")
    print(result["scope"]["seconds"], "seconds", result["attribution"]["stages"])


if __name__ == "__main__":
    main()
