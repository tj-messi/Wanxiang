"""Independent v4.1 P3 submission.

P3 is the fixed equal-weight blend of:
G0: a causal three-state HMM posterior-median physical mapping,
T0: a pooled physical residual HGB regressor, and
L0: a pooled Smooth-L1 IRLS residual regressor.

The module has no filesystem access and exposes only fit(train) and
predict(model, history, forecast).
"""
from __future__ import annotations

import math
import os
import time
import warnings

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore", category=UserWarning,
                        message="X does not have valid feature names")

DAY = 96
SITES = ("A", "B", "C")
CAPS = {"A": 8.0, "B": 15.0, "C": 25.0}
SEED = 42
HMM_K = 3
HMM_REG = 1e-3
HMM_ITERS = 30


def _cosz(phi, offset, doy, slot):
    lat = np.deg2rad(phi)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi *
                                      (np.asarray(doy) - 81) / 365.25)
    solar_hour = np.asarray(slot) / 4.0 + offset
    hour_angle = np.deg2rad(15.0 * (solar_hour - 12.0))
    return (np.sin(lat) * np.sin(decl) +
            np.cos(lat) * np.cos(decl) * np.cos(hour_angle))


def _fit_astro(frame):
    days = frame.assign(
        day=frame.time.dt.date,
        slot=frame.time.dt.hour * 4 + frame.time.dt.minute // 15)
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
        return np.r_[_cosz(phi, offset, doy, first),
                     _cosz(phi, offset, doy, last)]

    edge_fit = least_squares(
        residual, x0=[22.0, 0.0], bounds=([1.0, -3.0], [60.0, 3.0]))
    phi, offset = edge_fit.x
    live = frame.nwp_ghi.to_numpy(float) > 0
    slots = frame.time.dt.hour.to_numpy() * 4 + frame.time.dt.minute.to_numpy() // 15
    doy_rows = frame.time.dt.dayofyear.to_numpy()
    u = np.maximum(_cosz(phi, offset, doy_rows, slots), 0.0)
    y = frame.lmd_ghi.to_numpy(float)
    use = live & (y > 0) & (u > 0)

    def pinball(theta):
        a, b = theta
        pred = a * u[use] ** b
        r = y[use] - pred
        return np.where(r >= 0, 0.95 * r, -0.05 * r).sum()

    ab = minimize(pinball, [1000.0, 1.0],
                  bounds=[(1.0, 2000.0), (0.8, 1.5)],
                  method="Nelder-Mead",
                  options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-4})
    a, b = ab.x
    return dict(phi=float(phi), offset=float(offset), a=float(a), b=float(b))


def _astro_grid(params, times):
    accessor = times.dt if isinstance(times, pd.Series) else times
    slots = accessor.hour.to_numpy() * 4 + accessor.minute.to_numpy() // 15
    doy = accessor.dayofyear.to_numpy()
    u = np.maximum(_cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * u ** params["b"]


def _phys_x(ghi, temp, times):
    g = np.asarray(ghi, dtype=float) / 1000.0
    t = np.asarray(temp, dtype=float) - 25.0
    accessor = times.dt if isinstance(times, pd.Series) else times
    phase = 2 * np.pi * (
        accessor.hour.to_numpy() + accessor.minute.to_numpy() / 60.0) / 24.0
    return np.column_stack([g, g * t, g * g, g * np.sin(phase),
                            g * np.cos(phase)])


def _fit_phys(frame):
    x = _phys_x(frame.lmd_ghi, frame.lmd_temp, frame.time)
    y = (frame.power_mw / frame.capacity_mw).to_numpy(float)
    beta = Ridge(alpha=1.0, fit_intercept=False).fit(x, y).coef_.astype(float)
    temps = (-5, 5, 15, 25, 35)
    phase = 2 * np.pi * np.arange(DAY) / DAY
    rows = []
    for temp in temps:
        for g in (0.0, 1.1):
            rows.extend(np.column_stack([
                np.ones(DAY), np.full(DAY, temp - 25),
                np.full(DAY, 2 * g), np.sin(phase), np.cos(phase)
            ]).tolist())
    amat = np.asarray(rows).reshape(-1, 5)
    if (amat @ beta < -1e-10).any():
        target = x.T @ y
        gram = x.T @ x + np.eye(x.shape[1])

        def objective(v):
            return 0.5 * v @ gram @ v - target @ v

        def jac(v):
            return gram @ v - target

        feasible0 = np.array([
            max(beta[0], abs(beta[1]) * 60 + abs(beta[3]) +
                abs(beta[4]) + 0.01),
            0.0, max(beta[2], 0.0), 0.0, 0.0])
        res = minimize(objective, feasible0, jac=jac,
                       constraints={"type": "ineq", "fun": lambda v: amat @ v},
                       method="SLSQP",
                       options={"maxiter": 2000, "ftol": 1e-12})
        if res.success:
            beta = res.x
        if (amat @ beta < -1e-9).any():
            beta = np.array([max(float(beta[0]), 0.0), 0.0, 0.0, 0.0, 0.0])
    if not np.isfinite(beta).all():
        raise ValueError("non-finite physical fit")
    return beta


def _pphys(beta, ghi, temp, times):
    return np.clip(_phys_x(ghi, temp, times) @ beta, 0.0, 1.0)


def _forecast_features(forecast, astro, beta):
    g = forecast.nwp_ghi.to_numpy(float) / 1000.0
    temp = forecast.nwp_temp.to_numpy(float)
    clear = _astro_grid(astro, forecast.time)
    eff = np.maximum(clear, 100.0)
    k = np.divide(forecast.nwp_ghi.to_numpy(float), eff,
                  out=np.zeros(DAY), where=eff > 0)
    k[clear < 50.0] = 0.0
    k = np.clip(k, 0.0, 1.25)
    kday = float(forecast.nwp_ghi.sum() / max(clear.sum(), 1000.0))
    pad = np.pad(g, (2, 2), mode="edge")
    smooth = np.convolve(pad, np.ones(5) / 5, mode="valid")
    ramp = pad[3:-1] - pad[1:-3]
    rough = float(np.abs(np.diff(g)).mean())
    phase = 2 * np.pi * np.arange(DAY) / DAY
    base = [_pphys(beta, forecast.nwp_ghi, forecast.nwp_temp, forecast.time)]
    base.extend([g, smooth - g, ramp, np.full(DAY, rough),
                 np.sin(phase), np.cos(phase), np.full(DAY, kday),
                 eff / 1000.0 * np.full(DAY, kday), k])
    base.extend([np.maximum(0, g - v) for v in (0.20, 0.45, 0.70)])
    base.extend([np.maximum(0, k - v) for v in (0.40, 0.75)])
    return np.column_stack(base), dict(kday=kday, eff=eff)


def _history_features(history, astro, today_kday, today_eff):
    blocks = history.reset_index(drop=True)
    ghi = blocks.lmd_ghi.to_numpy(float).reshape(7, DAY)
    nwp = blocks.nwp_ghi.to_numpy(float).reshape(7, DAY)
    days = [blocks.time.iloc[i * DAY:(i + 1) * DAY] for i in range(7)]
    clear = np.stack([_astro_grid(astro, t) for t in days])
    kday = ghi.sum(1) / np.maximum(clear.sum(1), 1000.0)
    weights = 0.58 ** np.arange(6, -1, -1)
    ewm = float((weights * kday).sum() / weights.sum())
    delta = float(kday[-1] - today_kday)
    hmark = np.column_stack([
        np.full(DAY, kday[-1]), np.full(DAY, ewm),
        np.full(DAY, delta), today_eff / 1000.0 * delta])
    err = (ghi - nwp) / 1000.0
    err_slot = err.mean(0)
    day_err = err.sum(1)
    err_sd = float(day_err.std(ddof=0))
    herr = np.column_stack([
        np.broadcast_to(err_slot, (DAY,)), np.full(DAY, err_sd),
        np.full(DAY, err_sd * delta)])
    ramp = np.full(DAY, np.std(np.diff(ghi[-1]))) / 1000.0
    return hmark, herr, ramp


def _make_x(forecast, history, astro, beta):
    full, meta = _forecast_features(forecast, astro, beta)
    hmark, herr, ramp = _history_features(
        history, astro, meta["kday"], meta["eff"])
    return dict(full=np.column_stack([full, hmark]),
                mark=hmark, err=herr, ramp=ramp, meta=meta)


class _SmoothL1IRLS:
    def __init__(self, delta=1e-4, alpha=1e-4, steps=25):
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.steps = int(steps)

    def fit(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        self.mean_ = x.mean(0)
        self.scale_ = x.std(0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(z)), z])
        reg = np.eye(design.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
        for _ in range(self.steps):
            resid = design @ coef - y
            weights = 1.0 / np.sqrt(resid * resid + self.delta ** 2)
            lhs = design.T @ (weights[:, None] * design) + reg
            rhs = design.T @ (weights * y)
            coef = np.linalg.solve(lhs, rhs)
        self.coef_ = coef
        return self

    def predict(self, x):
        x = np.asarray(x, float)
        z = (x - self.mean_) / self.scale_
        return np.column_stack([np.ones(len(z)), z]) @ self.coef_


def _normalize(value):
    total = float(np.sum(value))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("HMM normalization failed")
    return value / total


def _log_emission(z, mu, cov):
    z = np.asarray(z, float)
    out = []
    for k in range(HMM_K):
        c = (cov[k] + cov[k].T) / 2.0
        sign, logdet = np.linalg.slogdet(c)
        if sign <= 0:
            raise ValueError("HMM covariance is not positive definite")
        d = z - mu[k]
        out.append(-0.5 * (4 * math.log(2 * math.pi) + logdet +
                           float(d @ np.linalg.solve(c, d))))
    return np.asarray(out)


def _forward_backward(seq, pi, trans, mu, cov):
    logs = np.vstack([_log_emission(z, mu, cov) for z in seq])
    alpha = np.zeros((len(seq), HMM_K))
    scales = np.zeros(len(seq))
    alpha[0] = pi * np.exp(logs[0] - np.max(logs[0]))
    scales[0] = alpha[0].sum()
    alpha[0] /= scales[0]
    for t in range(1, len(seq)):
        alpha[t] = (alpha[t - 1] @ trans) * np.exp(
            logs[t] - np.max(logs[t]))
        scales[t] = alpha[t].sum()
        alpha[t] /= scales[t]
    beta = np.ones_like(alpha)
    for t in range(len(seq) - 2, -1, -1):
        value = trans @ (np.exp(logs[t + 1] - np.max(logs[t + 1])) *
                         beta[t + 1])
        beta[t] = value / max(scales[t + 1], 1e-300)
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    xis = []
    for t in range(len(seq) - 1):
        xi = alpha[t][:, None] * trans
        xi *= (np.exp(logs[t + 1] - np.max(logs[t + 1])) *
               beta[t + 1])[None, :]
        xi /= max(xi.sum(), 1e-300)
        xis.append(xi)
    return gamma, xis


class _ThreeStateHMM:
    def __init__(self, sequences):
        self.sequences = [np.asarray(x, float) for x in sequences]
        self._fit()

    def _fit(self):
        all_x = np.vstack(self.sequences)
        if not np.isfinite(all_x).all():
            raise ValueError("HMM input contains non-finite values")
        q1, q2 = np.quantile(all_x[:, 0], [1 / 3, 2 / 3])
        labels_all = np.clip(np.digitize(all_x[:, 0], [q1, q2]), 0, 2)
        mu = np.vstack([
            all_x[labels_all == k].mean(0) if np.any(labels_all == k)
            else np.mean(all_x, 0) for k in range(HMM_K)])
        raw_cov = []
        for k in range(HMM_K):
            part = all_x[labels_all == k]
            c = np.cov(part, rowvar=False) if len(part) > 5 else np.cov(
                all_x, rowvar=False)
            c = np.atleast_2d(c).astype(float)
            if c.shape != (4, 4):
                c = np.eye(4)
            raw_cov.append(c)
        cov = np.asarray(raw_cov) + HMM_REG * np.eye(4)[None, :, :]
        trans = np.full((HMM_K, HMM_K), 0.1 / HMM_K)
        for seq in self.sequences:
            labels = np.clip(np.digitize(seq[:, 0], [q1, q2]), 0, 2)
            for a, b in zip(labels[:-1], labels[1:]):
                trans[a, b] += 1.0
        trans /= trans.sum(1, keepdims=True)
        pi = np.full(HMM_K, 1 / HMM_K)
        for _ in range(HMM_ITERS):
            gammas, xis_all = [], []
            for seq in self.sequences:
                gamma, xis = _forward_backward(seq, pi, trans, mu, cov)
                gammas.append(gamma)
                xis_all.append(xis)
            pi = np.mean([g[0] for g in gammas], axis=0)
            trans_num = np.full((HMM_K, HMM_K), 0.1)
            for xis in xis_all:
                trans_num += np.sum(xis, axis=0)
            trans = trans_num / trans_num.sum(1, keepdims=True)
            weights = np.vstack(gammas)
            mu = (weights.T @ all_x) / np.maximum(
                weights.sum(0)[:, None], 1e-12)
            raw_cov = []
            for k in range(HMM_K):
                d = all_x - mu[k]
                raw_cov.append((weights[:, k, None] * d).T @ d /
                               max(weights[:, k].sum(), 1e-12))
            cov = np.asarray(raw_cov) + HMM_REG * np.eye(4)[None, :, :]
        order = np.argsort(mu[:, 0])
        self.pi = pi[order]
        self.trans = trans[np.ix_(order, order)]
        self.mu = mu[order]
        self.cov = np.asarray([(c + c.T) / 2.0 for c in cov[order]])
        self.inv_cov = np.asarray([np.linalg.inv(c) for c in self.cov])
        self.logdet_cov = np.asarray([np.linalg.slogdet(c)[1]
                                      for c in self.cov])
        idx = [2, 3]
        self.cov_f = np.asarray([c[np.ix_(idx, idx)] for c in self.cov])
        self.inv_cov_f = np.asarray([np.linalg.inv(c) for c in self.cov_f])
        self.logdet_cov_f = np.asarray([np.linalg.slogdet(c)[1]
                                        for c in self.cov_f])

    def feature(self, history_z, forecast_z, beta, forecast, astro):
        if len(history_z) != 7:
            raise ValueError("history must contain exactly seven daily HMM rows")
        alpha = self.pi.copy()
        for z in history_z:
            logs = []
            for k in range(HMM_K):
                d = np.asarray(z) - self.mu[k]
                logs.append(-0.5 * (4 * math.log(2 * math.pi) +
                                    self.logdet_cov[k] +
                                    float(d @ self.inv_cov[k] @ d)))
            alpha = _normalize((alpha @ self.trans) *
                               np.exp(logs - np.max(logs)))
        prior = _normalize(alpha @ self.trans)
        f = np.asarray([forecast_z[2], forecast_z[3]], float)
        likes = []
        for k in range(HMM_K):
            d = f - self.mu[k][[2, 3]]
            likes.append(-0.5 * (2 * math.log(2 * math.pi) +
                                 self.logdet_cov_f[k] +
                                 float(d @ self.inv_cov_f[k] @ d)))
        weights = _normalize(prior * np.exp(likes - np.max(likes)))
        means, variances = [], []
        for k in range(HMM_K):
            syf = self.cov[k][np.ix_([0], [2, 3])]
            cm = self.mu[k][0] + (syf @ self.inv_cov_f[k] @
                                  (f - self.mu[k][[2, 3]])).item()
            cv = self.cov[k][0, 0] - (
                syf @ self.inv_cov_f[k] @ syf.T).item()
            means.append(cm)
            variances.append(max(cv, 1e-12))
        lo, hi = -0.5, 2.0
        for _ in range(70):
            mid = (lo + hi) / 2
            cdf = sum(weights[k] * 0.5 * (1 + math.erf(
                (mid - means[k]) / math.sqrt(2 * variances[k])))
                       for k in range(HMM_K))
            if cdf < 0.5:
                lo = mid
            else:
                hi = mid
        kmed = (lo + hi) / 2
        k_nwp = float(forecast_z[2])
        clear = _astro_grid(astro, forecast.time)
        scaled = np.clip(
            forecast.nwp_ghi.to_numpy(float) *
            np.clip(kmed / max(k_nwp, 0.15), 0.35, 2.2),
            0.0, 1.25 * np.maximum(clear, 100.0))
        p_bayes = _pphys(beta, scaled, forecast.nwp_temp, forecast.time)
        p_nwp = _pphys(beta, forecast.nwp_ghi, forecast.nwp_temp,
                       forecast.time)
        h = np.column_stack([
            np.full(DAY, weights[0]), np.full(DAY, weights[1]),
            np.full(DAY, weights[2]), np.full(DAY, kmed),
            np.full(DAY, kmed - k_nwp),
            np.maximum(clear, 100.0) / 1000.0 * (kmed - k_nwp),
            p_bayes - p_nwp])
        h[forecast.nwp_ghi.to_numpy(float) <= 0, -1] = 0.0
        return h


def _daily_z(frame, astro):
    rows = []
    for start in range(0, len(frame), DAY):
        cur = frame.iloc[start:start + DAY]
        if len(cur) != DAY:
            raise ValueError("training frame must contain complete days")
        ghi = cur.lmd_ghi.to_numpy(float)
        nwp = cur.nwp_ghi.to_numpy(float)
        clear = _astro_grid(astro, cur.time)
        denom = max(float(clear.mean()), 100.0)
        rows.append([
            ghi.sum() / max(float(clear.sum()), 1000.0),
            np.std(np.diff(ghi)) / denom,
            nwp.sum() / max(float(clear.sum()), 1000.0),
            np.std(np.diff(nwp)) / denom])
    return np.asarray(rows, float)


def _fit_hgb(x, y):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=120, max_leaf_nodes=12,
        min_samples_leaf=45, learning_rate=0.06,
        l2_regularization=1.0, early_stopping=False,
        random_state=SEED).fit(x, y)


def fit(train):
    """Fit the immutable P3 model from a dataframe of complete site days."""
    source = train.copy(deep=True)
    required = {"site", "time", "capacity_mw", "lmd_ghi", "nwp_ghi",
                "lmd_temp", "nwp_temp", "power_mw"}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    source["time"] = pd.to_datetime(source["time"])
    site_frames = {}
    for site in SITES:
        frame = source[source.site == site].sort_values("time").reset_index(
            drop=True).copy()
        if frame.empty or len(frame) % DAY:
            raise ValueError(f"{site}: training rows must be complete days")
        if not frame.capacity_mw.eq(CAPS[site]).all():
            raise ValueError(f"{site}: capacity mismatch")
        if frame.time.duplicated().any():
            raise ValueError(f"{site}: duplicate timestamps")
        site_frames[site] = frame
    n_days = {len(frame) // DAY for frame in site_frames.values()}
    if len(n_days) != 1:
        raise ValueError("sites must share the same number of complete days")
    fits = {}
    astro_phys_started = time.perf_counter()
    z_by_site = {}
    for site, frame in site_frames.items():
        astro = _fit_astro(frame)
        beta = _fit_phys(frame)
        fits[site] = {"astro": astro, "beta": beta}
        z_by_site[site] = _daily_z(frame, astro)
    astro_phys_seconds = time.perf_counter() - astro_phys_started
    hmm_started = time.perf_counter()
    hmm = _ThreeStateHMM([z_by_site[s] for s in SITES])
    hmm_seconds = time.perf_counter() - hmm_started

    xs, ys = [], []
    for site, frame in site_frames.items():
        one = np.zeros((DAY, 3))
        one[:, SITES.index(site)] = 1.0
        for day in range(7, len(frame) // DAY):
            forecast = frame.iloc[day * DAY:(day + 1) * DAY].copy()
            history = frame.iloc[(day - 7) * DAY:day * DAY].copy()
            x = _make_x(forecast, history, fits[site]["astro"],
                        fits[site]["beta"])
            tx = np.column_stack([x["full"], one])
            target = (forecast.power_mw.to_numpy(float) /
                      float(forecast.capacity_mw.iloc[0]) - x["full"][:, 0])
            live = forecast.nwp_ghi.to_numpy(float) > 0
            xs.append(tx[live])
            ys.append(target[live])
    train_x = np.vstack(xs)
    train_y = np.concatenate(ys)
    t0_started = time.perf_counter()
    t0 = _fit_hgb(train_x, train_y)
    t0_seconds = time.perf_counter() - t0_started
    l0_started = time.perf_counter()
    l0 = _SmoothL1IRLS(delta=1e-4, alpha=1e-4, steps=25).fit(
        train_x, train_y)
    l0_seconds = time.perf_counter() - l0_started
    return {
        "version": "v4.1-P3",
        "sites": fits,
        "hmm": hmm,
        "train_days": next(iter(n_days)),
        "T0": t0,
        "L0": l0,
        "fit_seconds": {
            "P_phys_plus_fit_astro": float(astro_phys_seconds),
            "G0": float(hmm_seconds),
            "T0": float(t0_seconds),
            "L0": float(l0_seconds),
            "P3": float(astro_phys_seconds + hmm_seconds +
                        t0_seconds + l0_seconds),
        },
    }


def _site_name(model, history, forecast):
    for frame in (forecast, history):
        if "site" in frame.columns and len(frame):
            site = str(frame.site.iloc[0])
            if site in SITES:
                return site
    if len(model["sites"]) == 1:
        return next(iter(model["sites"]))
    raise ValueError("site column is required for a multi-site model")


def predict(model, history, forecast):
    """Return one 96-slot P3 prediction without mutating any input."""
    h = history.copy(deep=True)
    f = forecast.copy(deep=True)
    if len(h) != 7 * DAY or len(f) != DAY:
        raise ValueError("history/forecast shape must be 672/96")
    if pd.Timestamp(h.time.max()) >= pd.Timestamp(f.time.min()):
        raise ValueError("history must precede forecast")
    site = _site_name(model, h, f)
    fit_state = model["sites"][site]
    x = _make_x(f, h, fit_state["astro"], fit_state["beta"])
    z_history = _daily_z(h, fit_state["astro"])
    fz_clear = _astro_grid(fit_state["astro"], f.time)
    fz = np.asarray([
        np.nan, np.nan,
        f.nwp_ghi.to_numpy(float).sum() /
        max(float(fz_clear.sum()), 1000.0),
        np.std(np.diff(f.nwp_ghi.to_numpy(float))) /
        max(float(fz_clear.mean()), 100.0)], float)
    hmm_h = model["hmm"].feature(
        z_history, fz, fit_state["beta"], f, fit_state["astro"])
    one = np.zeros((DAY, 3))
    one[:, SITES.index(site)] = 1.0
    tx = np.column_stack([x["full"], one])
    p = x["full"][:, 0]
    g0 = np.clip(p + hmm_h[:, -1], 0.0, 1.0)
    t0 = np.clip(p + model["T0"].predict(tx), 0.0, 1.0)
    l0 = np.clip(p + model["L0"].predict(tx), 0.0, 1.0)
    pred = (g0 + t0 + l0) / 3.0
    night = f.nwp_ghi.to_numpy(float) <= 0
    pred[night] = 0.0
    cap = f.capacity_mw.to_numpy(float)
    pred = np.clip(pred * cap, 0.0, cap)
    pred[night] = 0.0
    if pred.shape != (DAY,) or not np.isfinite(pred).all():
        raise ValueError("invalid prediction")
    return pred
