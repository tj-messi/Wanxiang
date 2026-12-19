"""Standalone C6 candidate for the Wanxiang PV student interface.

The implementation is intentionally self-contained: fit() and predict() do
not read or write files, retain no cross-call state, and use only the supplied
train/history/forecast frames. C6 is exactly 0.5 * C2 + 0.5 * C5 from the
validated Stage-1 experiment.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DAY = 96
SEED = 42
TREE = dict(loss="absolute_error", max_iter=120, max_leaf_nodes=12,
            min_samples_leaf=45, learning_rate=.06,
            l2_regularization=1.0, early_stopping=False,
            random_state=SEED)


def _cosz(phi, offset, doy, slot):
    lat = np.deg2rad(phi)
    decl = np.deg2rad(23.44) * np.sin(2*np.pi*(np.asarray(doy)-81)/365.25)
    solar_hour = np.asarray(slot) / 4.0 + offset
    hour_angle = np.deg2rad(15.0 * (solar_hour-12.0))
    return (np.sin(lat)*np.sin(decl) +
            np.cos(lat)*np.cos(decl)*np.cos(hour_angle))


def _fit_astro(frame):
    days = frame.assign(
        day=frame.time.dt.date,
        slot=frame.time.dt.hour*4 + frame.time.dt.minute//15)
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
    live = frame.nwp_ghi.to_numpy() > 0
    slots = frame.time.dt.hour.to_numpy()*4 + frame.time.dt.minute.to_numpy()//15
    doy_rows = frame.time.dt.dayofyear.to_numpy()
    u = np.maximum(_cosz(phi, offset, doy_rows, slots), 0.0)
    y = frame.lmd_ghi.to_numpy()
    use = live & (y > 0) & (u > 0)

    def pinball(theta):
        a, b = theta
        pred = a*u[use]**b
        r = y[use]-pred
        return np.where(r >= 0, .95*r, -.05*r).sum()

    ab = minimize(pinball, [1000.0, 1.0],
                  bounds=[(1.0, 2000.0), (.8, 1.5)],
                  method="Nelder-Mead",
                  options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-4})
    a, b = ab.x
    return dict(phi=float(phi), offset=float(offset), a=float(a),
                b=float(b))


def _astro_grid(params, times):
    slots = times.dt.hour.to_numpy()*4 + times.dt.minute.to_numpy()//15
    doy = times.dt.dayofyear.to_numpy()
    u = np.maximum(_cosz(params["phi"], params["offset"], doy, slots), 0.0)
    return params["a"] * u**params["b"]


def _phys_x(ghi, temp, times):
    g = np.asarray(ghi, dtype=float)/1000.0
    t = np.asarray(temp, dtype=float)-25.0
    phase = 2*np.pi*(times.dt.hour.to_numpy() +
                     times.dt.minute.to_numpy()/60.0)/24.0
    return np.column_stack([g, g*t, g*g, g*np.sin(phase), g*np.cos(phase)])


def _fit_phys(frame):
    x = _phys_x(frame.lmd_ghi, frame.lmd_temp, frame.time)
    y = (frame.power_mw/frame.capacity_mw).to_numpy()
    beta = Ridge(alpha=1.0, fit_intercept=False).fit(x, y).coef_.astype(float)
    temps = (-5, 5, 15, 25, 35)
    phase = 2*np.pi*np.arange(DAY)/DAY
    rows = []
    for temp in temps:
        for g in (0.0, 1.1):
            rows.extend(np.column_stack([
                np.ones(DAY), np.full(DAY, temp-25), np.full(DAY, 2*g),
                np.sin(phase), np.cos(phase)]).tolist())
    amat = np.asarray(rows).reshape(-1, 5)
    if (amat @ beta < -1e-10).any():
        target = x.T @ y
        gram = x.T @ x + np.eye(x.shape[1])

        def objective(v):
            return .5*v @ gram @ v-target @ v

        def jac(v):
            return gram @ v-target

        feasible0 = np.array([
            max(beta[0], abs(beta[1])*60 + abs(beta[3]) + abs(beta[4])+.01),
            0.0, max(beta[2], 0.0), 0.0, 0.0])
        res = minimize(objective, feasible0, jac=jac,
                       constraints={"type": "ineq", "fun": lambda v: amat @ v},
                       method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})
        if res.success:
            beta = res.x
        if (amat @ beta < -1e-9).any():
            beta = np.array([max(float(beta[0]), 0.0), 0.0, 0.0, 0.0, 0.0])
        if (amat @ beta < -1e-9).any():
            raise AssertionError("physical endpoint monotonicity failed")
    return beta


def _pphys(beta, ghi, temp, times):
    return np.clip(_phys_x(ghi, temp, times) @ beta, 0.0, 1.0)


def _forecast_full(forecast, astro, beta):
    n = len(forecast)
    if n != DAY:
        raise ValueError("forecast must contain exactly 96 rows")
    nwp = forecast.nwp_ghi.to_numpy(dtype=float)
    g = nwp/1000.0
    temp = forecast.nwp_temp.to_numpy(dtype=float)
    clear = _astro_grid(astro, forecast.time)
    eff = np.maximum(clear, 100.0)
    k = np.divide(nwp, eff, out=np.zeros(DAY), where=eff > 0)
    k[clear < 50.0] = 0.0
    k = np.clip(k, 0.0, 1.25)
    kday = nwp.sum()/max(clear.sum(), 1000.0)
    pad = np.pad(g, (2, 2), mode="edge")
    smooth = np.convolve(pad, np.ones(5)/5, mode="valid")
    ramp = pad[3:-1]-pad[1:-3]
    rough = np.abs(np.diff(g)).mean()
    phase = 2*np.pi*np.arange(DAY)/DAY
    phys = _pphys(beta, nwp, temp, forecast.time)
    base = [phys, g, smooth-g, ramp, np.full(DAY, rough),
            np.sin(phase), np.cos(phase), np.full(DAY, kday),
            eff/1000.0*np.full(DAY, kday), k]
    base.extend(np.maximum(0, g-v) for v in (.20, .45, .70))
    base.extend(np.maximum(0, k-v) for v in (.40, .75))
    full = np.column_stack(base)
    return full, float(kday), eff


def _history_block(history):
    if history is None or len(history) != 7*DAY:
        raise ValueError("history must contain exactly 672 rows")
    h = history.reset_index(drop=True)
    ghi = h.lmd_ghi.to_numpy(dtype=float).reshape(7, DAY)
    nwp = h.nwp_ghi.to_numpy(dtype=float).reshape(7, DAY)
    return h, ghi, nwp


def _history_features(history, astro, today_kday, today_eff):
    h, ghi, nwp = _history_block(history)
    times = h.time
    clear = _astro_grid(astro, times).reshape(7, DAY)
    kday = ghi.sum(1)/np.maximum(clear.sum(1), 1000.0)
    weights = .58**np.arange(6, -1, -1)
    ewm = (weights*kday).sum()/weights.sum()
    delta = float(kday[-1]-today_kday)
    hmark = np.column_stack([
        np.full(DAY, kday[-1]), np.full(DAY, ewm),
        np.full(DAY, delta), today_eff/1000.0*delta])
    err = (ghi-nwp)/1000.0
    err_slot = err.mean(0)
    err_sd = np.sum(err, axis=1).std(ddof=0)
    herr = np.column_stack([
        err_slot, np.full(DAY, err_sd), np.full(DAY, err_sd*delta)])
    ramp = np.full(DAY, np.diff(ghi[-1]).std())/1000.0
    return hmark, herr, ramp


def _features_for_day(forecast, history, astro, beta):
    full, kday, eff = _forecast_full(forecast, astro, beta)
    hmark, _, _ = _history_features(history, astro, kday, eff)
    return np.column_stack([full, hmark]), full[:, 0]


def _training_arrays(frame, astro, beta):
    frame = frame.sort_values("time")
    nday = len(frame)//DAY
    n_target = nday-7
    nwp = frame.nwp_ghi.to_numpy(dtype=float).reshape(nday, DAY)
    temp = frame.nwp_temp.to_numpy(dtype=float).reshape(nday, DAY)
    obs = frame.lmd_ghi.to_numpy(dtype=float).reshape(nday, DAY)
    power = (frame.power_mw/frame.capacity_mw).to_numpy(
        dtype=float).reshape(nday, DAY)
    times = frame.time
    clear_all = _astro_grid(astro, times).reshape(nday, DAY)
    target_nwp = nwp[7:]
    target_temp = temp[7:]
    target_clear = clear_all[7:]
    target_eff = np.maximum(target_clear, 100.0)
    g = target_nwp/1000.0
    k = np.divide(target_nwp, target_eff, out=np.zeros_like(target_nwp),
                  where=target_eff > 0)
    k[target_clear < 50.0] = 0.0
    k = np.clip(k, 0.0, 1.25)
    kday = target_nwp.sum(1)/np.maximum(target_clear.sum(1), 1000.0)
    pad = np.pad(g, ((0, 0), (2, 2)), mode="edge")
    smooth = np.lib.stride_tricks.sliding_window_view(
        pad, 5, axis=1).mean(axis=-1)
    ramp = pad[:, 3:-1]-pad[:, 1:-3]
    rough = np.abs(np.diff(g, axis=1)).mean(1, keepdims=True)
    phase = 2*np.pi*np.arange(DAY)/DAY
    phys = _pphys(beta, target_nwp.ravel(), target_temp.ravel(),
                  frame.time.iloc[7*DAY:]).reshape(n_target, DAY)
    base = [phys, g, smooth-g, ramp, np.broadcast_to(rough, g.shape),
            np.broadcast_to(np.sin(phase), g.shape),
            np.broadcast_to(np.cos(phase), g.shape),
            np.broadcast_to(kday[:, None], g.shape),
            target_eff/1000.0*kday[:, None], k]
    base.extend(np.maximum(0, g-v) for v in (.20, .45, .70))
    base.extend(np.maximum(0, k-v) for v in (.40, .75))
    full = np.stack(base, axis=-1)

    hist_obs = np.lib.stride_tricks.sliding_window_view(
        obs, 7, axis=0)[:-1]
    hist_nwp = np.lib.stride_tricks.sliding_window_view(
        nwp, 7, axis=0)[:-1]
    hist_clear = np.lib.stride_tricks.sliding_window_view(
        clear_all, 7, axis=0)[:-1]
    # sliding_window_view(..., axis=0) gives (n_target, 96, 7).
    hist_obs = np.moveaxis(hist_obs, -1, 1)
    hist_nwp = np.moveaxis(hist_nwp, -1, 1)
    hist_clear = np.moveaxis(hist_clear, -1, 1)
    hist_kday = hist_obs.sum(2)/np.maximum(hist_clear.sum(2), 1000.0)
    weights = .58**np.arange(6, -1, -1)
    ewm = (hist_kday*weights).sum(1)/weights.sum()
    delta = hist_kday[:, -1]-kday
    hmark = np.stack([
        np.broadcast_to(hist_kday[:, -1, None], (n_target, DAY)),
        np.broadcast_to(ewm[:, None], (n_target, DAY)),
        np.broadcast_to(delta[:, None], (n_target, DAY)),
        target_eff/1000.0*delta[:, None]], axis=-1)
    err = (hist_obs-hist_nwp)/1000.0
    err_slot = err.mean(1)
    err_sd = err.sum(2).std(axis=1, ddof=0)
    herr = np.stack([
        np.broadcast_to(err_slot[:, None, :], (n_target, DAY, DAY)),
        np.broadcast_to(err_sd[:, None, None], (n_target, DAY, DAY)),
        np.broadcast_to((err_sd*delta)[:, None, None],
                        (n_target, DAY, DAY))], axis=-1)
    ramp_hist = np.diff(hist_obs[:, -1, :], axis=1).std(axis=1)/1000.0
    # C2/C5 use only forecast + H_markov; keep the exact residual target.
    c2 = np.concatenate([full, hmark], axis=2).reshape(-1, full.shape[2]+4)
    y = power[7:].reshape(-1)
    live = target_nwp.reshape(-1) > 0
    p = full[:, :, 0].reshape(-1)
    return c2, y, p, live


def _fit_site(frame):
    frame = frame.sort_values("time")
    astro = _fit_astro(frame)
    beta = _fit_phys(frame)
    x, y, p, live = _training_arrays(frame, astro, beta)
    l1 = make_pipeline(StandardScaler(), QuantileRegressor(
        quantile=.5, alpha=1e-4, solver="highs-ipm"))
    c2 = l1.fit(x[live], y[live]-p[live])
    c5 = HistGradientBoostingRegressor(**TREE).fit(
        x[live], y[live]-p[live])
    return dict(astro=astro, beta=beta, c2=c2, c5=c5)


def fit(train):
    """Fit one independent C6 model per station."""
    models = {}
    for site, data in train.groupby("site", sort=True):
        models[str(site)] = _fit_site(data)
    return models


def predict(model, history, forecast):
    """Return one 96-slot C6 prediction without mutating inputs."""
    if len(forecast) != DAY:
        raise ValueError("forecast must contain exactly 96 rows")
    site = str(forecast.site.iloc[0])
    fitted = model[site]
    x, p = _features_for_day(
        forecast, history, fitted["astro"], fitted["beta"])
    c2 = np.clip(fitted["c2"].predict(x)+p, 0.0, 1.0)
    c5 = np.clip(fitted["c5"].predict(x)+p, 0.0, 1.0)
    frac = .5*c2+.5*c5
    nwp = forecast.nwp_ghi.to_numpy(dtype=float)
    frac[nwp <= 0] = 0.0
    return frac*forecast.capacity_mw.to_numpy(dtype=float)
