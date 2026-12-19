"""Site-local forecasting models. No file access or cross-case updates."""
import numpy as np
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DAY = 96
SEED = 42
TREE = dict(loss="absolute_error", max_iter=100, max_leaf_nodes=12,
            min_samples_leaf=45, learning_rate=0.07, l2_regularization=0.1,
            early_stopping=False, random_state=SEED)
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]


def forecast_features(f):
    """Day x slot x feature. All within-day neighbours are forecasts."""
    g = f.nwp_ghi.to_numpy().reshape(-1, DAY) / 1000
    t = f.nwp_temp.to_numpy().reshape(-1, DAY) / 30
    phase = 2 * np.pi * np.arange(DAY)[None, :] / DAY
    year = 2 * np.pi * (f.time.dt.dayofyear.to_numpy().reshape(-1, DAY) - 1) / 365.25
    pad = np.pad(g, ((0, 0), (2, 2)), mode="edge")
    smooth = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1).mean(-1)
    ramp = pad[:, 3:-1] - pad[:, 1:-3]
    avg = g.mean(1, keepdims=True)
    peak = g.max(1, keepdims=True)
    rough = np.abs(np.diff(g, axis=1)).mean(1, keepdims=True)
    periodic = [np.sin(phase), np.cos(phase), np.sin(year), np.cos(year)]
    linear = [g, g*t, g*g, *(g*p for p in periodic), g*avg, g*peak, g*rough, smooth-g, ramp]
    nonlinear = [g, t, *periodic, avg, peak, rough, smooth, ramp, smooth-g,
                 g / (peak + .01), g / (smooth + .01), t.mean(1, keepdims=True),
                 (g > 0).sum(1, keepdims=True), pad[:, :-4], pad[:, 4:]]
    return np.stack(linear, -1), np.stack(np.broadcast_arrays(*nonlinear), -1)


def lag_features(h):
    """For each seven-day block, produce features for the *following* day."""
    def blocks(x):
        return np.lib.stride_tricks.sliding_window_view(
            np.asarray(x).reshape(-1, DAY), 7, axis=0)
    power = blocks(h.power_mw / h.capacity_mw)
    obs = blocks(h.lmd_ghi / 1000)
    bias = obs - blocks(h.nwp_ghi / 1000)
    light = obs > .05
    denominator = (obs * light).sum((1, 2))[:, None]
    efficiency = np.divide((power * light).sum((1, 2))[:, None], denominator,
                           out=np.full_like(denominator, np.nan), where=denominator > 1e-6)
    cols = [power[:, :, -1], power.mean(2), power.std(2), obs[:, :, -1],
            obs[:, :, -1].mean(1, keepdims=True), efficiency,
            bias.mean(2), bias.std(2), bias.mean((1, 2))[:, None], bias.std((1, 2))[:, None]]
    return np.stack(np.broadcast_arrays(*cols), -1)


def daily(x):
    g = np.asarray(x).reshape(-1, DAY)
    return np.column_stack([np.log1p(g.mean(1)),
                            np.abs(np.diff(g, axis=1)).sum(1) / (1 + g.sum(1))])


def joint(h):
    return np.column_stack([daily(h.nwp_ghi), daily(h.lmd_ghi)])


def emission(z, mean, var, mix):
    """Log probability per state and mixture. Omitted dimensions are marginalized."""
    d = z.shape[-1]
    sq = (z[:, None, None, :] - mean[..., :d])**2
    return np.log(mix) - .5 * (np.log(2*np.pi*var[..., :d]) + sq/var[..., :d]).sum(-1)


def fit_hmm(h, k):
    """Baum-Welch on training days, two diagonal Gaussian components per state."""
    x = joint(h)
    center, scale = x.mean(0), x.std(0).clip(1e-6)
    z = (x - center) / scale
    order = np.argsort(z[:, 0] + z[:, 2])
    mean = z[order[((np.arange(k*2) + .5) * len(z)/(2*k)).astype(int)]].reshape(k, 2, -1)
    var = np.ones_like(mean)
    mix = np.full((k, 2), .5)
    trans = .6*np.eye(k) + .4/k
    prior = np.full(k, 1/k)
    for _ in range(30):
        log_parts = emission(z, mean, var, mix)
        log_b = logsumexp(log_parts, axis=2)
        b = np.exp(log_b - log_b.max(1, keepdims=True))
        a = np.empty_like(b)
        back = np.ones_like(b)
        p = prior
        for i, evidence in enumerate(b):
            post = p * evidence
            a[i] = post / post.sum()
            p = a[i] @ trans
        for i in range(len(b)-2, -1, -1):
            tmp = trans @ (b[i+1] * back[i+1])
            back[i] = tmp / tmp.sum()
        pairs = a[:-1, :, None] * trans * (b[1:] * back[1:])[:, None, :]
        counts = (pairs / pairs.sum((1, 2), keepdims=True)).sum(0) + .1
        trans = counts / counts.sum(1, keepdims=True)
        gamma = a * back
        gamma /= gamma.sum(1, keepdims=True)
        prior = (gamma.sum(0) + .1) / (len(z) + k*.1)
        resp = gamma[..., None] * np.exp(log_parts - log_b[..., None])
        mass = resp.sum(0)
        mix = (mass + .01) / (mass.sum(1, keepdims=True) + .02)
        mean = np.einsum("nkm,nd->kmd", resp, z) / mass.clip(1e-12)[..., None]
        resid = z[:, None, None, :] - mean
        var = ((resp[..., None] * resid**2).sum(0) / mass.clip(1e-12)[..., None]).clip(.05)
    return center, scale, mean, var, mix, trans, prior


def posteriors(params, f, h=None):
    center, scale, mean, var, mix, trans, prior = params

    def likelihood(x):
        d = x.shape[1]
        z = (x - center[:d]) / scale[:d]
        log_b = logsumexp(emission(z, mean, var, mix), axis=2)
        return np.exp(log_b - log_b.max(1, keepdims=True))

    today = likelihood(daily(f.nwp_ghi))
    p = np.broadcast_to(prior, today.shape)
    if h is not None:
        # Restart every block. Training smoother probabilities never enter the head.
        past = likelihood(joint(h))
        assert len(past) == len(today) + 6
        for lag in range(7):
            p = p * past[lag:lag+len(today)]
            p = (p / p.sum(1, keepdims=True)) @ trans
    p = p * today
    return np.repeat((p/p.sum(1, keepdims=True))[:, None, :], DAY, axis=1)


def design(f, h, kinds, hmms):
    linear, base = forecast_features(f)
    for kind in kinds:
        if kind.startswith("M1"):
            x = linear
        elif kind == "M2":
            x = base
        elif kind == "M3":
            x = np.concatenate([base, lag_features(h)], axis=2)
        else:
            key, k = kind.split(":")
            post = posteriors(hmms[int(k)], f, h if key == "M4_hmm_filter" else None)
            x = np.concatenate([base, post], axis=2)
        yield kind, x.reshape(-1, x.shape[-1])


def fit_site(d, kinds):
    d = d.sort_values("time")
    ks = sorted({int(key.split(":")[1]) for key in kinds if key.startswith("M4")})
    hmms = {k: fit_hmm(d, k) for k in ks}
    f = d.iloc[7*DAY:][FORECAST]
    h = d.iloc[:-DAY]
    y = (d.power_mw / d.capacity_mw).to_numpy()[7*DAY:]
    live = f.nwp_ghi.to_numpy() > 0
    heads = {}
    for name, x in design(f, h, kinds, hmms):
        if name.startswith("M1"):
            reg = (Ridge(alpha=1.) if name == "M1_L2" else
                   QuantileRegressor(quantile=.5, alpha=0., solver="highs-ipm"))
            head = make_pipeline(StandardScaler(), reg)
            head.fit(x[live], y[live])
        else:
            head = HistGradientBoostingRegressor(**TREE)
            # Learn the correction to a fixed irradiance offset, in capacity fractions.
            head.fit(x[live], y[live] - x[live, 0])
        heads[name] = head
    return heads, hmms


def predict_site(fitted, h, f):
    heads, hmms = fitted
    assert len(h) == 672 and len(f) == DAY and h.time.max() < f.time.min()
    out = {}
    for name, x in design(f, h, heads, hmms):
        y = heads[name].predict(x)
        if not name.startswith("M1"):
            y = y + x[:, 0]
        y[f.nwp_ghi.to_numpy() <= 0] = 0
        out[name] = np.clip(y, 0, 1) * f.capacity_mw.to_numpy()
    return out
