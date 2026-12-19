"""M1_L1: site-specific median power fraction from day-ahead forecasts."""
import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _features(frame):
    # Neighbours and daily statistics use only the 96 available NWP slots.
    g = frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    t = frame.nwp_temp.to_numpy().reshape(-1, 96) / 30
    phase = 2 * np.pi * np.arange(96)[None, :] / 96
    year = 2 * np.pi * (frame.time.dt.dayofyear.to_numpy().reshape(-1, 96) - 1) / 365.25
    pad = np.pad(g, ((0, 0), (2, 2)), mode="edge")
    smooth = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1).mean(-1)
    ramp = pad[:, 3:-1] - pad[:, 1:-3]
    rough = np.abs(np.diff(g, axis=1)).mean(1, keepdims=True)
    cols = [g, g*t, g*g, g*np.sin(phase), g*np.cos(phase), g*np.sin(year),
            g*np.cos(year), g*g.mean(1, keepdims=True), g*g.max(1, keepdims=True),
            g*rough, smooth-g, ramp]
    return np.stack(cols, -1).reshape(-1, len(cols))


def fit(train):
    models = {}
    for site, data in train.groupby("site"):
        # Keep the same eligible dates as the seven-day-history ablation.
        df = data.sort_values("time").iloc[7*96:]
        live = df.nwp_ghi.to_numpy() > 0
        y = (df.power_mw / df.capacity_mw).to_numpy()
        model = make_pipeline(StandardScaler(),
                              QuantileRegressor(quantile=.5, alpha=0., solver="highs-ipm"))
        models[site] = model.fit(_features(df)[live], y[live])
    return models


def predict(models, history, forecast):
    fraction = models[forecast.site.iloc[0]].predict(_features(forecast))
    fraction[forecast.nwp_ghi.to_numpy() <= 0] = 0
    return np.clip(fraction, 0, 1) * forecast.capacity_mw.to_numpy()
