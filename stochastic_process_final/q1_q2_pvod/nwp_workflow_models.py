#!/usr/bin/env python3
"""Agentic-Workflow-compliant weather-aware WindowModel adapters for Wanxiang energy-expert.

Conforms strictly to eneygyexpert's ModelCapabilities, ModelAudit, and
train_validation_test() lifecycle:
  tune(train_window, freq) -> FixedNWPWindowAdapter
  fit_frozen(window, freq) -> FittedNWPWindowAdapter
  forecast(window, freq)   -> pd.DataFrame(['unique_id', 'ds', alias])

Upstream Wanxiang repository remains untouched at commit 065315cc.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eneygyexpert.data import KEY_COLUMNS, ForecastWindow
from eneygyexpert.rolling_models.common import ModelAudit, horizon
from eneygyexpert.window_models import ModelCapabilities

DEFAULT_NWP_COLS = (
    "nwp_globalirrad",
    "nwp_directirrad",
    "nwp_temperature",
    "nwp_humidity",
    "nwp_windspeed",
    "nwp_winddirection",
    "nwp_pressure",
)


@dataclass(frozen=True)
class NWPTuningDecision:
    origin: pd.Timestamp
    model: str
    best_params: dict[str, Any]
    inner_score: float
    inner_n_windows: int
    inner_step_size: int | None
    metric: str


def _build_features_from_history(
    hist: pd.DataFrame,
    origin_idx: np.ndarray,
    target_idx: np.ndarray,
    lead: np.ndarray,
    nwp_cols: tuple[str, ...],
) -> np.ndarray:
    """Strictly causal feature matrix inside a single history DataFrame (ds <= last_target)."""
    n = len(target_idx)
    y_arr = hist["y"].to_numpy(dtype=float)
    nwp_g = hist["nwp_globalirrad"].to_numpy(dtype=float)
    ds = pd.DatetimeIndex(hist["ds"])

    # 1. Known-future NWP weather columns at target timestamp t
    feats = [hist[c].to_numpy(dtype=float)[target_idx] for c in nwp_cols]

    # 2. Target-day NWP irradiance summary (strictly within the target's forecast day block)
    day_offset = (lead - 1) // 96
    day_start = origin_idx + 1 + day_offset * 96
    day_mean = np.empty(n, dtype=float)
    day_max = np.empty(n, dtype=float)
    cache_day: dict[int, tuple[float, float]] = {}
    max_len = len(nwp_g)
    for i, s0 in enumerate(day_start):
        s_int = int(s0)
        if s_int not in cache_day:
            seg = nwp_g[s_int : min(s_int + 96, max_len)]
            cache_day[s_int] = (float(np.mean(seg)), float(np.max(seg)))
        day_mean[i], day_max[i] = cache_day[s_int]
    feats.extend([day_mean, day_max])

    # 3. Solar diurnal & annual harmonics
    t_ds = ds[target_idx]
    tod = (t_ds.hour * 60 + t_ds.minute) / 1440.0
    doy = t_ds.dayofyear / 365.25
    feats.extend([
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
        np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
        np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy),
    ])

    # 4. Strictly causal observed power (always <= origin_idx!)
    lag_steps = ((lead - 1) // 96 + 1) * 96
    lag1_idx = target_idx - lag_steps
    assert np.all(lag1_idx <= origin_idx), "CAUSAL LEAK: lag1_idx > origin_idx"
    lag2_idx = np.clip(lag1_idx - 96, 0, None)
    assert np.all(lag2_idx <= origin_idx), "CAUSAL LEAK: lag2_idx > origin_idx"
    feats.append(y_arr[lag1_idx])
    feats.append(y_arr[lag2_idx])

    p24_mean = np.empty(n, dtype=float)
    p24_max = np.empty(n, dtype=float)
    p7d_mean = np.empty(n, dtype=float)
    p7d_max = np.empty(n, dtype=float)
    cache_orig: dict[int, tuple[float, float, float, float]] = {}
    for i, oi in enumerate(origin_idx):
        o_int = int(oi)
        if o_int not in cache_orig:
            seg24 = y_arr[max(0, o_int - 95) : o_int + 1]
            seg7d = y_arr[max(0, o_int - 671) : o_int + 1]
            cache_orig[o_int] = (
                float(np.mean(seg24)), float(np.max(seg24)),
                float(np.mean(seg7d)), float(np.max(seg7d)),
            )
        p24_mean[i], p24_max[i], p7d_mean[i], p7d_max[i] = cache_orig[o_int]
    feats.extend([p24_mean, p24_max, p7d_mean, p7d_max])

    # 5. Lead step index
    feats.append(lead.astype(float))
    return np.column_stack(feats)


def _build_features_for_forecast(
    past: pd.DataFrame,
    future_uid: pd.DataFrame,
    nwp_cols: tuple[str, ...],
) -> np.ndarray:
    """Build causal feature matrix for forecasting h future steps strictly from past + future NWP."""
    h = len(future_uid)
    n_past = len(past)
    y_past = past["y"].to_numpy(dtype=float)
    nwp_fut = future_uid["nwp_globalirrad"].to_numpy(dtype=float)
    t_ds = pd.DatetimeIndex(future_uid["ds"])
    lead = np.arange(1, h + 1, dtype=int)

    # 1. Known-future NWP columns
    feats = [future_uid[c].to_numpy(dtype=float) for c in nwp_cols]

    # 2. Target-day NWP irradiance summary (aligned per 96-step day block inside future_uid)
    day_mean = np.empty(h, dtype=float)
    day_max = np.empty(h, dtype=float)
    for k in range(0, h, 96):
        seg = nwp_fut[k : min(k + 96, h)]
        day_mean[k : min(k + 96, h)] = float(np.mean(seg))
        day_max[k : min(k + 96, h)] = float(np.max(seg))
    feats.extend([day_mean, day_max])

    # 3. Solar diurnal & annual harmonics
    tod = (t_ds.hour * 60 + t_ds.minute) / 1440.0
    doy = t_ds.dayofyear / 365.25
    feats.extend([
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
        np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
        np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy),
    ])

    # 4. Strictly causal observed power (past indices < n_past)
    lag_steps = ((lead - 1) // 96 + 1) * 96
    lag1_idx = (n_past - 1 + lead) - lag_steps
    assert np.all((lag1_idx >= 0) & (lag1_idx < n_past)), "Invalid lag1_idx in forecast"
    lag2_idx = np.clip(lag1_idx - 96, 0, n_past - 1)
    feats.append(y_past[lag1_idx])
    feats.append(y_past[lag2_idx])

    seg24 = y_past[max(0, n_past - 96) :]
    seg7d = y_past[max(0, n_past - 672) :]
    feats.extend([
        np.full(h, float(np.mean(seg24))),
        np.full(h, float(np.max(seg24))),
        np.full(h, float(np.mean(seg7d))),
        np.full(h, float(np.max(seg7d))),
    ])

    # 5. Lead step index
    feats.append(lead.astype(float))
    return np.column_stack(feats)


def _sample_window_indices(min_hist: int, n_total: int, h: int, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origins, targets, leads = [], [], []
    o = min_hist - 1
    while o + h < n_total:
        origins.append(np.full(h, o, dtype=int))
        targets.append(np.arange(o + 1, o + 1 + h, dtype=int))
        leads.append(np.arange(1, h + 1, dtype=int))
        o += step
    return np.concatenate(origins), np.concatenate(targets), np.concatenate(leads)


def _make_estimator(kind: str, params: dict[str, Any]):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(params["alpha"])))
    if kind == "lgbm":
        return LGBMRegressor(
            objective="regression_l1",
            n_estimators=int(params.get("n_estimators", 220)),
            num_leaves=int(params["num_leaves"]),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Unknown NWP estimator kind: {kind}")


class FittedNWPWindowAdapter:
    """Frozen weather-aware model fitted once per phase; only inputs slide forward."""

    def __init__(self, source: FixedNWPWindowAdapter, estimators: dict[Any, Any]):
        self.source = source
        self.estimators = estimators
        self.alias = source.alias
        self.capabilities = source.capabilities
        self.audit = ModelAudit()

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        del freq
        outputs = []
        for uid, future_uid in window.future_covariates.groupby("unique_id", sort=False):
            past = window.history.loc[window.history.unique_id == uid].sort_values("ds")
            future_uid = future_uid.sort_values("ds")
            X_fut = _build_features_for_forecast(past, future_uid, self.source.future_covariate_cols)
            pred = np.clip(self.estimators[uid].predict(X_fut), 0.0, None)
            frame = future_uid.loc[:, list(KEY_COLUMNS)].copy()
            frame[self.alias] = pred
            outputs.append(frame)
        self.audit.predictions.append(dict(origin=window.origin, h=horizon(window)))
        return pd.concat(outputs, ignore_index=True)


class FixedNWPWindowAdapter:
    """Fixed-hyperparameter weather-aware adapter returned by tune()."""

    fit_on_full_history = True

    def __init__(
        self,
        *,
        kind: str,
        params: dict[str, Any],
        future_covariate_cols: tuple[str, ...],
        alias: str,
        step_size: int = 96,
        context_length: int = 672,
    ):
        self.kind = kind
        self.params = dict(params)
        self.future_covariate_cols = tuple(future_covariate_cols)
        self.alias = alias
        self.step_size = int(step_size)
        self.capabilities = ModelCapabilities(
            uses_historical_covariates=False,
            uses_future_covariates=True,
            requires_future_covariates_in_history=True,
            required_future_covariate_cols=self.future_covariate_cols,
            min_history=context_length,
            context_length=context_length,
            tuning_mode="fixed",
            update_mode="frozen",
            supported_update_modes=("frozen",),
        )

    def get_params(self) -> dict[str, Any]:
        return dict(
            kind=self.kind,
            params=dict(self.params),
            future_covariate_cols=self.future_covariate_cols,
            step_size=self.step_size,
            context_length=self.capabilities.context_length,
        )

    def fit_frozen(self, window: ForecastWindow, freq: str) -> FittedNWPWindowAdapter:
        del freq
        h = horizon(window)
        estimators = {}
        for uid, past in window.history.groupby("unique_id", sort=False):
            past = past.sort_values("ds").reset_index(drop=True)
            o_idx, t_idx, lead = _sample_window_indices(
                self.capabilities.context_length or 672, len(past), h, self.step_size
            )
            X_fit = _build_features_from_history(past, o_idx, t_idx, lead, self.future_covariate_cols)
            y_fit = past["y"].to_numpy(dtype=float)[t_idx]
            mdl = _make_estimator(self.kind, self.params)
            mdl.fit(X_fit, y_fit)
            estimators[uid] = mdl
        fitted = FittedNWPWindowAdapter(self, estimators)
        fitted.audit.fitted(window.history)
        return fitted

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        return self.fit_frozen(window, freq).forecast(window, freq)


class _BaseAutoNWPWindowAdapter:
    """Base class implementing train-only expanding-window CV tuning for NWP models."""

    fit_on_full_history = True

    def __init__(
        self,
        *,
        kind: str,
        grid: list[dict[str, Any]],
        future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
        alias: str,
        context_length: int = 672,
    ):
        self.kind = kind
        self.grid = grid
        self.future_covariate_cols = tuple(future_covariate_cols)
        self.alias = alias
        self.inner_n_windows = 3
        self.inner_step_size: int | None = 96
        self.metric = "mae"
        self.seasonality = 96
        self.selection_log: list[NWPTuningDecision] = []
        self.capabilities = ModelCapabilities(
            uses_historical_covariates=False,
            uses_future_covariates=True,
            requires_future_covariates_in_history=True,
            required_future_covariate_cols=self.future_covariate_cols,
            min_history=context_length,
            context_length=context_length,
            tuning_mode="native",
            update_mode="frozen",
            supported_update_modes=("frozen",),
        )

    def minimum_training_history(self, h: int) -> int:
        return max(self.capabilities.context_length or 672, 2 * 96 + h + 1)

    def tune(self, window: ForecastWindow, freq: str) -> FixedNWPWindowAdapter:
        del freq
        h = horizon(window)
        step = self.inner_step_size or 96
        ctx = self.capabilities.context_length or 672
        hist = window.history.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        # Single-station or multi-station pooled inner CV (train only!)
        past = hist.sort_values("ds").reset_index(drop=True)
        n_total = len(past)
        o_tr, t_tr, l_tr = _sample_window_indices(ctx, n_total, h, step)
        X_tr = _build_features_from_history(past, o_tr, t_tr, l_tr, self.future_covariate_cols)
        y_tr = past["y"].to_numpy(dtype=float)[t_tr]

        cut_points = [int(n_total * 0.55), int(n_total * 0.70), int(n_total * 0.85)]
        best_params, best_score = None, float("inf")
        for params in self.grid:
            fold_scores = []
            for ci, cp in enumerate(cut_points):
                nxt = cut_points[ci + 1] if ci + 1 < len(cut_points) else n_total
                m_fit = t_tr < cp
                m_val = (o_tr >= cp - 1) & (t_tr < nxt)
                if m_val.sum() == 0 or m_fit.sum() < 200:
                    continue
                mdl = _make_estimator(self.kind, params)
                mdl.fit(X_tr[m_fit], y_tr[m_fit])
                pred = np.clip(mdl.predict(X_tr[m_val]), 0.0, None)
                err = pred - y_tr[m_val]
                score = (
                    float(np.sqrt(np.mean(err ** 2)))
                    if self.metric == "rmse"
                    else float(np.mean(np.abs(err)))
                )
                fold_scores.append(score)
            mean_score = float(np.mean(fold_scores))
            if mean_score < best_score:
                best_score = mean_score
                best_params = dict(params)

        assert best_params is not None
        self.selection_log = [
            NWPTuningDecision(
                origin=window.origin,
                model=self.alias,
                best_params=best_params,
                inner_score=best_score,
                inner_n_windows=self.inner_n_windows,
                inner_step_size=step,
                metric=self.metric,
            )
        ]
        return FixedNWPWindowAdapter(
            kind=self.kind,
            params=best_params,
            future_covariate_cols=self.future_covariate_cols,
            alias=self.alias,
            step_size=step,
            context_length=ctx,
        )

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        return self.tune(window, freq).forecast(window, freq)


class AutoRidgeNWPWindowAdapter(_BaseAutoNWPWindowAdapter):
    """Weather-aware regularized linear regression complying with Agentic Workflow."""

    def __init__(self, *, future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
                 alias: str = "RidgeNWP", context_length: int = 672):
        super().__init__(
            kind="ridge",
            grid=[{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 500.0)],
            future_covariate_cols=future_covariate_cols,
            alias=alias,
            context_length=context_length,
        )


class AutoLGBMNWPWindowAdapter(_BaseAutoNWPWindowAdapter):
    """Weather-aware gradient boosted trees complying with Agentic Workflow."""

    def __init__(self, *, future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
                 alias: str = "LGBMNWP", context_length: int = 672):
        super().__init__(
            kind="lgbm",
            grid=[
                {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "n_estimators": 220},
            ],
            future_covariate_cols=future_covariate_cols,
            alias=alias,
            context_length=context_length,
        )
