#!/usr/bin/env python3
"""Agentic-Workflow-compliant context-window adapters for Wanxiang energy-expert.

Conforms strictly to eneygyexpert's ModelCapabilities, ModelAudit, and
train_validation_test() lifecycle:
  tune(train_window, freq) -> FixedAdapter
  fit_frozen(window, freq) -> FittedAdapter
  forecast(window, freq)   -> pd.DataFrame(['unique_id', 'ds', alias])

Supports BOTH:
  - Pure-history models (ZERO future weather):
      * AutoRidgeHistWindowAdapter  (alias='RidgeHist')
      * ContextThetaWindowAdapter   (alias='Theta')
      * AutoLGBMHistWindowAdapter   (alias='LGBMHist')
  - Strictly causal weather-aware NWP models (past context + known-future NWP,
    NO future lmd_* or power):
      * AutoRidgeNWPWindowAdapter   (alias='RidgeNWP')
      * AutoLGBMNWPWindowAdapter    (alias='LGBMNWP')

All context statistics strictly read ONLY past[origin - ctx + 1 : origin + 1]
(D = ctx // 96 days, e.g. D in {3, 6, 14}).

Backward-compatible helpers (_build_features_from_history,
_build_features_for_forecast, _sample_window_indices, _make_estimator) preserve
the original call signature (defaulting to context_length=672, use_nwp=True) so
q3_agy/eval_q2_transfer.py continues to run unchanged.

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
from statsforecast.models import Theta as SFTheta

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
    context_length: int = 672


def _ctx_slot_stats_for_origin(
    y_arr: np.ndarray,
    o_int: int,
    ctx_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]:
    """Compute strictly causal D-day context stats ending at o_int (inclusive).

    Returns per-slot (96,) arrays: (mean, median, std, min, max) aligned so index
    s in 0..95 matches the time-of-day slot s steps ahead of (o_int - 95), i.e.,
    position (o_int - (D-1)*96 + s) -> target slot (o_int + 1 + s).
    Plus 5 window-level scalars:
      (win_mean, win_max, win_std, last_minus_mean, second_minus_first_half).
    """
    ctx_len = ctx_days * 96
    start = o_int - ctx_len + 1
    assert start >= 0, f"Invalid context start {start} for o_int={o_int}, ctx_days={ctx_days}"
    mat = y_arr[start : o_int + 1].reshape(ctx_days, 96)  # row 0 = oldest day, row -1 = most recent day

    s_mean = mat.mean(axis=0)
    s_med = np.median(mat, axis=0)
    s_std = mat.std(axis=0)
    s_min = mat.min(axis=0)
    s_max = mat.max(axis=0)

    win_mean = float(mat.mean())
    win_max = float(mat.max())
    win_std = float(mat.std())
    last_minus_mean = float(mat[-1].mean() - win_mean)
    half = max(1, ctx_days // 2)
    h1_mean = float(mat[:half].mean())
    h2_mean = float(mat[half:].mean())
    half_trend = h2_mean - h1_mean
    return s_mean, s_med, s_std, s_min, s_max, win_mean, win_max, win_std, last_minus_mean, half_trend


def _build_context_features_from_history(
    hist: pd.DataFrame,
    origin_idx: np.ndarray,
    target_idx: np.ndarray,
    lead: np.ndarray,
    nwp_cols: tuple[str, ...],
    *,
    context_length: int = 672,
    use_nwp: bool = True,
) -> np.ndarray:
    """Strictly causal feature matrix inside a single history DataFrame (ds <= last_target)."""
    assert context_length % 96 == 0 and context_length >= 288, f"context_length={context_length} must be >=288 and multiple of 96"
    ctx_days = context_length // 96
    n = len(target_idx)
    y_arr = hist["y"].to_numpy(dtype=float)
    nwp_g = hist["nwp_globalirrad"].to_numpy(dtype=float) if use_nwp else None
    ds = pd.DatetimeIndex(hist["ds"])

    # 1. Pure-history same-slot lags within context (lag_1d, lag_2d, lag_3d: valid for all D >= 3)
    slot_in_day = (lead - 1) % 96
    day_offset = (lead - 1) // 96
    lag1_idx = origin_idx + 1 + slot_in_day - 96
    lag2_idx = origin_idx + 1 + slot_in_day - 192
    lag3_idx = origin_idx + 1 + slot_in_day - 288
    assert np.all(lag1_idx <= origin_idx) and np.all(lag3_idx >= 0), "CAUSAL LEAK or insufficient lag context"

    cache_orig: dict[int, tuple] = {}
    s_mean = np.empty(n, dtype=float)
    s_med = np.empty(n, dtype=float)
    s_std = np.empty(n, dtype=float)
    s_min = np.empty(n, dtype=float)
    s_max = np.empty(n, dtype=float)
    w_mean = np.empty(n, dtype=float)
    w_max = np.empty(n, dtype=float)
    w_std = np.empty(n, dtype=float)
    last_diff = np.empty(n, dtype=float)
    half_diff = np.empty(n, dtype=float)
    ctx_nwp_mean = np.empty(n, dtype=float) if use_nwp else None
    ctx_eff = np.empty(n, dtype=float) if use_nwp else None

    for i in range(n):
        o_int = int(origin_idx[i])
        if o_int not in cache_orig:
            stats = _ctx_slot_stats_for_origin(y_arr, o_int, ctx_days)
            if use_nwp and nwp_g is not None:
                start = o_int - context_length + 1
                g_ctx = nwp_g[start : o_int + 1]
                g_mean = float(g_ctx.mean())
                g_sum = float(g_ctx.sum())
                y_sum = float(y_arr[start : o_int + 1].sum())
                eff = y_sum / max(g_sum, 100.0)
                cache_orig[o_int] = (*stats, g_mean, eff)
            else:
                cache_orig[o_int] = stats
        st = cache_orig[o_int]
        sl = int(slot_in_day[i])
        s_mean[i] = st[0][sl]
        s_med[i] = st[1][sl]
        s_std[i] = st[2][sl]
        s_min[i] = st[3][sl]
        s_max[i] = st[4][sl]
        w_mean[i] = st[5]
        w_max[i] = st[6]
        w_std[i] = st[7]
        last_diff[i] = st[8]
        half_diff[i] = st[9]
        if use_nwp and ctx_nwp_mean is not None and ctx_eff is not None:
            ctx_nwp_mean[i] = st[10]
            ctx_eff[i] = st[11]

    # 2. Solar diurnal & annual harmonics
    t_ds = ds[target_idx]
    tod = (t_ds.hour * 60 + t_ds.minute) / 1440.0
    doy = t_ds.dayofyear / 365.25
    feats: list[np.ndarray] = [
        y_arr[lag1_idx],
        y_arr[lag2_idx],
        y_arr[lag3_idx],
        s_mean, s_med, s_std, s_min, s_max,
        w_mean, w_max, w_std, last_diff, half_diff,
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
        np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
        np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy),
    ]

    # 3. Optional known-future NWP features + context NWP calibration features
    if use_nwp and nwp_g is not None and ctx_nwp_mean is not None and ctx_eff is not None:
        feats.extend([hist[c].to_numpy(dtype=float)[target_idx] for c in nwp_cols])
        day_start = origin_idx + 1 + day_offset * 96
        day_mean = np.empty(n, dtype=float)
        day_max = np.empty(n, dtype=float)
        day_std = np.empty(n, dtype=float)
        cache_day: dict[int, tuple[float, float, float]] = {}
        max_len = len(nwp_g)
        for i, s0 in enumerate(day_start):
            s_int = int(s0)
            if s_int not in cache_day:
                seg = nwp_g[s_int : min(s_int + 96, max_len)]
                cache_day[s_int] = (float(seg.mean()), float(seg.max()), float(seg.std()))
            day_mean[i], day_max[i], day_std[i] = cache_day[s_int]
        target_ratio = day_mean / np.maximum(ctx_nwp_mean, 10.0)
        eff_pred = hist["nwp_globalirrad"].to_numpy(dtype=float)[target_idx] * ctx_eff
        feats.extend([day_mean, day_max, day_std, ctx_nwp_mean, ctx_eff, target_ratio, eff_pred])

    # 4. Lead step index
    feats.append(lead.astype(float))
    return np.column_stack(feats)


def _build_context_features_for_forecast(
    past: pd.DataFrame,
    future_uid: pd.DataFrame,
    nwp_cols: tuple[str, ...],
    *,
    context_length: int = 672,
    use_nwp: bool = True,
) -> np.ndarray:
    """Strictly causal feature matrix for forecasting h future steps from exact last context_length points."""
    assert context_length % 96 == 0 and context_length >= 288
    ctx_days = context_length // 96
    h = len(future_uid)
    n_past = len(past)
    assert n_past >= context_length, f"past length {n_past} < context_length {context_length}"

    past_ctx = past.iloc[-context_length:]
    y_ctx = past_ctx["y"].to_numpy(dtype=float)
    mat = y_ctx.reshape(ctx_days, 96)

    lead = np.arange(1, h + 1, dtype=int)
    slot_in_day = (lead - 1) % 96

    # Same-slot lags (always inside past_ctx because ctx_days >= 3)
    lag1 = mat[-1, slot_in_day]
    lag2 = mat[-2, slot_in_day]
    lag3 = mat[-3, slot_in_day]

    # D-day same-slot stats
    s_mean = mat.mean(axis=0)[slot_in_day]
    s_med = np.median(mat, axis=0)[slot_in_day]
    s_std = mat.std(axis=0)[slot_in_day]
    s_min = mat.min(axis=0)[slot_in_day]
    s_max = mat.max(axis=0)[slot_in_day]

    # D-day window scalars
    win_mean = float(mat.mean())
    win_max = float(mat.max())
    win_std = float(mat.std())
    last_diff = float(mat[-1].mean() - win_mean)
    half = max(1, ctx_days // 2)
    half_diff = float(mat[half:].mean() - mat[:half].mean())

    t_ds = pd.DatetimeIndex(future_uid["ds"])
    tod = (t_ds.hour * 60 + t_ds.minute) / 1440.0
    doy = t_ds.dayofyear / 365.25

    feats: list[np.ndarray] = [
        lag1, lag2, lag3,
        s_mean, s_med, s_std, s_min, s_max,
        np.full(h, win_mean), np.full(h, win_max), np.full(h, win_std),
        np.full(h, last_diff), np.full(h, half_diff),
        np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
        np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
        np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy),
    ]

    if use_nwp:
        feats.extend([future_uid[c].to_numpy(dtype=float) for c in nwp_cols])
        nwp_fut = future_uid["nwp_globalirrad"].to_numpy(dtype=float)
        day_mean = np.empty(h, dtype=float)
        day_max = np.empty(h, dtype=float)
        day_std = np.empty(h, dtype=float)
        for k in range(0, h, 96):
            seg = nwp_fut[k : min(k + 96, h)]
            day_mean[k : min(k + 96, h)] = float(seg.mean())
            day_max[k : min(k + 96, h)] = float(seg.max())
            day_std[k : min(k + 96, h)] = float(seg.std())
        g_ctx = past_ctx["nwp_globalirrad"].to_numpy(dtype=float)
        ctx_nwp_mean = float(g_ctx.mean())
        ctx_eff = float(y_ctx.sum()) / max(float(g_ctx.sum()), 100.0)
        target_ratio = day_mean / max(ctx_nwp_mean, 10.0)
        eff_pred = nwp_fut * ctx_eff
        feats.extend([
            day_mean, day_max, day_std,
            np.full(h, ctx_nwp_mean),
            np.full(h, ctx_eff),
            target_ratio,
            eff_pred,
        ])

    feats.append(lead.astype(float))
    return np.column_stack(feats)


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (used by q3_agy/eval_q2_transfer.py)
# ---------------------------------------------------------------------------
def _build_features_from_history(
    hist: pd.DataFrame,
    origin_idx: np.ndarray,
    target_idx: np.ndarray,
    lead: np.ndarray,
    nwp_cols: tuple[str, ...],
) -> np.ndarray:
    return _build_context_features_from_history(
        hist, origin_idx, target_idx, lead, nwp_cols, context_length=672, use_nwp=True
    )


def _build_features_for_forecast(
    past: pd.DataFrame,
    future_uid: pd.DataFrame,
    nwp_cols: tuple[str, ...],
) -> np.ndarray:
    return _build_context_features_for_forecast(
        past, future_uid, nwp_cols, context_length=672, use_nwp=True
    )


def _sample_window_indices(
    min_hist: int, n_total: int, h: int, step: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    raise ValueError(f"Unknown estimator kind: {kind}")


# ---------------------------------------------------------------------------
# Context-length-exact Theta adapter (pure history statistical decomposition)
# ---------------------------------------------------------------------------
class FittedContextThetaAdapter:
    """Calls statsforecast.models.Theta strictly on the last context_length points."""

    def __init__(self, source: ContextThetaWindowAdapter):
        self.source = source
        self.alias = source.alias
        self.capabilities = source.capabilities
        self.audit = ModelAudit()

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        del freq
        ctx = self.source.context_length
        h = horizon(window)
        outputs = []
        for uid, future_uid in window.future_covariates.groupby("unique_id", sort=False):
            past = window.history.loc[window.history.unique_id == uid].sort_values("ds")
            y_ctx = past["y"].to_numpy(dtype=float)[-ctx:]
            mdl = SFTheta(
                season_length=self.source.season_length,
                decomposition_type=self.source.decomposition_type,
            )
            pred = np.asarray(mdl.forecast(y=y_ctx, h=h)["mean"], dtype=float)
            frame = future_uid.sort_values("ds").loc[:, list(KEY_COLUMNS)].copy()
            frame[self.alias] = pred
            outputs.append(frame)
        self.audit.predictions.append(dict(origin=window.origin, h=h))
        return pd.concat(outputs, ignore_index=True)


class ContextThetaWindowAdapter:
    """Fixed statistical Theta adapter respecting exact input window length D days."""

    fit_on_full_history = True

    def __init__(
        self,
        *,
        alias: str = "Theta",
        season_length: int = 96,
        context_length: int = 576,
        decomposition_type: str = "additive",
    ):
        self.alias = alias
        self.season_length = int(season_length)
        self.context_length = int(context_length)
        self.decomposition_type = decomposition_type
        self.capabilities = ModelCapabilities(
            uses_historical_covariates=False,
            uses_future_covariates=False,
            requires_future_covariates_in_history=False,
            required_future_covariate_cols=(),
            min_history=self.context_length,
            context_length=self.context_length,
            tuning_mode="fixed",
            update_mode="frozen",
            supported_update_modes=("frozen",),
        )

    def get_params(self) -> dict[str, Any]:
        return dict(
            season_length=self.season_length,
            context_length=self.context_length,
            decomposition_type=self.decomposition_type,
        )

    def fit_frozen(self, window: ForecastWindow, freq: str) -> FittedContextThetaAdapter:
        del freq
        fitted = FittedContextThetaAdapter(self)
        fitted.audit.fitted(window.history)
        return fitted

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        return self.fit_frozen(window, freq).forecast(window, freq)


# ---------------------------------------------------------------------------
# Generalized context-aware Ridge / LGBM adapters (both pure-history & NWP)
# ---------------------------------------------------------------------------
class FittedContextWindowAdapter:
    """Frozen model fitted once per phase; only exact D-day context window slides forward."""

    def __init__(self, source: FixedContextWindowAdapter, estimators: dict[Any, Any]):
        self.source = source
        self.estimators = estimators
        self.alias = source.alias
        self.capabilities = source.capabilities
        self.audit = ModelAudit()

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        del freq
        ctx = self.source.capabilities.context_length or 672
        outputs = []
        for uid, future_uid in window.future_covariates.groupby("unique_id", sort=False):
            past = window.history.loc[window.history.unique_id == uid].sort_values("ds")
            future_uid = future_uid.sort_values("ds")
            X_fut = _build_context_features_for_forecast(
                past,
                future_uid,
                self.source.future_covariate_cols,
                context_length=ctx,
                use_nwp=self.source.use_nwp,
            )
            pred = np.clip(self.estimators[uid].predict(X_fut), 0.0, None)
            frame = future_uid.loc[:, list(KEY_COLUMNS)].copy()
            frame[self.alias] = pred
            outputs.append(frame)
        self.audit.predictions.append(dict(origin=window.origin, h=horizon(window)))
        return pd.concat(outputs, ignore_index=True)


class FixedContextWindowAdapter:
    """Fixed-hyperparameter adapter returned by tune()."""

    fit_on_full_history = True

    def __init__(
        self,
        *,
        kind: str,
        params: dict[str, Any],
        use_nwp: bool,
        future_covariate_cols: tuple[str, ...],
        alias: str,
        step_size: int = 96,
        context_length: int = 672,
    ):
        self.kind = kind
        self.params = dict(params)
        self.use_nwp = bool(use_nwp)
        self.future_covariate_cols = tuple(future_covariate_cols) if use_nwp else ()
        self.alias = alias
        self.step_size = int(step_size)
        self.capabilities = ModelCapabilities(
            uses_historical_covariates=False,
            uses_future_covariates=self.use_nwp,
            requires_future_covariates_in_history=self.use_nwp,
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
            use_nwp=self.use_nwp,
            future_covariate_cols=self.future_covariate_cols,
            step_size=self.step_size,
            context_length=self.capabilities.context_length,
        )

    def fit_frozen(self, window: ForecastWindow, freq: str) -> FittedContextWindowAdapter:
        del freq
        h = horizon(window)
        ctx = self.capabilities.context_length or 672
        estimators = {}
        for uid, past in window.history.groupby("unique_id", sort=False):
            past = past.sort_values("ds").reset_index(drop=True)
            o_idx, t_idx, lead = _sample_window_indices(ctx, len(past), h, self.step_size)
            X_fit = _build_context_features_from_history(
                past,
                o_idx,
                t_idx,
                lead,
                self.future_covariate_cols,
                context_length=ctx,
                use_nwp=self.use_nwp,
            )
            y_fit = past["y"].to_numpy(dtype=float)[t_idx]
            mdl = _make_estimator(self.kind, self.params)
            mdl.fit(X_fit, y_fit)
            estimators[uid] = mdl
        fitted = FittedContextWindowAdapter(self, estimators)
        fitted.audit.fitted(window.history)
        return fitted

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        return self.fit_frozen(window, freq).forecast(window, freq)


class _BaseAutoContextWindowAdapter:
    """Base class implementing train-only 3-fold expanding-window CV tuning."""

    fit_on_full_history = True

    def __init__(
        self,
        *,
        kind: str,
        grid: list[dict[str, Any]],
        use_nwp: bool,
        future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
        alias: str,
        context_length: int = 672,
    ):
        self.kind = kind
        self.grid = grid
        self.use_nwp = bool(use_nwp)
        self.future_covariate_cols = tuple(future_covariate_cols) if use_nwp else ()
        self.alias = alias
        self.inner_n_windows = 3
        self.inner_step_size: int | None = 96
        self.metric = "mae"
        self.seasonality = 96
        self.selection_log: list[NWPTuningDecision] = []
        self.capabilities = ModelCapabilities(
            uses_historical_covariates=False,
            uses_future_covariates=self.use_nwp,
            requires_future_covariates_in_history=self.use_nwp,
            required_future_covariate_cols=self.future_covariate_cols,
            min_history=context_length,
            context_length=context_length,
            tuning_mode="native",
            update_mode="frozen",
            supported_update_modes=("frozen",),
        )

    def minimum_training_history(self, h: int) -> int:
        return max(self.capabilities.context_length or 672, 2 * 96 + h + 1)

    def tune(self, window: ForecastWindow, freq: str) -> FixedContextWindowAdapter:
        del freq
        h = horizon(window)
        step = self.inner_step_size or 96
        ctx = self.capabilities.context_length or 672
        hist = window.history.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        past = hist.sort_values("ds").reset_index(drop=True)
        n_total = len(past)
        o_tr, t_tr, l_tr = _sample_window_indices(ctx, n_total, h, step)
        X_tr = _build_context_features_from_history(
            past,
            o_tr,
            t_tr,
            l_tr,
            self.future_covariate_cols,
            context_length=ctx,
            use_nwp=self.use_nwp,
        )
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
                context_length=ctx,
            )
        ]
        return FixedContextWindowAdapter(
            kind=self.kind,
            params=best_params,
            use_nwp=self.use_nwp,
            future_covariate_cols=self.future_covariate_cols,
            alias=self.alias,
            step_size=step,
            context_length=ctx,
        )

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        return self.tune(window, freq).forecast(window, freq)


class AutoRidgeHistWindowAdapter(_BaseAutoContextWindowAdapter):
    """Pure-history regularized linear regression strictly using D-day context window."""

    def __init__(self, *, alias: str = "RidgeHist", context_length: int = 576):
        super().__init__(
            kind="ridge",
            grid=[{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 500.0)],
            use_nwp=False,
            future_covariate_cols=(),
            alias=alias,
            context_length=context_length,
        )


class AutoLGBMHistWindowAdapter(_BaseAutoContextWindowAdapter):
    """Pure-history L1 gradient boosted trees strictly using D-day context window."""

    def __init__(self, *, alias: str = "LGBMHist", context_length: int = 576):
        super().__init__(
            kind="lgbm",
            grid=[
                {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "n_estimators": 220},
            ],
            use_nwp=False,
            future_covariate_cols=(),
            alias=alias,
            context_length=context_length,
        )


class AutoRidgeNWPWindowAdapter(_BaseAutoContextWindowAdapter):
    """Weather-aware regularized linear regression complying with Agentic Workflow."""

    def __init__(
        self,
        *,
        future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
        alias: str = "RidgeNWP",
        context_length: int = 672,
    ):
        super().__init__(
            kind="ridge",
            grid=[{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 500.0)],
            use_nwp=True,
            future_covariate_cols=future_covariate_cols,
            alias=alias,
            context_length=context_length,
        )


class AutoLGBMNWPWindowAdapter(_BaseAutoContextWindowAdapter):
    """Weather-aware L1 gradient boosted trees complying with Agentic Workflow."""

    def __init__(
        self,
        *,
        future_covariate_cols: tuple[str, ...] = DEFAULT_NWP_COLS,
        alias: str = "LGBMNWP",
        context_length: int = 672,
    ):
        super().__init__(
            kind="lgbm",
            grid=[
                {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "n_estimators": 220},
                {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "n_estimators": 220},
            ],
            use_nwp=True,
            future_covariate_cols=future_covariate_cols,
            alias=alias,
            context_length=context_length,
        )
