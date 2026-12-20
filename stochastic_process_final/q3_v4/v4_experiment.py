"""V4 Stage-1 experiment, restricted to the validated 2025-01..11 byte ranges.

The implementation keeps the v3 physical feature contract and adds a causal
three-state HMM.  The HMM is fitted with three independent station sequences;
target-day HMM features use only the previous seven observed days plus the
target-day NWP marginal likelihood.  December is never opened.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import sys
import time
import warnings
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning,
                        message="X does not have valid feature names")

HERE = Path(__file__).resolve().parent
OUT = HERE
ROOT = HERE.parent
BOOST = ROOT / "q3_boost"
sys.path.insert(0, str(BOOST))
import v3_experiment as v3

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
    LIGHTGBM_ERROR = None
except Exception as exc:  # pragma: no cover
    LIGHTGBM_AVAILABLE = False
    LIGHTGBM_ERROR = repr(exc)

SEED = 42
DAY = v3.DAY
SITES = v3.SITES
CAPS = v3.CAPS
FOLDS = v3.FOLD_STARTS
F5_START = v3.F5_START
CANDIDATES = ("V1", "V2", "V3", "V4", "V5", "V6")
DIAGNOSTICS = ("A0_D4_Ref", "X1_BayesAnchor_Only", "X2_V4_PlusAft",
               "X3_LGBM_HMM3", "X5_PrefixOnly_HMM3", "X6_ExactL1_Sanity")
PRIORITY = {name: i for i, name in enumerate(CANDIDATES)}
B_BOOT = 2000
HMM_K = 3
HMM_REG = 1e-3
HMM_MAX_ITERS = 30
HMM_ENTROPY_LIMIT = 0.85 * math.log(3.0)


def checked_frames():
    """Read only the three validated train.csv byte ranges."""
    path = ROOT / "Wanxiang_PV_Student" / "train.csv"
    if path.stat().st_size != 6464878:
        raise ValueError("unexpected train.csv size; refusing to widen read scope")
    frames, scope = {}, {}
    with path.open("rb", buffering=0) as handle:
        header = handle.read(65)
        for site in SITES:
            start, stop, digest = v3.SLICES[site]
            handle.seek(start)
            raw = handle.read(stop - start)
            got = hashlib.sha256(raw).hexdigest()
            if got != digest:
                raise ValueError(f"{site}: validated byte range changed")
            frame = pd.read_csv(io.BytesIO(header + raw), parse_dates=["time"])
            if not pd.DatetimeIndex(frame.time).equals(v3.GRID):
                raise ValueError(f"{site}: validated grid mismatch")
            if not frame.site.eq(site).all() or not frame.capacity_mw.eq(CAPS[site]).all():
                raise ValueError(f"{site}: site/capacity mismatch")
            if frame.time.max() > v3.END or frame.isna().any().any():
                raise ValueError(f"{site}: scope or missing-value failure")
            frames[site] = frame
            scope[site] = dict(byte_start=start, byte_stop=stop,
                               byte_sha256=got, rows=int(len(frame)),
                               min_time=str(frame.time.min()),
                               max_time=str(frame.time.max()))
    return frames, scope


def day_frame(frame, day):
    return frame.iloc[day * DAY:(day + 1) * DAY].copy()


def history_frame(frame, day):
    if day < 7 or len(frame.iloc[(day - 7) * DAY:day * DAY]) != 7 * DAY:
        raise ValueError("history must contain exactly 672 rows")
    return frame.iloc[(day - 7) * DAY:day * DAY].copy()


def forecast_frame(frame, day):
    out = day_frame(frame, day)[v3.old_c.FORECAST].copy()
    if len(out) != DAY:
        raise ValueError("forecast must contain exactly 96 rows")
    return out


def normalized_scores(pred, truth, cap):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))) / cap * 100.0)


class SmoothL1IRLS:
    """Deterministic smooth-L1 approximation used only for V1/V3."""

    def __init__(self, delta=1e-4, alpha=1e-4, steps=25):
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.steps = int(steps)

    def fit(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite IRLS input")
        self.mean_ = x.mean(0)
        self.scale_ = x.std(0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(z)), z])
        w = np.ones(len(z))
        reg = np.eye(design.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
        for _ in range(self.steps):
            resid = design @ coef - y
            w = 1.0 / np.sqrt(resid * resid + self.delta * self.delta)
            lhs = design.T @ (w[:, None] * design) + reg
            rhs = design.T @ (w * y)
            coef = np.linalg.solve(lhs, rhs)
        self.coef_ = coef
        return self

    def predict(self, x):
        x = np.asarray(x, float)
        z = (x - self.mean_) / self.scale_
        return np.column_stack([np.ones(len(z)), z]) @ self.coef_


def _daily_z(frame, astro):
    rows = []
    nday = len(frame) // DAY
    for day in range(nday):
        cur = day_frame(frame, day)
        ghi = cur.lmd_ghi.to_numpy(float)
        nwp = cur.nwp_ghi.to_numpy(float)
        clear = v3.astro_grid(astro, cur.time)
        denom = max(float(clear.mean()), 100.0)
        rows.append([
            ghi.sum() / max(float(clear.sum()), 1000.0),
            np.std(np.diff(ghi)) / denom,
            nwp.sum() / max(float(clear.sum()), 1000.0),
            np.std(np.diff(nwp)) / denom,
        ])
    return np.asarray(rows, float)


def _forecast_z(forecast, astro):
    clear = v3.astro_grid(astro, forecast.time)
    denom = max(float(clear.mean()), 100.0)
    ghi = forecast.nwp_ghi.to_numpy(float)
    return np.asarray([
        np.nan, np.nan,
        ghi.sum() / max(float(clear.sum()), 1000.0),
        np.std(np.diff(ghi)) / denom,
    ], float)


def _log_emission(z, mu, cov):
    out = []
    z = np.asarray(z, float)
    for k in range(HMM_K):
        c = (cov[k] + cov[k].T) / 2.0
        sign, logdet = np.linalg.slogdet(c)
        if sign <= 0:
            raise ValueError("HMM covariance is not positive definite")
        d = z - mu[k]
        out.append(-.5 * (4 * math.log(2 * math.pi) + logdet +
                          float(d @ np.linalg.solve(c, d))))
    return np.asarray(out)


def _normalize(v):
    s = float(np.sum(v))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("HMM probability normalization failed")
    return v / s


def _forward_backward(seq, pi, trans, mu, cov):
    tlen = len(seq)
    logs = np.vstack([_log_emission(z, mu, cov) for z in seq])
    alpha = np.zeros((tlen, HMM_K))
    scales = np.zeros(tlen)
    alpha[0] = pi * np.exp(logs[0] - np.max(logs[0]))
    scales[0] = alpha[0].sum()
    alpha[0] /= scales[0]
    for t in range(1, tlen):
        alpha[t] = (alpha[t - 1] @ trans) * np.exp(logs[t] - np.max(logs[t]))
        scales[t] = alpha[t].sum()
        alpha[t] /= scales[t]
    beta = np.ones((tlen, HMM_K))
    for t in range(tlen - 2, -1, -1):
        v = trans @ (np.exp(logs[t + 1] - np.max(logs[t + 1])) * beta[t + 1])
        beta[t] = v / max(scales[t + 1], 1e-300)
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    xis = []
    for t in range(tlen - 1):
        xi = alpha[t][:, None] * trans
        xi *= np.exp(logs[t + 1] - np.max(logs[t + 1]))[None, :] * beta[t + 1][None, :]
        xi /= max(xi.sum(), 1e-300)
        xis.append(xi)
    loglik = float(np.sum(np.log(np.maximum(scales, 1e-300))) +
                   np.sum(np.max(logs, axis=1)))
    return gamma, xis, loglik


class ThreeStateHMM:
    def __init__(self, sequences):
        self.sequences = [np.asarray(x, float) for x in sequences]
        self.fit()

    def fit(self):
        all_x = np.vstack(self.sequences)
        if not np.isfinite(all_x).all():
            raise ValueError("HMM input contains NaN/Inf")
        q1, q2 = np.quantile(all_x[:, 0], [1 / 3, 2 / 3])
        labels_all = np.clip(np.digitize(all_x[:, 0], [q1, q2]), 0, 2)
        mu = np.vstack([
            all_x[labels_all == k].mean(0) if np.any(labels_all == k)
            else np.mean(all_x, 0) for k in range(HMM_K)
        ])
        raw_cov = []
        for k in range(HMM_K):
            part = all_x[labels_all == k]
            c = np.cov(part, rowvar=False) if len(part) > 5 else np.cov(all_x, rowvar=False)
            c = np.atleast_2d(c).astype(float)
            if c.shape != (4, 4):
                c = np.eye(4)
            raw_cov.append(c)
        cov = np.asarray(raw_cov) + HMM_REG * np.eye(4)[None, :, :]
        trans = np.full((HMM_K, HMM_K), 0.1 / HMM_K)
        for seq in self.sequences:
            lab = np.clip(np.digitize(seq[:, 0], [q1, q2]), 0, 2)
            for a, b in zip(lab[:-1], lab[1:]):
                trans[a, b] += 1.0
        trans /= trans.sum(1, keepdims=True)
        pi = np.full(HMM_K, 1 / HMM_K)
        self.loglik_trace = []
        for _ in range(HMM_MAX_ITERS):
            gammas, xiall, ll = [], [], 0.0
            for seq in self.sequences:
                gamma, xis, loglik = _forward_backward(seq, pi, trans, mu, cov)
                gammas.append(gamma)
                xiall.append(xis)
                ll += loglik
            self.loglik_trace.append(float(ll))
            pi = np.mean([g[0] for g in gammas], axis=0)
            trans_num = np.full((HMM_K, HMM_K), 0.1)
            for xis in xiall:
                trans_num += np.sum(xis, axis=0)
            trans = trans_num / trans_num.sum(1, keepdims=True)
            weights = np.vstack(gammas)
            mu = (weights.T @ all_x) / np.maximum(weights.sum(0)[:, None], 1e-12)
            raw_cov = []
            for k in range(HMM_K):
                d = all_x - mu[k]
                c = (weights[:, k, None] * d).T @ d / max(weights[:, k].sum(), 1e-12)
                raw_cov.append(c)
            cov = np.asarray(raw_cov) + HMM_REG * np.eye(4)[None, :, :]
        order = np.argsort(mu[:, 0])
        inv = np.empty(HMM_K, int)
        inv[order] = np.arange(HMM_K)
        self.pi = pi[order]
        self.trans = trans[np.ix_(order, order)]
        self.mu = mu[order]
        self.raw_cov = np.asarray(raw_cov)[order]
        self.cov = np.asarray([(c + c.T) / 2.0 for c in cov[order]])
        self.inv_cov = np.asarray([np.linalg.inv(c) for c in self.cov])
        self.logdet_cov = np.asarray([np.linalg.slogdet(c)[1] for c in self.cov])
        fidx = [2, 3]
        self.cov_f = np.asarray([c[np.ix_(fidx, fidx)] for c in self.cov])
        self.inv_cov_f = np.asarray([np.linalg.inv(c) for c in self.cov_f])
        self.logdet_cov_f = np.asarray([np.linalg.slogdet(c)[1] for c in self.cov_f])
        self.gamma_train = []
        self.labels_train = []
        for seq in self.sequences:
            gamma, _, _ = _forward_backward(seq, self.pi, self.trans, self.mu, self.cov)
            self.gamma_train.append(gamma)
            self.labels_train.append(np.argmax(gamma, axis=1))

    def posterior(self, history_z, forecast_z):
        if len(history_z) != 7:
            raise ValueError("HMM forward filter requires exactly seven history days")
        alpha = self.pi.copy()
        for z in history_z:
            logs = []
            for k in range(HMM_K):
                d = np.asarray(z) - self.mu[k]
                logs.append(-.5 * (4 * math.log(2 * math.pi) +
                                   self.logdet_cov[k] +
                                   float(d @ self.inv_cov[k] @ d)))
            logs = np.asarray(logs)
            alpha = _normalize((alpha @ self.trans) *
                               np.exp(logs - np.max(logs)))
        prior = _normalize(alpha @ self.trans)
        f = np.asarray([forecast_z[2], forecast_z[3]], float)
        log_likes = []
        for k in range(HMM_K):
            d = f - self.mu[k][[2, 3]]
            log_likes.append(-.5 * (2 * math.log(2 * math.pi) +
                                    self.logdet_cov_f[k] +
                                    float(d @ self.inv_cov_f[k] @ d)))
        log_likes = np.asarray(log_likes)
        w = _normalize(prior * np.exp(log_likes - np.max(log_likes)))
        return w

    def feature(self, history_z, forecast_z, beta, forecast, astro):
        w = self.posterior(history_z, forecast_z)
        idx_y, idx_f = [0], [2, 3]
        f = np.asarray([forecast_z[2], forecast_z[3]], float)
        means, vars_ = [], []
        for k in range(HMM_K):
            sff = self.cov_f[k]
            syf = self.cov[k][np.ix_(idx_y, idx_f)]
            cm = self.mu[k][0] + (syf @ self.inv_cov_f[k] @
                                  (f - self.mu[k][idx_f])).item()
            cv = (self.cov[k][0, 0] -
                  (syf @ self.inv_cov_f[k] @ syf.T).item())
            means.append(cm)
            vars_.append(max(cv, 1e-12))
        lo, hi = -0.5, 2.0
        for _ in range(70):
            mid = (lo + hi) / 2
            cdf = sum(w[k] * .5 * (1 + math.erf(
                (mid - means[k]) / math.sqrt(2 * vars_[k]))) for k in range(HMM_K))
            if cdf < .5:
                lo = mid
            else:
                hi = mid
        kmed = (lo + hi) / 2
        k_nwp = float(forecast_z[2])
        clear = v3.astro_grid(astro, forecast.time)
        eff = np.maximum(clear, 100.0)
        scaled = np.clip(forecast.nwp_ghi.to_numpy(float) *
                         np.clip(kmed / max(k_nwp, .15), .35, 2.2),
                         0.0, 1.25 * eff)
        p_bayes = v3.pphys(beta, scaled, forecast.nwp_temp, forecast.time)
        p_nwp = v3.pphys(beta, forecast.nwp_ghi, forecast.nwp_temp, forecast.time)
        h = np.column_stack([
            np.full(DAY, w[0]), np.full(DAY, w[1]), np.full(DAY, w[2]),
            np.full(DAY, kmed), np.full(DAY, kmed - k_nwp),
            eff / 1000.0 * (kmed - k_nwp),
            p_bayes - p_nwp,
        ])
        h[forecast.nwp_ghi.to_numpy(float) <= 0, -1] = 0.0
        return h, dict(weights=w, k_bayes_med=float(kmed),
                       posterior_entropy=float(-np.sum(w * np.log(np.maximum(w, 1e-300)))))

    def audit(self, z_by_site, train_end):
        all_labels = np.concatenate(self.labels_train)
        overall = np.bincount(all_labels, minlength=HMM_K) / len(all_labels)
        site_share = {}
        site_emission = {}
        site_diag = {}
        for site, labels, seq in zip(SITES, self.labels_train,
                                     [z_by_site[s][:train_end] for s in SITES]):
            site_share[site] = (np.bincount(labels, minlength=HMM_K) /
                                max(len(labels), 1)).tolist()
            site_emission[site] = {}
            for k in range(HMM_K):
                part = seq[labels == k, 0]
                site_emission[site][str(k)] = float(part.mean()) if len(part) else None
            counts = np.zeros((HMM_K, HMM_K))
            for a, b in zip(labels[:-1], labels[1:]):
                counts[a, b] += 1
            trans = counts / np.maximum(counts.sum(1, keepdims=True), 1.0)
            site_diag[site] = np.diag(trans).tolist()
        raw_min, raw_cond, reg_min, reg_cond = [], [], [], []
        for c, r in zip(self.cov, self.raw_cov):
            raw_e = np.linalg.eigvalsh(r)
            reg_e = np.linalg.eigvalsh(c)
            raw_min.append(float(raw_e.min()))
            reg_min.append(float(reg_e.min()))
            raw_cond.append(float(np.linalg.cond(r)))
            reg_cond.append(float(np.linalg.cond(c)))
        means = self.mu[:, 0]
        audit = dict(overall_state_share=overall.tolist(),
                     station_state_share=site_share,
                     station_emission_k_day_lmd=site_emission,
                     station_transition_diagonal=site_diag,
                     shared_transition_diagonal=np.diag(self.trans).tolist(),
                     mu_k_day_lmd=means.tolist(),
                     mu_adjacent_diffs=np.diff(means).tolist(),
                     raw_cov_min_eigenvalue=raw_min,
                     raw_cov_condition=raw_cond,
                     regularized_cov_min_eigenvalue=reg_min,
                     regularized_cov_condition=reg_cond,
                     em_loglik_first=float(self.loglik_trace[0]),
                     em_loglik_last=float(self.loglik_trace[-1]))
        audit["passed"] = bool(
            np.isfinite(np.asarray(self.mu)).all() and
            np.isfinite(np.asarray(self.cov)).all() and
            np.all(overall >= .05) and
            all(np.all(np.asarray(site_share[s]) >= .03) for s in SITES) and
            np.all(np.diff(means) >= .10) and
            np.all(np.diag(self.trans) >= .25) and
            np.all(np.asarray(raw_min) > 1e-6) and
            np.all(np.asarray(raw_cond) <= 1e5) and
            np.all(np.asarray(reg_min) >= 1e-3) and
            np.all(np.asarray(reg_cond) <= 1e6))
        return audit


def fit_hmm_for_fold(frames, fits, train_end):
    z_by_site = {s: _daily_z(frames[s], fits[s]["astro"]) for s in SITES}
    hmm = ThreeStateHMM([z_by_site[s][:train_end] for s in SITES])
    audit = hmm.audit(z_by_site, train_end)
    return hmm, z_by_site, audit


def hmm_for_day(frame, fit, hmm, z_by_site, day):
    if day < 7:
        raise ValueError("HMM target day requires seven history days")
    history = history_frame(frame, day)
    forecast = forecast_frame(frame, day)
    hz = z_by_site[fit["site"]][day - 7:day]
    fz = _forecast_z(forecast, fit["astro"])
    h, info = hmm.feature(hz, fz, fit["beta"], forecast, fit["astro"])
    return h, info


def build_day_features(frame, fit, hmm, z_by_site, day, with_hmm=True,
                       with_err=True):
    history = history_frame(frame, day)
    forecast = forecast_frame(frame, day)
    x = v3.make_x(forecast, history, fit["astro"], fit["beta"])
    one = np.zeros((DAY, 3))
    one[:, SITES.index(fit["site"])] = 1.0
    base = np.column_stack([x["full"], x["mark"], one])
    h = None
    info = None
    if with_hmm:
        h, info = hmm_for_day(frame, fit, hmm, z_by_site, day)
        base = np.column_stack([base, h])
    if with_err:
        base = np.column_stack([base, x["err"]])
    truth = day_frame(frame, day)
    prev = day_frame(frame, day - 1)
    prev_clear = v3.astro_grid(fit["astro"], prev.time)
    prev_k = prev.lmd_ghi.to_numpy(float) / np.maximum(prev_clear, 100.0)
    aft_mask = (prev.time.dt.hour.to_numpy() >= 12) & (
        prev.time.dt.hour.to_numpy() < 15)
    aft_k = float(np.mean(prev_k[aft_mask]))
    h_aft = np.column_stack([np.full(DAY, aft_k),
                             np.full(DAY, aft_k - float(x["meta"]["kday"]))])
    return dict(x=base, x_full=x["full"], mark=x["mark"], err=x["err"],
                aft=h_aft, hmm=h, hmm_info=info, p=x["full"][:, 0],
                g=forecast.nwp_ghi.to_numpy(float) / 1000.0,
                obs=truth.lmd_ghi.to_numpy(float) / 1000.0,
                y=truth.power_mw.to_numpy(float) / float(truth.capacity_mw.iloc[0]),
                forecast=forecast, truth=truth)


def fit_hgb(x, target, old=False):
    if old:
        params = dict(loss="absolute_error", max_iter=120, max_leaf_nodes=12,
                      min_samples_leaf=45, learning_rate=.06,
                      l2_regularization=1.0, early_stopping=False,
                      random_state=SEED)
    else:
        params = dict(loss="absolute_error", max_iter=180, max_leaf_nodes=15,
                      min_samples_leaf=60, learning_rate=.05,
                      l2_regularization=1.0, early_stopping=False,
                      random_state=SEED)
    return HistGradientBoostingRegressor(**params).fit(x, target)


def fit_fold_models(frames, start_day, use_prefix=False):
    fits = {}
    for site in SITES:
        train = frames[site].iloc[:start_day * DAY]
        fits[site] = dict(site=site, astro=v3.fit_astro(train),
                          beta=v3.fit_phys(train)[0])
    full_hmm, z_by_site, hmm_audit = fit_hmm_for_fold(frames, fits, start_day)
    rows = {name: [] for name in ("v1", "v2", "v3", "v4", "v5",
                                  "a0", "x2", "x3")}
    targets = {name: [] for name in ("ghi", "resid")}
    hpost = []
    for site in SITES:
        frame = frames[site]
        day_iter = range(7, start_day)
        if use_prefix:
            day_iter = range(37, start_day)
        for day in day_iter:
            rec = build_day_features(frame, fits[site], full_hmm, z_by_site, day,
                                     with_hmm=True, with_err=True)
            # For X5 training, replace HMM features by the strict prefix-only
            # model fitted before the current 30-day segment.
            if use_prefix:
                raise RuntimeError("prefix training features are built separately")
            base = np.column_stack([rec["x_full"], rec["mark"],
                                    np.tile(np.eye(3)[SITES.index(site)], (DAY, 1))])
            h = rec["hmm"]
            v3x = np.column_stack([base, h])
            v5x = np.column_stack([v3x, rec["err"]])
            rows["v1"].append(base)
            rows["v2"].append(base)
            rows["v3"].append(v3x)
            rows["v4"].append(v3x)
            rows["v5"].append(v5x)
            rows["a0"].append(base)
            rows["x2"].append(np.column_stack([v3x, rec["aft"]]))
            rows["x3"].append(v3x)
            targets["ghi"].append(rec["obs"] - rec["g"])
            targets["resid"].append(rec["y"] - rec["p"])
            hpost.append(rec["hmm_info"])
    x1 = np.vstack(rows["v1"]); x2 = np.vstack(rows["v2"])
    x3 = np.vstack(rows["v3"]); x5 = np.vstack(rows["v5"])
    yghi = np.concatenate(targets["ghi"]); yres = np.concatenate(targets["resid"])
    model_fit_seconds = {}
    models = {}
    t_fit = time.perf_counter()
    models["V1"] = (SmoothL1IRLS().fit(x1, yghi), "ghi", "v1")
    model_fit_seconds["V1"] = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    models["V2"] = (fit_hgb(x2, yres), "resid", "v2")
    model_fit_seconds["V2"] = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    models["V3"] = (SmoothL1IRLS().fit(x3, yghi), "ghi", "v3")
    model_fit_seconds["V3"] = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    models["V4"] = (fit_hgb(x3, yres), "resid", "v4")
    model_fit_seconds["V4"] = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    models["V5"] = (fit_hgb(x5, yres), "resid", "v5")
    model_fit_seconds["V5"] = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    models["A0_D4_Ref"] = (fit_hgb(x2, yres, old=True), "resid", "v2")
    model_fit_seconds["A0_D4_Ref"] = time.perf_counter() - t_fit
    # X2 is V4's learner on V4 input plus the two fixed afternoon columns.
    xa = np.vstack(rows["x2"])
    t_fit = time.perf_counter()
    models["X2_V4_PlusAft"] = (fit_hgb(xa, yres), "resid", "x2")
    model_fit_seconds["X2_V4_PlusAft"] = time.perf_counter() - t_fit
    if LIGHTGBM_AVAILABLE:
        t_fit = time.perf_counter()
        models["X3_LGBM_HMM3"] = (LGBMRegressor(
            objective="regression_l1", n_estimators=220, num_leaves=15,
            min_child_samples=60, learning_rate=.05, subsample=.8,
            subsample_freq=1, colsample_bytree=.8, reg_lambda=1.0,
            random_state=SEED, n_jobs=1, verbosity=-1).fit(x3, yres),
            "resid", "v3")
        model_fit_seconds["X3_LGBM_HMM3"] = time.perf_counter() - t_fit
    return dict(fits=fits, hmm=full_hmm, z_by_site=z_by_site,
                hmm_audit=hmm_audit, models=models,
                train_hmm_info=hpost, train_rows=len(yres),
                model_fit_seconds=model_fit_seconds)


def prefix_training_features(frames, fits, start_day):
    """Build X5 training rows with 30-day strict prefix HMM chunks."""
    z_by_site = {s: _daily_z(frames[s], fits[s]["astro"]) for s in SITES}
    rows, ys = [], []
    for chunk_start in range(37, start_day, 30):
        chunk_stop = min(chunk_start + 30, start_day)
        model = ThreeStateHMM([z_by_site[s][:chunk_start] for s in SITES])
        for site in SITES:
            frame = frames[site]
            for day in range(chunk_start, chunk_stop):
                rec = build_day_features(frame, fits[site], model, z_by_site, day,
                                         with_hmm=True, with_err=True)
                base = np.column_stack([rec["x_full"], rec["mark"],
                                        np.tile(np.eye(3)[SITES.index(site)], (DAY, 1))])
                # X5 is the prefix-only causal audit paired to V4: keep the
                # learner, target, and feature set identical to V4.
                x = np.column_stack([base, rec["hmm"]])
                rows.append(x)
                ys.append(rec["y"] - rec["p"])
    if not rows:
        raise ValueError("X5 has no prefix-only training rows")
    return np.vstack(rows), np.concatenate(ys)


def predict_model(fold, frame, site, day, name):
    fit = fold["fits"][site]
    rec = build_day_features(frame, fit, fold["hmm"], fold["z_by_site"], day,
                             with_hmm=True, with_err=True)
    base = np.column_stack([rec["x_full"], rec["mark"],
                            np.tile(np.eye(3)[SITES.index(site)], (DAY, 1))])
    v3x = np.column_stack([base, rec["hmm"]])
    v5x = np.column_stack([v3x, rec["err"]])
    xmap = {
        "V1": base, "V2": base, "V3": v3x, "V4": v3x, "V5": v5x,
        "A0_D4_Ref": base, "X3_LGBM_HMM3": v3x,
        "X2_V4_PlusAft": np.column_stack([v3x, rec["aft"]]),
        "X5_PrefixOnly_HMM3": v3x,
    }
    p = rec["p"]
    forecast = rec["forecast"]
    cap = forecast.capacity_mw.to_numpy(float)
    def bounded(pred):
        out = np.clip(np.asarray(pred, float), 0.0, 1.0) * cap
        out[forecast.nwp_ghi.to_numpy(float) <= 0] = 0.0
        return out
    out = {}
    for model_name in ("V1", "V3"):
        model = fold["models"][model_name][0]
        ghi_hat = np.clip(rec["g"] + model.predict(xmap[model_name]), 0.0, None)
        pred = v3.pphys(fit["beta"], ghi_hat * 1000.0,
                        forecast.nwp_temp, forecast.time) * cap
        out[model_name] = bounded(pred / cap)
    for model_name in ("V2", "V4", "V5", "A0_D4_Ref",
                       "X2_V4_PlusAft", "X3_LGBM_HMM3",
                       "X5_PrefixOnly_HMM3"):
        if model_name not in fold["models"]:
            continue
        pred = fold["models"][model_name][0].predict(xmap[model_name]) + p
        out[model_name] = bounded(pred)
    # X1 is the zero-supervision Bayesian physical anchor.
    h = rec["hmm"]
    # Recompute the anchor through the stored HMM feature's last column:
    # p_bayes - p_nwp is H_hmm3[:, -1], so use the physical NWP anchor plus it.
    p_bayes = np.clip(p + h[:, -1], 0.0, 1.0)
    out["X1_BayesAnchor_Only"] = bounded(p_bayes)
    out["V6"] = bounded(.5 * out["V3"] / cap + .5 * out["V4"] / cap)
    return out, rec


def add_x5_fold(fold, frames, start_day):
    x, y = prefix_training_features(frames, fold["fits"], start_day)
    t_fit = time.perf_counter()
    fold["models"]["X5_PrefixOnly_HMM3"] = (fit_hgb(x, y), "resid", "x5")
    fold["model_fit_seconds"]["X5_PrefixOnly_HMM3"] = time.perf_counter() - t_fit


def evaluate_fold(fold_name, fold, frames, days):
    rows, infos = [], []
    for day in days:
        for site in SITES:
            pred, rec = predict_model(fold, frames[site], site, day, "V4")
            truth = rec["truth"].power_mw.to_numpy(float)
            cap = float(rec["truth"].capacity_mw.iloc[0])
            for model, values in pred.items():
                rows.append(dict(fold=fold_name, day=day,
                                 date=str(rec["truth"].time.iloc[0].date()),
                                 site=site, model=model,
                                 nMAE=normalized_scores(values, truth, cap),
                                 prediction_MW=values.tolist()))
            if rec["hmm_info"] is not None:
                infos.append(dict(fold=fold_name, day=day, site=site,
                                  entropy=rec["hmm_info"]["posterior_entropy"],
                                  max_weight=float(np.max(rec["hmm_info"]["weights"]))))
    return pd.DataFrame(rows), pd.DataFrame(infos)


def load_c6_baseline():
    base = {}
    for split, filename in (
        ("table_A", "v3_table_A_case.csv"),
        ("B1", "v3_table_B1_case.csv"),
        ("B2_all89", "v3_table_B2_all89_case.csv")):
        path = BOOST / filename
        df = pd.read_csv(path)
        if "fold" not in df or "date" not in df:
            raise ValueError(f"invalid frozen v3 baseline: {filename}")
        base[split] = df
    summary_path = BOOST / "v3_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    c6 = float(summary["table_A"]["scores"]["C6"])
    c6_b1 = float(summary["table_B"]["B1_12d"]["C6"])
    c6_b2 = float(summary["table_B"]["B2_all89"]["C6"])
    if abs(c6 - 2.9134) > 1e-4 or abs(c6_b1 - 2.8817) > 1e-4 or abs(c6_b2 - 2.4642) > 1e-4:
        raise AssertionError("frozen C6 displayed baseline mismatch")
    for split, value in (("table_A", c6), ("B1", c6_b1), ("B2_all89", c6_b2)):
        csv_score = float(base[split].query("model == 'C6'").nMAE.mean())
        if abs(csv_score - value) > 1e-9:
            raise AssertionError(f"frozen C6 {split} CSV/JSON mismatch")
    return base, dict(table_A=c6,
                      B1=c6_b1,
                      B2_all89=c6_b2,
                      exact_old=summary.get("exact_old"),
                      source="q3_boost/v3_summary.json and frozen daily CSV")


def combine_scores(new_case, c6_df, split):
    c6 = c6_df[split].copy()
    if split == "table_A":
        c6 = c6[c6.model.isin(["C6"])]
    else:
        c6 = c6[c6.model.isin(["C6"])]
    c6 = c6.rename(columns={"nMAE": "c6_nMAE"})
    keys = ["fold", "date", "site"]
    rows = new_case.merge(c6[keys + ["c6_nMAE"]], on=keys, how="left",
                          validate="many_to_one")
    if rows.c6_nMAE.isna().any():
        raise AssertionError(f"{split}: missing frozen C6 paired rows")
    return rows


def table_summary(case, split):
    part = case[case.split == split]
    daily = part.groupby(["model", "fold", "date"], as_index=False).agg(
        nMAE=("nMAE", "mean"), c6_nMAE=("c6_nMAE", "mean"))
    scores = daily.groupby("model").nMAE.mean().to_dict()
    folds = {m: daily[daily.model == m].groupby("fold").nMAE.mean().to_dict()
             for m in scores}
    sites = {m: part[part.model == m].groupby("site").nMAE.mean().to_dict()
             for m in scores}
    return daily, scores, folds, sites


def bootstrap_threshold(daily, models):
    folds = list(v3.FOLD_STARTS)
    deltas = {}
    for model in models:
        d = daily[daily.model == model].pivot_table(
            index=["fold", "date"], values="nMAE").sort_index()
        c = daily[daily.model == model].pivot_table(
            index=["fold", "date"], values="c6_nMAE").sort_index()
        delta = (d["nMAE"] - c["c6_nMAE"]).to_numpy().reshape(7, 25)
        deltas[model] = delta
    estimate = np.asarray([deltas[m].mean() for m in models])
    rng = np.random.default_rng(SEED)
    stars = np.empty((B_BOOT, len(models)))
    for b in range(B_BOOT):
        # Draw one synchronized set of within-fold 7-day blocks and reuse it
        # for every candidate. This preserves the paired comparison in both
        # Bonferroni and simultaneous upper bounds.
        fold_indices = []
        for _ in range(7):
            starts = rng.integers(0, 19, size=4)
            fold_indices.append(
                np.concatenate([np.arange(s, s + 7) for s in starts])[:25])
        for j, model in enumerate(models):
            blocks = [deltas[model][fold, fold_indices[fold]]
                      for fold in range(7)]
            stars[b, j] = np.mean(np.concatenate(blocks))
    q_bon = np.quantile(estimate[None, :] - stars, 1 - .05 / 6, axis=0)
    max_shift = np.max(estimate[None, :] - stars, axis=1)
    u_sim = estimate + np.quantile(max_shift, .95)
    return {m: dict(dbar_pp=float(estimate[i]),
                    q9917_star_pp=float(np.quantile(stars[:, i], 1 - .05 / 6)),
                    U_bonf_pp=float(estimate[i] + q_bon[i]),
                    U_sim_pp=float(u_sim[i]), bootstrap=B_BOOT)
            for i, m in enumerate(models)}


def gates(table_a, table_b1, table_b2, fold_scores, site_scores,
          boot, hmm_audits, prefix_pass, c6):
    out = {}
    for model in CANDIDATES:
        fs = fold_scores[model]
        early = np.mean([fs[f] - fold_scores["C6"][f]
                         for f in ("F1", "F2", "F3", "F4")]) < 0
        late = np.mean([fs[f] - fold_scores["C6"][f]
                        for f in ("F5", "F6", "F7")]) < 0
        hpass = (all(a["passed"] for a in hmm_audits.values())
                 if model in ("V3", "V4", "V5", "V6") else True)
        xpass = prefix_pass if model in ("V3", "V4", "V5", "V6") else True
        b = boot[model]
        station_a = {s: site_scores["table_A"][model][s] -
                     site_scores["table_A"]["C6"][s] for s in SITES}
        station_b = {s: site_scores["B2_all89"][model][s] -
                     site_scores["B2_all89"]["C6"][s] for s in SITES}
        out[model] = dict(
            gate1=bool(table_a[model] - c6["table_A"] <= -.08 and
                       b["U_bonf_pp"] < 0 and b["U_sim_pp"] < 0),
            gate2=bool(table_b1[model] < c6["B1"] and
                       table_b2[model] < c6["B2_all89"]),
            gate3=bool(sum(fold_scores[model][f] < fold_scores["C6"][f]
                           for f in v3.FOLD_STARTS) >= 5 and early and late),
            gate4=bool(all(v <= .03 for v in [*station_a.values(),
                                              *station_b.values()])),
            gate5=bool(hpass and xpass),
            hmm_audit_passed=bool(hpass),
            hmm_prefix_causality_passed=bool(xpass),
            all_five=bool(all([table_a[model] - c6["table_A"] <= -.08 and
                               b["U_bonf_pp"] < 0 and b["U_sim_pp"] < 0,
                               table_b1[model] < c6["B1"],
                               table_b2[model] < c6["B2_all89"],
                               sum(fold_scores[model][f] < fold_scores["C6"][f]
                                   for f in v3.FOLD_STARTS) >= 5 and early and late,
                               all(v <= .03 for v in [*station_a.values(),
                                                      *station_b.values()]),
                               hpass and xpass])),
            delta_table_A_pp=float(table_a[model] - c6["table_A"]),
            station_table_A_delta_pp=station_a,
            station_B2_delta_pp=station_b,
            early_mean_better=bool(early), late_mean_better=bool(late))
    return out


def x6_exact_l1(frames, fold, fold_name, start_day):
    # Exact L1 is deliberately limited to F1 and F5 as a sanity diagnostic.
    rows, yghi, yres = [], [], []
    for site in SITES:
        for day in range(7, start_day):
            rec = build_day_features(frames[site], fold["fits"][site], fold["hmm"],
                                     fold["z_by_site"], day, True, True)
            base = np.column_stack([rec["x_full"], rec["mark"],
                                    np.tile(np.eye(3)[SITES.index(site)], (DAY, 1))])
            v3x = np.column_stack([base, rec["hmm"]])
            rows.append((base, v3x))
            yghi.append(rec["obs"] - rec["g"])
            yres.append(rec["y"] - rec["p"])
    xb1 = np.vstack([r[0] for r in rows]); xb3 = np.vstack([r[1] for r in rows])
    yghi = np.concatenate(yghi); yres = np.concatenate(yres)
    exact1 = make_pipeline(
        StandardScaler(),
        QuantileRegressor(quantile=.5, alpha=1e-4, solver="highs-ipm")).fit(xb1, yghi)
    exact3 = make_pipeline(
        StandardScaler(),
        QuantileRegressor(quantile=.5, alpha=1e-4, solver="highs-ipm")).fit(xb3, yghi)
    # Compare coefficient-direction-independent fold scores on the dense window.
    pred1, pred3 = [], []
    for day in range(start_day + 7, start_day + 32):
        for site in SITES:
            rec = build_day_features(frames[site], fold["fits"][site], fold["hmm"],
                                     fold["z_by_site"], day, True, True)
            base = np.column_stack([rec["x_full"], rec["mark"],
                                    np.tile(np.eye(3)[SITES.index(site)], (DAY, 1))])
            v3x = np.column_stack([base, rec["hmm"]])
            cap = float(rec["truth"].capacity_mw.iloc[0])
            p1 = v3.pphys(fold["fits"][site]["beta"],
                          np.clip(rec["g"] + exact1.predict(base), 0, None) * 1000,
                          rec["forecast"].nwp_temp, rec["forecast"].time)
            p3 = v3.pphys(fold["fits"][site]["beta"],
                          np.clip(rec["g"] + exact3.predict(v3x), 0, None) * 1000,
                          rec["forecast"].nwp_temp, rec["forecast"].time)
            p1[rec["forecast"].nwp_ghi.to_numpy() <= 0] = 0
            p3[rec["forecast"].nwp_ghi.to_numpy() <= 0] = 0
            pred1.append(normalized_scores(p1 * cap, rec["truth"].power_mw, cap))
            pred3.append(normalized_scores(p3 * cap, rec["truth"].power_mw, cap))
    exact_gain = float(np.mean(pred3) - np.mean(pred1))
    return dict(fold=fold_name, exact_V1=float(np.mean(pred1)),
                exact_V3=float(np.mean(pred3)), exact_gain_pp=exact_gain,
                direction_consistent=bool(exact_gain <= 0),
                interpretation="Smooth-L1 IRLS under same features; not an exact-L1 equivalence claim")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    started = time.perf_counter()
    frames, scope = checked_frames()
    c6_csv, c6 = load_c6_baseline()
    folds, all_cases, all_infos = {}, [], []
    hmm_audits, fold_fit_seconds = {}, {}
    for name, start_day in FOLDS.items():
        print(f"[v4] fitting {name}", flush=True)
        t0 = time.perf_counter()
        fold = fit_fold_models(frames, start_day)
        add_x5_fold(fold, frames, start_day)
        fold_fit_seconds[name] = float(time.perf_counter() - t0)
        folds[name] = fold
        days = range(start_day + 7, start_day + 32)
        case, info = evaluate_fold(name, fold, frames, days)
        all_cases.append(case)
        all_infos.append(info)
        hmm_audits[name] = fold["hmm_audit"]
        print(f"[v4] {name} seconds={fold_fit_seconds[name]:.2f} "
              f"hmm_pass={fold['hmm_audit']['passed']}", flush=True)
    case_a = pd.concat(all_cases, ignore_index=True)
    info_a = pd.concat(all_infos, ignore_index=True)
    # F5 B1/B2 replay with the single frozen F5 model.
    b2_case, b2_info = evaluate_fold(
        "B2_all89", folds["F5"], frames, range(F5_START + 7, F5_START + 96))
    b1_days = list(range(F5_START + 7, F5_START + 96, 8))
    b1_case, b1_info = evaluate_fold("B1", folds["F5"], frames, b1_days)
    # Keep only candidate/diagnostic model rows and pair every table with C6.
    case_a = case_a[case_a.model.isin([*CANDIDATES, *DIAGNOSTICS])]
    b1_case = b1_case[b1_case.model.isin([*CANDIDATES, *DIAGNOSTICS])]
    b2_case = b2_case[b2_case.model.isin([*CANDIDATES, *DIAGNOSTICS])]
    case_a = combine_scores(case_a, c6_csv, "table_A")
    b1_case = combine_scores(b1_case, c6_csv, "B1")
    b2_case = combine_scores(b2_case, c6_csv, "B2_all89")
    case_a["split"] = "table_A"; b1_case["split"] = "B1"; b2_case["split"] = "B2_all89"
    all_case = pd.concat([case_a, b1_case, b2_case], ignore_index=True)
    daily_a, scores_a, folds_a, sites_a = table_summary(case_a, "table_A")
    daily_b1, scores_b1, folds_b1, sites_b1 = table_summary(b1_case, "B1")
    daily_b2, scores_b2, folds_b2, sites_b2 = table_summary(b2_case, "B2_all89")
    # C6 comparison appears as a frozen reference model in fold/site maps.
    fold_scores = {m: folds_a[m] for m in scores_a}
    fold_scores["C6"] = {}
    for f in FOLDS:
        x = c6_csv["table_A"]
        x = x[x.fold == f]
        fold_scores["C6"][f] = float(x[x.model == "C6"].nMAE.mean())
    site_scores = {
        "table_A": {m: sites_a[m] for m in sites_a},
        "B2_all89": {m: sites_b2[m] for m in sites_b2},
    }
    site_scores["table_A"]["C6"] = {
        s: float(c6_csv["table_A"].query("model == 'C6' and site == @s").nMAE.mean())
        for s in SITES}
    site_scores["B2_all89"]["C6"] = {
        s: float(c6_csv["B2_all89"].query("model == 'C6' and site == @s").nMAE.mean())
        for s in SITES}
    boot = bootstrap_threshold(daily_a, CANDIDATES)
    prefix_diff = float(scores_a["X5_PrefixOnly_HMM3"] - scores_a["V4"])
    prefix_pass = bool(prefix_diff <= .03 and
                       scores_a["X5_PrefixOnly_HMM3"] < scores_a["V2"])
    # X6 is intentionally restricted to F1/F5.
    x6 = {
        "F1": x6_exact_l1(frames, folds["F1"], "F1", FOLDS["F1"]),
        "F5": x6_exact_l1(frames, folds["F5"], "F5", FOLDS["F5"]),
    }
    gates_out = gates(scores_a, scores_b1, scores_b2, fold_scores, site_scores,
                      boot, hmm_audits, prefix_pass, c6)
    eligible = [m for m in CANDIDATES if gates_out[m]["all_five"]]
    if eligible:
        best = min(scores_a[m] for m in eligible)
        ties = [m for m in eligible if scores_a[m] - best < .005]
        ties.sort(key=lambda m: (scores_b1[m], PRIORITY[m]))
        winner = ties[0]
    else:
        best, ties, winner = None, [], "C6"
    night = {}
    for split, df in (("table_A", case_a), ("B1", b1_case), ("B2_all89", b2_case)):
        night[split] = {}
        raw = df.copy()
        # Reconstruct the mask from the stored forecast rows, without opening
        # any new train.csv bytes.
        unique = raw[["fold", "day", "site"]].drop_duplicates()
        count = 0
        for _, row in unique.iterrows():
            f = forecast_frame(frames[row.site], int(row.day))
            count += int((f.nwp_ghi.to_numpy() <= 0).sum())
        expected = 23885 if split == "table_A" else 13683 if split == "B2_all89" else None
        if expected is not None and count != expected:
            raise AssertionError(f"{split}: night-slot count {count} != {expected}")
        values_by_model = {m: [] for m in [*CANDIDATES, *DIAGNOSTICS]}
        for _, row in unique.iterrows():
            f = forecast_frame(frames[row.site], int(row.day))
            fold_obj = folds["F5" if split != "table_A" else row.fold]
            pred, _ = predict_model(fold_obj, frames[row.site], row.site,
                                    int(row.day), "V4")
            night_mask = f.nwp_ghi.to_numpy() <= 0
            for model in values_by_model:
                if model in pred:
                    values_by_model[model].extend(pred[model][night_mask])
        for model, vals in values_by_model.items():
            max_abs = float(np.max(np.abs(vals))) if vals else 0.0
            if max_abs != 0.0:
                raise AssertionError(f"{split}/{model}: night zero failed")
            night[split][model] = dict(night_slots=count, expected_slots=expected,
                                       max_abs_MW=max_abs, passed=True)
    # Zero-leakage mutation: only target-day measured fields are changed. The
    # daily summaries are recomputed from the mutated frame, while the target
    # representation must remain unchanged because it only uses prior history
    # plus target-day forecast fields.
    leak = {}
    for site in SITES:
        day = FOLDS["F1"] + 7
        frame = frames[site]
        fit = folds["F1"]["fits"][site]
        base_rec = build_day_features(frame, fit, folds["F1"]["hmm"],
                                      folds["F1"]["z_by_site"], day, True, True)
        mutated = frame.copy()
        idx = mutated.index[day * DAY:(day + 1) * DAY]
        mutated.loc[idx, "lmd_ghi"] += 9999.0
        mutated.loc[idx, "lmd_temp"] += 100.0
        mutated.loc[idx, "power_mw"] += 9999.0
        mut_z = dict(folds["F1"]["z_by_site"])
        mut_z[site] = _daily_z(mutated, fit["astro"])
        mut_rec = build_day_features(mutated, fit, folds["F1"]["hmm"],
                                     mut_z, day, True, True)
        diff = float(np.max(np.abs(base_rec["x"] - mut_rec["x"])))
        leak[site] = dict(max_abs_feature_diff=diff, passed=bool(diff <= 1e-14))
        if diff > 1e-14:
            raise AssertionError("target-day mutation changed HMM/features")
    # Posterior information and gain relation.
    info = pd.concat([info_a, b2_info, b1_info], ignore_index=True)
    entropy_by_fold = info_a.groupby("fold").entropy.mean().to_dict()
    confident_by_fold = info_a.groupby("fold").max_weight.apply(
        lambda x: float(np.mean(x >= .60))).to_dict()
    gain_relation = {}
    for f in FOLDS:
        a = daily_a[daily_a.fold == f]
        gain_relation[f] = dict(
            V3_minus_V1_pp=float(a[a.model == "V3"].nMAE.mean() -
                                 a[a.model == "V1"].nMAE.mean()),
            V4_minus_V2_pp=float(a[a.model == "V4"].nMAE.mean() -
                                 a[a.model == "V2"].nMAE.mean()),
            posterior_entropy_mean=float(entropy_by_fold[f]),
            posterior_confident_fraction=float(confident_by_fold[f]))
        hmm_audits[f]["posterior_entropy_mean"] = entropy_by_fold[f]
        hmm_audits[f]["posterior_confident_fraction"] = confident_by_fold[f]
        hmm_audits[f]["passed"] = bool(
            hmm_audits[f]["passed"] and entropy_by_fold[f] <= HMM_ENTROPY_LIMIT and
            confident_by_fold[f] >= .50)
    common_a = daily_a[daily_a.fold.isin(("F5", "F6", "F7"))]
    common_b = daily_b2
    common_dates = sorted(set(common_a.date) & set(common_b.date))
    f5_dates = sorted(set(common_a[common_a.fold == "F5"].date) &
                      set(common_b.date))
    late_dates = sorted(set(common_dates) - set(f5_dates))
    drift_common75 = {}
    drift_models = sorted(set(daily_a.model) & set(daily_b2.model))
    for model in drift_models:
        f5_b = common_b[(common_b.model == model) &
                        common_b.date.isin(f5_dates)].sort_values("date").nMAE.to_numpy()
        f5_a = common_a[(common_a.model == model) &
                        (common_a.fold == "F5") &
                        common_a.date.isin(f5_dates)].sort_values("date").nMAE.to_numpy()
        if len(f5_b) != len(f5_a) or len(f5_b) != 25:
            raise AssertionError(f"{model}: F5 common-day count is not 25")
        np.testing.assert_allclose(f5_b, f5_a, atol=1e-12, rtol=0)
        late_b = common_b[(common_b.model == model) &
                          common_b.date.isin(late_dates)].nMAE
        late_a = common_a[(common_a.model == model) &
                          common_a.date.isin(late_dates)].nMAE
        drift_common75[model] = dict(
            f5_common25_frozen=float(f5_b.mean()),
            f5_common25_refit=float(f5_a.mean()),
            f5_common25_max_abs_diff=float(np.max(np.abs(f5_b - f5_a))),
            f6_f7_common50_frozen=float(late_b.mean()),
            f6_f7_common50_refit=float(late_a.mean()),
            f6_f7_frozen_minus_refit_pp=float(late_b.mean() - late_a.mean()),
            passed=True)
    # Recompute gates after posterior information hard判据 is attached.
    gates_out = gates(scores_a, scores_b1, scores_b2, fold_scores, site_scores,
                      boot, hmm_audits, prefix_pass, c6)
    eligible = [m for m in CANDIDATES if gates_out[m]["all_five"]]
    if eligible:
        best = min(scores_a[m] for m in eligible)
        ties = [m for m in eligible if scores_a[m] - best < .005]
        ties.sort(key=lambda m: (scores_b1[m], PRIORITY[m]))
        winner = ties[0]
    else:
        winner, ties = "C6", []
    # Persist tables.
    all_case.drop(columns=["prediction_MW"], errors="ignore").to_csv(
        OUT / "v4_case_scores.csv", index=False)
    daily_a.to_csv(OUT / "v4_table_A_daily.csv", index=False)
    daily_b1.to_csv(OUT / "v4_table_B1_daily.csv", index=False)
    daily_b2.to_csv(OUT / "v4_table_B2_all89_daily.csv", index=False)
    pd.DataFrame([
        dict(fold=f, **{k: v for k, v in gain_relation[f].items()})
        for f in FOLDS]).to_csv(OUT / "v4_hmm_audit.csv", index=False)
    pd.DataFrame([dict(model=m, **gates_out[m]) for m in CANDIDATES]).to_csv(
        OUT / "v4_gate_table.csv", index=False)
    pd.DataFrame([dict(model=m, **boot[m]) for m in CANDIDATES]).to_csv(
        OUT / "v4_thresholds.csv", index=False)
    # Common-75 drift is inherited from v3's frozen audit and explicitly
    # retained; no December rows are touched.
    v3_summary = json.loads((BOOST / "v3_summary.json").read_text(encoding="utf-8"))
    summary = dict(
        scope=dict(first=str(v3.GRID[0]), last=str(v3.GRID[-1]),
                   december_rows_read=False, december_rows_scored=False,
                   byte_ranges=v3.SLICES, stations=scope, seed=SEED,
                   python=sys.version.split()[0], platform=platform.platform(),
                   source_sha256=hashlib.sha256(HERE.joinpath("v4_experiment.py").read_bytes()).hexdigest(),
                   fold_fit_seconds=fold_fit_seconds,
                   f5_single_model_fit_seconds=folds["F5"]["model_fit_seconds"],
                   seconds=float(time.perf_counter() - started)),
        fixed=dict(candidates=CANDIDATES, diagnostics=DIAGNOSTICS,
                   hmm_states=3, hmm_em_iterations=HMM_MAX_ITERS,
                   hmm_covariance_regularizer=HMM_REG,
                   HMM_entropy_limit=HMM_ENTROPY_LIMIT,
                   five_gate_thresholds=dict(table_A_delta_pp=-.08, B=2000,
                                             station_guard_pp=.03,
                                             prefix_delta_pp=.03)),
        table_A=dict(scores=scores_a, folds=folds_a, sites=sites_a,
                     C6=c6["table_A"], bootstrap=boot, gates=gates_out),
        table_B=dict(B1_12d=scores_b1, B2_all89=scores_b2,
                     C6_B1=c6["B1"], C6_B2=c6["B2_all89"],
                     f5_common75=drift_common75),
        hmm_audit=hmm_audits,
        posterior_gain_relation=gain_relation,
        x5_prefix_causality=dict(table_A_V4=float(scores_a["V4"]),
                                 table_A_X5=float(scores_a["X5_PrefixOnly_HMM3"]),
                                 delta_pp=prefix_diff, passed=prefix_pass),
        x6_exact_l1_sanity=x6,
        night_zero_audit=night,
        target_day_mutation_audit=leak,
        old_c6_reproduction=c6,
        model_family_scores=dict(
            available_lightgbm=LIGHTGBM_AVAILABLE,
            lightgbm_import_error=LIGHTGBM_ERROR,
            scores={m: {"table_A": scores_a.get(m),
                        "B1": scores_b1.get(m), "B2_all89": scores_b2.get(m)}
                    for m in [*CANDIDATES, *DIAGNOSTICS]}),
        decision=dict(eligible=eligible, approximate_tie_set=ties, winner=winner,
                      locked_to_C6=(winner == "C6"),
                      reason=("no candidate passed all five gates"
                              if winner == "C6" else "candidate passed all five gates")))
    (OUT / "v4_summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2,
                   allow_nan=False) + "\n", encoding="utf-8")
    decision = dict(winner=winner, eligible=eligible,
                    approximate_tie_set=ties, gates=gates_out,
                    table_A=scores_a, table_B1=scores_b1, table_B2_all89=scores_b2,
                    bootstrap=boot, hmm_audit=hmm_audits,
                    x5_prefix_causality=summary["x5_prefix_causality"],
                    x6_exact_l1_sanity=x6, night_zero_audit=night,
                    target_day_mutation_audit=leak,
                    old_c6_reproduction=c6,
                    source_sha256=summary["scope"]["source_sha256"],
                    no_december_rows_opened=True,
                    lock_reason=summary["decision"]["reason"])
    (OUT / "v4_decision.json").write_text(
        json.dumps(jsonable(decision), ensure_ascii=False, indent=2,
                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(winner=winner, eligible=eligible,
                          table_A={m: scores_a[m] for m in CANDIDATES},
                          B1={m: scores_b1[m] for m in CANDIDATES},
                          B2={m: scores_b2[m] for m in CANDIDATES},
                          seconds=summary["scope"]["seconds"]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
