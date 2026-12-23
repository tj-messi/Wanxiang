"""第三题原创预测模型：Spectral-Bayes HMM + Masked-OU Wiener（功率空间高斯混合中位数）。

独立建模思路与改进（相较本组上一版 TimeXer-HMM）：
  1. 非对称分位数天文晴空包络：先用滚动 29 天 98.5% 分位初始化，再用高辐照日非对称 pinball
     残差拟合季节变化昼长与晴空峰值，消除昼夜与季节周期漂移。
  2. 频谱-温光耦合隐状态判别（Bayes 因子融合 HMM）：在 3 态高斯混合隐马尔可夫模型
     （Empirical Bayes 收缩的逐站转移矩阵 + 因果 7 步前向滤波先验）基础上，利用晴空归一化
     对数透射率与去日温谐波序列提取 31 维气象与频谱耦合特征（含 4 频带 FFT 能量、多尺度
     差分粗糙度、昼夜温差及日内温光回归斜率/R²），融合二次多项式逻辑回归与 3 种子 MLP 的
     后验似然比 P(S|F)/P(S)，与 HMM 转移先验做严格贝叶斯更新。
  3. 昼间掩码 OU/Wiener 多尺度平滑与状态条件校准：仅在有效日照时隙上施加指数核
     （rho ∈ {0.60, 0.85, 0.94}）平滑，消除夜间边界污染；结合状态条件逐时隙温度偏差回归
     输出三态对数透射率分布。
  4. 功率空间精确高斯混合中位数解码：通过 5 点 Gauss-Hermite 数值积分纳入乘性功率噪声，
     反解光伏三参数热-光响应二次方程并做向量化二分，直接求 L1 最优的功率空间混合中位数，
     夜间强制归零、结果严格裁剪至 [0, capacity_mw]。

仅依赖标准 CPU 科学计算栈：numpy、pandas、scipy、scikit-learn。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit, ndtr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DAY = 96
HOUR = np.arange(DAY, dtype=float) / 4.0
FORECAST_COLS = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
HISTORY_COLS = [
    "site", "time", "capacity_mw",
    "lmd_ghi", "lmd_temp", "nwp_ghi", "nwp_temp", "power_mw",
]

H_DIST = np.abs(np.subtract.outer(np.arange(DAY), np.arange(DAY)))
OU_RAW = {r: r ** H_DIST for r in (0.60, 0.85, 0.94)}
OU_FULL_85 = OU_RAW[0.85] / OU_RAW[0.85].sum(axis=1, keepdims=True)

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(5)
GH_Z = _GH_X * np.sqrt(2.0)
GH_P = _GH_W / np.sqrt(np.pi)

TOP_POLY_IDX = [0, 2, 4, 7, 11, 12, 13, 16, 18, 20, 21, 24, 25, 27, 29]
MLP_SEEDS = (11, 29, 47)


# ---------------------------------------------------------------------------
# 基础数学与物理工具
# ---------------------------------------------------------------------------
def _to_logit(k: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return logit(np.clip((k - lo) / (hi - lo), 1e-4, 1.0 - 1e-4))


def _from_logit(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return lo + (hi - lo) * expit(v)


def _masked_ou_smooth(vals: np.ndarray, mask: np.ndarray, rho: float) -> np.ndarray:
    w = OU_RAW[rho]
    m_f = mask.astype(float)
    num = np.where(mask, vals, 0.0) @ w.T
    den = np.maximum(m_f @ w.T, 1e-8)
    return num / den


def _group_complete_days(df_site: pd.DataFrame):
    """按时间排序并提取完整 96 时隙自然日数组。"""
    d = df_site.sort_values("time", kind="mergesort").reset_index(drop=True)
    ts = pd.to_datetime(d["time"])
    dates = ts.dt.normalize()
    counts = dates.value_counts()
    full_dates = sorted(counts[counts == DAY].index)
    if not full_dates:
        return [], np.empty(0, float), None, None, None, None, None
    if len(full_dates) * DAY != len(d):
        d = d[dates.isin(full_dates)].reset_index(drop=True)
        ts = pd.to_datetime(d["time"])
    n_days = len(full_dates)
    doy = ts.iloc[::DAY].dt.dayofyear.to_numpy(float)
    lmd_g = d["lmd_ghi"].to_numpy(float).reshape(n_days, DAY)
    nwp_g = d["nwp_ghi"].to_numpy(float).reshape(n_days, DAY)
    lmd_t = d["lmd_temp"].to_numpy(float).reshape(n_days, DAY)
    nwp_t = d["nwp_temp"].to_numpy(float).reshape(n_days, DAY)
    cap = d["capacity_mw"].to_numpy(float).reshape(n_days, DAY)
    pwr_frac = d["power_mw"].to_numpy(float).reshape(n_days, DAY) / np.maximum(cap, 1e-8)
    return full_dates, doy, lmd_g, nwp_g, lmd_t, nwp_t, pwr_frac


def _fit_clear_sky_quantile(
    lmd_by_site: list[np.ndarray],
    days_by_site: list[np.ndarray],
    sites: tuple[str, ...],
) -> np.ndarray:
    """非对称分位数天文晴空包络拟合，支持任意数量场站。"""
    n_sites = len(sites)
    targets = []
    masks0 = []
    day_max_hi = []

    for si in range(n_sites):
        lg = lmd_by_site[si]
        n_d = len(lg)
        tgt = np.zeros_like(lg)
        for d in range(n_d):
            lo, hi = max(0, d - 14), min(n_d, d + 15)
            tgt[d] = np.percentile(lg[lo:hi], 98.5, axis=0)
        targets.append(tgt)
        masks0.append(tgt > 20.0)
        dmax = lg.max(axis=1)
        thr = float(np.percentile(dmax, 65))
        day_max_hi.append((lg > 50.0) & (dmax[:, None] > thr))

    def _eval_all(p: np.ndarray) -> list[np.ndarray]:
        l0, l1, d_sol, gamma, g0, g1 = p[n_sites:]
        outs = []
        for si in range(n_sites):
            days = days_by_site[si]
            noon = p[si]
            length = l0 + l1 * np.cos(2.0 * np.pi * (days - d_sol) / 365.0)
            phase = np.pi * (HOUR[None, :] - noon) / np.maximum(length[:, None], 1.0)
            b = np.maximum(np.cos(phase), 0.0)
            b[b < 1e-10] = 0.0
            amp = g0 + g1 * np.cos(2.0 * np.pi * (days - d_sol) / 365.0)
            outs.append(amp[:, None] * (b ** gamma))
        return outs

    # 基于训练数据自动估计各站太阳正午初值
    noons0 = []
    for si in range(n_sites):
        lg = lmd_by_site[si]
        dl = lg > 0.0
        has_dl = dl.any(axis=1)
        if has_dl.any():
            first = dl[has_dl].argmax(axis=1)
            last = (DAY - 1) - dl[has_dl, ::-1].argmax(axis=1)
            noon_est = float(np.clip(((first + last) / 8.0).mean(), 10.5, 13.5))
        else:
            noon_est = 12.0
        noons0.append(noon_est)

    p0 = np.array(noons0 + [12.2, 2.0, 172.0, 1.2, 770.0, 155.0], dtype=float)
    lb = np.array([10.0] * n_sites + [9.0, 0.0, 130.0, 0.5, 400.0, 0.0], dtype=float)
    ub = np.array([14.0] * n_sites + [15.0, 5.0, 215.0, 2.5, 1300.0, 500.0], dtype=float)

    def res1(p: np.ndarray) -> np.ndarray:
        preds = _eval_all(p)
        return np.concatenate([(preds[si] - targets[si])[masks0[si]] for si in range(n_sites)])

    p1 = least_squares(res1, np.clip(p0, lb + 1e-4, ub - 1e-4), bounds=(lb, ub)).x

    def res2(p: np.ndarray) -> np.ndarray:
        preds = _eval_all(p)
        parts = []
        for si in range(n_sites):
            m = day_max_hi[si]
            r = lmd_by_site[si][m] - preds[si][m]
            parts.append(np.where(r > 0.0, 12.0 * r, 0.4 * r))
        return np.concatenate(parts)

    return least_squares(res2, p1, bounds=(lb, ub)).x


def _eval_clear_sky(p: np.ndarray, n_sites: int, site_idx: int | None, days: np.ndarray) -> np.ndarray:
    l0, l1, d_sol, gamma, g0, g1 = p[n_sites:]
    noon = float(np.mean(p[:n_sites])) if site_idx is None else float(p[site_idx])
    length = l0 + l1 * np.cos(2.0 * np.pi * (days - d_sol) / 365.0)
    phase = np.pi * (HOUR[None, :] - noon) / np.maximum(length[:, None], 1.0)
    b = np.maximum(np.cos(phase), 0.0)
    b[b < 1e-10] = 0.0
    amp = g0 + g1 * np.cos(2.0 * np.pi * (days - d_sol) / 365.0)
    return amp[:, None] * (b ** gamma)


def _apply_phys(beta: np.ndarray, g: np.ndarray, t: np.ndarray) -> np.ndarray:
    gg = np.maximum(g, 0.0) / 1000.0
    tt = t - 25.0
    return np.clip(beta[0] * gg + beta[1] * gg * tt + beta[2] * gg * gg, 0.0, 1.0)


def _fit_phys_3p(
    lmd_by_site: list[np.ndarray],
    lt_by_site: list[np.ndarray],
    pwr_by_site: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray, float]:
    """按场站拟合三参数光伏热-光转换模型，并估计乘性功率噪声标准差。"""
    betas = []
    all_g, all_t, all_y = [], [], []
    ratios = []
    for lg, lt, pf in zip(lmd_by_site, lt_by_site, pwr_by_site):
        gg = lg.ravel() / 1000.0
        tt = lt.ravel() - 25.0
        yy = pf.ravel()
        ok = (gg > 0.005) & (yy > 0.0)
        x = np.column_stack([gg[ok], gg[ok] * tt[ok], gg[ok] * gg[ok]])
        b = Ridge(alpha=1e-4, fit_intercept=False).fit(x, yy[ok]).coef_.astype(float)
        betas.append(b)
        p_hat = _apply_phys(b, lg, lt)
        ok_p = (lg > 5.0) & (pf > 0.0)
        ratios.append((pf[ok_p] / np.maximum(p_hat[ok_p], 1e-4)) - 1.0)
        all_g.append(gg[ok])
        all_t.append(tt[ok])
        all_y.append(yy[ok])

    xg = np.concatenate(all_g)
    xt = np.concatenate(all_t)
    xy = np.concatenate(all_y)
    beta_pool = Ridge(alpha=1e-4, fit_intercept=False).fit(
        np.column_stack([xg, xg * xt, xg * xg]), xy
    ).coef_.astype(float)
    mult_sd = float(np.std(np.concatenate(ratios)))
    return betas, beta_pool, mult_sd


# ---------------------------------------------------------------------------
# 特征提取：31 维气象频谱-温光耦合特征 + 9 维昼间掩码 OU 槽特征
# ---------------------------------------------------------------------------
def _safe_log_std(arr: np.ndarray, axis: int = 1, floor: float = 1e-5) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        val = np.nanstd(arr, axis=axis)
    val = np.where(np.isfinite(val), val, floor)
    return np.log(np.maximum(floor, val))


def _extract_day_features(
    p_env: np.ndarray,
    n_sites: int,
    site_idx: int | None,
    d_nums: np.ndarray,
    ng: np.ndarray,
    nt: np.ndarray,
    t_diurnal: np.ndarray,
    t_yr_coef: np.ndarray,
    k_lo: float,
    k_hi: float,
    kn_lo: float,
    kn_hi: float,
    lg: np.ndarray | None = None,
    lt: np.ndarray | None = None,
) -> dict:
    gc = _eval_clear_sky(p_env, n_sites, site_idx, d_nums)
    ok = gc > 60.0
    # 若极短昼长日有效点不足 4 个，自动放宽晴空阈值
    low_dl = ok.sum(axis=1) < 4
    if np.any(low_dl):
        ok = ok.copy()
        ok[low_dl] = gc[low_dl] > 10.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kn = np.where(ok, ng / np.where(ok, gc, 1.0), np.nan)
        vn = np.where(ok, _to_logit(np.where(ok, kn, 0.5), kn_lo, kn_hi), np.nan)
        kn_m = np.nanmean(kn, axis=1)
        vn_m = np.nanmean(vn, axis=1)
        vn_med = np.nanmedian(vn, axis=1)
        vn_iqr = np.nanpercentile(vn, 75, axis=1) - np.nanpercentile(vn, 25, axis=1)
        vn_q90 = np.nanpercentile(vn, 90, axis=1)
        vn_q10 = np.nanpercentile(vn, 10, axis=1)

    kn_m = np.nan_to_num(kn_m, nan=0.0, posinf=0.0, neginf=0.0)
    vn_m = np.nan_to_num(vn_m, nan=0.0, posinf=0.0, neginf=0.0)
    vn_med = np.nan_to_num(vn_med, nan=0.0, posinf=0.0, neginf=0.0)
    vn_iqr = np.nan_to_num(vn_iqr, nan=0.0, posinf=0.0, neginf=0.0)
    vn_q90 = np.nan_to_num(vn_q90, nan=0.0, posinf=0.0, neginf=0.0)
    vn_q10 = np.nan_to_num(vn_q10, nan=0.0, posinf=0.0, neginf=0.0)

    d_sol = float(p_env[n_sites + 2])
    t_seas = t_yr_coef[0] + t_yr_coef[1] * np.cos(2.0 * np.pi * (d_nums - d_sol) / 365.0)

    kn_d = _safe_log_std(np.diff(kn, axis=1))
    vn_d1 = _safe_log_std(np.diff(vn, axis=1))
    vn_d2 = _safe_log_std(vn[:, 2:] - vn[:, :-2])
    vn_d4 = _safe_log_std(vn[:, 4:] - vn[:, :-4])
    vn_std = _safe_log_std(vn)

    vn_c = vn - vn_m[:, None]
    m1 = np.isfinite(vn_c[:, 1:]) & np.isfinite(vn_c[:, :-1])
    ac1_vn = np.sum(np.where(m1, vn_c[:, 1:] * vn_c[:, :-1], 0.0), axis=1) / np.maximum(
        np.sum(np.where(m1, vn_c[:, :-1] ** 2, 0.0), axis=1), 1e-8
    )

    # 去日温谐波与季节项
    nt_det = nt - t_diurnal[None, :]
    nt_a = nt.mean(axis=1) - t_seas
    nt_w = nt_det - nt_det.mean(axis=1, keepdims=True)
    nt_r1 = _safe_log_std(np.diff(nt_det, axis=1))
    nt_r2 = _safe_log_std(nt_det[:, 2:] - nt_det[:, :-2])
    nt_r4 = _safe_log_std(nt_det[:, 4:] - nt_det[:, :-4])
    nt_r8 = _safe_log_std(nt_det[:, 8:] - nt_det[:, :-8])
    nt_std = _safe_log_std(nt_det)
    ac1_nt = np.sum(nt_w[:, 1:] * nt_w[:, :-1], axis=1) / np.maximum(
        np.sum(nt_w[:, :-1] ** 2, axis=1), 1e-8
    )
    ac4_nt = np.sum(nt_w[:, 4:] * nt_w[:, :-4], axis=1) / np.maximum(
        np.sum(nt_w[:, :-4] ** 2, axis=1), 1e-8
    )

    night = ~ok
    nt_r1_day = _safe_log_std(np.where(ok[:, 1:] & ok[:, :-1], np.diff(nt_det, axis=1), np.nan))
    nt_r1_ngt = _safe_log_std(np.where(night[:, 1:] & night[:, :-1], np.diff(nt_det, axis=1), np.nan))

    fft_p = np.abs(np.fft.rfft(nt_w, axis=1)) ** 2
    f_b1 = np.log(np.maximum(1e-8, fft_p[:, 1:4].mean(axis=1)))
    f_b2 = np.log(np.maximum(1e-8, fft_p[:, 4:12].mean(axis=1)))
    f_b3 = np.log(np.maximum(1e-8, fft_p[:, 12:25].mean(axis=1)))
    f_b4 = np.log(np.maximum(1e-8, fft_p[:, 25:].mean(axis=1)))

    # 5 维物理温光耦合特征
    kn_c = np.where(ok, kn - kn_m[:, None], 0.0)
    nt_day_m = np.sum(np.where(ok, nt_det, 0.0), axis=1) / np.maximum(ok.sum(axis=1), 1)
    nt_ngt_m = np.sum(np.where(night, nt_det, 0.0), axis=1) / np.maximum(night.sum(axis=1), 1)
    nt_dn_diff = nt_day_m - nt_ngt_m
    nt_day_c = np.where(ok, nt_det - nt_day_m[:, None], 0.0)
    cov_kt = np.sum(kn_c * nt_day_c, axis=1)
    var_k = np.sum(kn_c ** 2, axis=1)
    var_t = np.sum(nt_day_c ** 2, axis=1)
    r2_kt = (cov_kt ** 2) / np.maximum(var_k * var_t, 1e-10)
    slope_kt = np.clip(cov_kt / np.maximum(var_t, 1e-6), -2.0, 2.0)
    nt_iqr = np.percentile(nt_w, 75, axis=1) - np.percentile(nt_w, 25, axis=1)
    nt_maxabs = np.log(np.maximum(1e-5, np.max(np.abs(np.diff(nt_det, axis=1)), axis=1)))

    fc_plus = np.column_stack([
        kn_m, kn_d, vn_m, vn_med, vn_d1, vn_d2, vn_d4, vn_std, vn_iqr, vn_q90, vn_q10, ac1_vn,
        nt_a, nt_r1, nt_r2, nt_r4, nt_r8, nt_std, ac1_nt, ac4_nt, nt_r1_day, nt_r1_ngt,
        f_b1, f_b2, f_b3, f_b4,
        nt_dn_diff, r2_kt, slope_kt, nt_iqr, nt_maxabs,
    ])
    fc_plus = np.nan_to_num(fc_plus, nan=0.0, posinf=0.0, neginf=0.0)

    vn_fill = np.where(ok & np.isfinite(vn), vn, vn_m[:, None])
    kn_fill = np.where(ok & np.isfinite(kn), kn, kn_m[:, None])
    vn_mou60 = _masked_ou_smooth(vn_fill, ok, 0.60)
    vn_mou85 = _masked_ou_smooth(vn_fill, ok, 0.85)
    vn_mou94 = _masked_ou_smooth(vn_fill, ok, 0.94)
    nt_ou85 = nt_w @ OU_FULL_85.T
    vm = vn_m[:, None]
    x_slot = np.stack([
        np.ones_like(vn_fill),
        np.broadcast_to(vm, vn_fill.shape),
        vn_fill - vm,
        vn_mou60 - vm,
        vn_mou85 - vm,
        vn_mou94 - vm,
        nt_w,
        nt_ou85,
        np.broadcast_to(nt_a[:, None], vn_fill.shape),
    ], axis=-1)
    x_slot = np.nan_to_num(x_slot, nan=0.0, posinf=0.0, neginf=0.0)

    out = dict(gc=gc, ok=ok, kn=kn, kn_fill=kn_fill, ng=ng, nt=nt, fc_plus=fc_plus, X_slot=x_slot)
    if lg is not None and lt is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kl = np.where(ok, lg / np.where(ok, gc, 1.0), np.nan)
            vl = np.where(ok, _to_logit(np.where(ok, kl, 0.5), k_lo, k_hi), np.nan)
            vl_m = np.nanmean(vl, axis=1)
        vl_m = np.nan_to_num(vl_m, nan=0.0, posinf=0.0, neginf=0.0)
        vl_d = _safe_log_std(np.diff(vl, axis=1))
        obs_f = np.nan_to_num(np.column_stack([vl_m, vl_d]), nan=0.0, posinf=0.0, neginf=0.0)
        out.update(kl=kl, vl=vl, obs_f=obs_f, lt=lt)
    return out


# ---------------------------------------------------------------------------
# 课程统一接口：fit(train) 与 predict(model, history, forecast)
# ---------------------------------------------------------------------------
def fit(train: pd.DataFrame) -> dict:
    """严格基于传入 train DataFrame 拟合 Spectral-Bayes HMM + Masked-OU Wiener 模型。"""
    tr = train[HISTORY_COLS].copy()
    tr["site"] = tr["site"].astype(str)
    sites = tuple(sorted(tr["site"].unique().tolist()))
    n_sites = len(sites)

    lmd_by_site, nwp_by_site, lt_by_site, nt_by_site, pwr_by_site, days_by_site = [], [], [], [], [], []
    for s in sites:
        df_s = tr[tr["site"] == s]
        _, doy, lg, ng, lt, nt, pf = _group_complete_days(df_s)
        lmd_by_site.append(lg)
        nwp_by_site.append(ng)
        lt_by_site.append(lt)
        nt_by_site.append(nt)
        pwr_by_site.append(pf)
        days_by_site.append(doy)

    p_env = _fit_clear_sky_quantile(lmd_by_site, days_by_site, sites)
    betas_list, beta_pool, mult_sd = _fit_phys_3p(lmd_by_site, lt_by_site, pwr_by_site)
    betas = {s: betas_list[si] for si, s in enumerate(sites)}

    # 2 阶日温谐波与全年余弦季节项（仅在训练集上估计）
    xt_day = np.column_stack([
        np.ones(DAY),
        np.cos(2.0 * np.pi * HOUR / 24.0),
        np.sin(2.0 * np.pi * HOUR / 24.0),
        np.cos(4.0 * np.pi * HOUR / 24.0),
        np.sin(4.0 * np.pi * HOUR / 24.0),
    ])
    nwp_t_mean_slot = np.vstack(nt_by_site).mean(axis=0)
    t_diurnal = xt_day @ np.linalg.lstsq(xt_day, nwp_t_mean_slot, rcond=None)[0]
    t_diurnal -= float(t_diurnal.mean())

    d_sol = float(p_env[n_sites + 2])
    all_days = np.concatenate(days_by_site)
    all_lt_daymean = np.concatenate([lt.mean(axis=1) for lt in lt_by_site])
    x_yr = np.column_stack([np.ones(len(all_days)), np.cos(2.0 * np.pi * (all_days - d_sol) / 365.0)])
    t_yr_coef = np.linalg.lstsq(x_yr, all_lt_daymean, rcond=None)[0]

    # 透射率 logit 变换经验物理边界（严格来自训练集）
    kl_samples, kn_samples = [], []
    for si in range(n_sites):
        gc_s = _eval_clear_sky(p_env, n_sites, si, days_by_site[si])
        ok_s = gc_s > 80.0
        kl_samples.append(lmd_by_site[si][ok_s] / gc_s[ok_s])
        kn_samples.append(nwp_by_site[si][ok_s] / gc_s[ok_s])
    kl_all = np.concatenate(kl_samples)
    kn_all = np.concatenate(kn_samples)
    k_lo = float(np.quantile(kl_all, 0.001) - 0.01)
    k_hi = float(np.quantile(kl_all, 0.999) + 0.01)
    kn_lo = float(np.quantile(kn_all, 0.001) - 0.02)
    kn_hi = float(np.quantile(kn_all, 0.999) + 0.02)

    tr_info = [
        _extract_day_features(
            p_env, n_sites, si, days_by_site[si], nwp_by_site[si], nt_by_site[si],
            t_diurnal, t_yr_coef, k_lo, k_hi, kn_lo, kn_hi,
            lg=lmd_by_site[si], lt=lt_by_site[si],
        )
        for si in range(n_sites)
    ]

    # 3 态高斯混合隐状态辨识（按平均透射率升序：阴天=0, 多云=1, 晴朗=2）
    f_obs = np.vstack([info["obs_f"] for info in tr_info])
    mu_o = f_obs.mean(axis=0)
    sd_o = np.maximum(f_obs.std(axis=0), 1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm = GaussianMixture(3, random_state=42, n_init=10).fit((f_obs - mu_o) / sd_o)
    order = np.argsort(gm.means_[:, 0])
    z_tr = [np.argmax(gm.predict_proba((info["obs_f"] - mu_o) / sd_o)[:, order], axis=1) for info in tr_info]
    z_all = np.concatenate(z_tr)
    pi_emp = np.bincount(z_all, minlength=3).astype(float)
    pi_emp = np.maximum(pi_emp, 1e-6)
    pi_emp /= pi_emp.sum()

    # 逐站 Empirical Bayes 收缩马尔可夫转移矩阵（向全局 pooled 矩阵收缩，强度 8.0）
    t_counts = [
        np.bincount(3 * z[:-1] + z[1:], minlength=9).reshape(3, 3).astype(float)
        if len(z) > 1 else np.zeros((3, 3), dtype=float)
        for z in z_tr
    ]
    t_pool = sum(t_counts) + 0.5
    t_pool /= t_pool.sum(axis=1, keepdims=True)
    t_site = {}
    for si, s in enumerate(sites):
        m_mat = t_counts[si] + 0.5 + 8.0 * t_pool
        t_site[s] = m_mat / m_mat.sum(axis=1, keepdims=True)

    # 频谱-温光耦合状态判别器（二次多项式逻辑回归 + 3 种子 MLP）
    f_fc = np.vstack([info["fc_plus"] for info in tr_info])
    scaler = StandardScaler().fit(f_fc)
    f_fc_z = scaler.transform(f_fc)
    poly = PolynomialFeatures(2, include_bias=False)
    f_poly = np.hstack([f_fc_z, poly.fit_transform(f_fc_z[:, TOP_POLY_IDX])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf_p = LogisticRegression(C=0.5, max_iter=500).fit(f_poly, z_all)
        mlps = [
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.2, max_iter=500, random_state=sd).fit(f_fc_z, z_all)
            for sd in MLP_SEEDS
        ]

    # 状态条件逐时隙对数透射率回归 & 温度偏差回归
    coefs, sds, t_regs = [], [], []
    for k in range(3):
        xs, ys, dks, dts = [], [], [], []
        for si in range(n_sites):
            idx = np.flatnonzero(z_tr[si] == k)
            if len(idx) == 0:
                continue
            ok_s = tr_info[si]["ok"][idx] & np.isfinite(tr_info[si]["vl"][idx])
            xs.append(tr_info[si]["X_slot"][idx][ok_s])
            ys.append(tr_info[si]["vl"][idx][ok_s])
            dks.append((tr_info[si]["kl"][idx] - tr_info[si]["kn"][idx])[ok_s])
            dts.append((tr_info[si]["lt"][idx] - tr_info[si]["nt"][idx])[ok_s])
        xk = np.vstack(xs)
        yk = np.concatenate(ys)
        bk = Ridge(alpha=5.0, fit_intercept=False).fit(xk, yk).coef_.astype(float)
        coefs.append(bk)
        sds.append(float(max(np.std(yk - xk @ bk), 1e-4)))
        dk_all = np.concatenate(dks)
        dt_all = np.concatenate(dts)
        t_reg = np.linalg.lstsq(
            np.column_stack([np.ones(len(dk_all)), dk_all]), dt_all, rcond=None
        )[0].astype(float)
        t_regs.append(t_reg)

    return {
        "model_name": "SpectralBayes_HMM_OUWiener",
        "sites": sites,
        "site_to_idx": {s: i for i, s in enumerate(sites)},
        "p_env": p_env,
        "betas": betas,
        "beta_pool": beta_pool,
        "mult_sd": mult_sd,
        "t_diurnal": t_diurnal,
        "t_yr_coef": t_yr_coef,
        "k_lo": k_lo,
        "k_hi": k_hi,
        "kn_lo": kn_lo,
        "kn_hi": kn_hi,
        "mu_o": mu_o,
        "sd_o": sd_o,
        "gm": gm,
        "order": order,
        "pi_emp": pi_emp,
        "T_site": t_site,
        "T_pool": t_pool,
        "scaler": scaler,
        "poly": poly,
        "clf_p": clf_p,
        "mlps": mlps,
        "coefs": np.stack(coefs, axis=0),
        "sds": np.asarray(sds, dtype=float),
        "t_regs": np.stack(t_regs, axis=0),
    }


def predict(model: dict, history: pd.DataFrame, forecast: pd.DataFrame) -> np.ndarray:
    """预测目标日 96 个时刻功率（MW），不修改输入且严格恢复原始行序。"""
    fc_raw = forecast[FORECAST_COLS].copy()
    if len(fc_raw) != DAY:
        raise ValueError(f"Expected forecast length {DAY}, got {len(fc_raw)}")
    fc_raw["_orig_pos"] = np.arange(DAY, dtype=int)
    fc_sorted = fc_raw.sort_values("time", kind="mergesort").reset_index(drop=True)

    site = str(fc_sorted["site"].iloc[0])
    cap = fc_sorted["capacity_mw"].to_numpy(float)
    ng = fc_sorted["nwp_ghi"].to_numpy(float)
    nt = fc_sorted["nwp_temp"].to_numpy(float)
    ts_f = pd.to_datetime(fc_sorted["time"])
    t_fc_start = ts_f.iloc[0]

    n_sites = len(model["sites"])
    site_idx = model["site_to_idx"].get(site, None)
    beta = model["betas"].get(site, model["beta_pool"])
    t_mat = model["T_site"].get(site, model["T_pool"])

    # 全零辐照日直接返回全零功率
    day_idx = np.flatnonzero(ng > 0.0)
    if len(day_idx) == 0:
        return np.zeros(DAY, dtype=float)

    # 严格因果历史筛选（仅保留预测时刻之前同一场站的完整日，最多取最近 7 天）
    h_raw = history[HISTORY_COLS].copy()
    h_raw["site"] = h_raw["site"].astype(str)
    h_raw = h_raw[h_raw["site"] == site]
    h_ts = pd.to_datetime(h_raw["time"])
    h_raw = h_raw[h_ts < t_fc_start]
    full_dates, h_days, h_lg, h_ng, h_lt, h_nt, _ = _group_complete_days(h_raw)

    if len(full_dates) >= 1:
        use_n = min(len(full_dates), 7)
        h_info = _extract_day_features(
            model["p_env"], n_sites, site_idx, h_days[-use_n:],
            h_ng[-use_n:], h_nt[-use_n:], model["t_diurnal"], model["t_yr_coef"],
            model["k_lo"], model["k_hi"], model["kn_lo"], model["kn_hi"],
            lg=h_lg[-use_n:], lt=h_lt[-use_n:],
        )
        obs_probs = model["gm"].predict_proba(
            (h_info["obs_f"] - model["mu_o"]) / model["sd_o"]
        )[:, model["order"]]
        alpha = obs_probs[0] / max(float(obs_probs[0].sum()), 1e-15)
        for t in range(1, use_n):
            alpha = (alpha @ t_mat) * obs_probs[t]
            alpha /= max(float(alpha.sum()), 1e-15)
        prior = alpha @ t_mat
    else:
        prior = model["pi_emp"].copy()

    # 提取目标日 31 维预报特征与 9 维掩码 OU 槽特征
    f_day = np.array([float(t_fc_start.dayofyear)])
    f_info = _extract_day_features(
        model["p_env"], n_sites, site_idx, f_day,
        ng.reshape(1, DAY), nt.reshape(1, DAY),
        model["t_diurnal"], model["t_yr_coef"],
        model["k_lo"], model["k_hi"], model["kn_lo"], model["kn_hi"],
    )
    fz = model["scaler"].transform(f_info["fc_plus"])
    fp = np.hstack([fz, model["poly"].transform(fz[:, TOP_POLY_IDX])])
    p_lr = model["clf_p"].predict_proba(fp)[0]
    p_mlp = np.mean([mlp.predict_proba(fz)[0] for mlp in model["mlps"]], axis=0)

    pi_emp = np.maximum(model["pi_emp"], 1e-6)
    w_lr = prior * (np.clip(p_lr, 1e-6, 1.0) / pi_emp)
    w_lr /= max(float(w_lr.sum()), 1e-15)
    w_mlp = prior * (np.clip(p_mlp, 1e-6, 1.0) / pi_emp)
    w_mlp /= max(float(w_mlp.sum()), 1e-15)
    w = 0.45 * w_lr + 0.55 * w_mlp

    # 功率空间精确高斯混合中位数（5 点 Gauss-Hermite 积分 + 28 步二分）
    x_day = f_info["X_slot"][0]
    gc = f_info["gc"][0]
    kn_d = f_info["kn_fill"][0]
    mus = x_day @ model["coefs"].T  # (96, 3)
    sds = model["sds"]
    k_lo, k_hi = model["k_lo"], model["k_hi"]

    g_i = gc[day_idx] / 1000.0
    b0, b1, b2 = float(beta[0]), float(beta[1]), float(beta[2])
    k_m = np.clip(_from_logit(mus[day_idx], k_lo, k_hi), 0.0, 1.15)
    t_regs = model["t_regs"]
    t_k = nt[day_idx, None] + np.column_stack([
        t_regs[k, 0] + t_regs[k, 1] * (k_m[:, k] - kn_d[day_idx])
        for k in range(3)
    ])

    a_c = b2 * (g_i[:, None, None] ** 2)
    b_c = (b0 + b1 * (t_k[:, :, None] - 25.0)) * g_i[:, None, None]
    b_c_safe = np.maximum(b_c, 1e-8)
    mult = np.maximum((1.0 + model["mult_sd"] * GH_Z)[None, None, :], 1e-4)
    mu_i = mus[day_idx, :, None]
    sd_i = sds[None, :, None]

    lo = np.zeros(len(day_idx), dtype=float)
    hi = np.ones(len(day_idx), dtype=float)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        y_req = mid[:, None, None] / mult
        disc = b_c_safe * b_c_safe + 4.0 * a_c * y_req
        denom = b_c_safe + np.sqrt(np.maximum(disc, 0.0))
        k_req = np.where(disc > 0.0, (2.0 * y_req) / np.maximum(denom, 1e-8), k_hi + 1.0)
        u_req = (k_req - k_lo) / (k_hi - k_lo)
        cdf_gh = np.where(
            u_req <= 0.0,
            0.0,
            np.where(
                u_req >= 1.0,
                1.0,
                ndtr((logit(np.clip(u_req, 1e-6, 1.0 - 1e-6)) - mu_i) / sd_i),
            ),
        )
        cdf = (cdf_gh @ GH_P) @ w
        go_right = cdf < 0.5
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)

    p_frac = np.zeros(DAY, dtype=float)
    p_frac[day_idx] = np.clip(0.5 * (lo + hi), 0.0, 1.0)
    mw_sorted = np.where(ng <= 0.0, 0.0, p_frac * cap)

    out = np.empty(DAY, dtype=float)
    out[fc_sorted["_orig_pos"].to_numpy(int)] = mw_sorted
    return out
