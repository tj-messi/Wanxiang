"""Paired PVOD evaluation. Irradiance analysis is post hoc."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from run_pvod import ROOT, PKG, DATA, MODELS

sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "examples"))
from pvod_split_pipeline import load_station

OUT = ROOT / "tables"
H = 96
STEP = pd.Timedelta(minutes=15)


def read_run(stage, names, station):
    src = ROOT / "outputs" / stage
    dest = OUT / stage
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("validation_scores.csv", "selection.json", "test_scores.csv"):
        shutil.copyfile(src / file, dest / file)
    selected = json.loads((src / "selection.json").read_text(encoding="utf8"))
    val = pd.read_csv(src / "validation_scores.csv").sort_values(["mae", "model"])
    assert list(val.model) == selected["selected_models"] and set(val.model) == set(names)
    assert selected["inner_n_windows"] == 91
    for row in val.itertuples():
        v = pd.read_csv(src / f"validation_{row.model}.csv", parse_dates=["ds", "origin"])
        v = v.sort_values("ds")
        assert v.ds.tolist() == list(station.index[9481:9481+32*H])
        assert v.origin.nunique() == 32 and (v.ds - v.lead * STEP == v.origin).all()
        np.testing.assert_allclose(v.y, station.y.iloc[9481:9481+32*H])
        e = v.y - v.y_pred
        assert np.isfinite(e).all()
        np.testing.assert_allclose([e.abs().mean(), np.sqrt((e**2).mean())], [row.mae, row.rmse])
    winner = val.iloc[0].model
    assert pd.read_csv(src / "test_scores.csv").model.tolist() == [winner]
    scores = pd.read_csv(src / "test_comparison_scores.csv").set_index("model").loc[names]
    scores.to_csv(dest / "test_comparison_scores.csv")
    ranking = val[["model", "mae", "rmse"]].join(scores[["mae", "rmse"]], on="model",
                                                 lsuffix="_val", rsuffix="_test")
    ranking.insert(0, "validation_rank", range(1, len(ranking) + 1))
    ranking.to_csv(dest / "ranking.csv", index=False)
    print(stage, ranking.to_string(index=False))
    f = pd.read_csv(src / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
    f = f[f.model.isin(names)].sort_values(["model", "ds"])
    target = station.iloc[12641:12641 + 32 * H].copy()
    for name in names:
        sub = f[f.model == name]
        assert sub.ds.tolist() == list(target.index)
        assert (sub.ds - sub.lead * STEP == sub.origin).all()
        np.testing.assert_array_equal(sub.lead, np.tile(np.arange(1, H + 1), 32))
        np.testing.assert_allclose(sub.y, target.y)
        assert np.isfinite(sub.y_pred).all()
        err = sub.y_pred - sub.y
        np.testing.assert_allclose([err.abs().mean(), np.sqrt((err**2).mean())],
                                   scores.loc[name, ["mae", "rmse"]].to_numpy(float))
        target[name] = sub.y_pred.to_numpy()
    target["origin"] = sub.origin.to_numpy()
    target["lead"] = sub.lead.to_numpy()
    return target.reset_index()[["origin", "ds", "lead", "y", *names,
                                 "nwp_globalirrad", "lmd_totalirrad"]], winner


def scenarios(station, test):
    # Match the test start time, not the start of the cleaned series.
    offset = 12641 % H
    train = station.iloc[:9481]
    n = (len(train) - offset) // H
    sums = train.nwp_globalirrad.iloc[offset:offset+n*H].to_numpy().reshape(n, H).sum(1)
    delta = np.median(abs(np.diff(sums)))
    level = np.median(sums)
    assert n == 98 and train.index[offset].time() == test.ds.iloc[0].time()
    np.testing.assert_allclose([delta, level], [709.28, 13985.825], atol=1e-8, rtol=0)
    pd.DataFrame({"start": train.index[offset:offset+n*H:H], "sum_nwp": sums,
                  "abs_change": np.r_[np.nan, abs(np.diff(sums))]}).to_csv(
                      OUT / "q2/train_thresholds.csv", index=False)
    windows = []
    for origin, block in test.groupby("origin"):
        previous = station.loc[:origin].tail(H)
        assert len(previous) == len(block) == H and previous.index[-1] + STEP == block.ds.iloc[0]
        total = block.nwp_globalirrad.sum()
        dn = total - previous.nwp_globalirrad.sum()
        dl = block.lmd_totalirrad.sum() - previous.lmd_totalirrad.sum()
        windows.append(dict(origin=origin, start=block.ds.iloc[0], end=block.ds.iloc[-1],
                            sum_nwp=total, delta_nwp=dn, delta_lmd=dl, opposite=dn*dl < 0,
                            change="small" if abs(dn) <= delta else "large",
                            level="low" if total <= level else "high"))
    labels = pd.DataFrame(windows)
    print(labels.change.value_counts(), labels.level.value_counts(), labels.opposite.sum())
    assert labels.change.value_counts().to_dict() == {"small": 8, "large": 24}
    assert labels.level.value_counts().to_dict() == {"low": 3, "high": 29}
    assert labels.opposite.sum() == 3
    labels.to_csv(OUT / "q2/windows.csv", index=False)
    labels[labels.opposite].to_csv(OUT / "q2/opposite.csv", index=False)
    return test.merge(labels, on="origin", validate="many_to_one"), float(delta), float(level)


def metrics(test, key, peak):
    rows = []
    for group, block in test.groupby(key):
        for mask, part in [("all", block), ("nwp_positive", block[block.nwp_globalirrad > 0]),
                           ("lmd_positive_posthoc", block[block.lmd_totalirrad > 0])]:
            assert part.origin.nunique() == block.origin.nunique()
            err = part[MODELS].sub(part.y, axis=0)
            maes = err.abs().mean()
            for model, mae in maes.items():
                rows.append({key: group, "mask": mask, "model": model, "n_windows": part.origin.nunique(),
                             "points": len(part), "mae": mae, "rmse": np.sqrt((err[model]**2).mean()),
                             "nmae_train_peak_pct": 100*mae/peak,
                             "mae_minus_naive": mae - maes["SeasonalNaive"]})
    return pd.DataFrame(rows)


def main():
    station = load_station(DATA).set_index("ds")
    assert len(station) == 15802
    peak = float(station.y.iloc[:9481].max())
    q1, first = read_run("q1", MODELS[:2], station)
    q2, second = read_run("q2", MODELS, station)
    assert q1[["origin", "ds", "y"]].equals(q2[["origin", "ds", "y"]])
    diff = (q1[MODELS[:2]] - q2[MODELS[:2]]).abs().max().to_dict()
    chosen = pd.read_csv(ROOT / "outputs/q1/plotted_test_windows.csv", parse_dates=["origin"]).origin.min()
    single = q1[q1.origin == chosen].drop(columns=["nwp_globalirrad", "lmd_totalirrad"])
    assert len(single) == H
    single.to_csv(OUT / "q1/single_window.csv", index=False)
    test, delta, level = scenarios(station, q2)
    series = q2[["y", *MODELS]]
    profile = series.agg(["mean", "min", "max"]).T
    profile["below_minus_1e_8"] = (series < -1e-8).sum()
    profile.to_csv(OUT / "q2/power_check.csv", index_label="series")
    paired = metrics(test, "origin", peak)
    paired.merge(test[["origin", "change", "level"]].drop_duplicates(), on="origin",
                 validate="many_to_one").to_csv(OUT / "q2/paired.csv", index=False)
    by_change = metrics(test, "change", peak)
    by_change.to_csv(OUT / "q2/change.csv", index=False)
    metrics(test, "level", peak).to_csv(OUT / "q2/level_descriptive.csv", index=False)
    print(by_change.to_string(index=False))
    worst = paired[(paired.model == second) & (paired["mask"] == "all")].sort_values(
        ["mae", "origin"], ascending=[False, True]).iloc[0]
    case = q2[q2.origin == worst.origin]
    assert len(case) == H
    case.to_csv(OUT / "q2/worst_window.csv", index=False)
    meta = dict(q1_winner=first, q1_origin=str(chosen), q2_winner=second, worst_origin=str(worst.origin),
                worst_mae=worst.mae, change_threshold=round(delta, 2), level_threshold=level,
                nmae_train_peak=peak, max_absolute_cross_run_prediction_difference=diff)
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(meta)


if __name__ == "__main__":
    main()
