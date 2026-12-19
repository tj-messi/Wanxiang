"""Check the deployed module against frozen case predictions and the course driver."""
import subprocess
import sys
import time

import experiment as e
import numpy as np
import pandas as pd

sys.path.insert(0, str(e.STUDENT))
import solution


def check_case_set(df, points, fold):
    start, n = e.FOLDS[fold]
    train = df[df.time < start]
    models = solution.fit(train.copy())
    held = points[points.fold == fold]
    worst_diff = 0.
    assert len(held) == n*3*96
    for (site, date), group in held.groupby(["site", "date"], sort=False):
        start_day = pd.Timestamp(date)
        case = df[(df.site == site) & (df.time >= start_day-pd.Timedelta(days=7)) &
                  (df.time < start_day+pd.Timedelta(days=1))]
        h, f = case.iloc[:-96].copy(), case.iloc[-96:][e.c.FORECAST].copy()
        assert len(h) == 672 and len(f) == 96 and h.time.min() >= start
        np.testing.assert_array_equal(group.time, f.time)
        np.testing.assert_allclose(group.power_mw, case.power_mw.iloc[-96:])
        pred = solution.predict(models, h, f)
        assert pred.shape == (96,) and np.isfinite(pred).all()
        assert (pred >= 0).all() and (pred <= f.capacity_mw.to_numpy()).all()
        np.testing.assert_allclose(pred, group.M1_L1, atol=1e-10, rtol=0)
        worst_diff = max(worst_diff, np.max(abs(pred-group.M1_L1.to_numpy())))
    # Repeat in reverse order with the history removed: this model uses F alone.
    for (site, date), group in list(held.groupby(["site", "date"]))[::-1]:
        pred = solution.predict(models, None, group[e.c.FORECAST])
        np.testing.assert_allclose(pred, group.M1_L1, atol=1e-10, rtol=0)
    return float(worst_diff)


def check_features(df):
    site = df[df.site == "A"].iloc[:109*96]
    f = site.iloc[672:][e.c.FORECAST]
    h = site.iloc[:-96]
    names = e.COMMON + [e.STATIC+":4", e.FILTER+":4"]
    hmms = {4: e.c.fit_hmm(site, 4)}
    batch = dict(e.c.design(f, h, names, hmms))
    for day in (0, 13, 101):
        i = day*96
        one = dict(e.c.design(f.iloc[i:i+96], h.iloc[i:i+672], names, hmms))
        for key in names:
            np.testing.assert_allclose(batch[key][i:i+96], one[key], atol=1e-12, rtol=0)
    replacement = h.iloc[:672].copy()
    replacement["lmd_ghi"] = 0.
    assert np.isnan(e.c.lag_features(replacement)[:, :, 5]).all()
    alt = dict(e.c.design(f.iloc[:96], replacement, names, hmms))
    for key in e.COMMON[:3]+[e.STATIC+":4"]:
        np.testing.assert_array_equal(batch[key][:96], alt[key])


def main():
    start = time.perf_counter()
    hashes = e.check_inputs()
    assert hashes == e.json.loads((e.OUT/"lock.json").read_text())["hashes"]
    assert e.json.loads((e.OUT/"decision.json").read_text())["winner"] == "M1_L1"
    hashes["solution.py"] = e.digest(e.STUDENT/"solution.py")
    df = pd.read_csv(e.STUDENT/"train.csv", parse_dates=["time"])
    check_features(df)
    errors = {}
    for phase in ["dev", "replay", "public"]:
        points = pd.read_csv(e.OUT/f"{phase}_points.csv", parse_dates=["time"])
        for fold in points.fold.unique():
            errors[fold] = check_case_set(df, points, fold)
            print(fold, errors[fold], flush=True)
    assert set(errors) == set(e.FOLDS)
    # Real blind inputs are unavailable. Test annual fit with a synthetic future timestamp.
    full = solution.fit(df.copy())
    for site, d in df.groupby("site"):
        h = d.iloc[-672:].copy()
        f = d.iloc[-96:][e.c.FORECAST].copy()
        f["time"] += pd.Timedelta(days=1)
        x = solution.predict(full, h, f)
        assert x.shape == (96,) and np.isfinite(x).all()
        assert (x >= 0).all() and (x <= f.capacity_mw.to_numpy()).all()
    output = subprocess.check_output([sys.executable, "-B", "run.py"], cwd=e.STUDENT, text=True)
    assert "2.4727%" in output and "1.9801%" in output
    info = dict(sha256=hashes, max_absolute_error_mw=errors, cases=96, slots=9216,
                order_check=True, annual_shape_check=True, offline_driver=output.splitlines(),
                seconds=time.perf_counter()-start)
    e.save_json(e.OUT/"verification.json", info)
    print(info)


if __name__ == "__main__":
    main()
