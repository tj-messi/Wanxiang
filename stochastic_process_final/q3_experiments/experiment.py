"""Run dev, replay, then public in order. Percentages include all 96 slots."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import platform
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import candidates as c
import solution_original_backup as original

ROOT = Path(__file__).resolve().parent
STUDENT = ROOT.parent / "Wanxiang_PV_Student"
OUT = ROOT / "results"
FOLDS = {f"dev{i+1}": (pd.Timestamp("2025-04-20") + pd.Timedelta(days=32*i), 4)
         for i in range(4)}
FOLDS.update(replay=(pd.Timestamp("2025-08-26"), 12),
             public=(pd.Timestamp("2025-11-30"), 4))
STATIC, FILTER = "M4_static_prior", "M4_hmm_filter"
BASE = ["SeasonalNaive", "M0_Ridge"]
COMMON = ["M1_L2", "M1_L1", "M2", "M3"]
KS = (2, 3, 4)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_inputs():
    files = [STUDENT/"run.py", ROOT/"solution_original_backup.py", STUDENT/"train.csv"]
    archive = STUDENT.with_name("Wanxiang_PV_Student(1).zip")
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            for path, expected in zip(files, ("run.py", "solution.py", "train.csv")):
                name, = [n for n in z.namelist() if Path(n).name == expected]
                assert z.read(name) == path.read_bytes()
    files.extend([ROOT/"candidates.py", Path(__file__)])
    return {file.name: digest(file) for file in files}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def save_table(name, df):
    df.to_csv(OUT/f"{name}.csv", index=False)
    df.to_json(OUT/f"{name}.json", orient="records", indent=2, double_precision=12)


def evaluate(df, fold, ks):
    start, count = FOLDS[fold]
    end = start + pd.Timedelta(days=count*8)
    train = df[df.time < start]
    held = df[(df.time >= start) & (df.time < end)]
    assert train.time.max() + pd.Timedelta(minutes=15) == start
    assert len(held) == 3*count*768 and len(train) == (start - df.time.min()).days*288
    kinds = COMMON + [f"{name}:{k}" for k in ks for name in (STATIC, FILTER)]
    ridge = original.fit(train)
    frames = []
    for site, d in train.groupby("site"):
        start_time = time.perf_counter()
        fitted = c.fit_site(d, kinds)
        group = held[held.site == site]
        for i in range(count):
            case = group.iloc[i*768:(i+1)*768]
            h = case.iloc[:672].copy()
            truth = case.iloc[672:].copy()
            f = truth[c.FORECAST].copy()
            assert f.time.iloc[0] == start + pd.Timedelta(days=8*i+7)
            pred = {"SeasonalNaive": h.power_mw.to_numpy()[-96:],
                    "M0_Ridge": original.predict(ridge, h, f), **c.predict_site(fitted, h, f)}
            for key, arr in pred.items():
                assert arr.shape == (96,) and np.isfinite(arr).all()
                assert (arr >= 0).all() and (arr <= f.capacity_mw.to_numpy()).all()
                if fold != "dev1" and len(ks) == 1:
                    key = key.split(":")[0]
                truth[key] = arr
            truth["fold"] = fold
            truth["date"] = f.time.iloc[0].date().isoformat()
            frames.append(truth)
        print(fold, site, round(time.perf_counter()-start_time, 3), "s", flush=True)
    return pd.concat(frames, ignore_index=True)


def case_scores(points, cols):
    e = points[cols].sub(points.power_mw, axis=0).abs().div(points.capacity_mw, axis=0)*100
    group = [points.fold, points.date, points.site]
    assert (e.groupby(group).size() == 96).all()
    return e.groupby(group).mean()


def freeze(development, hashes):
    all_k = [f"{name}:{k}" for k in KS for name in (STATIC, FILTER)]
    trial = case_scores(development, BASE + COMMON + all_k).groupby("fold").mean()
    save_table("dev_all_k", trial.reset_index())
    score = {k: float(trial[[f"{STATIC}:{k}", f"{FILTER}:{k}"]].to_numpy().mean()) for k in KS}
    k = min(KS, key=lambda i: (score[i], i))
    mean = trial.mean()
    pool = ["M0_Ridge", "M1_L2", "M1_L1", "M2", f"{STATIC}:{k}"]
    best = min(pool, key=lambda m: (mean[m], m)).split(":")[0]
    lock = dict(k=k, joint_k_scores=score, best_F=best, hashes=hashes, seed=c.SEED, tree=c.TREE,
                tie_break="eligible history: lower dev mean then name; otherwise best_F")
    save_json(OUT/"lock.json", lock)
    print(trial.T, score, best, flush=True)


def choose(scores, best):
    dev = scores.loc[["dev1", "dev2", "dev3", "dev4"]]
    gates, eligible = {}, []
    for key, refs in [("M3", [best]), (FILTER, sorted({best, STATIC}))]:
        gates[key] = {}
        for ref in refs:
            diff = dev[key]-dev[ref]
            replay = scores.loc["replay", key]-scores.loc["replay", ref]
            gates[key][ref] = dict(dev_delta_pp=float(diff.mean()), wins=int((diff < 0).sum()),
                                   replay_delta_pp=float(replay),
                                   passed=bool(diff.mean() < 0 and (diff < 0).sum() >= 3 and replay < 0))
        if all(v["passed"] for v in gates[key].values()):
            eligible.append(key)
    winner = min(eligible, key=lambda m: (dev[m].mean(), m)) if eligible else best
    return dict(gates=gates, winner=winner, best_F=best)


def summarize(dev, replay, lock, public=None):
    cols = BASE + COMMON + [STATIC, FILTER]
    dev = dev.rename(columns={f"{m}:{lock['k']}": m for m in (STATIC, FILTER)})
    frames = [dev, replay] + ([] if public is None else [public])
    points = pd.concat([f[["fold", "date", "site", "time", "capacity_mw", "power_mw",
                            "nwp_ghi", "nwp_temp", "lmd_ghi", "lmd_temp"]+cols] for f in frames],
                       ignore_index=True)
    cases = case_scores(points, cols)
    assert len(cases) == (84 if public is None else 96)
    days = cases.groupby(["fold", "date"]).mean()
    assert (cases.groupby(["fold", "date"]).size() == 3).all()
    scores = days.groupby("fold").mean()
    best = lock["best_F"]
    if public is None:
        selected = choose(scores, best)
        save_json(OUT/"decision.json", selected)
        print(selected)
    else:
        selected = json.loads((OUT/"decision.json").read_text())
        assert selected == choose(scores.drop(index="public"), best)
        np.testing.assert_allclose(scores.loc["public", BASE], [2.4727, 1.8383], atol=.00005, rtol=0)
    winner = selected["winner"]
    sites = cases.groupby(["fold", "site"]).mean()
    for site in "ABC":
        sites.loc[("dev_mean", site), :] = sites.xs(site, level="site").filter(
            regex="^dev[1-4]$", axis=0).mean()
    scores.loc["dev_mean"] = scores.loc[["dev1", "dev2", "dev3", "dev4"]].mean()
    np.testing.assert_allclose(sites.groupby("fold").mean().sort_index(), scores.sort_index())
    for ref in sorted({best, "M0_Ridge"}):
        for name in cols:
            days[f"{name}_minus_{ref}_pp"] = days[name]-days[ref]
    days["M3_minus_M2_pp"] = days.M3-days.M2
    days["M4_filter_minus_static_pp"] = days[FILTER]-days[STATIC]
    prefix = "pre_public_" if public is None else ""
    for name, data in [("folds", scores), ("sites", sites), ("paired_days", days), ("cases", cases)]:
        save_table(prefix+name, data.reset_index())
    if public is None:
        for stage, mask in [("dev", points.fold.str.startswith("dev")), ("replay", points.fold=="replay")]:
            ids = cases.reset_index()
            ids = ids[ids.fold.isin(points.loc[mask, "fold"].unique())]
            row = ids.sort_values([winner, "date", "site"], ascending=[False, True, True]).iloc[0]
            case = points[(points.date == row.date) & (points.site == row.site)]
            assert len(case) == 96
            save_table("worst_"+stage, case)
            print("worst", stage, row.date, row.site, row[winner])
    print(scores.T.to_string())


def main(stage):
    start = time.perf_counter()
    stamp = datetime.now().astimezone().isoformat()
    OUT.mkdir(exist_ok=True)
    hashes = check_inputs()
    path = OUT/f"{stage}_points.csv"
    if path.exists():
        raise FileExistsError(path)
    if stage != "dev":
        lock = json.loads((OUT/"lock.json").read_text())
        assert hashes == lock["hashes"]
        if stage == "public":
            assert (OUT/"decision.json").exists()
    df = pd.read_csv(STUDENT/"train.csv", parse_dates=["time"])
    until = dict(dev="2025-08-26", replay="2025-11-30", public="2026-01-01")[stage]
    df = df[df.time < until].sort_values(["site", "time"])
    assert (df.groupby("site").time.diff().dropna() == pd.Timedelta(minutes=15)).all()
    if stage == "dev":
        save_table("schedule", pd.DataFrame([
            dict(fold=k, train_end=(v-pd.Timedelta(days=1)).date().isoformat(),
                 start=v.date().isoformat(), end=(v+pd.Timedelta(days=8*n-1)).date().isoformat(),
                 cases=3*n) for k, (v, n) in FOLDS.items()]))
        points = pd.concat([evaluate(df, f"dev{i}", KS) for i in range(1, 5)], ignore_index=True)
        freeze(points, hashes)
    else:
        points = evaluate(df, stage, [lock["k"]])
        dev = pd.read_csv(OUT/"dev_points.csv")
        if stage == "replay":
            summarize(dev, points, lock)
        else:
            summarize(dev, pd.read_csv(OUT/"replay_points.csv"), lock, points)
    points.to_csv(path, index=False)
    info = dict(start=stamp, seconds=time.perf_counter()-start, command=f"python experiment.py {stage}",
                python=sys.version, platform=platform.platform(), cpu_only=True, hashes=hashes,
                versions={lib.__name__: lib.__version__ for lib in (np, pd, sklearn, scipy)})
    save_json(OUT/f"{stage}_run.json", info)
    print("seconds", info["seconds"])


if __name__ == "__main__":
    main(sys.argv[1])
