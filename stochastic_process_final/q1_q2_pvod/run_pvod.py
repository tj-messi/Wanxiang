"""Run the original PVOD example in a dedicated interpreter; no upstream edits."""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "Wanxiang/packages/energy-expert"
DATA = PKG / "dataset/PVOD/station00.csv"
SHA = "065315cc5542dcdc6963332a47c5f21e691dbae8"
MODELS = ["SeasonalNaive", "AutoRidge", "AutoLGBM"]


def main(stage):
    os.chdir(ROOT)
    sha = subprocess.check_output(["git", "-C", str(PKG), "rev-parse", "HEAD"], text=True).strip()
    if sha != SHA:
        raise ValueError(sha)
    subprocess.run(["git", "-C", str(PKG), "diff", "--exit-code", "HEAD", "--", "."], check=True)
    out = Path("outputs") / stage
    if out.exists():
        raise FileExistsError(f"{out} already exists; use a fresh run directory")
    data = DATA.relative_to(ROOT)
    if stage == "smoke":
        import pandas as pd
        # Only the first 1,920 points of the continuous training block.
        data = Path("smoke_train.csv")
        df = pd.read_csv(DATA).sort_values("date_time").drop_duplicates("date_time")
        df.tail(15802).head(1920).to_csv(data, index=False)
    models = MODELS[:2] if stage == "q1" else MODELS
    cmd = [sys.executable, str(PKG.relative_to(ROOT) / "examples/pvod_models_pipeline.py"),
           str(data), "--models", *models, "--h", "96", "--step", "96", "--context", "672",
           "--season-length", "96", "--num-samples", "1" if stage == "smoke" else "3",
           "--top-k", str(len(models)), "--plot", "--plot-seed", "42", "--output", out.as_posix()]
    settings = dict(PYTHONPATH=str(PKG), PYTHONHASHSEED="0", PYTHONUTF8="1", MPLBACKEND="Agg",
                    MPLCONFIGDIR=str(ROOT / ".mpl"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1")
    log = ROOT / "logs"
    log.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone()
    prefix = log / f"{stage}_{stamp:%Y%m%d_%H%M%S}"
    info = dict(stage=stage, time=stamp.isoformat(), commit=sha, python=sys.version,
                platform=platform.platform(), env=settings, command=subprocess.list2cmdline(cmd),
                station00_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                packages={p.name: p.version for p in md.distributions()})
    print(info["command"], prefix, flush=True)
    start = time.perf_counter()
    with prefix.with_suffix(".log").open("xb") as stream:
        result = subprocess.run(cmd, env={**os.environ, **settings}, stdout=stream, stderr=subprocess.STDOUT)
    info.update(seconds=time.perf_counter() - start, returncode=result.returncode)
    prefix.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(prefix.with_suffix(".log").read_text(encoding="utf8", errors="replace")[-2000:])
    print(stage, info["seconds"], "s")
    result.check_returncode()


if __name__ == "__main__":
    if sys.argv[1] not in ("smoke", "q1", "q2"):
        raise SystemExit("choose smoke, q1 or q2")
    main(sys.argv[1])
