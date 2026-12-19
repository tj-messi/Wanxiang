"""Check the full upstream environment or install the locked CPU dependency subset."""
import os
import hashlib
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from packaging.markers import Marker
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "Wanxiang/packages/energy-expert"
UV = ROOT / ".tools/bin/uv.exe"
ENV = ROOT / ".cpu"
os.environ.update(UV_CACHE_DIR=str(ROOT / ".cache"), UV_PYTHON=sys.executable,
                  UV_HTTP_TIMEOUT="20", UV_HTTP_RETRIES="1", UV_NO_PROGRESS="1",
                  UV_LINK_MODE="copy", UV_CONCURRENT_DOWNLOADS="16")


def run(*args, limit=150):
    start = time.monotonic()
    print("uv", *args, flush=True)
    try:
        subprocess.run([UV, *args], cwd=PKG, check=True, timeout=limit)
    finally:
        print("seconds:", round(time.monotonic() - start, 3), flush=True)


def locked_wheels():
    lock = tomllib.loads((PKG / "uv.lock").read_text(encoding="utf8"))
    tags = set(sys_tags())
    pending = ["statsforecast", "mlforecast", "lightgbm", "matplotlib"]
    by_name = {}
    while pending:
        name = pending.pop()
        if name in by_name:
            continue
        pkg, = [p for p in lock["package"] if p["name"] == name and
                any(Marker(m).evaluate() for m in p.get("resolution-markers", ["python_version >= '3'"]))]
        for wheel in pkg["wheels"]:
            if tags.intersection(parse_wheel_filename(wheel["url"].split("/")[-1])[3]):
                by_name[name] = f'{name} @ {wheel["url"]} --hash={wheel["hash"]}'
                break
        else:
            raise RuntimeError(f"No wheel for {name}")
        pending.extend(dep["name"] for dep in pkg.get("dependencies", [])
                       if "marker" not in dep or Marker(dep["marker"]).evaluate())
    return sorted(by_name.values())


def fetch(line):
    name, _, url, check = line.split()
    target = ROOT / ".wheels" / url.split("/")[-1]
    target.parent.mkdir(exist_ok=True)
    digest = check.split(":")[-1]
    for mirror in ("repo.huaweicloud.com/repository/pypi", "pypi.tuna.tsinghua.edu.cn",
                   "files.pythonhosted.org"):
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            break
        subprocess.run([r"D:\Git\mingw64\bin\curl.exe", "-fsSL", "--noproxy", "*",
                        "--max-time", "65", "--connect-timeout", "6", "-o", target,
                        url.replace("files.pythonhosted.org", mirror)])
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    print("verified", name, flush=True)
    return target


if __name__ == "__main__":
    os.chdir(ROOT)
    run("--version")
    if sys.argv[1] == "full":
        run("sync", "--locked", "--group", "dev", limit=20)
    elif sys.argv[1] in ("cpu", "mirror"):
        req = ROOT / "cpu-wheels.txt"
        req.write_text("\n".join(locked_wheels()) + "\n", encoding="utf8")
        if not ENV.exists():
            run("venv", ENV, "--python", sys.executable)
        if sys.argv[1] == "mirror":
            with ThreadPoolExecutor(6) as pool:
                files = list(pool.map(fetch, locked_wheels()))
            run("pip", "install", "--python", ENV / "Scripts/python.exe", "--offline",
                "--no-deps", *files)
        else:
            run("pip", "install", "--python", ENV / "Scripts/python.exe", "--require-hashes",
                "--no-deps", "-r", req)
        run("pip", "check", "--python", ENV / "Scripts/python.exe")
    else:
        raise SystemExit("choose full, cpu or mirror")
