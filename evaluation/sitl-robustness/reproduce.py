"""Verify inputs and reproduce the SITL evaluation in a new directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {relative}")
    print("Archive checksums verified.", flush=True)


def unpack(work):
    count = 0
    for path in sorted((ROOT / "recordings").glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                target = (work / member).resolve()
                if not target.is_relative_to(work) or target.exists():
                    raise ValueError(f"Unsafe or duplicate path: {member}")
                archive.extract(member, work)
                count += target.name == "flight.json"
    if count != 60:
        raise ValueError(f"Expected 60 recordings, found {count}")


def plot(work, results):
    source = work / "source"
    source.mkdir()
    for name in ("learn", "data", "follow_data", "experiment", "extend"):
        shutil.copy(work / f"{name}.py", source)
    shutil.copy(ROOT / "plots/monitor.py", source)
    shutil.copy(results / "results/decisions.csv.gz", work)
    shutil.copy(results / "results/per_flight.csv", work)
    shutil.copy(results / "followresults/decisions.csv.gz", work / "follow.csv.gz")
    subprocess.run([sys.executable, ROOT / "plots/plots.py"], cwd=work, check=True)
    for path in (ROOT / "metrics").glob("*.csv"):
        if path.read_bytes() != (work / path.name).read_bytes():
            raise ValueError(f"Metric mismatch: {path.name}")
    print("All four metric exports matched. Figures:", work / "paper")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "plots", "full"])
    mode = parser.parse_args().mode
    verify()
    if mode == "verify":
        return
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Run with Python assertions enabled.")
    work = Path(tempfile.mkdtemp(prefix="run-", dir=ROOT)).resolve()
    print("Working directory:", work, flush=True)
    shutil.copytree(ROOT / "analysis", work, dirs_exist_ok=True)
    if mode == "full":
        unpack(work)
        env = dict(os.environ)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        subprocess.run(["bash", "rerun.sh"], cwd=work, env=env, check=True)
        subprocess.run([sys.executable, "compare.py"], cwd=work, check=True)
        subprocess.run([sys.executable, "factorial.py"], cwd=work, check=True)
        import gzip
        for path in (ROOT / "factorial").glob("*"):
            generated = work / "factorial" / path.name
            read = gzip.decompress if path.suffix == ".gz" else bytes
            if read(path.read_bytes()) != read(generated.read_bytes()):
                raise ValueError(f"Factorial mismatch: {path.name}")
        print("Factorial outputs matched.")
    plot(work, work if mode == "full" else work / "reference")


if __name__ == "__main__":
    main()
