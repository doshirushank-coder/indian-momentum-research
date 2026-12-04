"""The price-only rerun sandbox: rebuild features, candidates, labels and factors on the price-only series without touching old outputs.

    python -m src.backtest.price_only_sandbox --step setup          # (re)create data/price_only/root
    python -m src.backtest.price_only_sandbox --step features       # the core indicators, the pivot levels, the volume features, the channel fit
    python -m src.backtest.price_only_sandbox --step ml             # the candidate build, the label grid, the factor table (the pattern detectors inside)
    python -m src.backtest.price_only_sandbox --step sync           # refresh the sandbox code copy (keeps its data)

Every module computes ROOT = Path(__file__).resolve().parents[2], so running a *copy* of src/ from data/price_only/root makes
the sandbox the project root: outputs land in data/price_only/root/data/processed/... and data/price_only/root/results/. Inputs are
symlinks to the main data; `processed/adjusted` points at the main `processed/adjusted_px` (the price-only rerun-only series).
the RS rating RS (`features/rs`) and the non-price inputs are linked unchanged. Steps run with the main .venv Python, resumable at
the level of each module's own checkpoints, and log their runtimes to data/price_only/root/steps.log.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
SANDBOX = MAIN / "data/price_only/root"
PROCESSED = MAIN / "data/processed"
# Main processed entries the sandbox must not inherit (rebuilt or replaced inside the sandbox).
REBUILT = {"adjusted", "adjusted_tr", "adjusted_px", "features", "ml"}
# Feature inputs kept as they are (the RS rating RS stays by design; the others are not built from adjusted prices).
FEATURES_LINKED = ["rs", "sectors.csv", "size_groups.parquet", "size_groups_traded_value.parquet",
                   "index_momentum.parquet"]
STEPS = {
    "features": [["-m", "src.features.core"], ["-m", "src.features.pivots"], ["-m", "src.features.volume"],
                 ["-m", "src.features.channel", "--section", "channel", "--workers", "6"],
                 ["-m", "src.features.channel", "--section", "channel_tuned", "--workers", "6"]],
    "ml": [["-m", "src.models.candidates", "--workers", "6"], ["-m", "src.models.labels"],
           ["-m", "src.models.factors", "--workers", "6"]],
}


def _link(target: Path, link: Path):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    link.symlink_to(target)


def code_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")) + sorted((root / "config").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def sync_code():
    for name in ("src", "config"):
        dest = SANDBOX / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(MAIN / name, dest, ignore=shutil.ignore_patterns("__pycache__"))
    (SANDBOX / "code_sha256.txt").write_text(code_digest(SANDBOX) + "\n")


def setup():
    if not (PROCESSED / "adjusted_px/day").is_dir():
        raise SystemExit("Build the price-only series first: python -m src.data.adjusted_tr --price-only")
    SANDBOX.mkdir(parents=True, exist_ok=True)
    sync_code()
    data = SANDBOX / "data"
    _link(MAIN / "data/raw", data / "raw")
    for entry in PROCESSED.iterdir():
        if entry.name not in REBUILT:
            _link(entry, data / "processed" / entry.name)
    _link(PROCESSED / "adjusted_px", data / "processed/adjusted")
    for name in FEATURES_LINKED:
        if (PROCESSED / "features" / name).exists():
            _link(PROCESSED / "features" / name, data / "processed/features" / name)
    (data / "processed/ml").mkdir(parents=True, exist_ok=True)
    (SANDBOX / "results/ml").mkdir(parents=True, exist_ok=True)
    print(f"Sandbox ready at {SANDBOX.relative_to(MAIN)}; code {code_digest(SANDBOX)[:12]}")


def run(step: str):
    if not (SANDBOX / "src").is_dir():
        raise SystemExit("Run --step setup first")
    env = {**os.environ, "PYTHONPATH": str(SANDBOX)}
    for args in STEPS[step]:
        began = time.monotonic()
        result = subprocess.run([sys.executable, *args], cwd=SANDBOX, env=env)
        line = f"{time.strftime('%Y-%m-%d %H:%M')} {' '.join(args)} exit {result.returncode} {time.monotonic() - began:.0f}s"
        with (SANDBOX / "steps.log").open("a") as log:
            log.write(line + "\n")
        print(line, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["setup", "sync", *STEPS], required=True)
    step = parser.parse_args().step
    if step == "setup":
        setup()
    elif step == "sync":
        sync_code()
        print(f"Code synced; {code_digest(SANDBOX)[:12]}")
    else:
        run(step)


if __name__ == "__main__":
    main()
