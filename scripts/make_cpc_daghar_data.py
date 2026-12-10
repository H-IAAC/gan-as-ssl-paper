#!/usr/bin/env python3
"""Build CPC_daghar_data/ (pre-training data) from the DAGHAR standardized view.

The pre-training data module (minerva.data.data_modules.har_rodrigues_24.HARDataModuleCPC,
the "rodrigues_2024" configs) expects one CSV per user and split, with one row per
time step:

    CPC_daghar_data/<dataset>/{train,val,test}/<user>.csv
    columns: accel-x,accel-y,accel-z,gyro-x,gyro-y,gyro-z,user,standard activity code,activity code

The standardized view (Zenodo 13987073) stores one 60-sample window per row
(accel-x-0 ... gyro-z-59). This script unrolls each window into 60 rows and writes the
windows of every user, in file order, to that user's CSV. The data module then cuts the
series back into the same 60-sample windows (window=60, overlap=60).

Usage:
    python scripts/make_cpc_daghar_data.py --src ../standardized_view --dst ../CPC_daghar_data
    python scripts/make_cpc_daghar_data.py ... --check ../CPC_daghar_data_original
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = {  # standardized_view folder -> CPC_daghar_data folder (names used in the configs)
    "KuHar": "kuhar",
    "MotionSense": "motion",
    "RealWorld_thigh": "rw-tight",
    "RealWorld_waist": "rw-waist",
    "UCI": "uci",
    "WISDM": "wisdm",
}
SPLITS = {"train.csv": "train", "validation.csv": "val", "test.csv": "test"}
CHANNELS = ["accel-x", "accel-y", "accel-z", "gyro-x", "gyro-y", "gyro-z"]
WINDOW = 60
EXTRA = ["user", "standard activity code", "activity code"]


def unroll(df: pd.DataFrame) -> pd.DataFrame:
    x = np.stack([df[[f"{c}-{i}" for i in range(WINDOW)]].to_numpy() for c in CHANNELS], axis=-1)
    out = pd.DataFrame(x.reshape(-1, len(CHANNELS)), columns=CHANNELS)
    out["user"] = np.repeat(df["user"].to_numpy(), WINDOW)
    out["standard activity code"] = np.repeat(df["standard activity code"].to_numpy(), WINDOW)
    # The original CPC_daghar_data repeats the standard code here (column is not used in training).
    out["activity code"] = out["standard activity code"]
    return out


def build(src: Path, dst: Path) -> None:
    for src_name, dst_name in DATASETS.items():
        for split_file, split in SPLITS.items():
            df = pd.read_csv(src / src_name / split_file)
            out_dir = dst / dst_name / split
            out_dir.mkdir(parents=True, exist_ok=True)
            for user, g in df.groupby("user", sort=False):
                unroll(g).to_csv(out_dir / f"{user}.csv", index=False)
            print(f"{dst_name}/{split}: {df['user'].nunique()} users, {len(df)} windows")


def check(new: Path, ref: Path) -> bool:
    ok = True
    for dst_name in DATASETS.values():
        for split in SPLITS.values():
            a = sorted(p.name for p in (new / dst_name / split).glob("*.csv"))
            b = sorted(p.name for p in (ref / dst_name / split).glob("*.csv"))
            if a != b:
                print(f"DIFF {dst_name}/{split}: file lists differ ({len(a)} vs {len(b)})")
                ok = False
                continue
            for name in a:
                x = pd.read_csv(new / dst_name / split / name)
                y = pd.read_csv(ref / dst_name / split / name)
                if x.shape != y.shape or not np.allclose(x[CHANNELS], y[CHANNELS]) or \
                        not (x[EXTRA].to_numpy() == y[EXTRA].to_numpy()).all():
                    print(f"DIFF {dst_name}/{split}/{name}")
                    ok = False
    print("check:", "identical" if ok else "differences found")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="standardized_view/ folder")
    ap.add_argument("--dst", type=Path, required=True, help="output CPC_daghar_data/ folder")
    ap.add_argument("--check", type=Path, help="existing CPC_daghar_data/ to compare against")
    args = ap.parse_args()
    build(args.src, args.dst)
    if args.check and not check(args.dst, args.check):
        raise SystemExit(1)
