"""Shared paths, dataset loading, and out-of-sample metrics."""
import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np
from scipy.stats import rankdata

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs" / "05_alpha158_augmentation"
DATA = RUNS / "data"
GROUPS = ("real", "gaussian", "diffusion", "label_diffusion")
MODELS = ("lightgbm", "mlp")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish_directory(staging, destination):
    for delay in (0.0, 0.1, 0.3, 0.8, 1.5):
        sleep(delay)
        if destination.exists():
            raise FileExistsError(destination)
        try:
            staging.rename(destination)
            return
        except PermissionError as exc:
            # Windows scanners can briefly hold new model checkpoints open.
            if getattr(exc, "winerror", None) not in {5, 32, 33} or delay == 1.5:
                raise


class Dataset:
    def __init__(self, folder):
        self.meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if self.meta.get("feature_set") != "alpha158" or self.meta.get("feature_layout") != "stock_date_factor":
            raise ValueError("Expected an Alpha158 panel from this experiment's 00_prepare.py.")
        self.features = np.load(folder / "features.npy", mmap_mode="r", allow_pickle=False)
        with np.load(folder / "windows.npz", allow_pickle=False) as source:
            self.windows = {name: source[name] for name in source.files}
        self.offsets = np.arange(1 - self.meta["context"], 1)

    def inputs(self, keys):
        rows = keys[:, :1] + self.offsets
        return self.features[keys[:, 1:2], rows]

    def snapshots(self, keys):
        return self.features[keys[:, 1], keys[:, 0]]

    def split(self, name):
        return self.windows[f"{name}_keys"], self.windows[f"{name}_y"]


def daily_ic(keys, target, predicted, min_stocks):
    dates, starts, sizes = np.unique(keys[:, 0], return_index=True, return_counts=True)
    result = np.full(len(dates), np.nan)
    for idx, (start, count) in enumerate(zip(starts, sizes)):
        if count >= min_stocks:
            stop = start + count
            a = rankdata(target[start:stop])
            b = rankdata(predicted[start:stop])
            a -= a.mean()
            b -= b.mean()
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm:
                result[idx] = np.dot(a, b) / norm
    return dates, result, sizes


def average_ic(ic):
    observed = ic[np.isfinite(ic)]
    return float(observed.mean()) if observed.size else None
