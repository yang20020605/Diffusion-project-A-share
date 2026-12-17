"""Evaluate Qlib's Alpha158 expressions on the experiment's local day bars."""
from itertools import islice

import numpy as np
import pandas as pd
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

ALPHA158_EXPRESSIONS, ALPHA158_NAMES = Alpha158DL.get_feature_config()


def select_factors(fields, requested=None):
    missing = set(ALPHA158_NAMES) - set(requested or ALPHA158_NAMES)
    active = []
    for expression, name in zip(ALPHA158_EXPRESSIONS, ALPHA158_NAMES):
        if name in missing:
            continue
        if name == "VWAP0" and "vwap" not in fields:
            if requested is not None:
                raise ValueError("VWAP0 requires an HFQ vwap column in the input Parquet.")
            continue
        active.append((expression, name))
    return active


def write_provider(root, dates, codes, prices):
    """Qlib's day-bin format starts with the first calendar offset as float32."""
    calendar = root / "calendars"
    calendar.mkdir(parents=True)
    (calendar / "day.txt").write_text("\n".join(dates.astype(str)) + "\n", encoding="ascii")
    bar = np.empty(len(dates) + 1, dtype="<f4")
    bar[0] = 0
    for idx, code in enumerate(codes):
        instrument = root / "features" / code.lower()
        instrument.mkdir(parents=True)
        for field, values in prices.items():
            bar[1:] = values[:, idx]
            bar.tofile(instrument / f"{field}.day.bin")


def evaluate_batches(root, dates, codes, active, workers, batch_size):
    qlib.init(provider_uri=str(root), kernels=workers, expression_cache=None, dataset_cache=None)
    expressions = [expression for expression, _ in active]
    times = pd.DatetimeIndex(dates)
    instrument = iter(codes)
    start = 0
    while group := list(islice(instrument, batch_size)):
        with np.errstate(divide="ignore", invalid="ignore"):
            frame = D.features(group, expressions, start_time=times[0], end_time=times[-1], freq="day")
        if not frame.index.is_unique:
            raise ValueError("Qlib returned duplicate instrument-date rows.")
        expected = pd.MultiIndex.from_product([group, times], names=["instrument", "datetime"])
        values = frame.reindex(index=expected, columns=expressions).to_numpy(dtype=np.float32, copy=True)
        stop = start + len(group)
        yield slice(start, stop), values.reshape(len(group), len(dates), len(expressions))
        start = stop


def normalize_panel(matrix, valid, train_dates, names, seed, batch_size):
    """Fit feature preprocessing on a reproducible sample of real training bars."""
    possible = np.flatnonzero(valid[train_dates].T)
    if not possible.size:
        raise ValueError("There are no valid training bars for feature normalization.")
    rng = np.random.default_rng(seed)
    picked = rng.choice(possible, min(250000, len(possible)), replace=False)
    stock, day = np.divmod(picked, len(train_dates))
    sample = matrix[stock, train_dates[day]]
    lower, upper, means, scales, observed = (np.empty(matrix.shape[-1]) for _ in range(5))
    for col, name in enumerate(names):
        values = sample[:, col]
        finite = values[np.isfinite(values)]
        observed[col] = len(finite)
        if not len(finite):
            raise ValueError(f"Alpha158 feature {name} has no finite observations in the training sample.")
        lower[col], upper[col] = np.quantile(finite, [0.005, 0.995])
        np.clip(finite, lower[col], upper[col], out=finite)
        means[col] = finite.mean(dtype=np.float64)
        scales[col] = finite.std(dtype=np.float64)
        if not np.isfinite(scales[col]) or scales[col] == 0:
            raise ValueError(f"Alpha158 feature {name} is constant after training winsorization.")
    del sample

    finite_total = np.zeros(matrix.shape[-1], dtype=np.int64)
    for start in range(0, len(matrix), batch_size):
        block = matrix[start:start + batch_size]
        finite_total += np.isfinite(block).sum(axis=(0, 1))
        np.clip(block, lower, upper, out=block)
        np.subtract(block, means, out=block)
        np.divide(block, scales, out=block)
    fraction = finite_total / (matrix.shape[0] * matrix.shape[1])
    return [{"name": name, "mean": float(m), "std": float(s), "bounds": [float(lo), float(hi)],
             "training_observed": int(n), "observed_fraction": float(f)}
            for name, m, s, lo, hi, n, f in zip(names, means, scales, lower, upper, observed, fraction)], len(picked)
