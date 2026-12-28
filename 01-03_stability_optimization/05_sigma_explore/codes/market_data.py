"""Build and sample a date-aligned A-share panel."""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "ashare_daily_2015_2025_filtered_20p5.parquet"
local_source = Path("G:/ashare_daily") / SOURCE.name
if not SOURCE.is_file() and local_source.is_file():
    SOURCE = local_source
PANEL = ROOT / "runs" / "00_data" / "panel.npz"
RUNS = ROOT / "runs"
FEATURES = ("close_return", "open_gap", "upper_shadow", "lower_shadow")
PRICE_BANDS = (0, 5, 20, 50, np.inf)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def make_panel(source):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    columns = ("open", "high", "low", "close", "volume")
    table = pq.read_table(source, columns=["trade_date", "exchange", "symbol", *columns])
    date_values = table["trade_date"].combine_chunks().cast(pa.int32()).to_numpy()
    dates, date_ids = np.unique(date_values, return_inverse=True)
    securities = pc.binary_join_element_wise(table["exchange"], table["symbol"], ".")
    encoded = pc.dictionary_encode(securities.combine_chunks())
    symbols = np.asarray(encoded.dictionary.to_pylist(), dtype="U")
    symbol_ids = encoded.indices.to_numpy()
    index = date_ids * len(symbols) + symbol_ids
    expected = len(dates) * len(symbols)
    if len(index) != expected or len(np.unique(index)) != expected:
        raise ValueError("Expected one row for each trading date and security in the aligned Parquet.")

    def aligned(field):
        values = np.empty(expected, dtype=np.float64)
        values[index] = table[field].combine_chunks().to_numpy()
        return values.reshape(len(dates), len(symbols))

    op, high, low, close, volume = map(aligned, columns)
    prev = np.full_like(close, np.nan)
    prev[1:] = close[:-1]
    traded = np.isfinite(volume) & (volume > 0) & np.isfinite(close) & (close > 0)
    adjacent = np.zeros_like(traded)
    adjacent[1:] = traded[1:] & traded[:-1]
    prev[~adjacent] = np.nan

    top, bottom = np.maximum(op, close), np.minimum(op, close)
    valid_ohlc = adjacent & np.isfinite(op) & np.isfinite(high) & np.isfinite(low)
    valid_ohlc &= (low > 0) & (high >= top) & (low <= bottom)
    features = np.full((*close.shape, len(FEATURES)), np.nan, dtype=np.float32)
    features[adjacent, 0] = np.log(close[adjacent] / prev[adjacent])
    features[valid_ohlc, 1] = np.log(op[valid_ohlc] / prev[valid_ohlc])
    features[valid_ohlc, 2] = np.log(high[valid_ohlc] / top[valid_ohlc])
    features[valid_ohlc, 3] = np.log(bottom[valid_ohlc] / low[valid_ohlc])
    return {"features": features, "prev_close": prev, "dates": dates.astype("datetime64[D]"), "symbols": symbols}


def load_panel(path):
    with np.load(path, allow_pickle=False) as store:
        return {name: store[name] for name in store.files}


def date_splits(dates, train_end, val_end, embargo=80):
    first, second = np.datetime64(train_end), np.datetime64(val_end)
    val_start = int(np.searchsorted(dates, first, side="right"))
    test_start = int(np.searchsorted(dates, second, side="right"))
    if not (0 < val_start < test_start <= len(dates)):
        raise ValueError("The date cutoffs must leave training, validation and test dates.")
    n, e = len(dates), int(embargo)
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[: max(0, val_start - e)] = True
    val[val_start : max(val_start, test_start - e)] = True
    test[test_start:] = True
    split = {"train": train, "validation": val, "test": test}
    if not all(mask.any() for mask in split.values()):
        raise ValueError("Embargo is too large for one of the splits.")
    return split


def window_indices(values, date_mask, context, horizon):
    length = context + horizon
    if context < 0 or horizon < 1 or length > len(values):
        raise ValueError("Window length is outside the available date range.")
    valid = np.isfinite(values).all(axis=-1)
    prefix = np.zeros((len(valid) + 1, valid.shape[1]), dtype=np.int32)
    np.cumsum(~valid, axis=0, dtype=np.int32, out=prefix[1:])
    positions = np.arange(len(valid) - length + 1)
    # Historical context can cross a boundary. All generated target dates stay inside the split.
    target_dates = date_mask[positions + context] & date_mask[positions + length - 1]
    return np.argwhere((prefix[length:] == prefix[:-length]) & target_dates[:, None])


def choose_windows(values, date_mask, context, horizon, limit, seed):
    indices = window_indices(values, date_mask, context, horizon)
    if len(indices) == 0:
        raise ValueError("No complete windows are available for this split and window size.")
    rng = np.random.default_rng(seed)
    return indices[rng.permutation(len(indices))[:limit]]


def values_at(values, indices, length):
    dates = indices[:, :1] + np.arange(length)
    return values[dates, indices[:, 1:2]]


def quantiles(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return {str(q): float(np.quantile(finite, q)) if finite.size else None
            for q in (0.01, 0.05, 0.5, 0.95, 0.99)}


def price_band_summary(current, prev, tick=None):
    result = []
    if tick is not None and (not np.isfinite(tick) or tick <= 0):
        raise ValueError("The quote tick must be positive.")
    current, prev = np.asarray(current, dtype=float), np.broadcast_to(prev, np.shape(current))
    rebased = None
    if tick is not None:
        with np.errstate(invalid="ignore", over="ignore"):
            new = np.rint(np.exp(current) * prev / tick)
            prior = np.rint(prev / tick)
        # A zero quote is outside the experiment domain.
        rebased = np.isfinite(new) & (new > 0) & (new == prior)
    for lo, hi in zip(PRICE_BANDS, PRICE_BANDS[1:]):
        mask = np.isfinite(current) & np.isfinite(prev) & (prev >= lo) & (prev < hi)
        result.append({
            "previous_close_from": lo,
            "previous_close_to_exclusive": hi if np.isfinite(hi) else None,
            "rows": int(mask.sum()),
            "exact_zero_rate": float((current[mask] == 0).mean()) if mask.any() else None,
            "zero_rate_after_tick_rounding": float(rebased[mask].mean()) if rebased is not None and mask.any() else None,
        })
    return result


TAIL_SIGMA_LEVELS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)
TAIL_ABS_RETURN_LEVELS = {}

def tail_summary(values, mean, std):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    result = {
        "samples": values.size,
        "nonfinite_rate": float((~valid).mean()),
        "quantiles": quantiles(values),
    }
    for level in TAIL_SIGMA_LEVELS:
        result[f"outside_{level}_train_sigma_rate"] = float(
            np.mean(valid & (np.abs(values - mean) > level * std))
        )
    for name, level in TAIL_ABS_RETURN_LEVELS.items():
        result[f"outside_abs_{name}_rate"] = float(
            np.mean(valid & (np.abs(values) > level))
        )
    return result


def path_summary(paths):
    paths = np.asarray(paths, dtype=float)
    valid = np.isfinite(paths).all(axis=-1)
    path_values = paths[valid]
    summary = {"paths": int(valid.size), "nonfinite_path_rate": float((~valid).mean())}
    if not len(path_values):
        return summary
    cumulative = path_values.cumsum(axis=1)
    with_zero = np.concatenate((np.zeros((len(cumulative), 1)), cumulative), axis=1)
    drawdown = -np.expm1(with_zero - np.maximum.accumulate(with_zero, axis=1))
    absolute = np.abs(path_values)
    autocorr = {}
    for lag in (1, 2, 5, 10):
        if lag < paths.shape[-1]:
            left = absolute[:, :-lag].ravel()
            right = absolute[:, lag:].ravel()
            autocorr[str(lag)] = float(np.corrcoef(left, right)[0, 1]) if left.std() > 0 and right.std() > 0 else None
    return {
        **summary,
        "cumulative_log_return": quantiles(cumulative[:, -1]),
        "daily_log_return": quantiles(path_values),
        "realized_volatility": quantiles(np.sqrt(np.square(path_values).sum(axis=1))),
        "max_drawdown": quantiles(drawdown.max(axis=1)),
        "absolute_return_autocorrelation": autocorr,
    }
