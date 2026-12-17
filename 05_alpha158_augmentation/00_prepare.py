"""Create a Qlib Alpha158 panel and date-purged regression windows."""
import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from alpha158_features import ALPHA158_NAMES, evaluate_batches, normalize_panel, select_factors, write_provider
from common import DATA, PROJECT, positive, publish_directory, write_json

NAME = "ashare_daily_2015_2025.parquet"
DEFAULT_SOURCE = PROJECT / "data" / NAME
if not DEFAULT_SOURCE.exists() and (Path("G:/ashare_daily") / NAME).exists():
    DEFAULT_SOURCE = Path("G:/ashare_daily") / NAME
FIELDS = ("open", "high", "low", "close", "volume")


def load_prices(source, cap, seed):
    parquet = pq.ParquetFile(source)
    basis = (parquet.schema_arrow.metadata or {}).get(b"price_adjustment", b"").decode()
    if "hfq" not in basis.lower():
        raise ValueError("The input must identify its OHLC adjustment as HFQ in Parquet metadata.")
    fields = (*FIELDS, "vwap") if "vwap" in parquet.schema_arrow.names else FIELDS
    dates = None
    symbols = set()
    for batch in parquet.iter_batches(columns=["trade_date", "exchange", "symbol"]):
        day = pc.cast(batch["trade_date"], pa.int32()).to_numpy()
        dates = np.union1d(dates, day) if dates is not None else np.unique(day)
        combined = pc.binary_join_element_wise(batch["exchange"], batch["symbol"], ".")
        symbols.update(pc.unique(combined).to_pylist())
    prefixes = {"SHSE": {"600", "601", "603", "605", "688"},
                "SZSE": {"000", "001", "002", "003", "300", "301"}}
    codes = sorted(item for item in symbols if item.split(".")[1][:3] in prefixes.get(item.split(".")[0], ()))
    if cap and len(codes) > cap:
        # For smoke runs, choose among the oldest codes with known data availability by the first day.
        first = parquet.read_row_group(0, columns=["trade_date", "exchange", "symbol", "close"])
        date0 = first["trade_date"][0]
        traded0 = pc.and_(pc.equal(first["trade_date"], date0), pc.is_finite(first["close"]))
        first = first.filter(traded0)
        early = set(pc.binary_join_element_wise(first["exchange"], first["symbol"], ".").to_pylist())
        candidates = [code for code in codes if code in early]
        if len(candidates) < cap:
            raise ValueError("Smoke cap exceeds the number of stocks with quotes on the first day.")
        codes = sorted(np.random.default_rng(seed).choice(candidates, size=cap, replace=False).tolist())
    if not codes:
        raise ValueError("No supported SHSE/SZSE A-share symbols.")
    shape = (len(dates), len(codes))
    values = {name: np.full(shape, np.nan, dtype=np.float64 if name == "close" else np.float32)
              for name in fields}
    code_set = pa.array(codes)
    for batch in parquet.iter_batches(columns=["trade_date", "exchange", "symbol", *fields]):
        combined = pc.binary_join_element_wise(batch["exchange"], batch["symbol"], ".")
        stock = pc.fill_null(pc.index_in(combined, value_set=code_set), -1).to_numpy()
        keep = stock >= 0
        days = pc.cast(batch["trade_date"], pa.int32()).to_numpy()[keep]
        loc = np.searchsorted(dates, days), stock[keep].astype(np.int32)
        for name in fields:
            values[name][loc] = batch[name].to_numpy()[keep]
    valid = np.isfinite(values["volume"]) & (values["volume"] > 0)
    valid &= np.isfinite(values["close"]) & (values["close"] > 0)
    for matrix in values.values():
        matrix[~valid | ~np.isfinite(matrix) | (matrix <= 0)] = np.nan
    dates = dates.astype("datetime64[D]")
    return dates, codes, values, valid, basis


def make_windows(dates, close, valid, args):
    train_end, val_end = np.datetime64(args.train_end), np.datetime64(args.val_end)
    if not dates[0] < train_end < val_end < dates[-1]:
        raise ValueError("Cutoffs must lie in order inside the source calendar.")
    if args.context + args.horizon > len(dates):
        raise ValueError("Calendar is shorter than input plus target window.")
    prefix = np.zeros((len(dates) + 1, valid.shape[1]), dtype=np.int32)
    np.cumsum(~valid, axis=0, dtype=np.int32, out=prefix[1:])
    days = np.arange(args.context - 1, len(dates) - args.horizon)
    ends = days + args.horizon
    complete = prefix[ends + 1] == prefix[days - args.context + 1]
    partitions = {
        "train": dates[ends] <= train_end,
        "validation": (dates[days] > train_end) & (dates[ends] <= val_end),
        "test": dates[days] > val_end,
    }
    rng = np.random.default_rng(args.data_seed)
    output, counts = {}, {}
    for split, available in partitions.items():
        split_days = days[available]
        eligible = complete[available]
        row, stock = np.where(eligible)
        counts[split] = len(row)
        if split != "train" and args.eval_per_day:
            # Whole test dates remain represented, and the stock sample is fixed across groups.
            selected = [start + np.sort(rng.choice(count, min(count, args.eval_per_day), replace=False))
                        for start, count in zip(np.r_[0, np.cumsum(eligible.sum(axis=1))[:-1]], eligible.sum(axis=1))
                        if count]
            if selected:
                take = np.concatenate(selected)
                row, stock = row[take], stock[take]
        day = split_days[row]
        if not len(day):
            raise ValueError(f"No complete windows in {split}.")
        y = np.log(close[day + args.horizon, stock] / close[day, stock])
        output[f"{split}_keys"] = np.column_stack((day, stock)).astype(np.int32)
        output[f"{split}_y"] = y.astype(np.float32)
    return output, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--train-end", default="2022-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context", type=positive, default=60)
    parser.add_argument("--horizon", type=positive, default=5)
    parser.add_argument("--max-stocks", type=int, default=0, help="First-day trading candidates for a smoke run. 0 uses all.")
    parser.add_argument("--eval-per-day", type=int, default=0, help="Use all eligible validation/test stocks by default. Positive caps are for smoke tests.")
    parser.add_argument("--data-seed", type=int, default=41)
    parser.add_argument("--factors", nargs="+", choices=ALPHA158_NAMES, help="Optional subset of Qlib feature names.")
    parser.add_argument("--feature-workers", type=positive, default=1, help="Qlib feature computation workers.")
    parser.add_argument("--feature-batch-stocks", type=positive, default=64)
    args = parser.parse_args()
    if min(args.max_stocks, args.eval_per_day, args.data_seed) < 0:
        parser.error("Limits and seed must be nonnegative.")
    if args.factors and len(set(args.factors)) != len(args.factors):
        parser.error("Factor names must be unique.")
    if args.out.exists():
        raise FileExistsError(args.out)

    dates, codes, prices, valid, basis = load_prices(args.source, args.max_stocks, args.data_seed)
    windows, counts = make_windows(dates, prices["close"], valid, args)
    active = select_factors(prices, args.factors)
    names = [name for _, name in active]
    print(f"{len(codes):,} stocks; {len(dates):,} dates; {len(names)} Alpha158 features; windows {counts}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".prepare-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        provider = Path(temp) / "qlib"
        write_provider(provider, dates, codes, prices)
        del prices
        matrix = np.lib.format.open_memmap(stage / "features.npy", mode="w+", dtype=np.float32,
                                           shape=(len(codes), len(dates), len(active)))
        for sl, batch in evaluate_batches(provider, dates, codes, active, args.feature_workers, args.feature_batch_stocks):
            batch[~np.isfinite(batch)] = np.nan
            batch[~valid[:, sl].T] = np.nan
            matrix[sl] = batch
            print(f"Computed factors for {sl.stop}/{len(codes)} stocks", flush=True)
        train_dates = np.flatnonzero(dates <= np.datetime64(args.train_end))
        details, sample_n = normalize_panel(matrix, valid, train_dates, names, args.data_seed, args.feature_batch_stocks)
        matrix.flush()
        del matrix
        np.savez_compressed(stage / "windows.npz", dates=dates, symbols=np.asarray(codes), **windows)
        write_json(stage / "metadata.json", {
            "id": uuid4().hex, "source": args.source.name, "price_basis": basis, "feature_set": "alpha158",
            "qlib_version": version("pyqlib"), "feature_layout": "stock_date_factor",
            "normalization_sample_size": sample_n,
            "context": args.context, "horizon": args.horizon, "stocks": len(codes), "dates": len(dates),
            "sampled_stocks": args.max_stocks, "train_end": args.train_end, "val_end": args.val_end,
            "data_seed": args.data_seed, "eval_per_day": args.eval_per_day, "eligible_windows": counts,
            "prepared_windows": {split: len(windows[f"{split}_y"]) for split in counts}, "factors": details,
        })
        publish_directory(stage, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
