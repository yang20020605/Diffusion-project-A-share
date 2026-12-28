"""Step 0: align the filtered Parquet and summarize observed A-share paths."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market_data import FEATURES, PANEL, SOURCE, date_splits, make_panel, path_summary, price_band_summary, quantiles, save_json, values_at, window_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--embargo", type=int, default=80)
    parser.add_argument("--out", type=Path, default=PANEL.parent)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context", type=int, default=60)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    panel = make_panel(args.source)
    dates = panel["dates"]
    returns = panel["features"][..., :1]
    splits = date_splits(dates, args.train_end, args.val_end, args.embargo)
    training = returns[splits["train"], :, 0]
    counts = {}
    for name, mask in splits.items():
        counts[name] = {
            "dates": int(mask.sum()),
            "valid_returns": int(np.isfinite(returns[mask]).sum()),
            "one_day_windows": len(window_indices(returns, mask, args.context, 1)),
            "twenty_day_windows": len(window_indices(returns, mask, args.context, 20)),
        }
    indices = window_indices(returns, splits["train"], 0, 20)
    if not len(indices):
        raise ValueError("No complete 20-day training paths are available for the reference statistics.")
    selected = np.random.default_rng(42).choice(len(indices), min(len(indices), 20000), replace=False)
    paths = values_at(returns, indices[selected], 20)[..., 0]
    shadows = {}
    for column in (2, 3):
        values = panel["features"][splits["train"], :, column]
        valid = np.isfinite(values)
        shadows[FEATURES[column]] = {
            "rows": int(valid.sum()),
            "exact_zero_rate": float((values[valid] == 0).mean()) if valid.any() else None,
            "positive_quantiles": quantiles(values[values > 0]),
        }
    summaries = {
        "source": str(args.source.resolve()), "symbols": len(panel["symbols"]),
        "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "train_end": args.train_end, "val_end": args.val_end, "context": args.context,
        "splits": counts, "missing_return_fraction": float((~np.isfinite(returns)).mean()),
        "train_return_quantiles": quantiles(training),
        "train_zero_by_price": price_band_summary(training, panel["prev_close"][splits["train"]]),
        "train_shadows": shadows,
        "train_twenty_day_reference": path_summary(paths),
        "note": "Uses the supplied filtered universe and source prices. Full-period selection limits point-in-time claims.",
    }
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "panel.npz", **panel,
                        train_end=args.train_end, val_end=args.val_end,
                        embargo=args.embargo)
    save_json(args.out / "data_summary.json", summaries)
    values = training[np.isfinite(training)]
    low, high = np.quantile(values, (0.005, 0.995))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(100 * values, bins=100, range=(100 * low, 100 * high), density=True)
    ax.set(xlabel="Daily log return (%)", ylabel="Density", title="Training returns (central 99% shown)")
    fig.tight_layout()
    fig.savefig(args.out / "training_distribution.png", dpi=140)
    plt.close(fig)
    print(f"Prepared {len(panel['symbols']):,} securities and {len(dates):,} dates in {args.out}")


if __name__ == "__main__":
    main()
