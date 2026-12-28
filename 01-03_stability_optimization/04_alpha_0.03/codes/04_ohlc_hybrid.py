"""Step 4: compare continuous OHLC generation with a discrete zero-shadow head."""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from market_data import RUNS, load_panel, path_summary, quantiles, save_json
from market_model import Sampler, add_training_args, choose_device, fit, rollout, sample_panel


def shadow_summary(values, prior_close):
    financial = np.asarray(values, dtype=float)
    close_ret, gap, upper, lower = np.moveaxis(financial, -1, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        opening = prior_close * np.exp(gap)
        close = prior_close * np.exp(close_ret)
        high = np.maximum(opening, close) * np.exp(upper)
        low = np.minimum(opening, close) * np.exp(-lower)
    finite = np.isfinite(financial).all(axis=-1)
    valid = finite & np.isfinite(high) & (low > 0)
    valid &= (high >= np.maximum(opening, close)) & (low <= np.minimum(opening, close))

    def measure(values):
        clean = values[finite]
        return {"zero_rate": float((clean == 0).mean()) if clean.size else None,
                "positive_quantiles": quantiles(clean[clean > 0])}

    return {"rows": financial.size // 4, "valid_ohlc_rate": float(valid.mean()),
            "nonfinite_feature_rate": float((~finite).mean()),
            "upper": measure(upper), "lower": measure(lower),
            "both_zero_rate": float(((upper[finite] == 0) & (lower[finite] == 0)).mean()) if finite.any() else None}


def plot_shadows(out, one_day):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column, title in zip(axes, (2, 3), ("Upper shadow", "Lower shadow")):
        cap = max(float(np.quantile(one_day["real"][..., column], 0.99)), 1e-4)
        for label, samples in one_day.items():
            values = samples[..., column].ravel()
            positive = values[np.isfinite(values) & (values > 0)]
            hist, edges = np.histogram(positive, bins=40, range=(0, cap))
            axis.stairs(hist / len(values), 100 * edges, label=label)
        axis.set(xlabel="Positive shadow log-size (%)", ylabel="Probability per bin", title=title)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "positive_shadows.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    device = choose_device(args.device)
    output = args.out or RUNS / "04_ohlc"
    if output.exists():
        raise FileExistsError(output)
    models = []
    for kind in ("flow", "hybrid"):
        checkpoint = fit(args, panel, output / kind, kind, 4, device)
        models.append(Sampler(checkpoint, panel, device))

    horizon = 20
    indices, history, truth, prev = sample_panel(panel, models, args.test_windows, args.seed, horizon)
    series = {"real": truth}
    for model in models:
        label = model.config["kind"]
        print(f"Rolling out OHLC {label} for {horizon} days", flush=True)
        series[label] = rollout(model, history, horizon, args.samples, args.sample_steps, args.seed + 10)
    one_day = {label: values[..., 0, :] for label, values in series.items()}
    results = {
        "test_contexts": len(history), "samples": args.samples, "steps": args.sample_steps, "seed": args.seed,
        "one_day": {label: shadow_summary(values, prev if label == "real" else prev[:, None])
                    for label, values in one_day.items()},
        "twenty_day_returns": {label: path_summary(values[..., 0]) for label, values in series.items()},
    }
    save_json(output / "hybrid_summary.json", results)
    np.savez_compressed(output / "ohlc_paths.npz", indices=indices, **series)
    plot_shadows(output, one_day)
    print(f"Step 4 results: {output}")


if __name__ == "__main__":
    main()
