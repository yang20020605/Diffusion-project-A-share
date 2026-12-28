"""Step 3: compare generative 5-day and 20-day paths on held-out histories."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from market_data import RUNS, load_panel, path_summary, save_json, tail_summary, values_at, window_indices
from market_model import Sampler, add_evaluation_args, choose_device, get_splits, rollout, sample_panel


def plot_paths(out, series):
    fig, axes = plt.subplots(1, len(series) - 1, figsize=(12, 4), sharey=True)
    truth = 100 * np.cumsum(series["real"][0])
    days = np.arange(1, len(truth) + 1)
    for axis, (label, values) in zip(axes, ((k, v) for k, v in series.items() if k != "real")):
        paths = values[0].astype(float)
        valid = np.isfinite(paths).all(axis=1)
        if valid.any():
            lower, median, upper = np.quantile(100 * paths[valid].cumsum(axis=1), (0.1, 0.5, 0.9), axis=0)
            axis.fill_between(days, lower, upper, alpha=0.2, label="Central 80%")
            axis.plot(days, median, label="Generated median")
        axis.plot(days, truth, color="black", linestyle="--", label="Observed")
        axis.set(title=label, xlabel="Trading days")
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Cumulative log return (%)")
    fig.tight_layout()
    fig.savefig(out / "example_paths.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    parser.add_argument("--ddpm", type=Path, default=RUNS / "01_ddpm" / "checkpoint.pt")
    parser.add_argument("--flow", type=Path, default=RUNS / "02_flow" / "checkpoint.pt")
    args = parser.parse_args()
    output = args.out or RUNS / "03_rollout"
    if output.exists():
        raise FileExistsError(output)
    panel = load_panel(args.panel)
    device = choose_device(args.device)
    models = [Sampler(file, panel, device) for file in (args.ddpm, args.flow)]
    if [(m.config["kind"], m.config["dimensions"]) for m in models] != [("ddpm", 1), ("flow", 1)]:
        parser.error("Expected the return-only DDPM and flow checkpoints.")
    horizon = 20
    indices, history, truth, _ = sample_panel(panel, models, args.test_windows, args.seed, horizon)
    series = {"real": truth[..., 0]}
    for model in models:
        label = model.config["kind"]
        print(f"Rolling out {label} for {horizon} days", flush=True)
        series[label] = rollout(model, history, horizon, args.samples, args.sample_steps, args.seed + 10)[..., 0]

    # The empirical baseline is an unconditional draw from intact training-period paths.
    values = panel["features"][..., :1]
    train_blocks = window_indices(values, get_splits(panel)["train"], 0, horizon)
    if not len(train_blocks):
        raise ValueError("No complete 20-day paths are available for the training-period baseline.")
    rng = np.random.default_rng(args.seed + 100)
    sampled = train_blocks[rng.integers(len(train_blocks), size=len(history) * args.samples)]
    series["historical_blocks"] = values_at(values, sampled, horizon)[..., 0].reshape(len(history), args.samples, horizon)
    mean, scale = models[0].config["mean"][0], models[0].config["scale"][0]
    results = {
        str(days): {
            label: {**path_summary(paths[..., :days]), "daily_tail": tail_summary(paths[..., :days], mean, scale)}
            for label, paths in series.items()
        }
        for days in (5, 20)
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "rollout_summary.json", {"test_contexts": len(history), "samples": args.samples,
                                               "steps": args.sample_steps, "seed": args.seed,
                                               "horizons": results})
    np.savez_compressed(output / "rollout_paths.npz", indices=indices, **series)
    plot_paths(output, series)
    print(f"Step 3 results: {output}")


if __name__ == "__main__":
    main()
