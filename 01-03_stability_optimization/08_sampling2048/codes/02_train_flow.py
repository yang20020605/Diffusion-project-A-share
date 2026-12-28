"""Step 2: train conditional rectified flow and compare it with DDPM."""
import argparse
from pathlib import Path

from market_data import RUNS, load_panel
from market_model import Sampler, add_training_args, choose_device, evaluate_one_day, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument("--ddpm", type=Path, default=RUNS / "01_ddpm" / "checkpoint.pt")
    args = parser.parse_args()
    panel = load_panel(args.panel)
    device = choose_device(args.device)
    baseline = Sampler(args.ddpm, panel, device)
    if baseline.config["kind"] != "ddpm" or baseline.config["dimensions"] != 1:
        parser.error("--ddpm must point to a return-only DDPM checkpoint.")
    paired = ("context", "width", "seed", "batch_size", "epochs", "lr")
    mismatches = [key for key in paired if baseline.config[key] != getattr(args, key)]
    for key, limit in (("train_windows", "train_window_limit"), ("val_windows", "validation_window_limit")):
        if baseline.config[limit] != getattr(args, key):
            mismatches.append(key)
    if mismatches:
        parser.error(f"Match the Step 1 configuration: {', '.join(mismatches)}.")
    output = args.out or RUNS / "02_flow"
    checkpoint = fit(args, panel, output, "flow", 1, device)
    flow = Sampler(checkpoint, panel, device)
    for key in ("train_windows", "validation_windows", "mean", "scale"):
        if baseline.config[key] != flow.config[key]:
            raise ValueError(f"DDPM and flow differ in {key}. Use the same panel for both runs.")
    evaluate_one_day(panel, [baseline, flow], args, output)
    print(f"Step 2 results: {output}")


if __name__ == "__main__":
    main()
