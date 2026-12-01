"""Step 1: train a conditional epsilon predictor and evaluate DDIM sampling."""
import argparse

from market_data import RUNS, load_panel
from market_model import Sampler, add_training_args, choose_device, evaluate_one_day, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    device = choose_device(args.device)
    output = args.out or RUNS / "01_ddpm"
    checkpoint = fit(args, panel, output, "ddpm", 1, device)
    evaluate_one_day(panel, [Sampler(checkpoint, panel, device)], args, output)
    print(f"Step 1 results: {output}")


if __name__ == "__main__":
    main()
