from __future__ import annotations

import argparse
from pathlib import Path

from config import SCENARIOS
from experiments import run_experiment, save_results
from visualize import generate_all_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Secure satellite communication architecture simulator")
    parser.add_argument("--scenario", choices=list(SCENARIOS.keys()) + ["all"], default="baseline")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scenarios = SCENARIOS.values() if args.scenario == "all" else [SCENARIOS[args.scenario]]

    frames = []
    for sc in scenarios:
        frames.append(run_experiment(sc, runs=args.runs, seed=args.seed))

    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    csv_path, summary_path = save_results(df)
    plot_paths = generate_all_plots(df)

    print(f"Saved detailed results to: {csv_path}")
    print(f"Saved summary results to: {summary_path}")
    for p in plot_paths:
        print(f"Saved plot: {p}")


if __name__ == "__main__":
    main()
