from __future__ import annotations

import pandas as pd

from config import SCENARIOS
from experiments import run_experiment


def main() -> None:
    rows = []
    for runs in [10, 25, 50, 100]:
        df = run_experiment(SCENARIOS["stressed"], runs=runs, seed=123)
        summary = df.groupby("scheme", as_index=False)[["session_latency_ms", "secure_throughput_mbps", "qber"]].mean()
        summary["load_runs"] = runs
        rows.append(summary)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv("results/load_test_summary.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
