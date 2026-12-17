import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.scm_task_v2.task import SCMTask
from experiments.analysis.analyze_scm_prior import SCM_PRIOR, feature_sparsity


CONFIGS = {
    "low": (0.75, 0.95),
    "default": (0.55, 0.75),
    "high": (0.35, 0.55),
    "very_high": (0.15, 0.35),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification",)
    parser.add_argument("--save-dir", type=Path, default=Path("results/analysis/sparsity_search"))

    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary_rows = []

    for name, connection_prob in CONFIGS.items():

        prior = copy.deepcopy(SCM_PRIOR)
        prior["generate_importance"] = False

        # Only modify the last layer
        prior["connection_probs"] = (*prior["connection_probs"][:-1], connection_prob)
        expected_sparsity = 1.0 - np.mean(connection_prob)

        print(f"\nConfiguration: {name}")
        print(f"Connection probabilities: {prior['connection_probs']}")
        print(f"Expected sparsity: {expected_sparsity:.4f}")

        rng = np.random.default_rng(args.seed)
        rows = []

        for i in range(args.n_tasks):
            num_classes = int(rng.integers(2, 5)) if args.task_kind == "classification" else None
            task = SCMTask(
                **prior,
                num_classes=num_classes,
                dag_seed=args.seed + 3 * i,
                aleatoric_seed=args.seed + 3 * i + 1,
                x_seed=args.seed + 3 * i + 2,
            )
            if not task.info["is_valid"]:
                continue

            active = task.info["feature_participation"].bool()
            rows.append({
                "config": name,
                "task": i,
                "connection_prob_min": connection_prob[0],
                "connection_prob_max": connection_prob[1],
                "n_features": active.numel(),
                "n_active": int(active.sum().item()),
                "feature_sparsity": feature_sparsity(active),
            })

        df = pd.DataFrame(rows)
        if df.empty:
            print(f"No valid tasks for {name}")
            continue

        s = df["feature_sparsity"]
        summary = {
            "config": name,
            "connection_prob_min": connection_prob[0],
            "connection_prob_max": connection_prob[1],
            "expected_sparsity": expected_sparsity,
            "n_valid": len(df),
            "valid_rate": len(df) / args.n_tasks,
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "q25": s.quantile(0.25),
            "median": s.median(),
            "q75": s.quantile(0.75),
            "max": s.max(),
        }
        all_rows.extend(rows)
        summary_rows.append(summary)

        print(f"Valid tasks: {len(df)}/{args.n_tasks}")
        print(s.describe())

    pd.DataFrame(all_rows).to_csv(args.save_dir / "sparsity_each_task.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.save_dir / "sparsity_summary.csv", index=False)
    print("\n" + "=" * 100)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()