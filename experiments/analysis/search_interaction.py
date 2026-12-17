import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.scm_task_v2.task import SCMTask
from experiments.analysis.analyze_scm_prior import SCM_PRIOR, interaction_strength


INTERACTION_CONFIGS = {
    "low": {
        "unary_op_probs": (4.0, 4.0, 0.5, 0.5, 0.3, 0.3, 0.4, 0.25),
        "binary_op_probs": (4.0, 4.0, 0.4, 0.3, 0.3),
        "ternary_op_probs": (8.0, 0.375, 0.375, 0.375, 0.375),
    },

    "default": {
        "unary_op_probs": SCM_PRIOR["unary_op_probs"],
        "binary_op_probs": SCM_PRIOR["binary_op_probs"],
        "ternary_op_probs": SCM_PRIOR["ternary_op_probs"],
    },

    "high": {
        "unary_op_probs": (0.25, 0.5, 2.0, 2.0, 2.0, 1.0, 1.5, 1.0),
        "binary_op_probs": (0.5, 0.5, 3.0, 2.5, 2.5),
        "ternary_op_probs": (0.5, 2.0, 2.0, 3.0, 2.0),
    },

    "very_high": {
        "unary_op_probs": (0.25, 0.5, 2.0, 2.0, 2.0, 1.0, 1.5, 1.0),
        "binary_op_probs": (0.25, 0.25, 5.0, 1.5, 2.0),
        "ternary_op_probs": (0.25, 2.5, 2.5, 3.75, 0.5),
    },

    "mul_dominant": {
        "unary_op_probs": (
            0.25, 0.5, 2.0, 2.0, 2.0, 1.0, 1.5, 1.0
        ),
        "binary_op_probs": (
            0.05, 0.05, 8.5, 0.2, 0.2
        ),
        "ternary_op_probs": (
            0.05, 4.4, 4.4, 0.4, 0.25
        ),
    },
    "non_additive_dominant": {
        "unary_op_probs": (
            0.25, 0.5, 2.0, 2.0, 2.0, 1.0, 1.5, 1.0
        ),
        "binary_op_probs": (
            0.05, 0.05, 2.0, 4.0, 2.9
        ),
        "ternary_op_probs": (
            0.05, 0.5, 0.5, 6.0, 2.45
        ),
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification",)
    parser.add_argument("--save-dir", type=Path, default=Path("results/analysis/interaction_search"),)

    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary_rows = []

    for name, config in INTERACTION_CONFIGS.items():

        prior = copy.deepcopy(SCM_PRIOR)
        prior["generate_importance"] = False
        prior["device"] = torch.device("cpu")

        # Keep Roots -> Features unchanged.
        # Modify only Features -> Target.
        for key in config:
            prior[key] = (SCM_PRIOR[key], config[key],)

        print(f"\nConfiguration: {name}")

        for key in config:
            print(f"{key}: {prior[key]}")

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

            info = task.info
            active = info["feature_participation"].bool()

            X = torch.cat([
                info["selected_latent_X_train"],
                info["selected_latent_X_test"],
            ], dim=0)

            strength = interaction_strength(
                task,
                X,
                active,
                n_samples=args.n_samples,
                seed=args.seed + i,
            )

            rows.append({
                "config": name,
                "task": i,
                "n_features": active.numel(),
                "n_active": int(active.sum().item()),
                "interaction_strength": strength,
            })

            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{args.n_tasks} tasks")

        df = pd.DataFrame(rows)
        if df.empty:
            print(f"No valid tasks for {name}")
            continue

        s = df["interaction_strength"]

        summary_rows.append({
            "config": name,
            "n_valid": len(df),
            "valid_rate": len(df) / args.n_tasks,
            "n_valid_interaction": s.count(),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "q25": s.quantile(0.25),
            "median": s.median(),
            "q75": s.quantile(0.75),
            "max": s.max(),
        })

        all_rows.extend(rows)
        print(f"Valid tasks: {len(df)}/{args.n_tasks}")
        print(s.describe())

    pd.DataFrame(all_rows).to_csv(args.save_dir / "interaction_each_task.csv", index=False,)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.save_dir / "interaction_summary.csv", index=False,)
    print("\n" + "=" * 100)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()