import argparse
import copy
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch

from src.data.scm_task_v2.task import SCMTask
from experiments.analysis.analyze_scm_prior import SCM_PRIOR, feature_dependency


NUM_ROOTS_CANDIDATES = [2, 5, 8, 10]

FIRST_LAYER_PROB_CANDIDATES = [
    (0.10, 0.25),
    (0.25, 0.40),
    (0.55, 0.75),
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--n-tasks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification",)
    parser.add_argument("--save-dir", type=Path, default=Path("results/analysis/dependency_search"),)
    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary_rows = []

    for num_roots, first_layer_prob in product(NUM_ROOTS_CANDIDATES, FIRST_LAYER_PROB_CANDIDATES):

        name = f"roots{num_roots}_p{first_layer_prob[0]:g}-{first_layer_prob[1]:g}"
        prior = copy.deepcopy(SCM_PRIOR)
        prior["generate_importance"] = False
        prior["num_roots"] = num_roots

        # Modify only Roots -> Features
        prior["connection_probs"] = (first_layer_prob, SCM_PRIOR["connection_probs"][-1],)

        print(f"\nConfiguration: {name}")
        print(f"num_roots: {num_roots}")
        print(f"connection_probs: {prior['connection_probs']}")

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

            mean_dep, mean_max_dep = feature_dependency(X, active)

            rows.append({
                "config": name,
                "task": i,
                "num_roots": num_roots,
                "first_prob_min": first_layer_prob[0],
                "first_prob_max": first_layer_prob[1],
                "n_features": active.numel(),
                "n_active": int(active.sum().item()),
                "dependency_mean": mean_dep,
                "dependency_mean_max": mean_max_dep,
            })

        df = pd.DataFrame(rows)

        if df.empty:
            print(f"No valid tasks for {name}")
            continue

        summary = {
            "config": name,
            "num_roots": num_roots,
            "first_prob_min": first_layer_prob[0],
            "first_prob_max": first_layer_prob[1],
            "n_valid": len(df),
            "valid_rate": len(df) / args.n_tasks,
            "n_valid_dependency": df["dependency_mean"].count(),
        }

        for metric in ["dependency_mean", "dependency_mean_max"]:
            s = df[metric]
            summary.update({
                f"{metric}_mean": s.mean(),
                f"{metric}_std": s.std(),
                f"{metric}_min": s.min(),
                f"{metric}_q25": s.quantile(0.25),
                f"{metric}_median": s.median(),
                f"{metric}_q75": s.quantile(0.75),
                f"{metric}_max": s.max(),
            })

        all_rows.extend(rows)
        summary_rows.append(summary)
        print(f"Valid tasks: {len(df)}/{args.n_tasks}")
        print(df[["dependency_mean", "dependency_mean_max"]].describe().T)

    pd.DataFrame(all_rows).to_csv(args.save_dir / "dependency_each_task.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.save_dir / "dependency_summary.csv", index=False)

    print("\n" + "=" * 100)
    if not summary_df.empty:
        print(summary_df[
            [
                "config",
                "n_valid",
                "valid_rate",
                "n_valid_dependency",
                "dependency_mean_mean",
                "dependency_mean_std",
                "dependency_mean_max_mean",
                "dependency_mean_max_std",
            ]
        ].to_string(index=False))


if __name__ == "__main__":
    main()