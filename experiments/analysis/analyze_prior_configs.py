import argparse
import copy
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch

from src.data.scm_task_v2.task import SCMTask

from experiments.analysis.analyze_scm_prior import (
    SCM_PRIOR,
    feature_sparsity,
    feature_dependency,
    interaction_strength,
)

from experiments.analysis.search_interaction import INTERACTION_CONFIGS


SPARSITY_CANDIDATES = [
    (0.75, 0.95),
    (0.55, 0.75),
    (0.35, 0.55),
    (0.15, 0.35),
]

DEPENDENCY_CANDIDATES = [
    (2, (0.10, 0.25)),
    (5, (0.10, 0.25)),
    (5, (0.25, 0.40)),
    (2, (0.55, 0.75)),
]


INTERACTION_CANDIDATES = [
    "low",
    "default",
    "high",
    "very_high",
]

METRICS = [
    "feature_sparsity",
    "feature_dependency_mean",
    "feature_dependency_mean_max",
    "interaction_strength",
]


def build_configs():
    configs = {}

    for idx, (last_prob, dependency, interaction) in enumerate(
        product(
            SPARSITY_CANDIDATES,
            DEPENDENCY_CANDIDATES,
            INTERACTION_CANDIDATES,
        )
    ):
        num_roots, first_prob = dependency

        prior = copy.deepcopy(SCM_PRIOR)

        prior["num_roots"] = num_roots
        prior["connection_probs"] = (first_prob, last_prob)

        for key in ["unary_op_probs", "binary_op_probs", "ternary_op_probs"]:
            prior[key] = (
                SCM_PRIOR[key],
                INTERACTION_CONFIGS[interaction][key],
            )

        prior["generate_importance"] = False
        prior["device"] = torch.device("cpu")

        configs[f"config_{idx:03d}"] = prior

    return configs


def measure_task(task, seed, n_samples):
    info = task.info

    active = info["feature_participation"].bool()

    X = torch.cat([
        info["selected_latent_X_train"],
        info["selected_latent_X_test"],
    ], dim=0)

    mean_dep, mean_max_dep = feature_dependency(X, active)

    return {
        "n_features": active.numel(),
        "n_active": int(active.sum().item()),
        "feature_sparsity": feature_sparsity(active),
        "feature_dependency_mean": mean_dep,
        "feature_dependency_mean_max": mean_max_dep,
        "interaction_strength": interaction_strength(
            task, X, active,
            n_samples=n_samples,
            seed=seed,
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--task-kind",
        choices=["classification", "regression"],
        default="classification",
    )

    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("results/analysis/prior_configs"),
    )

    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    configs = build_configs()

    # Save the exact prior configurations
    with open(args.save_dir / "configs.json", "w") as f:
        json.dump(configs, f, indent=4, default=str)

    all_rows = []
    summary_rows = []

    for idx, (name, prior) in enumerate(configs.items()):

        print(f"\n[{idx + 1}/{len(configs)}] {name}")
        print(f"num_roots: {prior['num_roots']}")
        print(f"connection_probs: {prior['connection_probs']}")

        rng = np.random.default_rng(args.seed)
        rows = []

        for i in range(args.n_tasks):

            num_classes = (
                int(rng.integers(2, 5))
                if args.task_kind == "classification"
                else None
            )

            task = SCMTask(
                **prior,
                num_classes=num_classes,
                dag_seed=args.seed + 3 * i,
                aleatoric_seed=args.seed + 3 * i + 1,
                x_seed=args.seed + 3 * i + 2,
            )

            if not task.info["is_valid"]:
                continue

            metrics = measure_task(
                task,
                seed=args.seed + i,
                n_samples=args.n_samples,
            )

            rows.append({
                "config": name,
                "task": i,
                **metrics,
            })

        df = pd.DataFrame(rows)

        if df.empty:
            print(f"No valid tasks for {name}")
            continue

        summary = {
            "config": name,
            "num_roots": prior["num_roots"],
            "first_prob_min": prior["connection_probs"][0][0],
            "first_prob_max": prior["connection_probs"][0][1],
            "last_prob_min": prior["connection_probs"][1][0],
            "last_prob_max": prior["connection_probs"][1][1],
            "n_valid": len(df),
            "valid_rate": len(df) / args.n_tasks,
            "n_zero_active": int((df["n_active"] == 0).sum()),
            "n_all_active": int(
                (df["n_active"] == df["n_features"]).sum()
            ),
        }

        for metric in METRICS:
            s = df[metric]

            summary.update({
                f"{metric}_count": s.count(),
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
        print(df[METRICS].describe().T)

        # Save after each configuration
        pd.DataFrame(all_rows).to_csv(
            args.save_dir / "metrics_each_task.csv",
            index=False,
        )

        pd.DataFrame(summary_rows).to_csv(
            args.save_dir / "metrics_summary.csv",
            index=False,
        )

    print("\n" + "=" * 100)

    summary_df = pd.DataFrame(summary_rows)

    if not summary_df.empty:
        print(summary_df[
            [
                "config",
                "valid_rate",
                "feature_sparsity_mean",
                "feature_dependency_mean_mean",
                "feature_dependency_mean_max_mean",
                "interaction_strength_mean",
            ]
        ].to_string(index=False))


if __name__ == "__main__":
    main()