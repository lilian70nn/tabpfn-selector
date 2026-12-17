import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from src.data.scm_task_v2.task import SCMTask


SCM_PRIOR = {
    "n_min": 400,
    "n_max": 512,
    "d_min": 8,
    "d_max": 12,
    "test_frac": 0.15,
    "p_missing": 0.05,
    "num_roots": 5,
    "num_layers": 3,
    "final_width": 1,

    "connection_probs": (
        (0.25, 0.40),
        (0.55, 0.75),
    ),

    "source_prior_probs": (0.55, 0.20, 0.15, 0.10),
    "arity_probs": (2.5, 3.0, 3.0,),
    "unary_op_probs": (1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.5, 0.75),
    "binary_op_probs":(2.0, 2.0, 2.0, 1.5, 1.5),
    "ternary_op_probs": (3.0, 1.0, 1.0, 3.0, 1.5),
    "observation_type_probs": (6.5, 1.75, 1.75),
    "scale_min": 0.25,
    "scale_max": 4.0,
    "categorical_cardinalities": (2, 3, 4, 5, 6),
    "categorical_cardinality_probs": (0.40, 0.30, 0.18, 0.08, 0.04,),
    "min_samples_per_category": 8,
    "min_component_weight": 0.05,
    "observation_noise_scale": 0.03,
    "device":torch.device("cpu")
}


def feature_sparsity(active):
    return float((~active).float().mean())


def feature_dependency(X, active):
    X = X.detach().cpu().numpy()
    active = active.detach().cpu().numpy().astype(bool)

    valid = X.std(axis=0) > 1e-8
    X = X[:, valid]
    active = active[valid]

    if not active.any() or not (~active).any():
        return np.nan, np.nan

    ranks = rankdata(X, axis=0)
    corr = np.corrcoef(ranks, rowvar=False)
    cross_corr = np.abs(corr[np.ix_(active, ~active)])

    mean_dependency = cross_corr.mean()
    mean_max_dependency = cross_corr.max(axis=0).mean()

    return float(mean_dependency), float(mean_max_dependency)



@torch.no_grad()
def interaction_strength(task, X, active, n_samples=16384, seed=0):
    X_active = X[:, active]
    d_active = X_active.shape[1]

    if d_active < 2:
        return 0.0

    target_function = task.scm.connections[-1].child_functions[0]

    generator = torch.Generator(device=X.device)
    generator.manual_seed(seed)

    # Independently sample each feature from its empirical marginal
    idx_a = torch.randint(X_active.shape[0], (n_samples, d_active), generator=generator, device=X.device)
    idx_b = torch.randint(X_active.shape[0], (n_samples, d_active), generator=generator, device=X.device)

    cols = torch.arange(d_active, device=X.device)
    A = X_active[idx_a, cols]
    B = X_active[idx_b, cols]

    # Total output variance
    f_a = target_function(A).double()
    if not torch.isfinite(f_a).all():
        return float("nan")
    total_var = f_a.var(unbiased=False)

    if total_var <= 1e-12:
        return float("nan")

    # First-order Sobol indices
    sobol_indices = []

    for i in range(d_active):
        B_i = B.clone()
        B_i[:, i] = A[:, i]
        f_bi = target_function(B_i).double()

        if not torch.isfinite(f_bi).all():
            return float("nan")
        covariance = ((f_a - f_a.mean()) * (f_bi - f_bi.mean())).mean()
        S_i = covariance / total_var
        sobol_indices.append(S_i)

    # Fraction of variance explained by all interaction effects
    interaction = 1.0 - torch.stack(sobol_indices).sum()

    return float(interaction)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--metric", choices=["sparsity", "dependency", "interaction"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification")
    parser.add_argument("--save-path", type=Path, required=True)
    args = parser.parse_args()

    prior = copy.deepcopy(SCM_PRIOR)
    prior["generate_importance"] = False
    prior["device"] = torch.device("cpu")

    rng = np.random.default_rng(args.seed)
    rows = []

    for i in range(args.n_tasks):
        num_classes = int(rng.integers(2, 5)) if args.task_kind == "classification" else None
        task_kwargs = dict(prior)
        task_kwargs.update(
            num_classes=num_classes,
            dag_seed=args.seed + 3 * i,
            aleatoric_seed=args.seed + 3 * i + 1,
            x_seed=args.seed + 3 * i + 2,
        )

        task = SCMTask(**task_kwargs)
        if not task.info["is_valid"]:
            continue

        info = task.info
        active = info["feature_participation"].bool()
        row = {"task": i, "n_features": active.numel(), "n_active": int(active.sum().item())}

        if args.metric == "sparsity":
            row["feature_sparsity"] = feature_sparsity(active)
        else:
            X = torch.cat([
                info["selected_latent_X_train"],
                info["selected_latent_X_test"],
            ], dim=0)

            if args.metric == "dependency":
                mean_dep, mean_max_dep = feature_dependency(X, active)
                row["feature_dependency_mean"] = mean_dep
                row["feature_dependency_mean_max"] = mean_max_dep
            elif args.metric == "interaction":
                row["interaction_strength"] = interaction_strength(task, X, active, seed=args.seed + i)

        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"Generated {i + 1}/{args.n_tasks} tasks")

    if not rows:
        raise RuntimeError("No valid tasks generated")

    df = pd.DataFrame(rows)
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.save_path, index=False)
    print(f"\nValid tasks: {len(df)}/{args.n_tasks}")
    metric_columns = {
        "sparsity": ["feature_sparsity"],
        "dependency": ["feature_dependency_mean", "feature_dependency_mean_max"],
        "interaction": ["interaction_strength"],
    }

    print(df[metric_columns[args.metric]].describe().T)
    print(f"\nSaved: {args.save_path}")


if __name__ == "__main__":
    main()