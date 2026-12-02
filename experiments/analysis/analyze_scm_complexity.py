
import random
import pandas as pd
from tqdm import tqdm

from src.data.scm_task_v2.task import SCMTask
from src.data.scm_task_v2.priors import SCM_PRIOR


N_VALID_TASKS = 10000
BASE_SEED = 42
MAX_ATTEMPTS = N_VALID_TASKS * 2


def program_stats(node):
    if node[0] == "input":
        return 0, 0

    children = [program_stats(child) for child in node[3:]]
    operator_count = 1 + sum(count for count, depth in children)
    expression_depth = 1 + max(depth for count, depth in children)
    return operator_count, expression_depth


def evaluate_task(task):
    scm = task.scm
    feature_connection = scm.connections[0]
    target_connection = scm.connections[-1]

    feature_parent_count = feature_connection.adj.sum(dim=0).float().mean().item()
    target_parent_count = int(target_connection.adj[:, 0].sum().item())

    target_function = target_connection.child_functions[0]
    if target_function is None:
        target_operator_count, target_expression_depth = 0, 0
    else:
        target_operator_count, target_expression_depth = program_stats(target_function.program)

    return {
        "feature_parent_count": feature_parent_count,
        "target_parent_count": target_parent_count,
        "target_operator_count": target_operator_count,
        "target_expression_depth": target_expression_depth
    }


def main():
    rows = []
    attempted = 0

    config = dict(SCM_PRIOR)
    config["generate_importance"] = False

    with tqdm(total=N_VALID_TASKS, desc="SCM Structural Complexity") as pbar:
        for idx in range(MAX_ATTEMPTS):
            attempted += 1
            rng = random.Random(BASE_SEED + idx)

            task = SCMTask(
                **config, num_classes=None,
                dag_seed=rng.randrange(2**31),
                x_seed=rng.randrange(2**31),
                aleatoric_seed=rng.randrange(2**31)
            )

            if not bool(task.info["is_valid"]):
                continue

            row = evaluate_task(task)
            row["task_id"] = idx
            rows.append(row)
            pbar.update(1)

            if len(rows) == N_VALID_TASKS:
                break

    if len(rows) < N_VALID_TASKS:
        raise RuntimeError(f"Only {len(rows)} valid tasks after {attempted} attempts.")

    df = pd.DataFrame(rows)
    df.to_csv("results/evaluation/scm_complexity_tasks.csv", index=False)

    metrics = [
        "feature_parent_count",
        "target_parent_count",
        "target_operator_count",
        "target_expression_depth"
    ]

    summary = df[metrics].agg(["mean", "std", "min", "max"]).T.reset_index()
    summary.columns = ["Metric", "Mean", "Std", "Min", "Max"]
    summary.to_csv("results/evaluation/scm_complexity_summary.csv", index=False)

    print(f"\nGenerated: {attempted}, Valid: {len(df)}")
    print("\n=== SCM Structural Complexity ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
