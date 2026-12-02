
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.scm_task_v2.task import SCMTask
from src.data.scm_task_v2.priors import SCM_PRIOR


N_TASKS = 5000
SEED = 42
OUTPUT = Path("results/evaluation")

METHODS = ("gradient", "eigen_top1", "eigen_90", "mi", "marginal", "permutation")
TASK_TYPES = {"Regression": None, "2 classes": 2, "3 classes": 3, "4 classes": 4}
NONZERO_THRESHOLD = 1e-8


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    records = []

    for task_type, num_classes in TASK_TYPES.items():
        valid_count, attempts = 0, 0

        with tqdm(total=N_TASKS, desc=f"SCM | {task_type}") as pbar:
            while valid_count < N_TASKS:
                attempts += 1
                if attempts > N_TASKS * 20:
                    raise RuntimeError(f"Too many invalid tasks for {task_type}.")

                dag_seed, aleatoric_seed, x_seed = map(int, rng.integers(1, 2**31 - 1, size=3))

                task = SCMTask(
                    **SCM_PRIOR, num_classes=num_classes,
                    dag_seed=dag_seed, aleatoric_seed=aleatoric_seed, x_seed=x_seed,
                    generate_importance=True, importance_method="gradient", importance_methods=METHODS
                )

                info = task.info
                if not bool(info["is_valid"]):
                    continue

                valid_count += 1
                d = len(info["feature_type"])

                for method in METHODS:
                    value = info["feature_importances"].get(method)
                    method_ok = bool(info["importance_results_ok"].get(method, False))
                    error = info["importance_errors"].get(method, "")

                    record = {
                        "task_type": task_type, "task_id": valid_count, "attempt": attempts,
                        "dag_seed": dag_seed, "aleatoric_seed": aleatoric_seed, "x_seed": x_seed,
                        "d": d, "method": method, "status": "error",
                        "top1": np.nan, "top3": np.nan, "nonzero_ratio": np.nan,
                        "scores": "", "error": error
                    }

                    if value is not None:
                        scores = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
                        scores = scores.astype(np.float64).reshape(-1)

                        if len(scores) != d or not np.isfinite(scores).all():
                            record["status"] = "invalid_vector"
                        else:
                            record["scores"] = json.dumps(scores.tolist())
                            total = scores.sum()

                            if total <= 1e-12:
                                record["status"] = "all_zero"
                            elif (scores < 0).any() or not np.isclose(total, 1.0, atol=1e-5):
                                record["status"] = "invalid_vector"
                            elif not method_ok:
                                record["status"] = "low_signal"
                            else:
                                record["status"] = "ok"
                                record["top1"] = float(scores.max())
                                record["top3"] = float(np.sort(scores)[-3:].sum())
                                record["nonzero_ratio"] = float(np.mean(scores > NONZERO_THRESHOLD))

                    records.append(record)

                pbar.update(1)

        pd.DataFrame(records).to_csv(OUTPUT / "importance_task_results.csv", index=False)

    results = pd.DataFrame(records)
    summary_rows = []

    for task_type in TASK_TYPES:
        for method in METHODS:
            group = results[(results["task_type"] == task_type) & (results["method"] == method)]
            valid = group[group["status"] == "ok"]

            row = {
                "task_type": task_type, "method": method,
                "n_tasks": len(group), "n_scored": len(valid),
                "n_all_zero": int((group["status"] == "all_zero").sum()),
                "n_errors": int((group["status"] == "error").sum()),
                "n_other_invalid": int(group["status"].isin(["invalid_vector", "low_signal"]).sum())
            }

            for metric in ("top1", "top3", "nonzero_ratio"):
                row[f"{metric}_mean"] = valid[metric].mean()
                row[f"{metric}_std"] = valid[metric].std(ddof=1)

            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "importance_characteristics_summary.csv", index=False)

    print("\n=== Importance Characteristics ===")
    print(summary.round(4).to_string(index=False))
    print(f"\nResults saved to: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
