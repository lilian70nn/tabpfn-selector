
import torch
import pandas as pd
from tqdm import tqdm

from src.data.datasets import SyntheticTaskDataset
from src.data.linear_task import LinearTask
from src.data.scm_task_v2.task import SCMTask
from src.data.scm_task_v2.priors import LINEAR_PRIOR, SCM_PRIOR


N_TASKS = 10000
BASE_SEED = 42


def get_targets(task):
    for train_key, test_key in [("y_train", "y_test"), ("train_y", "test_y"), ("Y_train", "Y_test")]:
        if hasattr(task, train_key) and hasattr(task, test_key):
            return torch.cat([torch.as_tensor(getattr(task, train_key)).reshape(-1),
                              torch.as_tensor(getattr(task, test_key)).reshape(-1)])
    for key in ("y", "targets"):
        if hasattr(task, key):
            return torch.as_tensor(getattr(task, key)).reshape(-1)
    raise AttributeError(f"Cannot find target labels. Available attributes: {list(vars(task))}")


def get_categorical_ratio(task):
    info = task.info if isinstance(task.info, dict) else {}
    feature_type = info.get("feature_type", getattr(task, "feature_type", None))

    if feature_type is not None:
        feature_type = torch.as_tensor(feature_type)
        return (feature_type.bool() if feature_type.dtype == torch.bool else feature_type == 1).float().mean().item()

    categorical_mask = info.get("categorical_mask", getattr(task, "categorical_mask", None))
    if categorical_mask is not None:
        return torch.as_tensor(categorical_mask).float().mean().item()

    raise AttributeError("Cannot find feature_type or categorical_mask.")


def evaluate(prior_name, task_factory, config, num_classes, seed):
    kwargs = dict(config)
    if prior_name == "SCM":
        kwargs["generate_importance"] = False

    is_regression = num_classes is None
    dataset = SyntheticTaskDataset(
        num_tasks=N_TASKS, task_factory=task_factory, task_kwargs=kwargs,
        task_kind="regression" if is_regression else "classification",
        min_classes=2 if is_regression else num_classes,
        max_classes=2 if is_regression else num_classes,
        base_seed=seed
    )

    valid = 0
    categorical_ratios = []
    class_balances = []

    for i in tqdm(range(len(dataset)), desc=f"{prior_name} | classes={num_classes}"):
        task = dataset[i]
        if task is None:
            continue

        valid += 1
        categorical_ratios.append(get_categorical_ratio(task))

        if not is_regression:
            y = get_targets(task).long()
            counts = torch.bincount(y, minlength=num_classes)[:num_classes]
            class_balances.append((counts.min().float() / counts.max()).item())

    return {
        "Prior": prior_name,
        "Task": "Regression" if is_regression else f"{num_classes} classes",
        "Attempted": len(dataset),
        "Valid": valid,
        "Valid Rate (%)": 100 * valid / len(dataset),
        "Categorical (%)": 100 * sum(categorical_ratios) / len(categorical_ratios) if categorical_ratios else float("nan"),
        "Class Balance": sum(class_balances) / len(class_balances) if class_balances else float("nan")
    }


def main():
    results = []
    priors = [("Linear", LinearTask, LINEAR_PRIOR), ("SCM", SCMTask, SCM_PRIOR)]

    for prior_idx, (name, factory, config) in enumerate(priors):
        for group_idx, num_classes in enumerate([None, 2, 3, 4]):
            seed = BASE_SEED + prior_idx * 100000 + group_idx * 10000
            results.append(evaluate(name, factory, config, num_classes, seed))

    df = pd.DataFrame(results)
    df.to_csv("results/evaluation/chapter4_task_validity.csv", index=False)

    print("\n=== Task Validity and Label Characteristics ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
