import copy
import csv
from pathlib import Path
from functools import partial

import torch
from torch.utils.data import DataLoader

from src.training.eval import evaluate_synthetic
from src.model.tabpfn import TabularPFNModel
from src.data.datasets import SyntheticTaskDataset
from src.data.scm_task_v2.task import SCMTask
from src.data.linear_task import LinearTask
from src.data.collate import collate_tasks

from experiments.config import SCM_PRIOR, LINEAR_PRIOR


ROOT = Path("results/training")
OUTPUT_PATH = Path("results/evaluation/robustness_cross_prior_imp_weight0_v2.csv")

MODELS = {
    "classification": {
        "linear": "linear_classification_imp_weight0_epoch4_v2",
        "scm": "scm_classification_imp_weight0_epoch4_v2",
    },
    "regression": {
        "linear": "linear_regression_imp_weight0_epoch4_v2",
        "scm": "scm_regression_imp_weight0_epoch4_v2",
    },
}


def load_model(task_kind, run_name, device):
    model_kwargs = dict(k=64, m=120, n_heads=4, depth=16, max_cardinality=10, task_kind=task_kind, backbone_version="v2")

    if task_kind == "classification":
        model_kwargs["max_classes"] = 4
    else:
        model_kwargs["num_y_buckets"] = 100

    model = TabularPFNModel(**model_kwargs)

    ckpt_path = ROOT / run_name / "best_ckpt.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def make_loader(task_kind, prior_name):
    if prior_name == "linear":
        task_factory = LinearTask
        prior = copy.deepcopy(LINEAR_PRIOR)
    else:
        task_factory = SCMTask
        prior = copy.deepcopy(SCM_PRIOR)

    dataset_kwargs = dict(num_tasks=10000, task_factory=task_factory, task_kind=task_kind, task_kwargs=prior)

    if task_kind == "classification":
        dataset_kwargs.update(min_classes=2, max_classes=4, base_seed=105500)
    else:
        dataset_kwargs["base_seed"] = 102500

    dataset = SyntheticTaskDataset(**dataset_kwargs)

    return DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=partial(collate_tasks, use_selector=True))


def main():
    device = torch.device("cuda")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for task_kind in ("classification", "regression"):

        linear_val_loader = make_loader(task_kind, "linear")
        scm_val_loader = make_loader(task_kind, "scm")

        comparisons = [
            ("linear", "scm", scm_val_loader),
            ("scm", "linear", linear_val_loader),
        ]

        for train_prior, eval_prior, val_loader in comparisons:

            run_name = MODELS[task_kind][train_prior]
            model = load_model(task_kind, run_name, device)

            print(f"\nEvaluating {run_name} | {train_prior} -> {eval_prior}", flush=True)

            metrics = evaluate_synthetic(model=model, loader=val_loader, device=device, importance_weight=0.0)

            results.append({
                "task_kind": task_kind,
                "train_prior": train_prior,
                "eval_prior": eval_prior,
                "backbone_version": "v2",
                "epochs": 4,
                **metrics,
            })

            with open(OUTPUT_PATH, "w", newline="") as f:
                fieldnames = list(dict.fromkeys(key for row in results for key in row))
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results)

            print(metrics, flush=True)
            print(f"Saved results to {OUTPUT_PATH}", flush=True)

            del model

    print(f"\nFinished {len(results)} evaluations.", flush=True)


if __name__ == "__main__":
    main()