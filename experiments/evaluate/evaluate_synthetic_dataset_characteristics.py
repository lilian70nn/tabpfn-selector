import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data.datasets import SyntheticTaskDataset
from src.data.scm_task_v2.task import SCMTask
from src.data.collate import collate_tasks
from src.model.tabpfn import TabularPFNModel
from src.training.helper import move_batch_to_device
from experiments.config import SCM_PRIOR
from experiments.evaluate.analyze_real_dataset_characteristics import (
    encode_features, compute_dependency, compute_target_dependency,
)


ROOT = Path("results/training")
OUT_DIR = Path("results/evaluation")

WO_IMP = ROOT / "scm_classification_imp_weight0_epoch4_v2/best_ckpt.pt"
W_IMP = ROOT / "scm_classification_mi_w_imp_start0.3_epoch4_v2/best_ckpt.pt"

NUM_TASKS = 3000
BASE_SEED = 115500
BATCH_SIZE = 16


def load_model(path, device):
    model = TabularPFNModel(
        k=64, m=120, n_heads=4, depth=16, max_cardinality=10,
        task_kind="classification", backbone_version="v2", max_classes=4,
    )

    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model


def compute_characteristics(task):
    X_raw = torch.cat([task.X_train, task.X_test], dim=0).detach().cpu().numpy()
    y = torch.cat([task.y_train, task.y_test], dim=0).detach().cpu().numpy().astype(int)
    categorical_indicator = task.info["feature_type"].detach().cpu().numpy() == 1

    X_df = pd.DataFrame(X_raw)
    X, categorical_flags = encode_features(X_df, categorical_indicator)

    dependency = compute_dependency(X, categorical_flags)
    mean_mi, concentration = compute_target_dependency(X, y, categorical_flags)

    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(np.unique(y)),
        "feature_dependency": dependency,
        "mean_target_mi": mean_mi,
        "mi_concentration": concentration,
    }


@torch.no_grad()
def compute_accuracy(model, batch):
    out = model(batch)

    logits = out["logits"]
    test_mask = out["test_mask"]

    C = logits.shape[-1]
    class_idx = torch.arange(C, device=logits.device)[None, None, :]
    valid_class = class_idx < batch.n_classes[:, None, None]

    logits = logits.masked_fill(~valid_class, float("-inf"))
    y_pred = logits.argmax(dim=-1)
    y_true = batch.y_test.long()

    correct = ((y_pred == y_true) & test_mask).sum(dim=1)
    n_test = test_mask.sum(dim=1)

    accuracy = correct.float() / n_test.clamp_min(1)
    accuracy = accuracy.masked_fill(n_test == 0, float("nan"))

    return accuracy.cpu().numpy()


def evaluate_batch(tasks, task_ids, model_wo, model_w, device):
    batch = collate_tasks(tasks, use_selector=True)
    batch = move_batch_to_device(batch, device)

    acc_wo = compute_accuracy(model_wo, batch)
    acc_w = compute_accuracy(model_w, batch)

    records = []

    for i, task in enumerate(tasks):
        record = compute_characteristics(task)

        record.update({
            "task_id": task_ids[i],
            "accuracy_wo_imp": float(acc_wo[i]),
            "accuracy_w_imp": float(acc_w[i]),
            "delta_accuracy": float(acc_w[i] - acc_wo[i]),
        })

        records.append(record)

    return records


def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    prior = copy.deepcopy(SCM_PRIOR)
    prior["generate_importance"] = True
    prior["importance_method"] = "mi"

    dataset = SyntheticTaskDataset(
        num_tasks=NUM_TASKS, task_factory=SCMTask, task_kind="classification",
        min_classes=2, max_classes=4, base_seed=BASE_SEED, task_kwargs=prior,
    )

    model_wo = load_model(WO_IMP, device)
    model_w = load_model(W_IMP, device)

    records = []
    tasks = []
    task_ids = []
    skipped = 0

    for idx in tqdm(range(len(dataset)), desc="Synthetic evaluation"):
        task = dataset[idx]

        if task is None:
            skipped += 1
            continue

        tasks.append(task)
        task_ids.append(idx)

        if len(tasks) == BATCH_SIZE:
            records.extend(evaluate_batch(tasks, task_ids, model_wo, model_w, device))
            tasks, task_ids = [], []

    if tasks:
        records.extend(evaluate_batch(tasks, task_ids, model_wo, model_w, device))

    df = pd.DataFrame(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "synthetic_dataset_characteristics.csv"
    df.to_csv(out_path, index=False)

    print(f"\nEvaluated tasks: {len(df)}/{NUM_TASKS}")
    print(f"Skipped invalid tasks: {skipped}")
    print(df.describe().to_string())
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()