from dataclasses import dataclass
import torch
from .utils import build_cell_mask
from typing import Optional

@dataclass
class TaskBatch:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor

    Ntr_max: int
    Nte_max: int
    d_max: int

    n_train: torch.Tensor
    n_test: torch.Tensor
    d_emb: torch.Tensor

    feature_type: torch.Tensor
    cardinality: torch.Tensor

    feature_importance: Optional[torch.Tensor]

    cell_mask: torch.Tensor
    x_mean: torch.Tensor
    x_std: torch.Tensor
    y_mean: torch.Tensor | None
    y_std: torch.Tensor | None

    n_classes: torch.Tensor | None
    use_selector: bool = True
    feature_perm: Optional[torch.Tensor] = None
    reference_importance_mi: Optional[torch.Tensor] = None
    reference_importance_rf: Optional[torch.Tensor] = None
    reference_importance_linear_perm: Optional[torch.Tensor] = None
    feature_participation: Optional[torch.Tensor] = None



def collate_tasks(tasks, use_selector=True):
    tasks = [t for t in tasks if t is not None]
    if not tasks:
        return None
    B = len(tasks)
    device = tasks[0].X_train.device

    n_train = torch.tensor(
        [t.X_train.shape[0] for t in tasks],
        dtype=torch.long,
        device=device,
    )
    n_test = torch.tensor(
        [t.X_test.shape[0] for t in tasks],
        dtype=torch.long,
        device=device,
    )
    d_emb = torch.tensor(
        [t.X_train.shape[1] for t in tasks],
        dtype=torch.long,
        device=device,
    )

    Ntr_max = int(n_train.max().item())
    Nte_max = int(n_test.max().item())
    d_max = int(d_emb.max().item())

    y_dtype = tasks[0].y_train.dtype

    X_train = torch.full(
        (B, Ntr_max, d_max),
        torch.nan,
        dtype=torch.float32,
        device=device,
    )
    X_test = torch.full(
        (B, Nte_max, d_max),
        torch.nan,
        dtype=torch.float32,
        device=device,
    )

    y_train = torch.zeros(
        (B, Ntr_max),
        dtype=y_dtype,
        device=device,
    )
    y_test = torch.zeros(
        (B, Nte_max),
        dtype=y_dtype,
        device=device,
    )

    feature_type = torch.zeros(
        (B, d_max),
        dtype=torch.long,
        device=device,
    )
    cardinality = torch.zeros(
        (B, d_max),
        dtype=torch.long,
        device=device,
    )

    if use_selector and all(t.info.get("feature_importance") is not None for t in tasks):
        feature_importance = torch.zeros((B, d_max), dtype=torch.float32, device=device)
    else:
        feature_importance = None

    feature_participation = torch.zeros((B, d_max), dtype=torch.long, device=device)

    x_mean = torch.zeros((B, d_max), dtype=torch.float32, device=device)
    x_std = torch.ones((B, d_max), dtype=torch.float32, device=device)

    y_mean = torch.zeros((B,), dtype=torch.float32, device=device)
    y_std = torch.ones((B,), dtype=torch.float32, device=device)

    n_classes_list = []

    for b, task in enumerate(tasks):

        nt = task.X_train.shape[0]
        ne = task.X_test.shape[0]
        d = task.X_train.shape[1]

        ft = task.info["feature_type"].to(device=device)
        is_cont = ft == 0

        Xtr_i = task.X_train.float()

        mean_i = torch.zeros(d, dtype=torch.float32, device=device)
        std_i = torch.ones(d, dtype=torch.float32, device=device)

        if bool(is_cont.any()):
            X_cont = Xtr_i[:, is_cont]

            cont_mean = torch.nanmean(X_cont, dim=0)

            centered = X_cont - cont_mean[None, :]
            cont_var = torch.nanmean(centered ** 2, dim=0)
            cont_std = torch.sqrt(cont_var).clamp_min(1e-6)

            cont_mean = torch.nan_to_num(cont_mean, nan=0.0)
            cont_std = torch.nan_to_num(cont_std, nan=1.0).clamp_min(1e-6)

            mean_i[is_cont] = cont_mean
            std_i[is_cont] = cont_std

        is_cat = ft == 1
        for j in torch.where(is_cat)[0].tolist():
            values = Xtr_i[:, j]
            values = values[torch.isfinite(values)]
            if values.numel() > 0:
                mode = torch.mode(values).values
                mean_i[j] = mode
            else:
                mean_i[j] = 0.0

        x_mean[b, :d] = mean_i
        x_std[b, :d] = std_i

        ytr_i = task.y_train.float()

        if task.n_classes is None:
            y_mean[b] = ytr_i.mean()
            y_std[b] = ytr_i.std(unbiased=False).clamp_min(1e-6)
        else:
            y_mean[b] = torch.mode(task.y_train.long()).values.float()

        X_train[b, :nt, :d] = task.X_train
        y_train[b, :nt] = task.y_train

        X_test[b, :ne, :d] = task.X_test
        y_test[b, :ne] = task.y_test

        feature_type[b, :d] = task.info["feature_type"]
        cardinality[b, :d] = task.info["cardinality"]
        feature_participation[b, :d] = task.info["feature_participation"]

        if feature_importance is not None:
            feature_importance[b, :d] = task.info["feature_importance"]

        # n_classes_list.append(task.n_classes)
        if task.n_classes is None:
            n_classes_list.append(None)
        else:
            #n_classes_list.append(int(task.n_classes))
            ytr = task.y_train.long()
            n_classes_list.append(int(ytr.max().item()) + 1)

    all_regression = all(c is None for c in n_classes_list)
    all_classification = all(c is not None for c in n_classes_list)

    assert all_regression or all_classification, (
        "Do not mix regression and classification tasks in one batch."
    )

    if all_regression:
        n_classes = None
    else:
        n_classes = torch.tensor(
            [int(c) for c in n_classes_list],
            dtype=torch.long,
            device=device,
        )

        y_std = None

    cell_mask = build_cell_mask(
            B=B,
            Ntr_max=Ntr_max,
            Nte_max=Nte_max,
            d_max=d_max,
            n_train=n_train,
            n_test=n_test,
            d_emb=d_emb,
            device=device,
            use_selector=use_selector,
        )

    return TaskBatch(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        Ntr_max=Ntr_max,
        Nte_max=Nte_max,
        d_max=d_max,
        n_train=n_train,
        n_test=n_test,
        d_emb=d_emb,
        feature_type=feature_type,
        cardinality=cardinality,
        feature_importance=feature_importance,
        cell_mask=cell_mask,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        n_classes=n_classes,
        use_selector=use_selector,
        feature_participation=feature_participation,
    )


