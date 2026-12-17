import argparse
import copy
import torch
from pathlib import Path
from functools import partial
from torch.utils.data import DataLoader

from src.data.datasets import SyntheticTaskDataset
from src.data.scm_task_v2.task import SCMTask
from src.data.linear_task import LinearTask
from src.data.collate import collate_tasks
from src.model.tabpfn import TabularPFNModel
from src.feature_selection.trainer import train_selection
from experiments.config import SCM_PRIOR, LINEAR_PRIOR
from experiments.analysis.analyze_prior_configs import build_configs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-config",type=str, default=None)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--method", choices=["st", "reinforce"], required=True)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification")
    parser.add_argument("--prior", choices=["scm", "linear"], default="scm")
    parser.add_argument("--topk-frac", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-path", type=Path, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.prior == "scm":
        prior = copy.deepcopy(SCM_PRIOR)
        prior["generate_importance"] = False
        task_factory = SCMTask
    else:
        prior = copy.deepcopy(LINEAR_PRIOR)
        task_factory = LinearTask

    train_prior = copy.deepcopy(prior)
    val_prior = copy.deepcopy(prior)
    if args.prior_config is not None:
        if args.prior != "scm":
            raise ValueError("prior_config is only supported for SCM.")
        train_prior = build_configs()[args.prior_config]
    

    if args.task_kind == "classification":
        train_dataset = SyntheticTaskDataset(
            num_tasks=105500,
            task_factory=task_factory,
            task_kind="classification",
            min_classes=2,
            max_classes=4,
            base_seed=0,
            task_kwargs=train_prior,
        )

        val_dataset = SyntheticTaskDataset(
            num_tasks=10000,
            task_factory=task_factory,
            task_kind="classification",
            min_classes=2,
            max_classes=4,
            base_seed=105500,
            task_kwargs=val_prior,
        )

    else:
        train_dataset = SyntheticTaskDataset(
            num_tasks=102500,
            task_factory=task_factory,
            task_kind="regression",
            base_seed=0,
            task_kwargs=train_prior,
        )

        val_dataset = SyntheticTaskDataset(
            num_tasks=10000,
            task_factory=task_factory,
            task_kind="regression",
            base_seed=102500,
            task_kwargs=val_prior,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=partial(collate_tasks, use_selector=True),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=partial(collate_tasks, use_selector=True),
    )

    model_kwargs = dict(
        k=64,
        m=120,
        n_heads=4,
        depth=16,
        max_cardinality=10,
        task_kind=args.task_kind,
        backbone_version="v2",
    )

    if args.task_kind == "classification":
        model_kwargs["max_classes"] = 4
    else:
        model_kwargs["num_y_buckets"] = 100

    model = TabularPFNModel(**model_kwargs).to(device)

    if args.init_ckpt is not None:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded pretrained model from {args.init_ckpt}")

    if args.freeze_backbone:
        model.backbone.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-4,
        weight_decay=1e-2,
    )

    if args.save_path is None:
        run_name = f"{args.prior}_{args.task_kind}_{args.method}_topk{args.topk_frac:g}"
        if args.method == "st":
            run_name += f"_tau{args.tau:g}"
        run_name += f"_epoch{args.epochs:g}_seed{args.seed}_v2"
        if args.freeze_backbone:
            run_name += "_frozen_backbone"
        if args.prior_config is not None:
            run_name += f"_{args.prior_config}"
        save_path = Path(__file__).resolve().parents[2] / "results" / "training" / run_name
    else:
        save_path = args.save_path

    steps = int(args.epochs * len(train_loader))

    train_selection(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        device=device,
        steps=steps,
        topk_frac=args.topk_frac,
        tau=args.tau,
        grad_clip=1.0,
        log_every=100,
        val_loader=val_loader,
        val_every=args.val_every,
        best_metric="subset_pred_loss",
        snapshot_epochs=False,
        save_path=save_path,
        method=args.method,
    )


if __name__ == "__main__":
    main()