import argparse
import csv
import json
import os
import random
import threading
from itertools import product
from pathlib import Path
import sqlalchemy as sa

import optuna
import tempfile
import time

import torch
from optuna.trial import TrialState

from experiments.training.hp_search_config import DEPTH_CHOICES, K_CHOICES, N_HEADS_CHOICES, FFN_RATIO_CHOICES
from src.model.tabpfn import TabularPFNModel
from src.training.train import train_synthetic
from experiments.training.hp_search_utils import (
    CLAIMS, SQLITE_TIMEOUT,make_loaders, config_key, setup_database, reserve_config,
    update_claim, heartbeat_loop, recover_interrupted, remaining_seconds, write_transaction, retry_on_locked,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--task-kind", choices=["classification", "regression"], default="classification")
    parser.add_argument("--prior", choices=["scm", "linear"], default="scm")
    parser.add_argument("--use-importance", action="store_true")
    parser.add_argument("--importance-method", default="eigen_90", choices=["gradient", "eigen_top1", "eigen_90", "mi", "marginal", "permutation"])
    parser.add_argument("--importance-weight", type=float, default=50.0)
    parser.add_argument("--importance-start-frac", type=float, default=0.0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--min-remaining-hours", type=float, default=4.0)
    parser.add_argument("--save-root", type=Path, default=Path(__file__).resolve().parents[2] / "results/hp_search/backbone")
    return parser.parse_args()



def all_configs():
    for depth, k, n_heads, ratio in product(DEPTH_CHOICES, K_CHOICES, N_HEADS_CHOICES, FFN_RATIO_CHOICES):
        if k % n_heads == 0:
            yield {"depth": depth, "k": k, "n_heads": n_heads, "ffn_ratio": ratio}


def suggest_config(trial):
    return {
        "depth": trial.suggest_categorical("depth", DEPTH_CHOICES),
        "k": trial.suggest_categorical("k", K_CHOICES),
        "n_heads": trial.suggest_categorical("n_heads", N_HEADS_CHOICES),
        "ffn_ratio": trial.suggest_categorical("ffn_ratio", FFN_RATIO_CHOICES),
    }


def select_config(study, storage, engine, study_name, root, owner, job_id, sampler):
    for attempt in range(20):
        trial = study.ask()
        params = suggest_config(trial)

        if params["k"] % params["n_heads"] != 0:
            trial.set_user_attr("skip_reason", "invalid_k_n_heads")
            study.tell(trial, state=TrialState.PRUNED)
            continue
        output_path = root / f"trial_{trial.number:04d}"

        if reserve_config(engine, study_name, params, trial, owner, job_id, output_path):
            return trial, params, output_path

        study.tell(trial, state=TrialState.PRUNED)

    # After 20 repeated recommendations, choose an unused configuration.
    candidates = list(all_configs())
    random.shuffle(candidates)

    for params in candidates:
        fixed_study = optuna.create_study(
            study_name=study_name, storage=storage, direction="minimize", load_if_exists=True,
            sampler=optuna.samplers.PartialFixedSampler(params, sampler),
        )
        trial = fixed_study.ask()
        chosen = suggest_config(trial)
        output_path = root / f"trial_{trial.number:04d}"

        if reserve_config(engine, study_name, chosen, trial, owner, job_id, output_path):
            return trial, chosen, output_path

        fixed_study.tell(trial, state=TrialState.PRUNED)

    return None


@retry_on_locked
def export_results(engine, study_name, root, fixed_args):
    with write_transaction(engine) as conn:
        rows = conn.execute(
            sa.select(CLAIMS).where(
                CLAIMS.c.study_name == study_name,
                CLAIMS.c.status == "COMPLETE",
            )
        ).mappings().all()
        records = []
        for item in rows:
            params = json.loads(item["params_json"])
            data = json.loads(item["metrics_json"])

            record = {
                "trial": item["trial_number"],
                **fixed_args,
                **params,
                "m": round(params["k"] * params["ffn_ratio"]),
                "num_params": data.get("num_params"),
                "best_step": data["best_step"],
                "total_steps": data.get("total_steps"),
                "training_time_seconds": data.get("training_time_seconds"),
                "peak_gpu_allocated_gib": data.get("peak_gpu_allocated_gib"),
                "peak_gpu_reserved_gib": data.get("peak_gpu_reserved_gib"),
                "gpu_name": data.get("gpu_name"),
                "checkpoint": str(Path(item["output_path"]) / "best_ckpt.pt"),
            }

            record.update({f"val_{k}": v for k, v in data["val_metrics"].items()})
            records.append(record)

        records.sort(key=lambda x: x["trial"])
        fields = list(dict.fromkeys(key for record in records for key in record))
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                dir=root,
                prefix=".results_",
                suffix=".csv",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=fields,)
                writer.writeheader()
                writer.writerows(records)
            os.replace(temp_path, root / "results.csv")

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training script.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    fixed_args = {
        "backbone_version": args.backbone_version, "prior": args.prior, "task_kind": args.task_kind,
        "use_importance": args.use_importance, "importance_method": args.importance_method,
        "importance_weight": args.importance_weight, "importance_start_frac": args.importance_start_frac,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed, "val_every": args.val_every,
    }
    space = {"depth": DEPTH_CHOICES, "k": K_CHOICES, "n_heads": N_HEADS_CHOICES, "ffn_ratio": FFN_RATIO_CHOICES}
    fingerprint = config_key({"fixed": fixed_args, "space": space})[:12]
    study_name = f"backbone_{args.backbone_version}_{args.prior}_{args.task_kind}_{fingerprint}"
    root = args.save_root.resolve() / study_name
    root.mkdir(parents=True, exist_ok=True)

    (root / "search_config.json").write_text(json.dumps({"fixed": fixed_args, "space": space}, indent=2))
    db_path = root / "study.db"
    storage_url = f"sqlite:///{db_path.resolve()}"
    engine = sa.create_engine(storage_url, connect_args={"timeout": SQLITE_TIMEOUT,}, poolclass=sa.pool.NullPool,)
    setup_database(engine)

    storage = optuna.storages.RDBStorage(
        url=storage_url,
        engine_kwargs={
            "connect_args": {"timeout": SQLITE_TIMEOUT,},
            "poolclass": sa.pool.NullPool,
        },
    )

    job_id = os.environ.get("SLURM_JOB_ID", "")
    sampler_seed = (args.seed + int(job_id or 0) + os.getpid()) % (2**32)
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, constant_liar=True)
    study = optuna.create_study(study_name=study_name, storage=storage, direction="minimize",
                                sampler=sampler, load_if_exists=True)

    train_loader, val_loader, generator = make_loaders(args)
    steps = int(args.epochs * len(train_loader))

    owner = f"{job_id or 'local'}_{os.getpid()}"
    completed = 0

    while completed < args.n_trials:
        if remaining_seconds() < args.min_remaining_hours * 3600:
            print("[stop] Not enough SLURM time for another configuration.", flush=True)
            break

        recover_interrupted(engine, study, study_name)
        selected = select_config(study, storage, engine, study_name, root, owner, job_id, sampler)
        if selected is None:
            print("[stop] No unused configurations remain.", flush=True)
            break

        trial, params, output_path = selected
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "config.json").write_text(json.dumps({**fixed_args, **params,
            "m": round(params["k"] * params["ffn_ratio"])}, indent=2))

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        generator.manual_seed(args.seed)

        model_kwargs = dict(k=params["k"], m=round(params["k"] * params["ffn_ratio"]),
                            n_heads=params["n_heads"], depth=params["depth"],
                            max_cardinality=10, task_kind=args.task_kind,
                            backbone_version=args.backbone_version)
        if args.task_kind == "classification":
            model_kwargs["max_classes"] = 4
        else:
            model_kwargs["num_y_buckets"] = 100

        stop_event = threading.Event()
        heartbeat = threading.Thread(target=heartbeat_loop,
            args=(engine, study_name, params, owner, stop_event), daemon=True)

        print(f"[start] trial={trial.number} params={params}", flush=True)
        try:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start_time = time.perf_counter()

            model = TabularPFNModel(**model_kwargs)
            num_params = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
            heartbeat.start()

            train_synthetic(
                model=model, train_loader=train_loader, optimizer=optimizer, device=device,
                steps=steps, importance_weight=args.importance_weight if args.use_importance else None,
                importance_start_frac=args.importance_start_frac, grad_clip=1.0,
                log_every=100, val_loader=val_loader, val_every=min(args.val_every,steps),
                best_metric="pred_loss", imp_trace=False, save_path=output_path,
            )

            torch.cuda.synchronize(device)
            training_time = time.perf_counter() - start_time
            peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            gpu_name = torch.cuda.get_device_name(device)

            ckpt = torch.load(output_path / "best_ckpt.pt", map_location="cpu", weights_only=True)
            metrics = {k: float(v) for k, v in ckpt["val_metrics"].items()}
            details = {
                "best_step": int(ckpt["step"]),
                "val_metrics": metrics,
                "num_params": num_params,
                "total_steps": steps,
                "training_time_seconds": training_time,
                "peak_gpu_allocated_gib": peak_allocated,
                "peak_gpu_reserved_gib": peak_reserved,
                "gpu_name": gpu_name,
            }
            for name, value in details.items():
                if name != "val_metrics":
                    trial.set_user_attr(name, value)

            for name, value in metrics.items():
                trial.set_user_attr(name, value)

            study.tell(trial, float(metrics["pred_loss"]))
            update_claim(engine, study_name, params, owner, "COMPLETE", details)
            completed += 1
            print(f"[complete] trial={trial.number} val_pred_loss={metrics['pred_loss']:.6f}", flush=True)

        except BaseException as exc:
            state = next((t.state for t in study.get_trials(deepcopy=False) if t.number == trial.number), None)
            if state == TrialState.COMPLETE:
                raise
            message = str(exc).lower()
            is_cuda_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                isinstance(exc, RuntimeError) and "out of memory" in message and "cuda" in message
            )
            study.tell(trial, state=TrialState.FAIL, skip_if_finished=True)
            if is_cuda_oom:
                update_claim(engine, study_name, params, owner, "OOM", {"error": str(exc)})
                print(f"[OOM] trial={trial.number}, params={params}; skipping configuration.", flush=True)
                continue
            update_claim(engine, study_name, params, owner, "FAILED")
            raise
        finally:
            stop_event.set()
            if heartbeat.is_alive():
                heartbeat.join(timeout=5)
            if "model" in locals():
                del model
            if "optimizer" in locals():
                del optimizer
            torch.cuda.empty_cache()

        export_results(engine, study_name, root, fixed_args)

    export_results(engine, study_name, root, fixed_args)
    print(f"[finished] This job completed {completed} configurations. Results: {root / 'results.csv'}")


if __name__ == "__main__":
    main()
