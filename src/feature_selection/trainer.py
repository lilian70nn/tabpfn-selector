from pathlib import Path
import csv
import shutil
import sys

import torch
from tqdm import tqdm

from src.training.helper import move_batch_to_device
from .forward import forward_st, forward_reinforce
from .loss import reinforce_loss
from .eval import evaluate_selection


def train_selection(
    model,
    train_loader,
    optimizer,
    device,
    steps=5000,
    topk_frac=0.5,
    tau=1.0,
    grad_clip=1.0,
    log_every=50,
    val_loader=None,
    val_every=500,
    best_metric="subset_pred_loss",
    snapshot_epochs=False,
    save_path=None,
    method="st"
):
    model.to(device)
    model.train()

    save_dir = None
    log_path = None
    best_ckpt_path = None
    val_history_path = None

    if save_path is not None:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        log_path = save_dir / "train_log.txt"
        val_history_path = save_dir / "validation_history.csv"
        val_history_path.unlink(missing_ok=True)
        best_ckpt_path = save_dir / "best_ckpt.pt"
        with open(log_path, "w") as f:
            f.write("")

    def log_line(s):
        if log_path is not None:
            with open(log_path, "a") as f:
                f.write(s + "\n")

    log_line(f"[setup] method={method} | topk_frac={topk_frac} | tau={tau}")

    train_iter = iter(train_loader)
    running_losses = {}
    running_n = 0
    best_value = float("inf")
    val_history = []

    for step in tqdm(
        range(1, steps + 1), desc=f"Training {method.upper()}",
        total=steps, unit="step", file=sys.stdout,
        mininterval=60, ncols=100
    ):

        while True:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            if batch is not None:
                break

        assert bool(batch.use_selector)

        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        if method == "st":
            out = forward_st(model, batch, topk_frac, tau)
            loss = model.prediction_loss(batch, out)
            losses = {"subset_pred_loss": loss}
        elif method == "reinforce":
            out_full, out_subset, log_probs = forward_reinforce(model, batch, topk_frac)
            losses = reinforce_loss(model, batch, out_full, out_subset, log_probs)
            loss = losses["loss"]
        else:
            raise ValueError(f"Unknown selection method: {method}")

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=True
            )

        optimizer.step()

        for key, value in losses.items():
            running_losses[key] = running_losses.get(key, 0.0) + float(value.detach())

        running_n += 1

        if step % log_every == 0 or step == steps:
            log_line(
                f"step {step:06d} | "
                + " | ".join(f"{key} {value / running_n:.4f}" for key, value in running_losses.items())
            )
            running_losses = {}
            running_n = 0

        if val_loader is not None and (step % val_every == 0 or step == steps):
            val_metrics = evaluate_selection(
                model=model,
                loader=val_loader,
                device=device,
                topk_frac=topk_frac,
            )

            if val_history_path is not None:
                val_history.append({"step": step, **val_metrics})
                fields = list(dict.fromkeys(key for row in val_history for key in row))

                with open(val_history_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(val_history)

            current_value = val_metrics[best_metric]

            if current_value < best_value:
                best_value = current_value

                if best_ckpt_path is not None:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "step": step,
                            "best_metric": best_metric,
                            "best_value": best_value,
                            "val_metrics": val_metrics,
                            "topk_frac": topk_frac,
                            "tau": tau,
                            "method": method,
                        },
                        best_ckpt_path
                    )

                log_line(f"[best] step {step:06d} | val_{best_metric} {best_value:.6f}")

            log_line(
                f"[val] step {step:06d} | "
                + " | ".join(f"{key} {value:.4f}" for key, value in val_metrics.items())
            )

            model.train()

        if snapshot_epochs and step % len(train_loader) == 0 and best_ckpt_path is not None and best_ckpt_path.is_file():
            epoch = step // len(train_loader)
            snapshot_dir = save_dir / "snapshot_epochs" / f"epoch{epoch}"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt_path, snapshot_dir / "best_ckpt.pt")
            log_line(f"[snapshot] Epoch {epoch}: copied best_ckpt.pt")