from pathlib import Path
import csv

from src.training.helper import move_batch_to_device
from src.training.eval import evaluate_synthetic
import torch
import shutil
from tqdm import tqdm
import sys


def train_synthetic(
    model,
    train_loader,
    optimizer,
    device,
    steps=5000,
    importance_weight: float = 0.0,
    importance_start_frac: float = 0.0,
    grad_clip=1.0,
    log_every=50,
    val_loader=None,
    val_every=500,
    best_metric="pred_loss",
    imp_trace=True,
    trace_num_tables=10,
    snapshot_epochs=False,
    save_path=None,
):

    if importance_weight is None:
        importance_weight = 0.0

    if not 0 <= importance_weight < float("inf"):
        raise ValueError("importance_weight must be finite and non-negative.")

    if not 0.0 <= importance_start_frac <= 1.0:
        raise ValueError("importance_start_frac must be between 0 and 1.")

    if steps <= 0:
        raise ValueError("Training must contain at least one step.")


    use_importance = importance_weight > 0

    if use_importance:
        if train_loader.dataset.task_kwargs.get("generate_importance") is False:
            raise ValueError("Training data must provide feature importance targets.")

        if val_loader is not None and val_loader.dataset.task_kwargs.get("generate_importance") is False:
            raise ValueError("Validation data must provide feature importance targets.")

    model.to(device)
    model.train()

    save_dir = None
    log_path = None
    trace_path = None
    best_ckpt_path = None
    val_history_path = None

    if save_path is not None:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        log_path = save_dir / "train_log.txt"
        val_history_path = save_dir / "validation_history.csv"
        val_history_path.unlink(missing_ok=True)
        trace_path = save_dir / "importance_trace.txt"
        best_ckpt_path = save_dir / "best_ckpt.pt"
        with open(log_path, "w") as f:
            f.write("")
        if imp_trace:
            with open(trace_path, "w") as f:
                f.write("")

    def log_line(s):
        if log_path is not None:
            with open(log_path, "a") as f:
                f.write(s + "\n")

    def trace_line(s):
        if trace_path is not None:
            with open(trace_path, "a") as f:
                f.write(s + "\n")

    train_iter = iter(train_loader)
    trace_batch = None
    actual_trace_num_tables = 0

    if imp_trace:

        raw_trace_batch = next(iter(val_loader))
        original_batch_size = int(raw_trace_batch.X_train.shape[0])
        actual_trace_num_tables = min(int(trace_num_tables), original_batch_size)

        for name, value in vars(raw_trace_batch).items():
            if (torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == original_batch_size):
                setattr(raw_trace_batch, name, value[:actual_trace_num_tables].clone())

        trace_batch = move_batch_to_device(raw_trace_batch, device)

        d_list = trace_batch.d_emb.detach().cpu().tolist()
        gt_imp_list = trace_batch.feature_importance.detach().float().cpu().tolist()

        trace_line(f"[setup] num_tables={actual_trace_num_tables}")

        for table_idx, d in enumerate(d_list):
            gt_imp = gt_imp_list[table_idx][:d]
            gt_str = ",".join(f"{x:.8f}" for x in gt_imp)
            trace_line(f"[gt_imp] table={table_idx} d={d} values={gt_str}")

        model.eval()
        with torch.no_grad():
            trace_out = model(trace_batch, return_selector_layers=True)
            trace_logits_layers = trace_out["importance_logits_layers"]
            #trace_scores_layers = torch.sigmoid(trace_logits_layers)

            feat_idx = torch.arange(trace_batch.d_max, device=trace_logits_layers.device)[None, None, :]
            feat_mask = feat_idx < trace_batch.d_emb[:, None, None]
            trace_scores_layers = torch.softmax(trace_logits_layers.masked_fill(~feat_mask, float("-inf")), dim=-1)

        imp_score_layers_list = trace_scores_layers.detach().float().cpu().tolist()

        for table_idx, d in enumerate(d_list):
            for layer_idx, layer_scores in enumerate(imp_score_layers_list[table_idx]):
                imp_scores = layer_scores[:d]
                score_str = ",".join(f"{x:.8f}" for x in imp_scores)
                trace_line(f"[imp_score] step=0 table={table_idx} layer={layer_idx} d={d} values={score_str}")

        model.train()


    running_loss = 0.0
    running_pred = 0.0
    running_imp = 0.0
    running_n = 0
    running_imp_n = 0
    best_value = float("inf")
    importance_start_step = int(steps * importance_start_frac)
    val_history = []

    for step in tqdm(
        range(1, steps + 1), desc="Training", 
        total=steps, unit="step", file=sys.stdout,
        mininterval=60, ncols=100
    ):

        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)


        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)

        if step <= importance_start_step:
            current_importance_weight = 0.0
        else:
            current_importance_weight = importance_weight

        if use_importance and step == importance_start_step + 1:
            log_line(
                f"[importance supervision ON] step={step} | "
                f"start_frac={importance_start_frac:.3f} | "
                f"weight={importance_weight}"
            )

        loss_dict = model.total_loss(batch, out, importance_weight=importance_weight)
        if step <= importance_start_step:
            loss = loss_dict["pred_loss"]
        else:
            loss = loss_dict["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        running_loss += float(loss.detach())
        running_pred += float(loss_dict["pred_loss"].detach())
        running_n += 1

        if use_importance:
            running_imp += float(loss_dict["importance_loss"].detach())
            running_imp_n += 1

        if step % log_every == 0:
            if use_importance:
                log_line(
                    f"step {step:06d} | "
                    f"total_loss {running_loss / running_n:.4f} | "
                    f"pred_loss {running_pred / running_n:.4f} | "
                    f"imp_loss {running_imp / max(running_imp_n, 1):.6f} | "
                    f"imp_weight {current_importance_weight:.1f}"
                )
            else:
                log_line(
                    f"step {step:06d} | "
                    f"pred_loss {running_pred / running_n:.4f}"
                )

            running_loss = 0.0
            running_pred = 0.0
            running_imp = 0.0
            running_n = 0
            running_imp_n = 0

        if val_loader is not None and (step % val_every == 0 or step == steps):
            val_metrics = evaluate_synthetic(
                model=model,
                loader=val_loader,
                device=device,
                importance_weight=importance_weight,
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
                        },
                        best_ckpt_path
                    ) 
                log_line(f"[best] step {step:06d} | val_{best_metric} {best_value:.6f}")

            log_line(f"[val] step {step:06d} | " + " | ".join(f"{key} {value:.4f}" for key, value in val_metrics.items()))

            if imp_trace:
                model.eval()
                with torch.no_grad():
                    trace_out = model(trace_batch, return_selector_layers=True)
                    trace_logits_layers = trace_out["importance_logits_layers"]
                    #trace_scores_layers = torch.sigmoid(trace_logits_layers)

                    feat_idx = torch.arange(trace_batch.d_max, device=trace_logits_layers.device)[None, None, :]
                    feat_mask = feat_idx < trace_batch.d_emb[:, None, None]
                    trace_scores_layers = torch.softmax(trace_logits_layers.masked_fill(~feat_mask, float("-inf")), dim=-1)

                imp_score_layers_list = trace_scores_layers.detach().float().cpu().tolist()

                for table_idx, d in enumerate(d_list):
                    for layer_idx, layer_scores in enumerate(imp_score_layers_list[table_idx]):
                        imp_scores = layer_scores[:d]
                        score_str = ",".join(f"{x:.8f}" for x in imp_scores)
                        trace_line(f"[imp_score] step={step} table={table_idx} layer={layer_idx} d={d} values={score_str}")

            model.train()

        if snapshot_epochs and step % len(train_loader) == 0 and best_ckpt_path is not None and best_ckpt_path.is_file():
            epoch = step // len(train_loader)
            snapshot_dir = save_dir / "snapshot_epochs" / f"epoch{epoch}"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt_path, snapshot_dir / "best_ckpt.pt")
            log_line(f"[snapshot] Epoch {epoch}: copied best_ckpt.pt")

