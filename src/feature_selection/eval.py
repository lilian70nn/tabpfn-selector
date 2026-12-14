import torch

from src.training.helper import move_batch_to_device
from src.training.metrics import classification_metrics, regression_metrics
from src.training.eval import make_topk_cell_mask
from .forward import forward_importance, forward_prediction


@torch.no_grad()
def evaluate_selection(model, loader, device, topk_frac=0.5):
    model.eval()
    assert 0 < topk_frac <= 1.0

    metric_sums = {}
    metric_counts = {}
    n_batches = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        # First forward
        tokens, cell_mask, meta, importance_logits, out_full = forward_importance(
            model, batch, return_full=True
        )

        # Deterministic feature selection
        mask_s = make_topk_cell_mask(batch, importance_logits, topk_frac)
        tokens_s = tokens * mask_s[:, :, :, None].to(tokens.dtype)

        # Second forward
        out_subset = forward_prediction(model, tokens_s, mask_s, meta)

        # Prediction metrics
        if model.task_kind == "classification":
            full_metrics = classification_metrics(batch, out_full)
            subset_metrics = classification_metrics(batch, out_subset)
        else:
            borders = model.encoder.regression_borders
            full_metrics = regression_metrics(batch, out_full, borders)
            subset_metrics = regression_metrics(batch, out_subset, borders)

        metrics = {
            "full_pred_loss": float(model.prediction_loss(batch, out_full)),
            "subset_pred_loss": float(model.prediction_loss(batch, out_subset)),
            **{f"full_{k}": v for k, v in full_metrics.items()},
            **{f"subset_{k}": v for k, v in subset_metrics.items()},
        }

        # Aggregate metrics
        for key, value in metrics.items():
            value = float(value)
            if value != value:
                continue
            metric_sums[key] = metric_sums.get(key, 0.0) + value
            metric_counts[key] = metric_counts.get(key, 0) + 1

        n_batches += 1

    if n_batches == 0:
        raise ValueError("Evaluation loader returned no batches")

    return {key: value / metric_counts[key] for key, value in metric_sums.items()}