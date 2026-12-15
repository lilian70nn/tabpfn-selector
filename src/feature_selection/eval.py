import math
import torch

from sklearn.metrics import roc_auc_score

from src.training.helper import move_batch_to_device
from src.training.metrics import classification_metrics, regression_metrics
from src.training.eval import make_topk_cell_mask
from .forward import forward_importance, forward_prediction


@torch.no_grad()
def selection_metrics(batch, importance_logits):
    entropies = []
    aucs = []

    for b in range(importance_logits.shape[0]):
        d = int(batch.d_emb[b].item())

        logits = importance_logits[b, :d].float()
        probs = torch.softmax(logits, dim=-1)

        # Normalized importance entropy
        if d > 1:
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
            entropy = entropy / math.log(d)
            entropies.append(float(entropy))

        # Participation AUROC
        target = batch.feature_participation[b, :d]

        if target.unique().numel() == 2:
            auc = roc_auc_score(
                target.detach().cpu().numpy(),
                logits.detach().cpu().numpy(),
            )
            aucs.append(float(auc))

    return entropies, aucs


@torch.no_grad()
def evaluate_selection(model, loader, device, topk_frac=0.5):
    model.eval()
    assert 0 < topk_frac <= 1.0

    metric_sums = {}
    metric_counts = {}
    n_batches = 0
    entropies = []
    aucs = []

    for batch in loader:

        if batch is None:
            continue
        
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

        batch_entropies, batch_aucs = selection_metrics(batch, importance_logits)
        entropies.extend(batch_entropies)
        aucs.extend(batch_aucs)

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

    result = {key: value / metric_counts[key] for key, value in metric_sums.items()} 
    result["importance_entropy"] = sum(entropies) / len(entropies) if entropies else float("nan")
    result["participation_auc"] = sum(aucs) / len(aucs) if aucs else float("nan")

    return result


