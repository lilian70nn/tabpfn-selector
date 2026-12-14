import torch


def reinforce_loss(model, batch, out_full, out_subset, log_probs):
    # Per-task baseline
    with torch.no_grad():
        full_loss = model.prediction_loss(batch, out_full, reduction="per_task")

    # Per-task prediction loss
    subset_loss = model.prediction_loss(batch, out_subset, reduction="per_task")

    # REINFORCE
    advantage = (full_loss - subset_loss).detach()
    policy_loss = -advantage * log_probs

    # Weight by the number of valid test samples
    weights = out_subset["test_mask"].sum(dim=1).to(subset_loss.dtype)
    weights = weights / weights.sum()

    pred_loss = (weights * subset_loss).sum()
    policy_loss = (weights * policy_loss).sum()
    loss = pred_loss + policy_loss

    return {
        "loss": loss,
        "subset_pred_loss": pred_loss,
        "policy_loss": policy_loss,
        "full_pred_loss": (weights * full_loss).sum(),
        "advantage": (weights * advantage).sum(),
    }