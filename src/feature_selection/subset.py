import math
import torch
import torch.nn.functional as F

from .straight_through import st_gumbel_topk
from .reinforce import reinforce_topk


def construct_selected_inputs(tokens, cell_mask, meta, logits, d_emb, topk_frac, tau=1.0, method="st"):
    assert 0 < topk_frac <= 1.0

    B, N, _, K = tokens.shape
    d_max = meta["d_max"]
    y_slot = meta["y_slot"]

    # Number of selected features per task
    d_list = d_emb.tolist()
    k_list = [max(1, math.ceil(topk_frac * d)) for d in d_list]
    new_d_max = max(k_list)

    selected_tokens = []
    selected_masks = []
    log_probs = []

    for b in range(B):
        d = d_list[b]
        k = k_list[b]

        feature_tokens = tokens[b, :, :d, :]

        if method == "st":
            P_st, indices = st_gumbel_topk(logits[b, :d], k, tau)
            feature_tokens_s = torch.einsum("ndh,dk->nkh", feature_tokens, P_st.to(feature_tokens.dtype))

        elif method == "reinforce":
            indices, log_prob = reinforce_topk(logits[b, :d], k)
            feature_tokens_s = feature_tokens[:, indices, :]
            log_probs.append(log_prob)

        else:
            raise ValueError(f"Unknown selection method: {method}")

        # Select corresponding cell mask columns
        feature_mask_s = cell_mask[b, :, :d][:, indices]

        # Pad to the new maximum feature dimension
        pad_size = new_d_max - k
        feature_tokens_s = F.pad(feature_tokens_s, (0, 0, 0, pad_size))
        feature_mask_s = F.pad(feature_mask_s, (0, pad_size), value=False)

        # Preserve the original target column
        y_tokens = tokens[b, :, y_slot:y_slot + 1, :]
        y_mask = cell_mask[b, :, y_slot:y_slot + 1]

        tokens_s = torch.cat([feature_tokens_s, y_tokens], dim=1)
        mask_s = torch.cat([feature_mask_s, y_mask], dim=1)

        selected_tokens.append(tokens_s)
        selected_masks.append(mask_s)

    # Reconstruct the batch
    tokens_subset = torch.stack(selected_tokens, dim=0)
    cell_mask_subset = torch.stack(selected_masks, dim=0)

    # Update feature-dependent metadata
    meta_subset = meta.copy()
    meta_subset["d_max"] = new_d_max
    meta_subset["F"] = new_d_max + 1
    meta_subset["y_slot"] = new_d_max

    assert tokens_subset.shape == (B, N, new_d_max + 1, K)
    assert cell_mask_subset.shape == (B, N, new_d_max + 1)

    if method == "reinforce":
        return tokens_subset, cell_mask_subset, meta_subset, torch.stack(log_probs)

    return tokens_subset, cell_mask_subset, meta_subset