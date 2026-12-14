import torch
import torch.nn.functional as F


def reinforce_topk(logits, k):
    assert logits.ndim == 1
    assert 1 <= k <= logits.numel()

    logits = logits.float()
    available = torch.ones_like(logits, dtype=torch.bool)

    indices = []
    log_probs = []

    for _ in range(k):
        masked_logits = logits.masked_fill(~available, float("-inf"))
        log_p = F.log_softmax(masked_logits, dim=0)

        idx = torch.multinomial(log_p.detach().exp(), num_samples=1).squeeze(0)

        indices.append(idx)
        log_probs.append(log_p[idx])

        available = available.clone()
        available[idx] = False

    return torch.stack(indices), torch.stack(log_probs).sum()