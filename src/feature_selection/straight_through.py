import torch
import torch.nn.functional as F

def st_topk(logits, k, tau=1.0):
    assert logits.ndim == 1
    assert 1 <= k <= logits.numel()
    assert tau > 0

    logits = logits.float()
    d = logits.numel()
    eps = torch.finfo(logits.dtype).eps

    # # Gumbel perturbation
    # u = torch.rand_like(logits).clamp(eps, 1.0 - eps)
    # gumbel = -torch.log(-torch.log(u))
    # scores = logits + gumbel

    scores = logits

    # Hard selection matrix: [d, k]
    indices = torch.topk(scores, k=k, sorted=True).indices
    P_hard = F.one_hot(indices, num_classes=d).T.to(logits.dtype)

    # Soft selection matrix: [d, k]
    relaxed_scores = scores
    soft_vectors = []

    for _ in range(k):
        a = torch.softmax(relaxed_scores / tau, dim=0)
        soft_vectors.append(a)
        relaxed_scores = relaxed_scores + torch.log((1.0 - a).clamp_min(eps))

    P_soft = torch.stack(soft_vectors, dim=1)

    # Straight-through selection matrix
    P_st = P_hard + (P_soft - P_soft.detach()) 

    return P_st, indices