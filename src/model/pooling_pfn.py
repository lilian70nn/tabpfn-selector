import copy
import torch
from torch import nn
from src.model.tabpfn import TabularPFNModel


class PoolingPFNModel(TabularPFNModel):
    def __init__(self, *args, pooling="mean", **kwargs):
        super().__init__(*args, **kwargs)

        assert self.backbone_version == "v2"
        assert pooling in ("mean", "attention")

        self.pooling = pooling

        if self.pooling == "attention":
            k = self.importance_head[1].in_features
            self.attention_pool = nn.Linear(k, 1, bias=False)

    def pool_features(self, h, cell_mask, meta):
        test_start = meta["test_start"]
        d_max = meta["d_max"]

        # Context observations and feature columns only
        x = h[:, :test_start, :d_max, :]           # [B, N, D, K]
        mask = cell_mask[:, :test_start, :d_max]   # [B, N, D]

        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        if self.pooling == "mean":
            count = mask.sum(dim=1).clamp_min(1)
            pooled = x.sum(dim=1) / count.unsqueeze(-1)

        elif self.pooling == "attention":
            scores = self.attention_pool(x).squeeze(-1)  # [B, N, D]
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

            weights = torch.softmax(scores, dim=1)
            weights = weights.masked_fill(~mask, 0.0)

            pooled = (weights.unsqueeze(-1) * x).sum(dim=1)

        return pooled  # [B, D, K]

    def forward(self, batch, return_selector_layers=False):
        if return_selector_layers:
            raise ValueError("Layer-wise extraction is not supported for pooling models.")

        # Disable selector row without modifying the original batch
        encoder_batch = copy.copy(batch)
        encoder_batch.use_selector = False

        tokens, cell_mask, meta = self.encoder(encoder_batch)
        h, _ = self.backbone(tokens, cell_mask, meta, False)

        test_start = meta["test_start"]
        y_slot = meta["y_slot"]

        test_repr = h[:, test_start:, y_slot, :]
        test_mask = cell_mask[:, test_start:, y_slot]

        importance_logits = None
        pooled_repr = None

        if bool(batch.use_selector):
            pooled_repr = self.pool_features(h, cell_mask, meta)
            importance_logits = self.importance_head(pooled_repr).squeeze(-1)

        y_test_logits = self.head(test_repr)

        return {
            "logits": y_test_logits,
            "test_mask": test_mask,
            "importance_logits": importance_logits,
            "importance_logits_layers": None,
            "selector_repr": pooled_repr,
            "meta": meta,
        }