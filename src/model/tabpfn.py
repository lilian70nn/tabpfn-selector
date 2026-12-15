import torch.nn.functional as F
from torch import nn
from src.model.encoder import TabularInputEncoder, RowInputEncoderV1
from src.model.backbone import  TabularBackbone
import torch
from src.model.encoder import bucketize_y

class TabularPFNModel(nn.Module):
    def __init__(
        self,
        k: int,
        m: int,
        n_heads: int,
        depth: int,
        max_cardinality: int,
        task_kind: str,
        max_classes: int | None = None,
        num_y_buckets: int | None = None,
        backbone_version="v2"
    ):
        super().__init__()

        assert task_kind in ["classification", "regression"]
        self.task_kind = task_kind

        assert backbone_version in ("v1", "v2")
        self.backbone_version = backbone_version
        if backbone_version == "v1":
            self.max_features = 24
            self.encoder = RowInputEncoderV1(
                k=k,
                max_features=self.max_features,
                max_cardinality=max_cardinality,
                task_kind=task_kind,
                max_classes=max_classes,
                num_y_buckets=num_y_buckets,
            )
        else:
            self.max_features = None
            self.encoder = TabularInputEncoder(
                k=k,
                max_cardinality=max_cardinality,
                task_kind=task_kind,
                max_classes=max_classes,
                num_y_buckets=num_y_buckets,
            )

        
        self.backbone = TabularBackbone(
            k=k,
            m=m,
            n_heads=n_heads,
            depth=depth,
            version=backbone_version,
        )

        self.importance_head = nn.Sequential(
            nn.LayerNorm(k),
            nn.Linear(k, k),
            nn.GELU(),
            nn.Linear(
                k,
                self.max_features if self.backbone_version == "v1" else 1,
            ),
          )

        if task_kind == "classification":
            assert max_classes is not None
            self.head = nn.Linear(k, max_classes)
        else:
            assert num_y_buckets is not None
            self.head = nn.Linear(k, num_y_buckets)

    def forward(self, batch, return_selector_layers=False):
        tokens, cell_mask, meta = self.encoder(batch)

        h, selector_layers = self.backbone(tokens, cell_mask, meta, return_selector_layers)

        test_start = meta["test_start"]
        y_slot = meta["y_slot"]
        selector_idx = meta["selector_idx"]
        d_max = meta["d_max"]

        test_repr = h[:, test_start:, y_slot, :]      # [B, Nte_max, K]
        test_mask = cell_mask[:, test_start:, y_slot] # [B, Nte_max]

        importance_logits = None
        importance_logits_layers = None

        if bool(batch.use_selector):
            if self.backbone_version == "v1":
                selector_repr = h[:, selector_idx, 0, :]
                positions = meta["feature_positions"]
                importance_logits = self.importance_head(selector_repr)
                importance_logits = importance_logits.gather(dim=1, index=positions)
                if return_selector_layers:
                    selector_init = tokens[:, selector_idx, 0, :]
                    selector_all_layers = torch.cat([selector_init[:, None, None, :], selector_layers], dim=1)
                    importance_logits_layers = self.importance_head(selector_all_layers).squeeze(2)
                    importance_logits_layers = importance_logits_layers.gather(
                        dim=-1,
                        index=positions[:, None, :].expand(-1, importance_logits_layers.shape[1], -1),
                    )

            else:
                selector_repr = h[:, selector_idx, :d_max, :]          # [B, d_max, K]
                importance_logits = self.importance_head(selector_repr).squeeze(-1)  # [B, d_max]

                if return_selector_layers:
                    selector_init = tokens[:, selector_idx, :d_max, :]
                    selector_all_layers = torch.cat([selector_init.unsqueeze(1), selector_layers], dim=1)
                    importance_logits_layers = self.importance_head(selector_all_layers).squeeze(-1)

        y_test_logits = self.head(test_repr)

        return {
            "logits": y_test_logits,
            "test_mask": test_mask,
            "importance_logits": importance_logits,
            "importance_logits_layers": importance_logits_layers,
            "selector_repr": selector_repr if bool(batch.use_selector) else None,
            "meta": meta,
        }

    def prediction_loss(self, batch, out, reduction="mean"):
        logits = out["logits"]
        test_mask = out["test_mask"]

        if self.task_kind == "classification":
            assert batch.n_classes is not None
            B, Nte_max, C = logits.shape
            class_idx = torch.arange(C, device=logits.device)[None, None, :]
            valid_class = class_idx < batch.n_classes[:, None, None]
            logits = logits.masked_fill(~valid_class, float("-inf"))
            target = batch.y_test.long()
            target_ok = target < batch.n_classes[:, None]
            assert bool(target_ok[test_mask].all())
            # return F.cross_entropy(logits[test_mask], target[test_mask])

        else:
            assert batch.y_mean is not None
            assert batch.y_std is not None
            y_z = (batch.y_test.float() - batch.y_mean[:, None]) / batch.y_std[:, None]
            target = bucketize_y(y_z, self.encoder.regression_borders)
            # return F.cross_entropy(logits[test_mask], target_bucket[test_mask])

        if reduction == "mean":
            return F.cross_entropy(logits[test_mask], target[test_mask])

        elif reduction == "per_task":
            sample_losses = F.cross_entropy(logits[test_mask], target[test_mask], reduction="none")
            losses = sample_losses.new_zeros(test_mask.shape)
            losses[test_mask] = sample_losses
            n_test = test_mask.sum(dim=1)
            assert bool((n_test > 0).all()), "Task has no valid test samples"
            return losses.sum(dim=1) / n_test
        else:
            raise ValueError(f"Unknown reduction: {reduction}")



    # def importance_loss(self, batch, out):

    #     assert bool(batch.use_selector)
    #     assert out["importance_logits"] is not None

    #     logits = out["importance_logits"]  # [B, d_max]
    #     pred = torch.sigmoid(logits)

    #     feat_idx = torch.arange(batch.d_max, device=pred.device)[None, :]
    #     feat_mask = feat_idx < batch.d_emb[:, None]

    #     target = batch.feature_importance.float()  # [B, d_max]

    #     return F.mse_loss(pred[feat_mask], target[feat_mask])

    def importance_loss(self, batch, out):
        assert bool(batch.use_selector)
        assert out["importance_logits"] is not None

        logits = out["importance_logits"]  # [B, d_max]
        feat_idx = torch.arange(batch.d_max, device=logits.device)[None, :]
        feat_mask = feat_idx < batch.d_emb[:, None]

        masked_logits = logits.masked_fill(~feat_mask, float("-inf"))
        pred = torch.softmax(masked_logits, dim=-1)

        target = batch.feature_importance.float()  # [B, d_max]

        return F.mse_loss(pred[feat_mask], target[feat_mask])


    def total_loss(self, batch, out, importance_weight=None):
        
        pred_loss = self.prediction_loss(batch, out)
        loss = pred_loss
        result = {"loss": loss, "pred_loss": pred_loss}

        if bool(batch.use_selector):
            assert importance_weight is not None
            assert importance_weight >= 0

            importance_loss = self.importance_loss(batch, out)
            loss = pred_loss + importance_weight * importance_loss

            result["loss"] = loss
            result["importance_loss"] = importance_loss

        else:
            assert importance_weight is None

        return result
