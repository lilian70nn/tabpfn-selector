from .subset import construct_selected_inputs

def forward_importance(model, batch, return_full=False):
    assert model.backbone_version == "v2"
    assert batch.use_selector

    tokens, cell_mask, meta = model.encoder(batch)
    h, _ = model.backbone(tokens, cell_mask, meta)

    selector_repr = h[:, meta["selector_idx"], :meta["d_max"], :]
    importance_logits = model.importance_head(selector_repr).squeeze(-1)

    if return_full:
        test_repr = h[:, meta["test_start"]:, meta["y_slot"], :]
        test_mask = cell_mask[:, meta["test_start"]:, meta["y_slot"]]
        out_full = {"logits": model.head(test_repr), "test_mask": test_mask}
        return tokens, cell_mask, meta, importance_logits, out_full

    return tokens, cell_mask, meta, importance_logits


def forward_prediction(model, tokens, cell_mask, meta):
    h, _ = model.backbone(tokens, cell_mask, meta)

    test_repr = h[:, meta["test_start"]:, meta["y_slot"], :]
    test_mask = cell_mask[:, meta["test_start"]:, meta["y_slot"]]

    return {
        "logits": model.head(test_repr),
        "test_mask": test_mask,
    }


def forward_st(model, batch, topk_frac, tau=1.0):
    # First forward: importance prediction
    tokens, cell_mask, meta, importance_logits = forward_importance(model, batch)

    # Feature selection
    tokens_s, cell_mask_s, meta_s = construct_selected_inputs(
        tokens, cell_mask, meta, importance_logits, batch.d_emb, topk_frac, tau, method="st"
    )

    # Second forward: subset prediction
    out = forward_prediction(model, tokens_s, cell_mask_s, meta_s)
    out["importance_logits"] = importance_logits

    return out


def forward_reinforce(model, batch, topk_frac):
    # First forward: importance and full prediction
    tokens, cell_mask, meta, importance_logits, out_full = forward_importance(
        model, batch, return_full=True
    )

    # Feature selection
    tokens_s, cell_mask_s, meta_s, log_probs = construct_selected_inputs(
        tokens, cell_mask, meta, importance_logits, batch.d_emb,
        topk_frac, method="reinforce"
    )

    # Second forward: subset prediction
    out_subset = forward_prediction(model, tokens_s, cell_mask_s, meta_s)
    out_subset["importance_logits"] = importance_logits

    return out_full, out_subset, log_probs