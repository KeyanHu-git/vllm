# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov-head zero-sync compact tree proposal builder.

Isolated under `spec_decode/dspark/` so `tree_core.py` remains model-agnostic
and reusable across EAGLE, MTP, DFlash, and DSpark speculators.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from vllm.v1.worker.gpu.spec_decode.tree_core import (
    TreeSpecProposal,
    tree_child_fanouts,
)

# Matches _MAX_LOG_ODDS in acceptance_estimator.py.
_MAX_LOG_ODDS = 40.0
# Score penalty for KKT-pruned branches (preserves ancestor closure while
# collapsing pruned node_scores = exp(score) to 0.0 for downstream AV ranking).
_PRUNE_PENALTY = 1.0e4


def markov_tree_step_specs(
    beam_widths: Sequence[int],
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    """Return `(step_idx, n_par, k_ch, pool_off, cell_base, next_beam)` per depth.

    Supports any DSpark block size `K_blk = len(beam_widths) + 1 >= 2`.
    """
    widths = [int(x) for x in beam_widths]
    fanouts = tree_child_fanouts(widths)
    specs: list[tuple[int, int, int, int, int, int]] = []
    pool_off = 0
    cell_base = 0
    num_steps = len(fanouts)
    for step_idx in range(num_steps):
        n_par = 1 if step_idx == 0 else widths[step_idx - 1]
        k_ch = fanouts[step_idx]
        next_beam = widths[step_idx] if step_idx < len(widths) else 0
        specs.append((step_idx, n_par, k_ch, pool_off, cell_base, next_beam))
        pool_off += n_par * k_ch
        cell_base += k_ch
    return tuple(specs)


def markov_tree_pool_and_cells(beam_widths: Sequence[int]) -> tuple[int, int]:
    """Return `(total_pool_size, total_cell_count)` for `beam_widths`."""
    specs = markov_tree_step_specs(beam_widths)
    last = specs[-1]
    return last[3] + last[1] * last[2], last[4] + last[2]


def _topk_log_probs(
    logits: torch.Tensor,
    k: int,
    inv_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-k log-probabilities without materializing an FP32 [..., V] tensor.

    Runs `topk` and fused `logsumexp` directly in native dtype (BF16/FP16/FP32)
    with FP32 accumulation inside `logsumexp`, cutting HBM traffic by ~6x on
    large vocabularies while keeping exact non-positive log-probabilities.
    """
    scaled = logits * inv_t.to(logits.dtype) if inv_t is not None else logits
    top_logits, topi = torch.topk(scaled, k, dim=-1)
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True).float()
    topv = (top_logits.float() - lse).clamp_max(0.0)
    return topv, topi


def _score_candidate_edges(
    topv: torch.Tensor,
    n_ch: int,
    cell_base: int,
    calib_slope: torch.Tensor | None,
    calib_intercepts: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if calib_slope is None or calib_intercepts is None:
        return topv.clamp_max(0.0), None, None, None

    # Safe log-odds log(q / (1 - q)) = log_q - log(-expm1(log_q)).
    # Clamping topv <= -1e-6 caps extreme confidence at feat ~ +13.8 where
    # sigmoid is saturated while avoiding fp32 cancellation and extra [..., V]
    # buffer allocations.
    safe_topv = topv.clamp_max(-1.0e-6)
    log_comp = torch.log((-torch.expm1(safe_topv)).clamp_min(1.0e-18))
    feat = (safe_topv - log_comp).clamp(-_MAX_LOG_ODDS, _MAX_LOG_ODDS)

    ranks = torch.arange(
        cell_base, cell_base + n_ch, dtype=torch.int32, device=topv.device
    )
    betas = calib_intercepts[ranks]
    z = calib_slope * feat + betas
    # Clamp sibling edge probabilities to satisfy the simplex sum <= 1 constraint
    # before taking log-probabilities so cumulative tree survival never overestimates.
    raw_pred = torch.sigmoid(z)
    sib_sum = raw_pred.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pred = raw_pred / sib_sum
    log_alpha = torch.where(
        sib_sum > 1.0,
        torch.log(pred.clamp_min(1.0e-38)),
        F.logsigmoid(z),
    ).clamp_max(0.0)
    cells = ranks.expand_as(topv).to(torch.int32)
    return log_alpha, feat, pred, cells


def build_compact_markov_tree(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    markov_embed_fn: Callable[[torch.Tensor], torch.Tensor],
    markov_bias_fn: Callable[[torch.Tensor], torch.Tensor],
    num_drafts: int = 11,
    beam_widths: Sequence[int] = (3, 3, 2, 2),
    *,
    req_idx_mapping: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    calib_slope: torch.Tensor | None = None,
    calib_intercepts: torch.Tensor | None = None,
    sigma0: float = 1.0,
    log_lambda_prune: torch.Tensor | None = None,
    d2t_scatter_index: torch.Tensor | None = None,
    logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> TreeSpecProposal:
    """Fixed-shape, zero-host-sync, graph-capturable Best-First Markov Tree Builder.

    Supports arbitrary DSpark block sizes `K_blk = len(beam_widths) + 1 >= 2`.

    Prefix-closure invariant (exact without float epsilon):
      Every candidate edge contributes a non-positive log-probability
      (`edge_lp <= 0.0`), so `score(child) <= score(parent)` holds in exact
      IEEE-754 arithmetic across all finite magnitudes (including `-1e30` or
      one-hot `0.0`). Because candidates are concatenated strictly in increasing
      depth order (`pool_idx(parent) < pool_idx(child)`), `argsort(-all_scores,
      stable=True)` breaks every tie in favor of the shallower ancestor,
      mathematically guaranteeing a connected ancestor-closed subtree with
      `0 <= parent[u] < u` for all `1 <= u <= num_drafts`.
    """
    if base_logits.ndim != 3:
        raise ValueError(
            "base_logits must be 3D [B, K_blk, V], got shape "
            f"{tuple(base_logits.shape)}"
        )
    B, K_blk, V = base_logits.shape
    widths = tuple(int(w) for w in beam_widths)
    if K_blk < 2 or len(widths) != K_blk - 1:
        raise ValueError(
            f"Expected K_blk = len(beam_widths) + 1 >= 2, got K_blk={K_blk}, "
            f"beam_widths={widths}"
        )
    step_specs = markov_tree_step_specs(widths)
    pool_size, num_cells = markov_tree_pool_and_cells(widths)
    if not (1 <= num_drafts <= pool_size):
        raise ValueError(
            f"num_drafts ({num_drafts}) must be in [1, pool_size={pool_size}]"
        )
    if any(k_ch > V for _, _, k_ch, _, _, _ in step_specs):
        raise ValueError(f"Vocab size {V} smaller than beam child fanout")

    device = base_logits.device
    use_calib = calib_slope is not None and calib_intercepts is not None
    if use_calib:
        assert calib_intercepts is not None
        if calib_intercepts.shape[0] < num_cells:
            raise ValueError(
                f"calib_intercepts has {calib_intercepts.shape[0]} cells, "
                f"need at least {num_cells}"
            )

    inv_t: torch.Tensor | None = None
    if use_calib:
        if temperature is not None and req_idx_mapping is not None:
            safe_idx = req_idx_mapping.clamp_min(0).to(torch.int64)
            t_req = temperature[safe_idx].float()
            t_eff = torch.sqrt(t_req * t_req + (sigma0 * sigma0))
            inv_t = (1.0 / t_eff).view(B, 1, 1)
        else:
            inv_t = torch.full(
                (B, 1, 1), 1.0 / max(sigma0, 1e-3), dtype=torch.float32, device=device
            )

    prune_floor: torch.Tensor | None = None
    if log_lambda_prune is not None:
        prune_floor = log_lambda_prune.to(device=device, dtype=torch.float32).reshape(1)

    pool_toks: list[torch.Tensor] = []
    pool_scores: list[torch.Tensor] = []
    pool_parent_pool_idx: list[torch.Tensor] = []
    pool_feats: list[torch.Tensor] = []
    pool_preds: list[torch.Tensor] = []
    pool_cells: list[torch.Tensor] = []

    # Depth 0: expand directly from the anchor token.
    _, _, c0, pool_off0, cell_base0, b0 = step_specs[0]
    emb0 = markov_embed_fn(anchor_ids)
    logits0 = base_logits[:, 0] + markov_bias_fn(emb0)
    if logit_transform is not None:
        logits0 = logit_transform(logits0)
    topv0, topi0 = _topk_log_probs(
        logits0, c0, inv_t[:, 0, :] if inv_t is not None else None
    )
    edge0, feat0, pred0, cell0 = _score_candidate_edges(
        topv0, c0, cell_base0, calib_slope, calib_intercepts
    )
    edge0 = torch.nan_to_num(edge0, nan=-1.0e30, neginf=-1.0e30, posinf=0.0).clamp_max(
        0.0
    )

    pool_toks.append(topi0)
    pool_scores.append(edge0)
    pool_parent_pool_idx.append(
        torch.full((B, c0), -1, dtype=torch.int64, device=device)
    )
    if use_calib:
        assert feat0 is not None and pred0 is not None and cell0 is not None
        pool_feats.append(feat0)
        pool_preds.append(pred0)
        pool_cells.append(cell0)

    beam_toks = topi0[:, :b0]
    beam_lp = edge0[:, :b0]
    beam_pidx = (
        torch.arange(pool_off0, pool_off0 + b0, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(B, -1)
    )

    # Depths 1 .. K_blk - 1 (appended strictly in increasing depth order).
    for step_idx, n_par, n_ch, pool_off, cell_base, next_beam in step_specs[1:]:
        prev_ids = (
            d2t_scatter_index[beam_toks] if d2t_scatter_index is not None else beam_toks
        )
        emb = markov_embed_fn(prev_ids.reshape(B * n_par))
        bias = markov_bias_fn(emb).view(B, n_par, V)
        logits = base_logits[:, step_idx : step_idx + 1, :] + bias
        if logit_transform is not None:
            logits = logit_transform(logits)
        topv, topi = _topk_log_probs(logits, n_ch, inv_t)
        edge_lp, feat_s, pred_s, cell_s = _score_candidate_edges(
            topv, n_ch, cell_base, calib_slope, calib_intercepts
        )
        edge_lp = torch.nan_to_num(
            edge_lp, nan=-1.0e30, neginf=-1.0e30, posinf=0.0
        ).clamp_max(0.0)

        par_lp = beam_lp.unsqueeze(-1).expand(B, n_par, n_ch)
        cand_lp = torch.minimum(par_lp + edge_lp, par_lp).reshape(B, n_par * n_ch)
        cand_lp = torch.nan_to_num(cand_lp, nan=-1.0e30, neginf=-1.0e30, posinf=0.0)
        if prune_floor is not None:
            cand_lp = torch.where(
                cand_lp < prune_floor, cand_lp - _PRUNE_PENALTY, cand_lp
            )

        cand_tok = topi.reshape(B, n_par * n_ch)
        cand_par = (
            beam_pidx.unsqueeze(-1).expand(B, n_par, n_ch).reshape(B, n_par * n_ch)
        )

        pool_toks.append(cand_tok)
        pool_scores.append(cand_lp)
        pool_parent_pool_idx.append(cand_par)
        if use_calib:
            assert feat_s is not None and pred_s is not None and cell_s is not None
            pool_feats.append(feat_s.reshape(B, n_par * n_ch))
            pool_preds.append(pred_s.reshape(B, n_par * n_ch))
            pool_cells.append(cell_s.reshape(B, n_par * n_ch))

        if next_beam > 0:
            sel_v, sel_i = torch.topk(cand_lp, next_beam, dim=-1)
            beam_toks = torch.gather(cand_tok, 1, sel_i)
            beam_lp = sel_v
            beam_pidx = pool_off + sel_i

    all_toks = torch.cat(pool_toks, dim=1)
    all_scores = torch.cat(pool_scores, dim=1)
    all_par = torch.cat(pool_parent_pool_idx, dim=1)
    p_total = all_toks.shape[1]

    # Stable descending sort preserves shallower pool order on exact ties,
    # guaranteeing 0 <= parent[u] < u unconditionally without fp32 epsilon loss.
    top_pidx = torch.argsort(-all_scores, dim=-1, stable=True)[:, :num_drafts]
    top_scores = torch.gather(all_scores, 1, top_pidx)
    draft_tokens = torch.gather(all_toks, 1, top_pidx)
    if d2t_scatter_index is not None:
        draft_tokens = d2t_scatter_index[draft_tokens]
    raw_parents = torch.gather(all_par, 1, top_pidx)

    pidx_to_vnode = torch.zeros((B, p_total), dtype=torch.int32, device=device)
    vnode_ids = (
        torch.arange(1, num_drafts + 1, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(B, -1)
    )
    pidx_to_vnode.scatter_(1, top_pidx, vnode_ids)

    safe_par = raw_parents.clamp_min(0)
    mapped_par = torch.gather(pidx_to_vnode, 1, safe_par)
    mapped_par = torch.where(raw_parents < 0, torch.zeros_like(mapped_par), mapped_par)

    parents = torch.empty((B, num_drafts + 1), dtype=torch.int32, device=device)
    parents[:, 0] = -1
    parents[:, 1:] = mapped_par
    node_scores = torch.exp(top_scores)

    node_feats = (
        torch.gather(torch.cat(pool_feats, dim=1), 1, top_pidx) if use_calib else None
    )
    node_preds = (
        torch.gather(torch.cat(pool_preds, dim=1), 1, top_pidx) if use_calib else None
    )
    node_cells = (
        torch.gather(torch.cat(pool_cells, dim=1), 1, top_pidx) if use_calib else None
    )
    return TreeSpecProposal(
        draft_tokens=draft_tokens,
        parent_indices=parents,
        node_scores=node_scores,
        node_features=node_feats,
        node_edge_preds=node_preds,
        node_cell_ids=node_cells,
    )
