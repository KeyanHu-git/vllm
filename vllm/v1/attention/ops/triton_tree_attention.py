# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-Plane Split-KV Triton tree attention and deferred path-only KV commit.

Architectural summary:
  - Plane 1 (Committed Paged Prefix): Each tree node attends to all committed
    prefix tokens `[0, prefix_len)` directly from paged `kv_cache` via
    `block_table` without modifying paged KV during tree verification.
  - Plane 2 (Contiguous Tree Scratch Plane): In the exact same online-softmax
    loop, each tree node `u` attends to local tree candidates `v in [0, qlen)`
    from contiguous `(k_tree, v_tree)` masked by the int64 ancestor bitmask
    `(ancestor_masks[b, u] >> v) & 1 != 0`.
  - Deferred Path-Only Commit: After `TreeRejectionSampler` selects the exact
    winning root-to-leaf path `spec_tree_path[b, 0..path_len-1]`,
    `commit_accepted_tree_kv` writes ONLY the winning path's `(K, V)` directly
    into contiguous logical paged slots `[prefix_len, prefix_len + path_len)`
    across arbitrary `block_size` page boundaries. Rejected sibling branches
    never enter paged `kv_cache`.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _triton_dual_plane_tree_attn_kernel(
    q_ptr,  # [num_tokens, num_q_heads, head_dim]
    q_stride_t,
    q_stride_h,
    k_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    kt_stride_t,
    kt_stride_h,
    v_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    vt_stride_t,
    vt_stride_h,
    k_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    v_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    out_ptr,  # [num_tokens, num_q_heads, head_dim]
    out_stride_t,
    out_stride_h,
    block_table_ptr,  # [num_reqs_padded, max_blocks] int32
    bt_stride_r,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    seq_lens_ptr,  # [num_reqs_padded] int32
    ancestor_masks_ptr,  # [num_reqs_padded, MAX_TREE_NODES] int64
    am_stride_r,
    softmax_scale,
    softcap,
    sliding_window,
    NUM_KV_HEADS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    GQA_P: tl.constexpr,
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
    MAX_TREE_NODES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
):
    b = tl.program_id(0)
    h_kv = tl.program_id(1)
    q_blk = tl.program_id(2)

    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    q_start = q_blk * BLOCK_Q
    if qlen <= 0 or q_start >= qlen:
        return

    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prefix_len = tl.maximum(seq_len - qlen, 0)

    # Pack GQA_RATIO query heads per KV head into BLOCK_M so each KV tile is
    # read from HBM once per KV head rather than once per Q head.
    m_offs = tl.arange(0, BLOCK_M)
    q_offs = q_start + (m_offs // GQA_P)
    g_offs = m_offs % GQA_P
    h_q = h_kv * GQA_RATIO + g_offs
    q_mask = (q_offs < qlen) & (g_offs < GQA_RATIO)
    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM

    # Load Q tile [BLOCK_M, HEAD_DIM_P].
    q_ptrs = (
        q_ptr
        + (bos + q_offs[:, None]).to(tl.int64) * q_stride_t
        + h_q[:, None].to(tl.int64) * q_stride_h
        + d_offs[None, :]
    )
    q_tile = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_P], dtype=tl.float32)

    # Compute exact per-node tree depth from ancestor bitmask popcount - 1
    # so sliding-window bounds match each node's logical RoPE position.
    is_tree = qlen <= MAX_TREE_NODES
    anc_masks = tl.load(
        ancestor_masks_ptr + b * am_stride_r + q_offs,
        mask=q_mask & is_tree,
        other=0,
    ).to(tl.int64)

    kv_begin = 0
    node_win_min = tl.zeros([BLOCK_M], dtype=tl.int32)
    if USE_SLIDING_WINDOW:
        # 64-bit SWAR popcount on anc_masks (non-negative bitmask, bits 0..62).
        x = anc_masks
        x = x - ((x >> 1) & 0x5555555555555555)
        x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
        popc = ((x * 0x0101010101010101) >> 56).to(tl.int32)
        node_depth = tl.where(is_tree, tl.maximum(popc - 1, 0), q_offs)
        # sliding_window == window_size - 1 (vLLM Triton convention).
        node_win_min = tl.maximum(prefix_len + node_depth - sliding_window, 0)
        kv_begin = tl.maximum(prefix_len - sliding_window, 0)

    # ------------------------------------------------------------------
    # Plane 1: Committed Paged Prefix [kv_begin, prefix_len)
    # ------------------------------------------------------------------
    kv_offs_base = tl.arange(0, BLOCK_KV)
    for kv_start in range(kv_begin, prefix_len, BLOCK_KV):
        kv_pos = kv_start + kv_offs_base
        kv_valid = kv_pos < prefix_len
        blk_idx = kv_pos // BLOCK_SIZE_KV_PAGE
        blk_off = kv_pos % BLOCK_SIZE_KV_PAGE
        phys_blk = tl.load(
            block_table_ptr + b * bt_stride_r + blk_idx,
            mask=kv_valid,
            other=0,
        ).to(tl.int64)

        k_ptrs = (
            k_cache_ptr
            + phys_blk[:, None] * kc_stride_b
            + blk_off[:, None].to(tl.int64) * kc_stride_s
            + h_kv * kc_stride_h
            + d_offs[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_blk[:, None] * vc_stride_b
            + blk_off[:, None].to(tl.int64) * vc_stride_s
            + h_kv * vc_stride_h
            + d_offs[None, :]
        )
        k_tile = tl.load(k_ptrs, mask=kv_valid[:, None] & d_mask[None, :], other=0.0)
        v_tile = tl.load(v_ptrs, mask=kv_valid[:, None] & d_mask[None, :], other=0.0)

        qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * softmax_scale
        if USE_SOFTCAP:
            qk = softcap * (2.0 * tl.sigmoid(2.0 * (qk / softcap)) - 1.0)
        if USE_SLIDING_WINDOW:
            prefix_allowed = kv_valid[None, :] & (
                kv_pos[None, :] >= node_win_min[:, None]
            )
        else:
            prefix_allowed = kv_valid[None, :]
        qk = tl.where(prefix_allowed, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        has_valid = m_ij > -float("inf")
        p = tl.where(
            has_valid[:, None],
            tl.exp(qk - tl.where(has_valid, m_ij, 0.0)[:, None]),
            0.0,
        )
        alpha = tl.where(
            has_valid,
            tl.exp(tl.where(m_i > -float("inf"), m_i - m_ij, -float("inf"))),
            1.0,
        )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
        m_i = m_ij

    # ------------------------------------------------------------------
    # Plane 2: Contiguous Tree Scratch Plane [0, qlen) with Ancestor Mask
    # ------------------------------------------------------------------

    for v_start in range(0, qlen, BLOCK_KV):
        v_offs = v_start + kv_offs_base
        v_valid = v_offs < qlen
        kt_ptrs = (
            k_tree_ptr
            + (bos + v_offs[:, None]).to(tl.int64) * kt_stride_t
            + h_kv * kt_stride_h
            + d_offs[None, :]
        )
        vt_ptrs = (
            v_tree_ptr
            + (bos + v_offs[:, None]).to(tl.int64) * vt_stride_t
            + h_kv * vt_stride_h
            + d_offs[None, :]
        )
        kt_tile = tl.load(kt_ptrs, mask=v_valid[:, None] & d_mask[None, :], other=0.0)
        vt_tile = tl.load(vt_ptrs, mask=v_valid[:, None] & d_mask[None, :], other=0.0)

        qk = tl.dot(q_tile, tl.trans(kt_tile)).to(tl.float32) * softmax_scale
        if USE_SOFTCAP:
            qk = softcap * (2.0 * tl.sigmoid(2.0 * (qk / softcap)) - 1.0)

        if is_tree:
            bit = tl.full([1, BLOCK_KV], 1, dtype=tl.int64) << tl.minimum(
                v_offs[None, :].to(tl.int64), 62
            )
            allowed = ((anc_masks[:, None] & bit) != 0) & v_valid[None, :]
        else:
            # Prefill fallback inside mixed batches: standard causal mask.
            allowed = (v_offs[None, :] <= q_offs[:, None]) & v_valid[None, :]

        qk = tl.where(allowed, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        has_valid = m_ij > -float("inf")
        p = tl.where(
            has_valid[:, None],
            tl.exp(qk - tl.where(has_valid, m_ij, 0.0)[:, None]),
            0.0,
        )
        alpha = tl.where(
            has_valid,
            tl.exp(tl.where(m_i > -float("inf"), m_i - m_ij, -float("inf"))),
            1.0,
        )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt_tile.dtype), vt_tile).to(tl.float32)
        m_i = m_ij

    out_tile = (acc / tl.maximum(l_i[:, None], 1.0e-12)).to(out_ptr.dtype.element_ty)
    out_ptrs = (
        out_ptr
        + (bos + q_offs[:, None]).to(tl.int64) * out_stride_t
        + h_q[:, None].to(tl.int64) * out_stride_h
        + d_offs[None, :]
    )
    tl.store(out_ptrs, out_tile, mask=q_mask[:, None] & d_mask[None, :])


def triton_dual_plane_tree_attention(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestor_masks: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    softcap: float = 0.0,
    sliding_window: tuple[int, int] = (-1, -1),
) -> None:
    """Launch the Dual-Plane Split-KV tree verification attention kernel.

    Args:
        q: `[num_tokens, num_q_heads, head_dim]` query tensor.
        k_tree: `[num_tokens, num_kv_heads, head_dim]` contiguous scratch keys.
        v_tree: `[num_tokens, num_kv_heads, head_dim]` contiguous scratch values.
        key_cache: `[num_blocks, block_size, num_kv_heads, head_dim]` paged keys.
        value_cache: `[num_blocks, block_size, num_kv_heads, head_dim]` paged values.
        out: `[num_tokens, num_q_heads, head_dim]` output buffer.
        block_table: `[num_reqs_padded, max_blocks]` int32 block table.
        query_start_loc: `[num_reqs_padded + 1]` int32 cumulative query offsets.
        seq_lens: `[num_reqs_padded]` int32 total sequence lengths (`prefix + qlen`).
        ancestor_masks: `[num_reqs_padded, max_tree_nodes]` int64 ancestor bitmasks.
        max_query_len: Maximum query length in this batch.
        softmax_scale: Attention scale factor (`1 / sqrt(head_dim)`).
        softcap: Optional logit softcap (`0.0` disables softcap).
        sliding_window: `(left, right)` sliding window tuple (`-1` disables).

    """
    num_reqs_padded = seq_lens.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k_tree.shape[1]
    head_dim = q.shape[2]
    block_size_kv_page = key_cache.shape[1]
    max_tree_nodes = ancestor_masks.shape[1]

    gqa_ratio = num_q_heads // num_kv_heads
    gqa_p = triton.next_power_of_2(gqa_ratio)
    block_q = 16 if gqa_p <= 4 else max(1, 64 // gqa_p)
    block_m = max(16, block_q * gqa_p)
    block_kv = 64
    head_dim_p = triton.next_power_of_2(head_dim)
    grid = (num_reqs_padded, num_kv_heads, triton.cdiv(max_query_len, block_q))
    win_left = sliding_window[0] if sliding_window is not None else -1

    _triton_dual_plane_tree_attn_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        k_tree,
        k_tree.stride(0),
        k_tree.stride(1),
        v_tree,
        v_tree.stride(0),
        v_tree.stride(1),
        key_cache,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache,
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        out,
        out.stride(0),
        out.stride(1),
        block_table,
        block_table.stride(0),
        query_start_loc,
        seq_lens,
        ancestor_masks,
        ancestor_masks.stride(0),
        softmax_scale,
        float(softcap),
        int(win_left),
        NUM_KV_HEADS=num_kv_heads,
        GQA_RATIO=gqa_ratio,
        GQA_P=gqa_p,
        BLOCK_SIZE_KV_PAGE=block_size_kv_page,
        HEAD_DIM=head_dim,
        HEAD_DIM_P=head_dim_p,
        MAX_TREE_NODES=max_tree_nodes,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        BLOCK_KV=block_kv,
        USE_SOFTCAP=softcap > 0.0,
        USE_SLIDING_WINDOW=win_left > 0,
    )


@triton.jit
def _commit_accepted_tree_kv_kernel(
    k_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    kt_stride_t,
    kt_stride_h,
    v_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    vt_stride_t,
    vt_stride_h,
    k_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    v_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    block_table_ptr,  # [num_reqs_padded, max_blocks] int32
    bt_stride_r,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    seq_lens_ptr,  # [num_reqs_padded] int32
    path_ptr,  # [num_reqs, max_path_len] int32
    path_stride_r,
    path_len_ptr,  # [num_reqs] int32
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
):
    """Commit ONLY the accepted root-to-leaf path from scratch KV into paged cache."""
    b = tl.program_id(0)
    step = tl.program_id(1)
    h_kv = tl.program_id(2)

    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    if step >= acc_len:
        return

    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if qlen <= 0:
        return
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prefix_len = tl.maximum(seq_len - qlen, 0)

    node_u = tl.load(path_ptr + b * path_stride_r + step).to(tl.int32)
    src_tok = (bos + node_u).to(tl.int64)
    dst_pos = prefix_len + step
    blk_idx = dst_pos // BLOCK_SIZE_KV_PAGE
    blk_off = (dst_pos % BLOCK_SIZE_KV_PAGE).to(tl.int64)
    phys_blk = tl.load(block_table_ptr + b * bt_stride_r + blk_idx).to(tl.int64)

    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM

    k_val = tl.load(
        k_tree_ptr + src_tok * kt_stride_t + h_kv * kt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    v_val = tl.load(
        v_tree_ptr + src_tok * vt_stride_t + h_kv * vt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    tl.store(
        k_cache_ptr
        + phys_blk * kc_stride_b
        + blk_off * kc_stride_s
        + h_kv * kc_stride_h
        + d_offs,
        k_val.to(k_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        v_cache_ptr
        + phys_blk * vc_stride_b
        + blk_off * vc_stride_s
        + h_kv * vc_stride_h
        + d_offs,
        v_val.to(v_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )


def commit_accepted_tree_kv(
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted_path: torch.Tensor,
    accepted_path_len: torch.Tensor,
) -> None:
    """Scatter ONLY accepted tree path K/V into contiguous logical paged KV slots."""
    num_reqs = accepted_path.shape[0]
    max_path_len = accepted_path.shape[1]
    num_kv_heads = k_tree.shape[1]
    head_dim = k_tree.shape[2]
    block_size_kv_page = key_cache.shape[1]

    grid = (num_reqs, max_path_len, num_kv_heads)
    _commit_accepted_tree_kv_kernel[grid](
        k_tree,
        k_tree.stride(0),
        k_tree.stride(1),
        v_tree,
        v_tree.stride(0),
        v_tree.stride(1),
        key_cache,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache,
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table,
        block_table.stride(0),
        query_start_loc,
        seq_lens,
        accepted_path,
        accepted_path.stride(0),
        accepted_path_len,
        BLOCK_SIZE_KV_PAGE=block_size_kv_page,
        HEAD_DIM=head_dim,
        HEAD_DIM_P=triton.next_power_of_2(head_dim),
    )
