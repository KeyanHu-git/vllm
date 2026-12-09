# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for zero-sync compact Markov tree speculation and Dual-Plane Split-KV."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.ops.triton_tree_attention import (
    commit_accepted_tree_kv,
    triton_dual_plane_tree_attention,
)
from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
    build_compact_markov_tree,
    markov_tree_pool_and_cells,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import (
    SpecTreeInputs,
    TreeRejectionSampler,
    collapse_tree_to_chain,
    compact_accepted_tree_path_states,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GPU")


def _ancestor_masks_from_parents(parents: list[int]) -> list[int]:
    masks: list[int] = []
    for u, p in enumerate(parents):
        if u == 0:
            masks.append(1)
        else:
            masks.append(masks[p] | (1 << u))
    return masks


def _depths_from_parents(parents: list[int]) -> list[int]:
    depths: list[int] = []
    for u, p in enumerate(parents):
        depths.append(0 if u == 0 else depths[p] + 1)
    return depths


def _dense_tree_attention_ref(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestor_masks: torch.Tensor,
    softmax_scale: float,
    softcap: float = 0.0,
    sliding_window: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    """Exact FP32 dense reference for Dual-Plane Split-KV tree attention."""
    num_q_heads = q.shape[1]
    num_kv_heads = k_tree.shape[1]
    gqa = num_q_heads // num_kv_heads
    block_size = key_cache.shape[1]
    max_tree_nodes = ancestor_masks.shape[1]
    win_left = sliding_window[0] if sliding_window is not None else -1

    out = torch.zeros_like(q, dtype=torch.float32)
    num_reqs = seq_lens.shape[0]
    for b in range(num_reqs):
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        if qlen <= 0:
            continue
        seq_len = int(seq_lens[b].item())
        prefix_len = max(seq_len - qlen, 0)

        # Gather committed paged prefix [prefix_len, num_kv_heads, head_dim].
        if prefix_len > 0:
            pos = torch.arange(prefix_len, device=q.device)
            blk_idx = pos // block_size
            blk_off = pos % block_size
            phys_blk = block_table[b, blk_idx].long()
            k_pre = key_cache[phys_blk, blk_off].float()
            v_pre = value_cache[phys_blk, blk_off].float()
        else:
            k_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)
            v_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)

        k_loc = k_tree[bos:eos].float()
        v_loc = v_tree[bos:eos].float()
        k_all = torch.cat([k_pre, k_loc], dim=0)  # [seq_len, H_kv, D]
        v_all = torch.cat([v_pre, v_loc], dim=0)
        k_all = k_all.repeat_interleave(gqa, dim=1)  # [seq_len, H_q, D]
        v_all = v_all.repeat_interleave(gqa, dim=1)

        q_b = q[bos:eos].float()  # [qlen, H_q, D]
        scores = torch.einsum("qhd,khd->hqk", q_b, k_all) * softmax_scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)

        is_tree = qlen <= max_tree_nodes
        mask = torch.zeros((qlen, seq_len), dtype=torch.bool, device=q.device)
        for u in range(qlen):
            if is_tree:
                am = int(ancestor_masks[b, u].item())
                depth = max(bin(am).count("1") - 1, 0)
            else:
                am = 0
                depth = u
            win_min = max(prefix_len + depth - win_left, 0) if win_left > 0 else 0
            if prefix_len > 0:
                mask[u, win_min:prefix_len] = True
            for v in range(qlen):
                if is_tree:
                    if (am >> v) & 1:
                        mask[u, prefix_len + v] = True
                elif v <= u:
                    mask[u, prefix_len + v] = True

        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[bos:eos] = torch.einsum("hqk,khd->qhd", probs, v_all)
    return out.to(q.dtype)


@requires_cuda
@pytest.mark.parametrize("sliding_window", [(-1, -1), (12, -1)])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_dual_plane_tree_attention_matches_dense_reference(
    sliding_window: tuple[int, int],
    softcap: float,
):
    """Dual-Plane Split-KV kernel matches dense reference on branching + mixed batch."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    max_tree_nodes = 16
    num_blocks = 32

    # 3 requests:
    #   req 0: 12-node branching tree (prefix 27 -> spans 2 pages)
    #   req 1: 16-node wide-beam tree (prefix 5 -> single partial page)
    #   req 2: 24-token mixed prefill (> max_tree_nodes, causal fallback)
    parents_0 = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 9]
    parents_1 = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    q_lens = [len(parents_0), len(parents_1), 24]
    prefix_lens = [27, 5, 19]
    seq_lens = torch.tensor(
        [p + q for p, q in zip(prefix_lens, q_lens, strict=True)],
        dtype=torch.int32,
        device=device,
    )
    qsl = torch.tensor(
        [0, q_lens[0], q_lens[0] + q_lens[1], sum(q_lens)],
        dtype=torch.int32,
        device=device,
    )
    total_tokens = sum(q_lens)

    ancestor_masks = torch.zeros((3, max_tree_nodes), dtype=torch.int64, device=device)
    ancestor_masks[0, : len(parents_0)] = torch.tensor(
        _ancestor_masks_from_parents(parents_0), dtype=torch.int64, device=device
    )
    ancestor_masks[1, : len(parents_1)] = torch.tensor(
        _ancestor_masks_from_parents(parents_1), dtype=torch.int64, device=device
    )

    q = torch.randn((total_tokens, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    v_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache_orig = key_cache.clone()
    value_cache_orig = value_cache.clone()

    # Non-contiguous scrambled block table.
    block_table = torch.tensor(
        [
            [7, 2, 15, 11],
            [3, 9, 1, 0],
            [18, 4, 12, 6],
        ],
        dtype=torch.int32,
        device=device,
    )
    scale = head_dim**-0.5
    out = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=max(q_lens),
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    ref = _dense_tree_attention_ref(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)
    # Plane 1 paged KV cache must remain 100% untouched during verification.
    assert torch.equal(key_cache, key_cache_orig)
    assert torch.equal(value_cache, value_cache_orig)


@requires_cuda
def test_commit_accepted_tree_kv_cross_page_boundary_no_sibling_pollution():
    """Deferred path-only commit scatters winning path across page boundaries only."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_kv_heads = 2
    head_dim = 64
    block_size = 16
    num_blocks = 12

    # req 0: prefix_len = 14, qlen = 12, winning path [0, 2, 5, 9, 11] (len 5)
    #        -> writes logical pos 14, 15 (page p0=5) and 16, 17, 18 (page p1=9).
    # req 1: prefill row with commit_path_len = 0 -> must write NOTHING.
    qsl = torch.tensor([0, 12, 20], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([14 + 12, 8], dtype=torch.int32, device=device)
    block_table = torch.tensor(
        [[5, 9, 2], [4, 7, 1]],
        dtype=torch.int32,
        device=device,
    )
    k_tree = torch.randn((20, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_tree = torch.randn((20, num_kv_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.zeros_like(key_cache)

    accepted_path = torch.tensor(
        [[0, 2, 5, 9, 11, 0], [0, 1, 2, 3, 4, 5]],
        dtype=torch.int32,
        device=device,
    )
    accepted_path_len = torch.tensor([5, 0], dtype=torch.int32, device=device)

    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )

    expected_slots = [(5, 14, 0), (5, 15, 2), (9, 16 - 16, 5), (9, 1, 9), (9, 2, 11)]
    written = {(blk, off) for blk, off, _ in expected_slots}
    for blk, off, node_u in expected_slots:
        assert torch.equal(key_cache[blk, off], k_tree[node_u])
        assert torch.equal(value_cache[blk, off], v_tree[node_u])

    # Every other physical slot (including req 1 pages and rejected siblings) stays 0.
    for blk in range(num_blocks):
        for off in range(block_size):
            if (blk, off) not in written:
                assert torch.count_nonzero(key_cache[blk, off]).item() == 0
                assert torch.count_nonzero(value_cache[blk, off]).item() == 0


@pytest.mark.parametrize(
    ("k_blk", "beam_widths", "num_drafts"),
    [
        (2, (3,), 3),
        (5, (3, 3, 2, 2), 11),
        (7, (3, 3, 2, 2, 2, 2), 15),
    ],
)
@pytest.mark.parametrize("mode", ["normal", "ties", "extreme_underflow", "calibrated"])
def test_build_compact_markov_tree_prefix_closure_invariants(
    k_blk: int,
    beam_widths: tuple[int, ...],
    num_drafts: int,
    mode: str,
):
    """Exact prefix closure 0 <= parent[u] < u holds across K_blk and extreme logits."""
    torch.manual_seed(123)
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    batch = 4
    vocab = 32
    d_model = 8
    embed_w = torch.randn((vocab, d_model), device=device) * 0.1
    bias_w = torch.randn((d_model, vocab), device=device) * 0.1

    def markov_embed(ids: torch.Tensor) -> torch.Tensor:
        return embed_w[ids]

    def markov_bias(emb: torch.Tensor) -> torch.Tensor:
        return emb @ bias_w

    anchor_ids = torch.randint(0, vocab, (batch,), device=device)
    if mode == "ties":
        base_logits = torch.zeros((batch, k_blk, vocab), device=device)
        bias_w.zero_()
    elif mode == "extreme_underflow":
        base_logits = torch.full((batch, k_blk, vocab), -1.0e30, device=device)
        base_logits[:, :, 0] = 0.0
        base_logits[:, :, 1] = -1.0e30
    else:
        base_logits = torch.randn((batch, k_blk, vocab), device=device)

    calib_slope = None
    calib_intercepts = None
    if mode == "calibrated":
        _, num_cells = markov_tree_pool_and_cells(beam_widths)
        calib_slope = torch.tensor(1.2, device=device)
        calib_intercepts = torch.full((num_cells,), 2.0, device=device)

    d2t = torch.arange(vocab, device=device) + 100
    proposal = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[(ids - 100).clamp(0, vocab - 1)],
        markov_bias,
        num_drafts=num_drafts,
        beam_widths=beam_widths,
        calib_slope=calib_slope,
        calib_intercepts=calib_intercepts,
        d2t_scatter_index=d2t,
    )

    assert proposal.draft_tokens.shape == (batch, num_drafts)
    assert proposal.parent_indices.shape == (batch, num_drafts + 1)
    assert proposal.node_scores is not None
    assert proposal.node_scores.shape == (batch, num_drafts)
    assert torch.all((proposal.draft_tokens >= 100) & (proposal.draft_tokens < 132))
    assert torch.all(proposal.node_scores >= 0.0)
    assert torch.all(proposal.node_scores <= 1.0001)

    parents_cpu = proposal.parent_indices.cpu().tolist()
    for row in parents_cpu:
        assert row[0] == -1
        for u in range(1, num_drafts + 1):
            assert 0 <= row[u] < u, f"Broken topological closure at u={u}: {row}"


@pytest.mark.parametrize("k_chain", [4, 16, 48])
def test_collapse_tree_to_chain_pure_device_unbounded_depth(k_chain: int):
    """collapse_tree_to_chain runs purely on device without a k_chain <= 32 cap."""
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    # Build a tree of size k_chain + 1 where node 1 is the primary child of root
    # (0 -> 1 -> 3 -> 4 -> ... -> k_chain + 1) and node 2 is a side sibling of 1.
    n_tree = k_chain + 1
    parents = [-1, 0, 0, 1] + [u - 1 for u in range(4, n_tree + 1)]
    tokens = torch.arange(100, 100 + n_tree, dtype=torch.int64, device=device)
    draft_buf = tokens.unsqueeze(0).clone()
    parents_t = torch.tensor([parents], dtype=torch.int32, device=device)
    slots = torch.tensor([0], dtype=torch.int32, device=device)

    collapse_tree_to_chain(
        draft_buf,
        parents_t,
        slots,
        n_tree=n_tree,
        k_chain=k_chain,
    )
    # Primary chain follows node 1 (tok 100), skips side sibling 2 (tok 101),
    # then follows nodes 3..n_tree (toks 102..100+n_tree-1).
    expected = [100] + list(range(102, 102 + k_chain - 1))
    assert draft_buf[0, :k_chain].cpu().tolist() == expected


@requires_cuda
def test_spec_tree_inputs_masks_positions_and_prefill_protection():
    """SpecTreeInputs rewrites tree decode positions and protects prefill rows."""
    device = torch.device("cuda")
    m_rows = 8
    sti = SpecTreeInputs(max_num_reqs=4, num_rows=m_rows, device=device)
    # Slot 0: branching tree; slot 1: stale branching tree reused by short prefill!
    tree_par = torch.tensor([-1, 0, 0, 1, 2, 2, 3, 5], dtype=torch.int32, device=device)
    sti.parents_by_req[0] = tree_par
    sti.parents_by_req[1] = tree_par

    # Batch:
    #   b=0 -> slot 0, decode (root_pos=20 >= prefill_len=10, qlen=8)
    #   b=1 -> slot 1, short prefill (root_pos=0 < prefill_len=5, qlen=5 <= M)
    positions = torch.tensor(
        [20, 21, 22, 23, 24, 25, 26, 27, 0, 1, 2, 3, 4],
        dtype=torch.int64,
        device=device,
    )
    qsl = torch.tensor([0, 8, 13], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    prefill_len = torch.tensor([10, 5, 0, 0], dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        positions=positions,
        query_start_loc=qsl,
        idx_mapping=idx_mapping,
        spec_tree_parents=None,
        spec_tree_ancestor_masks=None,
    )

    sti.apply(batch, prefill_len=prefill_len, dummy=False)
    exp_depths = _depths_from_parents(tree_par.cpu().tolist())
    assert positions[:8].cpu().tolist() == [20 + d for d in exp_depths]
    assert batch.spec_tree_ancestor_masks[0].cpu().tolist() == (
        _ancestor_masks_from_parents(tree_par.cpu().tolist())
    )
    # Short prefill row must keep linear positions 0..4 and causal chain mask.
    assert positions[8:13].cpu().tolist() == [0, 1, 2, 3, 4]
    assert batch.spec_tree_ancestor_masks[1].cpu().tolist() == [
        (1 << (u + 1)) - 1 for u in range(m_rows)
    ]


@requires_cuda
def test_tree_rejection_sampler_and_path_compaction():
    """TreeRejectionSampler accepts non-contiguous branch and compacts states."""
    device = torch.device("cuda")
    m_rows = 6
    # Tree: 0 -> {1, 2}; 2 -> {3, 4}; 4 -> {5}
    parents = torch.tensor([[-1, 0, 0, 2, 2, 4]], dtype=torch.int32, device=device)
    # Draft tokens at nodes 0..5 (node 0 is anchor=99; winning path 0->2->4->5).
    input_ids = torch.tensor([99, 10, 20, 30, 40, 50], dtype=torch.int32, device=device)
    # Target samples: at 0->20 (matches node 2), at 2->40 (matches node 4),
    # at 4->50 (matches node 5), at 5->77 (bonus token).
    target_choices = [20, 99, 40, 99, 50, 77]
    vocab = 100
    logits = torch.full((m_rows, vocab), -10.0, dtype=torch.float32, device=device)
    for row, tok in enumerate(target_choices):
        logits[row, tok] = 10.0

    class DummySampler:
        compute_nans = False
        req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([5], dtype=torch.int32, device=device)
            )
        )

        def sample(self, lg, *args, **kwargs):
            return lg.argmax(dim=-1).to(torch.int64), None

    verifier = TreeRejectionSampler(
        sampler=DummySampler(),
        max_num_reqs=2,
        num_rows=m_rows,
        device=device,
    )
    positions = torch.tensor([5, 6, 6, 7, 7, 8], dtype=torch.int64, device=device)
    batch = SimpleNamespace(
        num_reqs=1,
        input_ids=input_ids,
        positions=positions,
        logits_indices=torch.arange(m_rows, dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        cu_num_logits_np=None,
        query_start_loc=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([5 + m_rows], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([5 + m_rows], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int64, device=device),
        idx_mapping_np=[0],
        expanded_idx_mapping=torch.zeros(m_rows, dtype=torch.int64, device=device),
        expanded_local_pos=torch.arange(m_rows, dtype=torch.int32, device=device),
        spec_tree_parents=parents,
        spec_tree_path=None,
        spec_tree_path_len=None,
    )

    out = verifier(logits, batch)
    assert out.num_sampled.cpu().tolist() == [4]
    assert out.num_rejected.cpu().tolist() == [2]
    assert out.sampled_token_ids[0, :4].cpu().tolist() == [20, 40, 50, 77]
    assert batch.spec_tree_path[0, :4].cpu().tolist() == [0, 2, 4, 5]
    assert batch.spec_tree_path_len.cpu().tolist() == [4]

    # Verify in-place hidden/aux/position compaction along path [0, 2, 4, 5].
    hidden = torch.arange(m_rows * 16, dtype=torch.float32, device=device).view(
        m_rows, 16
    )
    aux = [hidden.clone() * 2.0]
    expected_hidden = hidden[[0, 2, 4, 5]].clone()
    expected_aux = aux[0][[0, 2, 4, 5]].clone()
    compact_accepted_tree_path_states(hidden, aux, batch)
    assert torch.equal(hidden[:4], expected_hidden)
    assert torch.equal(aux[0][:4], expected_aux)
    assert batch.positions[:4].cpu().tolist() == [5, 6, 7, 8]


def test_dspark_tree_fail_closed_validation():
    """PR-2 fails closed when tree mode is combined with adaptive verification."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    spec_cfg = SimpleNamespace(
        num_speculative_tokens=11,
        dspark_draft_topk=None,
        quantization=None,
        draft_lm_head_quantization=None,
        dspark_tree_num_drafts=11,
        dspark_tree_beam_widths=(3, 3, 2, 2, 2, 2),
        enable_adaptive_verification=True,
        target_model_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        draft_model_config=SimpleNamespace(
            architectures=["Qwen3DSparkModel"],
            hf_config=SimpleNamespace(block_size=7, vocab_size=151936),
        ),
    )
    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        DSparkSpeculatorConfig.apply_options(spec_cfg)
