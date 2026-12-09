# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model- and accelerator-agnostic tree speculative decoding core.

Owns pure tree topology contracts, zero-host-sync tree/chain utilities,
ancestor bitmask generation, and lossless Sample-and-Match tree verification:
  - `TreeSpecConfig`: validated fixed/adaptive tree configuration dataclass.
  - `TreeSpecProposal` / `TreeSpeculator`: protocol seam between tree
    speculators (DSpark, EAGLE, MTP, DFlash) and model runners.
  - `collapse_tree_to_chain`: pure-device extraction of the primary topological
    greedy branch when falling back to linear chain verification (zero host sync).
  - `SpecTreeInputs`: rewrites verify-row positions to tree depths and stages
    batch-ordered `spec_tree_parents` + packed int64 `spec_tree_ancestor_masks`.
  - `TreeRejectionSampler`: lossless Sample-and-Match tree verifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    _iter_request_chunks,
    get_max_chunk_logits,
)

# Bounded by the 64-bit ancestor bitmask (root node 0 + up to 62 draft nodes).
MAX_TREE_DRAFTS = 62


def tree_child_fanouts(beam_widths: Sequence[int]) -> tuple[int, ...]:
    """Derive per-depth child fanouts `(c_0, ..., c_{D-1})` from `beam_widths`."""
    if not beam_widths:
        raise ValueError("beam_widths must contain at least one positive integer")
    widths = [int(w) for w in beam_widths]
    if any(w < 1 for w in widths):
        raise ValueError(f"beam_widths must all be >= 1, got {widths}")
    fanouts: list[int] = []
    for depth, width in enumerate(widths):
        if depth == 0:
            cap = 5
        elif depth == 1:
            cap = 4
        else:
            cap = 3
        fanouts.append(min(width, cap))
    fanouts.append(min(widths[-1], 2))
    return tuple(fanouts)


def tree_cell_count(beam_widths: Sequence[int]) -> int:
    """Total disjoint `(depth, sibling_rank)` cells for `beam_widths`."""
    return sum(tree_child_fanouts(beam_widths))


@dataclass(frozen=True)
class TreeSpecConfig:
    """Validated configuration for fixed-width or adaptive tree speculation."""

    enabled: bool = False
    tree_num_drafts: int = 11
    chain_num_drafts: int = 5
    beam_widths: tuple[int, ...] = (3, 3, 2, 2)
    adaptive_budget: bool = False
    use_online_calibration: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.chain_num_drafts <= self.tree_num_drafts <= MAX_TREE_DRAFTS):
            raise ValueError(
                f"Invalid tree/chain draft counts: chain={self.chain_num_drafts}, "
                f"tree={self.tree_num_drafts} (max {MAX_TREE_DRAFTS})"
            )
        if not self.beam_widths or any(int(w) < 1 for w in self.beam_widths):
            raise ValueError(
                f"beam_widths must be non-empty positive ints, got {self.beam_widths}"
            )

    @property
    def tree_query_len(self) -> int:
        return self.tree_num_drafts + 1

    @property
    def chain_query_len(self) -> int:
        return self.chain_num_drafts + 1

    @property
    def max_depth(self) -> int:
        """Maximum number of draft levels below the root."""
        return len(self.beam_widths) + 1

    @property
    def max_path_len(self) -> int:
        """Maximum accepted path length including the root (1 + max_depth)."""
        return len(self.beam_widths) + 2

    @property
    def num_cells(self) -> int:
        return tree_cell_count(self.beam_widths)


@dataclass
class TreeSpecProposal:
    """Model-agnostic output of a tree speculator (DSpark, EAGLE, MTP, DFlash)."""

    draft_tokens: torch.Tensor  # [B, N_tree] int32/int64
    parent_indices: torch.Tensor  # [B, M_tree] int32 (-1 at root, 0 <= par[u] < u)
    node_scores: torch.Tensor | None = None  # [B, N_tree] fp32 monotonic survival
    node_features: torch.Tensor | None = None  # [B, N_tree] fp32 logit(q_eff)
    node_edge_preds: torch.Tensor | None = None  # [B, N_tree] fp32 edge prob
    node_cell_ids: torch.Tensor | None = None  # [B, N_tree] int32 (depth, rank) cell


@runtime_checkable
class TreeSpeculator(Protocol):
    """Opt-in protocol implemented by speculators supporting tree proposals."""

    tree_spec_config: TreeSpecConfig | None
    tree_parents_out: torch.Tensor | None
    tree_node_scores_out: torch.Tensor | None


@triton.jit
def _collapse_tree_to_chain_kernel(
    draft_tokens_ptr,
    draft_stride,
    parents_ptr,
    parents_stride,
    slots_ptr,
    N_TREE: tl.constexpr,
    K_CHAIN: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Extract highest-scoring topological greedy branch of length K_CHAIN in-place."""
    idx = tl.program_id(0)
    slot = tl.load(slots_ptr + idx).to(tl.int64)
    d_base = draft_tokens_ptr + slot * draft_stride
    p_base = parents_ptr + slot * parents_stride

    cur = tl.full((), 0, tl.int32)
    k_offs = tl.arange(0, K_PAD)
    chain = tl.full((K_PAD,), -1, dtype=tl.int64)

    for step in tl.static_range(K_CHAIN):
        found = tl.full((), -1, tl.int32)
        for j in tl.static_range(1, N_TREE + 1):
            par = tl.load(p_base + j)
            take = (found < 0) & (cur >= 0) & (par == cur)
            found = tl.where(take, j, found)
        tok = tl.where(
            found > 0,
            tl.load(d_base + tl.maximum(found - 1, 0)).to(tl.int64),
            -1,
        )
        chain = tl.where(k_offs == step, tok, chain)
        cur = found

    tl.store(
        d_base + k_offs,
        chain.to(draft_tokens_ptr.dtype.element_ty),
        mask=k_offs < K_CHAIN,
    )


def collapse_tree_to_chain(
    draft_tokens: torch.Tensor,
    parents_by_req: torch.Tensor,
    slots: torch.Tensor | Sequence[int],
    n_tree: int,
    k_chain: int,
) -> None:
    """Collapse tree drafts in `slots` into their primary chain of length `k_chain`.

    Device execution always runs the pure-device Triton kernel for arbitrary
    `k_chain <= MAX_TREE_DRAFTS` without host-device synchronization.
    """
    if k_chain <= 0:
        return
    if isinstance(slots, torch.Tensor):
        num_slots = int(slots.shape[0])
        if num_slots == 0:
            return
        slots_t = slots.to(dtype=torch.int32, device=draft_tokens.device)
    else:
        num_slots = len(slots)
        if num_slots == 0:
            return
        slots_t = torch.tensor(slots, dtype=torch.int32, device=draft_tokens.device)

    if draft_tokens.device.type != "cpu":
        _collapse_tree_to_chain_kernel[(num_slots,)](
            draft_tokens,
            draft_tokens.stride(0),
            parents_by_req,
            parents_by_req.stride(0),
            slots_t,
            N_TREE=n_tree,
            K_CHAIN=k_chain,
            K_PAD=max(1, triton.next_power_of_2(k_chain)),
        )
        return

    # Pure CPU fallback (used only in CPU unit tests, never on GPU).
    slots_i64 = slots_t.to(torch.int64)
    pars = parents_by_req[slots_i64, : n_tree + 1].tolist()
    toks = draft_tokens[slots_i64, :n_tree].tolist()
    out: list[list[int]] = []
    for p_row, t_row in zip(pars, toks, strict=True):
        cur = 0
        chain: list[int] = []
        for _ in range(k_chain):
            nxt = -1
            if cur >= 0:
                for j in range(1, n_tree + 1):
                    if p_row[j] == cur:
                        nxt = j
                        break
            if nxt < 0:
                chain.append(-1)
                cur = -1
            else:
                chain.append(t_row[nxt - 1])
                cur = nxt
        out.append(chain)
    draft_tokens[slots_i64, :k_chain] = torch.tensor(
        out, dtype=draft_tokens.dtype, device=draft_tokens.device
    )


@triton.jit
def _apply_spec_tree_positions_and_masks_kernel(
    positions_ptr,  # [num_tokens] int64 (in-place: overwritten with root_pos + depth)
    out_parents_ptr,  # [num_reqs_padded, M] int32
    out_parents_stride,
    out_masks_ptr,  # [num_reqs_padded, M] int64 (bit v == 1 iff v ancestor of u)
    out_masks_stride,
    parents_by_req_ptr,  # [max_num_reqs, M] int32
    parents_by_req_stride,
    idx_mapping_ptr,  # [num_reqs] int64
    qsl_ptr,  # [num_reqs_padded + 1] int32
    prefill_len_ptr,  # [max_num_reqs] int32
    num_reqs,
    M: tl.constexpr,
    IS_DUMMY: tl.constexpr,
    HAS_PREFILL_LEN: tl.constexpr,
):
    """Rewrite verify-row positions to tree depths and build int64 ancestor bitmasks."""
    b = tl.program_id(0)
    p_out_base = out_parents_ptr + b * out_parents_stride
    m_out_base = out_masks_ptr + b * out_masks_stride

    if IS_DUMMY or b >= num_reqs:
        # Causal chain masks for dummy / padded slots: mask[u] = (1 << (u + 1)) - 1.
        for u in tl.static_range(M):
            tl.store(p_out_base + u, u - 1)
            mask_u = (tl.full((), 1, tl.int64) << (u + 1)) - 1
            tl.store(m_out_base + u, mask_u)
        return

    req_slot = tl.load(idx_mapping_ptr + b).to(tl.int64)
    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    root_pos = tl.load(positions_ptr + bos).to(tl.int64)

    is_prefill = False
    if HAS_PREFILL_LEN:
        p_len = tl.load(prefill_len_ptr + req_slot).to(tl.int64)
        is_prefill = root_pos < p_len

    if is_prefill or qlen > M:
        # Prefill row in mixed batch: emit causal chain masks and keep positions intact.
        for u in tl.static_range(M):
            tl.store(p_out_base + u, u - 1)
            mask_u = (tl.full((), 1, tl.int64) << (u + 1)) - 1
            tl.store(m_out_base + u, mask_u)
        return

    p_in_base = parents_by_req_ptr + req_slot * parents_by_req_stride

    # Root node u = 0: parent = -1, depth = 0, ancestor mask = 1 (bit 0).
    tl.store(p_out_base + 0, -1)
    tl.store(m_out_base + 0, tl.full((), 1, tl.int64))

    for u in tl.static_range(1, M):
        raw_p = tl.load(p_in_base + u).to(tl.int32)
        p = tl.where((raw_p >= 0) & (raw_p < u), raw_p, u - 1)
        tl.store(p_out_base + u, p)
        p_mask = tl.load(m_out_base + p)
        u_mask = p_mask | (tl.full((), 1, tl.int64) << u)
        tl.store(m_out_base + u, u_mask)
        if u < qlen:
            # Depth equals popcount(u_mask) - 1; compute via parent walk in <= M hops.
            cur = p
            depth = 1
            for _hop in range(M):
                if cur > 0:
                    cur = tl.load(p_out_base + cur).to(tl.int32)
                    depth += 1
            tl.store(
                positions_ptr + bos + u,
                (root_pos + depth).to(positions_ptr.dtype.element_ty),
            )


class SpecTreeInputs:
    """Stages batch-ordered tree parents, ancestor bitmasks, and tree positions."""

    def __init__(self, max_num_reqs: int, num_rows: int, device: torch.device):
        assert 1 <= num_rows <= MAX_TREE_DRAFTS + 1
        self.max_num_reqs = max_num_reqs
        self.num_rows = num_rows
        self.device = device
        chain = torch.arange(-1, num_rows - 1, dtype=torch.int32, device=device)
        self.parents_by_req = chain.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.batch_parents = chain.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        shifts = torch.arange(1, num_rows + 1, dtype=torch.int64, device=device)
        chain_masks = (
            torch.ones(num_rows, dtype=torch.int64, device=device) << shifts
        ) - 1
        self.batch_ancestor_masks = (
            chain_masks.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        )
        self.scores_by_req = torch.ones(
            (max_num_reqs, max(1, num_rows - 1)), dtype=torch.float32, device=device
        )

    def apply(
        self,
        input_batch: InputBatch,
        *,
        prefill_len: torch.Tensor | None = None,
        dummy: bool = False,
    ) -> None:
        num_reqs_padded = input_batch.num_reqs_after_padding
        M = self.num_rows
        if self.device.type != "cpu":
            has_plen = prefill_len is not None
            plen_arg = (
                prefill_len if prefill_len is not None else self.parents_by_req[:, 0]
            )
            _apply_spec_tree_positions_and_masks_kernel[(num_reqs_padded,)](
                input_batch.positions,
                self.batch_parents,
                self.batch_parents.stride(0),
                self.batch_ancestor_masks,
                self.batch_ancestor_masks.stride(0),
                self.parents_by_req,
                self.parents_by_req.stride(0),
                input_batch.idx_mapping,
                input_batch.query_start_loc,
                plen_arg,
                input_batch.num_reqs,
                M=M,
                IS_DUMMY=1 if dummy else 0,
                HAS_PREFILL_LEN=1 if has_plen else 0,
            )
            input_batch.spec_tree_parents = self.batch_parents[:num_reqs_padded]
            input_batch.spec_tree_ancestor_masks = self.batch_ancestor_masks[
                :num_reqs_padded
            ]
            return

        chain = torch.arange(-1, M - 1, dtype=torch.int32, device=self.device)
        chain_masks = (
            1 << torch.arange(1, M + 1, dtype=torch.int64, device=self.device)
        ) - 1
        self.batch_parents[:num_reqs_padded] = chain
        self.batch_ancestor_masks[:num_reqs_padded] = chain_masks
        if not dummy:
            qsl = input_batch.query_start_loc
            idx_map = input_batch.idx_mapping
            for b in range(input_batch.num_reqs):
                req_slot = int(idx_map[b].item())
                bos = int(qsl[b].item())
                eos = int(qsl[b + 1].item())
                qlen = eos - bos
                root_pos = int(input_batch.positions[bos].item())
                if prefill_len is not None and root_pos < int(
                    prefill_len[req_slot].item()
                ):
                    continue
                if qlen > M:
                    continue
                raw_par = self.parents_by_req[req_slot, :M]
                row_par = self.batch_parents[b, :M]
                row_mask = self.batch_ancestor_masks[b, :M]
                row_par[0] = -1
                row_mask[0] = 1
                depths = [0] * M
                for u in range(1, M):
                    p = int(raw_par[u].item())
                    p = p if 0 <= p < u else u - 1
                    row_par[u] = p
                    row_mask[u] = int(row_mask[p].item()) | (1 << u)
                    depths[u] = depths[p] + 1
                if qlen > 1:
                    for u in range(1, min(qlen, M)):
                        input_batch.positions[bos + u] = root_pos + depths[u]
        input_batch.spec_tree_parents = self.batch_parents[:num_reqs_padded]
        input_batch.spec_tree_ancestor_masks = self.batch_ancestor_masks[
            :num_reqs_padded
        ]


@triton.jit
def _tree_accept_kernel(
    path_ptr,  # [max_num_reqs, ROWS] int32
    path_stride,
    path_len_ptr,  # [max_num_reqs] int32
    sampled_ptr,  # [num_reqs, ROWS] int64
    sampled_stride,
    target_ptr,  # [num_logits] int64
    input_ids_ptr,  # [num_tokens] int32
    positions_ptr,  # [num_tokens] int64
    logits_indices_ptr,  # [num_logits] int64
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    parents_ptr,  # [num_reqs, ROWS] int32
    parents_stride,
    idx_mapping_ptr,  # [num_reqs] int64
    prefill_len_ptr,  # [max_num_reqs] int32
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + b).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + b + 1).to(tl.int64)
    n = end - start
    r = tl.arange(0, ROWS_P)
    target = tl.load(target_ptr + start).to(tl.int64)
    sampled = tl.where(r == 0, target, tl.full((ROWS_P,), -1, dtype=tl.int64))
    path = r.to(tl.int32)
    cur = 0
    depth = 0
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    root_tok_idx = tl.load(logits_indices_ptr + start).to(tl.int64)
    root_pos = tl.load(positions_ptr + root_tok_idx).to(tl.int64)
    prefill_len = tl.load(prefill_len_ptr + req).to(tl.int64)
    if root_pos >= prefill_len:
        for j in range(1, ROWS):
            if j < n:
                par = tl.load(parents_ptr + b * parents_stride + j).to(tl.int32)
                tok_idx = tl.load(logits_indices_ptr + start + j).to(tl.int64)
                draft = tl.load(input_ids_ptr + tok_idx).to(tl.int64)
                if (par == cur) & (draft == target):
                    cur = j
                    depth += 1
                    target = tl.load(target_ptr + start + j).to(tl.int64)
                    sampled = tl.where(r == depth, target, sampled)
                    path = tl.where(r == depth, j, path)
    tl.store(path_len_ptr + b, depth + 1)
    tl.store(path_ptr + b * path_stride + r, path, mask=r < ROWS)
    tl.store(sampled_ptr + b * sampled_stride + r, sampled, mask=r < ROWS)


class TreeRejectionSampler:
    """Lossless Sample-and-Match tree verifier."""

    enable_adaptive_verification = False

    def __init__(
        self,
        sampler: Sampler,
        max_num_reqs: int,
        num_rows: int,
        device: torch.device,
    ):
        self.sampler = sampler
        self.path = torch.zeros(
            max_num_reqs, num_rows, dtype=torch.int32, device=device
        )
        self.path_len = torch.ones(max_num_reqs, dtype=torch.int32, device=device)

    def _sample_target(
        self, logits: torch.Tensor, input_batch: InputBatch
    ) -> torch.Tensor:
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
        seq_lens_np = input_batch.seq_lens_cpu_upper_bound.numpy()
        max_chunk = get_max_chunk_logits(logits.shape[-1])
        if logits.shape[0] <= max_chunk:
            sampled, _ = self.sampler.sample(
                logits,
                input_batch.expanded_idx_mapping,
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                pos,
                input_ids,
                input_batch.expanded_local_pos,
                seq_lens_np,
            )
            return sampled

        cu_num_logits_np = input_batch.cu_num_logits_np
        chunks = []
        for start, end in _iter_request_chunks(cu_num_logits_np, max_chunk):
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            sampled, _ = self.sampler.sample(
                logits[lo:hi],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                pos[lo:hi],
                input_ids[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                seq_lens_np[start:end],
            )
            chunks.append(sampled)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: object = None,
    ) -> SamplerOutput:
        del draft_logits
        parents = input_batch.spec_tree_parents
        assert parents is not None
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        target = self._sample_target(logits, input_batch)

        num_reqs = input_batch.num_reqs
        rows = self.path.shape[1]
        prefill_len_gpu = self.sampler.req_states.prefill_len.gpu

        if target.device.type != "cpu":
            sampled = target.new_empty(num_reqs, rows)
            _tree_accept_kernel[(num_reqs,)](
                self.path,
                self.path.stride(0),
                self.path_len,
                sampled,
                sampled.stride(0),
                target,
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.cu_num_logits,
                parents,
                parents.stride(0),
                input_batch.idx_mapping,
                prefill_len_gpu,
                ROWS=rows,
                ROWS_P=triton.next_power_of_2(rows),
            )
            input_batch.spec_tree_path = self.path[:num_reqs]
            input_batch.spec_tree_path_len = self.path_len[:num_reqs]
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                self.path_len[:num_reqs].clone(),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                prefill_len_gpu,
            )
        else:
            sampled = target.new_full((num_reqs, rows), -1)
            for b in range(num_reqs):
                start = int(input_batch.cu_num_logits[b].item())
                end = int(input_batch.cu_num_logits[b + 1].item())
                n = end - start
                cur_target = int(target[start].item())
                sampled[b, 0] = cur_target
                self.path[b] = torch.arange(rows, dtype=torch.int32)
                cur = 0
                depth = 0
                req = int(input_batch.idx_mapping[b].item())
                root_tok_idx = int(input_batch.logits_indices[start].item())
                root_pos = int(input_batch.positions[root_tok_idx].item())
                p_len = int(prefill_len_gpu[req].item())
                if root_pos >= p_len:
                    for j in range(1, min(rows, n)):
                        par = int(parents[b, j].item())
                        tok_idx = int(input_batch.logits_indices[start + j].item())
                        draft = int(input_batch.input_ids[tok_idx].item())
                        if par == cur and draft == cur_target:
                            cur = j
                            depth += 1
                            cur_target = int(target[start + j].item())
                            sampled[b, depth] = cur_target
                            self.path[b, depth] = j
                self.path_len[b] = depth + 1
            input_batch.spec_tree_path = self.path[:num_reqs]
            input_batch.spec_tree_path_len = self.path_len[:num_reqs]
            num_sampled = self.path_len[:num_reqs].clone()
            is_chunked = (
                input_batch.seq_lens[:num_reqs]
                < prefill_len_gpu[input_batch.idx_mapping[:num_reqs]]
            )
            num_sampled = torch.where(
                is_chunked, torch.zeros_like(num_sampled), num_sampled
            )
            num_logits_per_req = (
                input_batch.cu_num_logits[1 : num_reqs + 1]
                - input_batch.cu_num_logits[:num_reqs]
            )
            num_rejected = torch.where(
                is_chunked,
                torch.zeros_like(num_sampled),
                num_logits_per_req - num_sampled,
            )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


@triton.jit
def _compact_tree_hidden_and_pos_kernel(
    hidden_ptr,  # [num_tokens, H]
    hidden_stride_t,
    positions_ptr,  # [num_tokens] int64
    qsl_ptr,  # [num_reqs + 1] int32
    path_ptr,  # [num_reqs, max_path] int32
    path_stride_r,
    path_len_ptr,  # [num_reqs] int32
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UPDATE_POS: tl.constexpr,
):
    """Gather accepted tree path hidden rows into contiguous [bos..bos+path_len)
    and align positions[bos + d] = root_pos + d for downstream DSpark/DFlash."""
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if acc_len <= 1 or qlen <= 1:
        return

    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    root_pos = tl.load(positions_ptr + bos).to(tl.int64)

    # Path nodes are strictly increasing (0 == path[0] < path[1] < ... < path[L-1]),
    # so writing d = 1..acc_len-1 from src = bos + path[d] >= bos + d is safe in-place.
    for d in range(1, acc_len):
        node_u = tl.load(path_ptr + b * path_stride_r + d).to(tl.int32)
        if node_u != d:
            src_row = (bos + node_u).to(tl.int64)
            dst_row = (bos + d).to(tl.int64)
            val = tl.load(
                hidden_ptr + src_row * hidden_stride_t + h_offs,
                mask=h_mask,
                other=0.0,
            )
            tl.store(
                hidden_ptr + dst_row * hidden_stride_t + h_offs,
                val,
                mask=h_mask,
            )
        if UPDATE_POS and h_blk == 0:
            tl.store(
                positions_ptr + bos + d,
                (root_pos + d).to(positions_ptr.dtype.element_ty),
            )


def compact_accepted_tree_path_states(
    hidden_states: torch.Tensor,
    aux_hidden_states: list[torch.Tensor] | None,
    input_batch: InputBatch,
) -> None:
    """Compact accepted tree path hidden states and logical positions in-place.

    Because tree path indices strictly satisfy `path[d] >= d` (depth `d` node
    cannot have topological index `< d`), iterating `d = 1..path_len - 1`
    compacts every accepted row into `[bos, bos + path_len)` without aliasing
    and aligns `positions[bos + d] = root_pos + d` for DSpark/DFlash context KV.
    """
    path = input_batch.spec_tree_path
    path_len = input_batch.spec_tree_path_len
    if path is None or path_len is None:
        return
    num_reqs = input_batch.num_reqs
    if num_reqs <= 0:
        return

    tensors: list[torch.Tensor] = [hidden_states]
    if aux_hidden_states:
        tensors.extend(aux_hidden_states)

    if hidden_states.device.type != "cpu":
        block_h = 256
        for idx, t in enumerate(tensors):
            h_dim = t.shape[-1]
            grid = (num_reqs, triton.cdiv(h_dim, block_h))
            _compact_tree_hidden_and_pos_kernel[grid](
                t,
                t.stride(0),
                input_batch.positions,
                input_batch.query_start_loc,
                path,
                path.stride(0),
                path_len,
                H=h_dim,
                BLOCK_H=block_h,
                UPDATE_POS=1 if idx == 0 else 0,
            )
        return

    # Pure CPU fallback for CPU unit tests.
    for b in range(num_reqs):
        acc_len = int(path_len[b].item())
        bos = int(input_batch.query_start_loc[b].item())
        root_pos = int(input_batch.positions[bos].item())
        for d in range(1, acc_len):
            node_u = int(path[b, d].item())
            if node_u != d:
                for t in tensors:
                    t[bos + d].copy_(t[bos + node_u])
            input_batch.positions[bos + d] = root_pos + d
