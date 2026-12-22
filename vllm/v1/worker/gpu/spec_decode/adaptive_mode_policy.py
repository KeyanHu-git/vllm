# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU mode scoring, chain probe planning, and async confidence ring."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import NotRequired, TypedDict

import numpy as np
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.spec_decode.verification_plan import ProposalMode

_RATE_EPS = 1e-6


class AVProbeBatch(TypedDict):
    """Typed startup profiling batch emitted by AdaptiveVerificationManager."""

    num_tokens: int
    num_reqs: int
    context_len: int
    allow_skip_drafts: NotRequired[bool]
    probe_tree_verify: NotRequired[bool]
    probe_proposal_mode: NotRequired[ProposalMode]


def fill_undrafted(
    confidences: np.ndarray, num_drafted: np.ndarray, estimates: np.ndarray
) -> np.ndarray:
    """`confidences` with each row's positions at or past its draft count replaced
    by `estimates`."""
    undrafted = np.arange(confidences.shape[1]) >= num_drafted[:, None]
    return np.where(undrafted, estimates, confidences)


def sanitize_probabilities(arr: np.ndarray) -> np.ndarray:
    """Replace non-finite entries and clamp probabilities into `[0, 1]`."""
    clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(clean, 0.0, 1.0, out=clean)
    return clean


def fill_unobserved_survival(
    survival: np.ndarray,
    obs_mask: np.ndarray | None,
    ema: np.ndarray | None,
    cold_prior: np.ndarray,
    *,
    valid_cols: np.ndarray | None = None,
    monotone: bool = False,
) -> tuple[np.ndarray, int]:
    """Replace unobserved rows using observed column means, mode EMA, or prior.

    Keeps stale pre-prefill or unlanded ring entries from distorting total draft
    budgets or mode forecasts without mutating observation masks or estimator
    statistics.
    """
    num_rows, width = survival.shape
    if num_rows <= 0 or width <= 0:
        return survival, 0
    if obs_mask is None:
        return survival, num_rows
    num_obs = int(np.count_nonzero(obs_mask))
    if num_obs >= num_rows:
        return survival, num_obs
    filled = survival.copy()
    prior_fb = (
        np.minimum.accumulate(ema[:width]) if ema is not None else cold_prior[:width]
    )
    if num_obs > 0:
        if valid_cols is not None:
            obs_valid = obs_mask[:, None] & valid_cols
            col_counts = obs_valid.sum(axis=0)
            fallback = np.where(
                col_counts > 0,
                np.where(obs_valid, filled, 0.0).sum(axis=0)
                / np.maximum(col_counts, 1),
                prior_fb,
            )
        else:
            fallback = filled[obs_mask].mean(axis=0)
        if monotone:
            fallback = np.minimum.accumulate(fallback)
    else:
        fallback = prior_fb
    filled[~obs_mask] = fallback
    return filled, num_obs


def score_budget_curve(
    survival: np.ndarray,
    num_sampling_reqs: int,
    max_budget: int,
    verify_ms: np.ndarray,
    draft_ms: float,
    commit_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    compute_rate_ub: bool = False,
) -> tuple[float, float, float]:
    """Return `(best_y, best_w, max_rate_ub)` over budgets `g = 1..max_budget`."""
    scores = (
        survival[0, :max_budget]
        if survival.shape[0] == 1
        else np.sort(survival.ravel())[::-1][:max_budget]
    )
    expected = float(num_sampling_reqs) + np.cumsum(scores, dtype=np.float64)
    commit_ms: np.ndarray | float = (
        commit_fn(expected) if commit_fn is not None else 0.0
    )
    costs = np.maximum(verify_ms[1:] + commit_ms + draft_ms, _RATE_EPS)
    best_idx = int(np.argmax(expected / costs))
    rate_ub = 0.0
    if compute_rate_ub and len(costs) > 0:
        g_vals = np.arange(1, len(costs) + 1, dtype=np.float64)
        rate_ub = float(np.max((float(num_sampling_reqs) + g_vals) / costs))
    return float(expected[best_idx]), float(costs[best_idx]), rate_ub


def max_probe_query_len(
    num_reqs: int,
    ctx_len: int,
    *,
    cap_to_decode: bool,
    width: int,
    max_num_tokens: int,
    eff_max_model_len: int | None,
    caps: Sequence[tuple[int, int, int]],
) -> int:
    """Maximum per-request query length feasible under model and KV page caps."""
    if num_reqs <= 0:
        return 0
    q = width if cap_to_decode else max_num_tokens
    if eff_max_model_len is not None and eff_max_model_len > 0:
        q = min(q, eff_max_model_len - ctx_len)
    if caps:
        for grp_blocks, grp_page_sz, grp_win in caps:
            blocks_per_req = grp_blocks // num_reqs
            if blocks_per_req < 1:
                return 0
            eff_len = min(ctx_len, grp_win) if grp_win > 0 else ctx_len
            q = min(q, blocks_per_req * grp_page_sz - eff_len)
    return max(0, q)


def max_probe_ctx_for_query(
    num_reqs: int,
    q_req: int,
    max_ctx: int,
    *,
    eff_max_model_len: int | None,
    caps: Sequence[tuple[int, int, int]],
) -> int:
    """Maximum context length feasible for `num_reqs` with query width `q_req`."""
    if num_reqs <= 0 or q_req <= 0:
        return 0
    lim = max_ctx
    if eff_max_model_len is not None and eff_max_model_len > 0:
        lim = min(lim, eff_max_model_len - q_req)
    for grp_blocks, grp_page_sz, grp_win in caps:
        blocks_per_req = grp_blocks // num_reqs
        if blocks_per_req < 1:
            return 0
        cap_tokens = blocks_per_req * grp_page_sz
        if cap_tokens < q_req:
            return 0
        if grp_win <= 0 or cap_tokens - q_req < grp_win:
            lim = min(lim, cap_tokens - q_req)
    return max(0, lim)


def resolve_long_profile_context(
    *,
    width: int,
    base_l1: int,
    anchor_l0: int,
    max_num_reqs: int,
    max_num_tokens: int,
    eff_max_model_len: int | None,
    caps: Sequence[tuple[int, int, int]],
    max_swa_window: int,
    has_full_attn: bool,
    require_full_width: bool,
) -> tuple[int, int, int] | None:
    """Resolve feasible `(l1, l_mid, l1_serial)` long-context profiling anchors."""

    def _feasible_reqs(ctx_len: int) -> int:
        if require_full_width:
            cap = max_num_reqs
            for grp_blocks, grp_page_sz, grp_win in caps:
                eff_len = min(ctx_len, grp_win) if grp_win > 0 else ctx_len
                blocks_per_req = max(1, cdiv(eff_len + width, grp_page_sz))
                cap = min(cap, grp_blocks // blocks_per_req)
            return cap
        if (
            max_probe_query_len(
                1,
                ctx_len,
                cap_to_decode=True,
                width=width,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
            )
            < 2
        ):
            return 0
        if (
            max_num_reqs >= 2
            and max_probe_query_len(
                2,
                ctx_len,
                cap_to_decode=True,
                width=width,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
            )
            >= 2
        ):
            return 2
        return 1

    eff_l1 = base_l1
    if eff_max_model_len is not None:
        eff_l1 = max(0, min(eff_l1, eff_max_model_len - width - 1))
    if eff_l1 <= anchor_l0:
        return None
    max_reqs = _feasible_reqs(eff_l1)
    if max_reqs < 1 and caps:
        full_caps = [(gb, ps) for gb, ps, gw in caps if gw == 0] or [
            (gb, ps) for gb, ps, _ in caps
        ]
        stepped = (
            min(gb * ps for gb, ps in full_caps)
            - (width if require_full_width else 2)
            - 1
        )
        if eff_max_model_len is not None:
            stepped = min(stepped, eff_max_model_len - width - 1)
        if stepped >= max(4 * anchor_l0, 512):
            eff_l1 = stepped
            max_reqs = _feasible_reqs(eff_l1)
    if max_reqs < 1:
        return None
    min_post_span = max(256, (max_swa_window - anchor_l0) // 2)
    if has_full_attn and max_swa_window > anchor_l0 and eff_l1 < 2 * max_swa_window:
        stretched = 2 * max_swa_window
        if eff_max_model_len is not None:
            stretched = min(stretched, eff_max_model_len - width - 1)
        if (
            stretched > eff_l1
            and stretched - max_swa_window >= min_post_span
            and _feasible_reqs(stretched) >= 2
        ):
            eff_l1 = stretched
    eff_l_mid = (
        max_swa_window
        if (
            has_full_attn
            and max_swa_window > anchor_l0
            and eff_l1 - max_swa_window >= min_post_span
            and _feasible_reqs(max_swa_window) >= 1
        )
        else anchor_l0
    )
    eff_l1_serial = eff_l1
    cand_serial = min(4 * eff_l1, 32768)
    if eff_max_model_len is not None:
        cand_serial = min(cand_serial, eff_max_model_len - width - 1)
    if cand_serial > eff_l1 and _feasible_reqs(cand_serial) >= 1:
        eff_l1_serial = cand_serial
    return eff_l1, eff_l_mid, eff_l1_serial


def select_l1_probe_buckets(
    l1_graphs: Sequence[tuple[int, list[tuple[int, int, int]]]],
    decode_width: int,
) -> set[int]:
    """Select bounded representative FULL capture buckets for L1 context probes."""
    small_limit = max(4, decode_width)
    first_ge_d = next((c for c, _ in l1_graphs if c >= decode_width), 0)
    selected_caps = {
        c
        for c, _ in l1_graphs
        if len(l1_graphs) <= 8
        or c <= 4
        or c == first_ge_d
        or (c <= small_limit and (c & (c - 1)) == 0)
    }
    rem_caps = [c for c, _ in l1_graphs if c not in selected_caps]
    if rem_caps:
        idxs = sorted(
            {
                0,
                len(rem_caps) // 3,
                (2 * len(rem_caps)) // 3,
                len(rem_caps) - 1,
            }
        )
        selected_caps.update(rem_caps[i] for i in idxs)
    return selected_caps


def emit_chain_l0_probes(
    *,
    max_num_reqs: int,
    max_num_tokens: int,
    chain_width: int,
    l0: int,
    cg_limit: int,
    capture_sizes: Sequence[int],
    replays: int,
    max_query_len_fn: Callable[[int, int], int],
    emit_once: Callable[..., Iterator[AVProbeBatch]],
) -> Iterator[AVProbeBatch]:
    """Emit factorized L0 ordinary-chain verify + chain draft probes.

    Covers:
    1. Every reachable FULL capture bucket's legal `(B_lo, B_hi, widest)`
       endpoints plus one within-bucket `(lo, hi)` pair at the widest row so
       each bucket identifies `(a_C(B), d_C)` without unmeasured gaps.
    2. Power-of-2 request counts (`1, 2, 4, ..., max_num_reqs`) for clean 1D
       CHAIN draft curve support and cross-boundary `(cg_limit, cg_limit+1, ...)`
       continuity.
    3. Reachable non-FULL (eager/piecewise) decode tail anchors (`cg_limit+1`,
       `cg_limit + cg_limit // 2`, geometric doubling up to
       `min(max_num_tokens, max_num_reqs * chain_width)`) at legal `[B_lo, B_hi]`
       plus cross-boundary large-`B` pairs so the 2D eager chain grid is
       directly identified across `B` and `T`.
    """
    sorted_caps = sorted(int(c) for c in capture_sizes) if capture_sizes else []
    max_chain_decode_tokens = min(max_num_tokens, max_num_reqs * max(1, chain_width))
    emitted_pairs: set[tuple[int, int]] = set()

    def _emit_chain(t_val: int, b_val: int) -> Iterator[AVProbeBatch]:
        if (b_val, t_val) in emitted_pairs or b_val < 1 or t_val < b_val:
            return
        emitted_pairs.add((b_val, t_val))
        yield from emit_once(
            t_val,
            b_val,
            l0,
            replays,
            probe_tree_verify=False,
            probe_proposal_mode=ProposalMode.CHAIN,
        )

    # 1. Legal FULL capture bucket endpoints + widest within-bucket pair.
    if sorted_caps and chain_width >= 2:
        prev = 0
        for cap in sorted_caps:
            if prev >= max_num_tokens or (cg_limit > 0 and cap > cg_limit):
                break
            b_start = max(1, cdiv(prev + 1, chain_width))
            b_end = min(cap, max_num_reqs)
            rows: list[tuple[int, int, int]] = []
            for b in range(b_start, b_end + 1):
                q_lim = min(chain_width, max_query_len_fn(b, l0))
                if q_lim < 1:
                    break
                lo = max(b, prev + 1)
                hi = min(cap, b * q_lim, max_num_tokens)
                if lo <= hi:
                    rows.append((b, lo, hi))
            if rows:
                widest = max(rows, key=lambda r: r[2] - r[1])
                picked = {rows[0], rows[-1], widest}
                for b, lo, hi in sorted(picked):
                    yield from _emit_chain(hi, b)
                    if lo < hi and b == widest[0]:
                        yield from _emit_chain(lo, b)
            prev = cap

    # 2. Power-of-2 request grid for 1D CHAIN draft curve + max-width anchors.
    chain_bs: set[int] = {1, max_num_reqs}
    b_pow = 2
    while b_pow < max_num_reqs:
        chain_bs.add(b_pow)
        b_pow *= 2
    cross_bs: list[int] = []
    for b in sorted(chain_bs):
        q_lim = min(chain_width, max_query_len_fn(b, l0))
        if q_lim < 2:
            continue
        t_full = min(b * q_lim, max_num_tokens)
        if cg_limit > 0 and b < cg_limit < t_full:
            yield from _emit_chain(cg_limit, b)
            yield from _emit_chain(t_full, b)
            cross_bs.append(b)
        else:
            yield from _emit_chain(t_full, b)

    # 3. Non-FULL (eager) decode tail anchors across legal [B_lo, B_hi] and
    #    cross-boundary large-B rows.
    if cg_limit > 0 and cg_limit < max_chain_decode_tokens and chain_width >= 2:
        tail_ts: set[int] = set()
        t_first = cg_limit + 1
        if t_first <= max_chain_decode_tokens:
            tail_ts.add(t_first)
        t_half = min(cg_limit + cg_limit // 2, max_chain_decode_tokens)
        if t_half > cg_limit:
            tail_ts.add(t_half)
        size = cg_limit
        while size < max_chain_decode_tokens:
            nxt = min(size * 2, max_chain_decode_tokens)
            if (
                nxt < max_chain_decode_tokens
                and max_chain_decode_tokens - nxt < size // 2
            ):
                nxt = max_chain_decode_tokens
            size = nxt
            if size > cg_limit:
                tail_ts.add(size)
        near_ts = sorted(t for t in (t_first, t_half) if t in tail_ts)
        for t_val in sorted(tail_ts):
            b_hi = min(t_val, max_num_reqs)
            while b_hi >= 1 and t_val > b_hi * min(
                chain_width, max_query_len_fn(b_hi, l0)
            ):
                b_hi -= 1
            if b_hi < 1:
                continue
            b_lo = min(b_hi, max(1, cdiv(t_val, chain_width)))
            cand_bs = {b_lo, b_hi}
            if t_val in near_ts:
                for b in cross_bs:
                    if b <= b_hi and t_val <= b * min(
                        chain_width, max_query_len_fn(b, l0)
                    ):
                        cand_bs.add(b)
            for b in sorted(cand_bs):
                yield from _emit_chain(t_val, b)


def emit_chain_l1_probes(
    *,
    max_num_reqs: int,
    max_num_tokens: int,
    chain_width: int,
    l0: int,
    l_mid: int,
    l1: int,
    l1_serial: int,
    capture_sizes: Sequence[int],
    replays: int,
    max_query_len_fn: Callable[[int, int], int],
    emit_once: Callable[..., Iterator[AVProbeBatch]],
    cg_limit: int = 0,
    max_ctx_len_fn: Callable[[int, int], int] | None = None,
) -> Iterator[AVProbeBatch]:
    """Emit bounded per-cap FULL + matched non-FULL (eager) CHAIN L1 probes."""
    if not capture_sizes or chain_width < 2 or l1 <= l0:
        return
    sorted_caps = sorted(int(c) for c in capture_sizes)

    def _cap_rows(ctx_len: int) -> list[tuple[int, list[tuple[int, int]]]]:
        out: list[tuple[int, list[tuple[int, int]]]] = []
        prev = 0
        for cap in sorted_caps:
            rows: list[tuple[int, int]] = []
            for b in range(1, max_num_reqs + 1):
                q_lim = min(chain_width, max_query_len_fn(b, ctx_len))
                if q_lim < 2:
                    break
                lo = max(prev + 1, b + 1)
                hi = min(cap, max_num_tokens, b * q_lim)
                if lo <= hi:
                    rows.append((b, hi))
            if rows:
                out.append((cap, rows))
            prev = cap
        return out

    l1_caps = _cap_rows(l1)
    if l1_caps:
        l1_serial_b1: dict[int, int] = {}
        if l1_serial > l1:
            for cap, rows in _cap_rows(l1_serial):
                if rows[0][0] == 1:
                    l1_serial_b1[cap] = rows[0][1]

        paired = [cap for cap, rows in l1_caps if len(rows) >= 2]
        selected: set[int] = set()
        if paired:
            selected.add(paired[0])
            selected.add(paired[-1])
        b1_caps = [cap for cap, rows in l1_caps if rows[0][0] == 1]
        if b1_caps:
            selected.add(b1_caps[-1])
        selected.add(l1_caps[-1][0])

        emitted: set[tuple[int, int]] = set()
        for cap, rows in l1_caps:
            if cap not in selected:
                continue
            for b, hi in (rows[0], rows[-1]):
                if (b, hi) in emitted:
                    continue
                emitted.add((b, hi))
                ctx_hi = (
                    l1_serial
                    if (b == 1 and cap in l1_serial_b1 and l1_serial_b1[cap] == hi)
                    else l1
                )
                yield from emit_once(
                    hi,
                    b,
                    l0,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )
                if l_mid > l0:
                    yield from emit_once(
                        hi,
                        b,
                        l_mid,
                        replays,
                        probe_tree_verify=False,
                        probe_proposal_mode=ProposalMode.CHAIN,
                    )
                yield from emit_once(
                    hi,
                    b,
                    ctx_hi,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )

    # Matched non-FULL (eager) long-context pairs at the first reachable
    # beyond-graph decode anchor `(B_lo, cg_limit + 1)` and `(B_hi, cg_limit + 1)`.
    eff_cg_limit = cg_limit if cg_limit > 0 else sorted_caps[-1]
    max_chain_decode_tokens = min(max_num_tokens, max_num_reqs * chain_width)
    t_eager = eff_cg_limit + 1
    if eff_cg_limit > 0 and t_eager <= max_chain_decode_tokens:
        b_hi = min(t_eager, max_num_reqs)
        while b_hi >= 1 and t_eager > b_hi * min(
            chain_width, max_query_len_fn(b_hi, l0)
        ):
            b_hi -= 1
        if b_hi >= 1:
            b_lo = min(b_hi, max(1, cdiv(t_eager, chain_width)))
            for b in sorted({b_lo, b_hi}):
                q_req = cdiv(t_eager, b)
                if max_ctx_len_fn is not None:
                    ctx_hi = min(l1, int(max_ctx_len_fn(b, q_req)))
                elif max_query_len_fn(b, l1) >= q_req:
                    ctx_hi = l1
                else:
                    ctx_hi = l0
                if ctx_hi <= l0:
                    continue
                yield from emit_once(
                    t_eager,
                    b,
                    l0,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )
                if l_mid > l0 and l_mid < ctx_hi:
                    yield from emit_once(
                        t_eager,
                        b,
                        l_mid,
                        replays,
                        probe_tree_verify=False,
                        probe_proposal_mode=ProposalMode.CHAIN,
                    )
                yield from emit_once(
                    t_eager,
                    b,
                    ctx_hi,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )


class AsyncChainConfidenceRing:
    """Non-blocking D2H ring buffer for dual-mode CHAIN survival snapshots."""

    def __init__(
        self,
        max_num_reqs: int,
        width: int,
        num_slots: int,
        device: torch.device,
        cold_prior: np.ndarray | None,
    ) -> None:
        self.width = width
        self.cold_prior = cold_prior
        self.stale_confidences = [
            CpuGpuBuffer(max_num_reqs, width, dtype=torch.float32, device=device)
            for _ in range(num_slots)
        ]
        self.copy_events = [
            torch.Event(blocking=True, device=device) for _ in range(num_slots)
        ]
        self.pending_resets: list[list[int]] = [[] for _ in range(num_slots)]
        self.stale_synced = [True] * num_slots
        self.stale_write_seq = [0] * num_slots
        self.stale_seq_counter = 0
        self.gpu_observed = np.zeros(max_num_reqs, dtype=np.bool_)
        self.stale_observed = [
            np.zeros(max_num_reqs, dtype=np.bool_) for _ in range(num_slots)
        ]
        self.stale_idx = 0
        self.last_completed_seq = 0
        self.last_completed_conf: np.ndarray | None = None
        self.last_completed_obs: np.ndarray | None = None
        cold = cold_prior if cold_prior is not None else 1.0
        for slot in self.stale_confidences:
            slot.np[:] = cold

    def _finalize_slot(self, slot_idx: int) -> None:
        resets = self.pending_resets[slot_idx]
        if resets:
            cold = self.cold_prior if self.cold_prior is not None else 1.0
            self.stale_confidences[slot_idx].np[resets] = cold
            self.stale_observed[slot_idx][resets] = False
            resets.clear()
        self.stale_synced[slot_idx] = True
        if (
            slot_idx < len(self.stale_write_seq)
            and self.stale_write_seq[slot_idx] > self.last_completed_seq
        ):
            self.last_completed_seq = self.stale_write_seq[slot_idx]
            self.last_completed_conf = self.stale_confidences[slot_idx].np.copy()
            self.last_completed_obs = self.stale_observed[slot_idx].copy()

    def _drain_ready_slots(self) -> None:
        """Finalize all completed D2H ring slots without ever blocking the host."""
        for idx in range(len(self.stale_confidences)):
            if not self.stale_synced[idx] and (
                not self.copy_events or self.copy_events[idx].query()
            ):
                self._finalize_slot(idx)

    def _latest_ready_slot(self) -> int | None:
        if (
            not self.stale_write_seq
            or not self.copy_events
            or self.stale_seq_counter == 0
        ):
            return self.stale_idx if self.stale_confidences else None
        self._drain_ready_slots()
        best_idx = -1
        best_seq = 0
        for idx, seq in enumerate(self.stale_write_seq):
            if seq > best_seq and self.stale_synced[idx]:
                best_idx = idx
                best_seq = seq
        return best_idx if best_idx >= 0 else None

    def read_snapshot_with_seq(
        self, slots: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Non-blocking read of `(chain_conf[B, width], chain_obs[B], seq)`."""
        read_idx = self._latest_ready_slot()
        read_seq = (
            self.stale_write_seq[read_idx]
            if read_idx is not None and read_idx < len(self.stale_write_seq)
            else 0
        )
        if self.last_completed_conf is not None and self.last_completed_seq > read_seq:
            obs = (
                self.last_completed_obs[slots]
                if self.last_completed_obs is not None
                else np.zeros(len(slots), dtype=np.bool_)
            )
            return (
                self.last_completed_conf[slots, :width],
                obs,
                self.last_completed_seq,
            )
        if read_idx is not None and self.stale_confidences:
            return (
                self.stale_confidences[read_idx].np[slots, :width],
                self.stale_observed[read_idx][slots],
                read_seq,
            )
        if self.last_completed_conf is not None:
            obs = (
                self.last_completed_obs[slots]
                if self.last_completed_obs is not None
                else np.zeros(len(slots), dtype=np.bool_)
            )
            return (
                self.last_completed_conf[slots, :width],
                obs,
                self.last_completed_seq,
            )
        if self.cold_prior is not None:
            conf = np.broadcast_to(
                self.cold_prior[None, :width], (len(slots), width)
            ).copy()
        else:
            conf = np.zeros((len(slots), width), dtype=np.float32)
        return conf, np.zeros(len(slots), dtype=np.bool_), 0

    def read_snapshot(
        self, slots: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Non-blocking read of `(chain_conf[B, width], chain_obs[B])`."""
        conf, obs, _ = self.read_snapshot_with_seq(slots, width)
        return conf, obs

    def reset_slot(self, req_idx: int) -> None:
        self.gpu_observed[req_idx] = False
        cold = self.cold_prior if self.cold_prior is not None else 1.0
        for i, buf in enumerate(self.stale_confidences):
            if not self.stale_synced or self.stale_synced[i]:
                buf.np[req_idx] = cold
                self.stale_observed[i][req_idx] = False
            else:
                self.pending_resets[i].append(req_idx)
        if self.last_completed_conf is not None:
            self.last_completed_conf[req_idx] = cold
        if self.last_completed_obs is not None:
            self.last_completed_obs[req_idx] = False

    def record(
        self,
        gpu_probs: torch.Tensor,
        obs_idx: np.ndarray | None,
        copy_stream: torch.Stream,
        device: torch.device,
    ) -> None:
        if obs_idx is not None:
            self.gpu_observed[obs_idx] = True
        num_slots = len(self.stale_confidences)
        if num_slots == 0:
            return
        write_idx = -1
        for off in range(num_slots):
            cand = (self.stale_idx + off) % num_slots
            if self.stale_synced[cand]:
                write_idx = cand
                break
            if not self.copy_events or self.copy_events[cand].query():
                self._finalize_slot(cand)
                write_idx = cand
                break
        if write_idx < 0:
            # All ring slots are still in flight on the copy stream; skip this
            # advisory CPU snapshot rather than stalling the GPU producer.
            return
        self.stale_idx = (write_idx + 1) % num_slots
        write_slot = self.stale_confidences[write_idx]
        write_slot.gpu.copy_(gpu_probs)
        self.stale_observed[write_idx][:] = self.gpu_observed
        current_stream = torch.accelerator.current_stream(device)
        copy_stream.wait_stream(current_stream)
        with stream(copy_stream, current_stream):
            write_slot.copy_to_cpu()
            self.copy_events[write_idx].record()
        self.stale_synced[write_idx] = False
        self.stale_seq_counter += 1
        if write_idx < len(self.stale_write_seq):
            self.stale_write_seq[write_idx] = self.stale_seq_counter
