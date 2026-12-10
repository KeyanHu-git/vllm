# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed guard tests for DSpark tree speculation (RFC #73159 / PR-2 #73224).

PR-2 advertises "fail closed" for unsupported combinations, but only the
config-level `enable_adaptive_verification` rejection had a test. These tests
cover the remaining guards, all runnable on CPU (no GPU / triton kernels).

Note: `from vllm.v1.worker.gpu.model_runner import ...` is done lazily inside
each test; if the model_runner import chain grows GPU-only imports, move
`validate_spec_tree_backends` to a lighter module and update these imports.
"""

from types import SimpleNamespace

import pytest


def _make_fake_group(backend_name: str, supports_tree: bool, layer_names):
    """Fake attention group mirroring objects read by
    `validate_spec_tree_backends` (only `.backend` and `.layer_names`)."""

    class _FakeBackend:
        pass

    backend = _FakeBackend
    backend.__name__ = backend_name
    backend.supports_spec_tree_verify = supports_tree
    return SimpleNamespace(backend=backend, layer_names=list(layer_names))


def test_backend_without_tree_support_rejected():
    """A backend with supports_spec_tree_verify=False must fail at init."""
    from vllm.v1.worker.gpu.model_runner import validate_spec_tree_backends

    groups = [
        [_make_fake_group("FlashAttentionBackend", False, ["layer.0.attn"])],
    ]
    with pytest.raises(ValueError, match="FlashAttentionBackend"):
        validate_spec_tree_backends(groups, None)
    with pytest.raises(ValueError, match="Attention backend FlashAttentionBackend"):
        validate_spec_tree_backends(groups, {"layer.0.attn"})


def test_backend_error_suggests_triton():
    """The error must tell users which backend to pass (actionable fail-closed)."""
    from vllm.v1.worker.gpu.model_runner import validate_spec_tree_backends

    groups = [[_make_fake_group("FlashInferBackend", False, ["a"])]]
    with pytest.raises(ValueError, match="--attention-backend TRITON_ATTN"):
        validate_spec_tree_backends(groups, None)


def test_tree_capable_backend_accepted():
    """A backend with supports_spec_tree_verify=True must pass validation."""
    from vllm.v1.worker.gpu.model_runner import validate_spec_tree_backends

    groups = [
        [_make_fake_group("TritonAttentionBackend", True, ["layer.0.attn"])],
    ]
    validate_spec_tree_backends(groups, {"layer.0.attn"})


def test_unrelated_layers_skip_rejection():
    """Groups with no target layers must not trigger rejection (unchanged APs)."""
    from vllm.v1.worker.gpu.model_runner import validate_spec_tree_backends

    groups = [
        [
            _make_fake_group("FlashAttentionBackend", False, ["other.layer"]),
            _make_fake_group("TritonAttentionBackend", True, ["layer.0.attn"]),
        ],
    ]
    validate_spec_tree_backends(groups, {"layer.0.attn"})


def _make_spec_cfg(**overrides) -> SimpleNamespace:
    """Minimal spec config accepted by DSparkSpeculatorConfig.apply_options.

    Mirrors the fixture used by test_tree_spec_decode.py in PR-2, with the
    known-good baseline (tree mode, no AV, no topk, valid range).
    """
    base = dict(
        num_speculative_tokens=11,
        dspark_draft_topk=None,
        quantization=None,
        draft_lm_head_quantization=None,
        dspark_tree_num_drafts=11,
        dspark_tree_beam_widths=(3, 3, 2, 2, 2, 2),
        enable_adaptive_verification=False,
        target_model_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        draft_model_config=SimpleNamespace(
            architectures=["Qwen3DSparkModel"],
            hf_config=SimpleNamespace(block_size=7, vocab_size=151936),
        ),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_tree_num_drafts_rejects_below_one():
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    with pytest.raises(ValueError, match="must be in"):
        DSparkSpeculatorConfig.apply_options(_make_spec_cfg(dspark_tree_num_drafts=0))


def test_tree_num_drafts_rejects_above_max():
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.tree_core import MAX_TREE_DRAFTS

    with pytest.raises(ValueError, match="must be in"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec_cfg(dspark_tree_num_drafts=MAX_TREE_DRAFTS + 1)
        )


def test_tree_num_drafts_rejects_topk_narrowing():
    """Tree mode replaces topk candidate narrowing; combining them is invalid."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    with pytest.raises(ValueError, match="dspark_draft_topk"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec_cfg(dspark_draft_topk=4)
        )


def test_tree_num_drafts_rejects_num_spec_tokens_mismatch():
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    with pytest.raises(ValueError, match="must match"):
        DSparkSpeculatorConfig.resolve_num_speculative_tokens(
            _make_spec_cfg(num_speculative_tokens=9)  # != dspark_tree_num_drafts=11
        )


def test_tree_num_drafts_derives_num_spec_tokens_when_omitted():
    """Omitted num_speculative_tokens takes the tree width instead of erroring."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    spec = _make_spec_cfg(num_speculative_tokens=None, dspark_tree_beam_widths=None)
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 11


def test_tree_mode_with_adaptive_verification_rejected():
    """Regression: keep PR-2's original fail-closed case green."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec_cfg(enable_adaptive_verification=True)
        )
