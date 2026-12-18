"""Tests for the sort-free fused top-k then top-p path (tl_fused_mm_groupmax_topk)."""

import pytest
import torch

from fused_mm_sampling.core import get_sampler
from fused_mm_sampling.tl_fused_mm_groupmax_topk import (
    MAX_TOP_K,
    groupmax_topk,
    groupmax_topk_and_sample,
)

device = torch.device("cuda")
TEMPERATURE = 0.75
NUM_DRAWS = 4_000


@pytest.mark.parametrize("group", [4, 8, 16])
@pytest.mark.parametrize("top_k", [1, 20, MAX_TOP_K])
@pytest.mark.parametrize("vocab_size,n_hidden_states", [(129, 1), (257, 17), (1000, 3)])
def test_groupmax_topk_matches_reference(vocab_size, n_hidden_states, top_k, group):
    """Stage 1 plus the group selection must return the exact global top-k."""
    weights, hidden_states, reference = exact_inputs(vocab_size, n_hidden_states)
    temperature = torch.tensor(TEMPERATURE, device=device)

    vals, ids, _ = groupmax_topk(weights, hidden_states, temperature, top_k, group=group)

    expected_vals, expected_ids = reference.topk(top_k, dim=-1)
    torch.testing.assert_close(vals, expected_vals, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)


@pytest.mark.parametrize("top_k,top_p", [(1, 0.95), (20, 0.5), (20, 0.95), (MAX_TOP_K, 1.0)])
@pytest.mark.parametrize("vocab_size,n_hidden_states", [(129, 1), (257, 17)])
def test_groupmax_samples_stay_in_support(vocab_size, n_hidden_states, top_k, top_p):
    """Every draw lies in the top-k then top-p support, and the support is covered."""
    weights, hidden_states, reference = exact_inputs(vocab_size, n_hidden_states)
    temperature = torch.tensor(TEMPERATURE, device=device)
    sampler = get_sampler("fused-groupmax-topk", weights=weights).prepare()

    samples = torch.cat(
        [
            sampler.sample(
                weights=weights,
                hidden_states=hidden_states,
                num_samples=1,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            for _ in range(NUM_DRAWS)
        ],
        dim=1,
    )

    assert samples.shape == (n_hidden_states, NUM_DRAWS)
    for row in range(n_hidden_states):
        allowed = set(reference_support(reference[row], top_k, top_p).cpu().tolist())
        sampled = set(torch.unique(samples[row]).cpu().tolist())
        assert sampled <= allowed, f"row {row}: tokens outside the support: {sampled - allowed}"
        assert sampled == allowed, f"row {row}: support not covered: {allowed - sampled}"


def test_groupmax_per_row_top_k_and_top_p():
    """Rows of one batch may use different k, p, and temperature."""
    vocab_size, n_hidden_states = 257, 4
    weights, hidden_states, reference = exact_inputs(vocab_size, n_hidden_states)
    top_k = torch.tensor([1, 5, 20, MAX_TOP_K], dtype=torch.int32, device=device)
    top_p = torch.tensor([1.0, 0.5, 0.9, 0.95], dtype=torch.float32, device=device)
    temperature = torch.full((n_hidden_states,), TEMPERATURE, device=device)

    samples = torch.cat(
        [
            groupmax_topk_and_sample(weights, hidden_states, 1, temperature, top_k, top_p)
            for _ in range(NUM_DRAWS)
        ],
        dim=1,
    )

    for row in range(n_hidden_states):
        allowed = set(
            reference_support(reference[row], int(top_k[row]), float(top_p[row])).cpu().tolist()
        )
        sampled = set(torch.unique(samples[row]).cpu().tolist())
        assert sampled == allowed, f"row {row}: sampled {sampled}, expected {allowed}"


def test_groupmax_rejects_unsupported_arguments():
    weights, hidden_states, _ = exact_inputs(129, 1)
    temperature = torch.tensor(TEMPERATURE, device=device)
    with pytest.raises(ValueError, match="MAX_TOP_K"):
        groupmax_topk_and_sample(weights, hidden_states, 1, temperature, MAX_TOP_K + 1)
    with pytest.raises(ValueError, match="one sample per row"):
        groupmax_topk_and_sample(weights, hidden_states, 2, temperature, 20)


def exact_inputs(vocab_size: int, n_hidden_states: int):
    """Inputs whose FP32 logits are exact and distinct within a row.

    Two exactly representable BF16 factors give logit = id % 128 / 128 + id // 128, so
    the reference top-k has no ties and no rounding. Odd rows are negated, which makes
    them favor low token ids. V=129 and V=257 leave a one-entry tail tile, and 17 rows
    leave an incomplete block of hidden states.
    """
    ids = torch.arange(vocab_size, device=device)
    weights = torch.zeros(vocab_size, 64, device=device, dtype=torch.bfloat16)
    weights[:, 0] = ids % 128
    weights[:, 1] = ids // 128
    hidden_states = torch.zeros(n_hidden_states, 64, device=device, dtype=torch.bfloat16)
    hidden_states[:, 0], hidden_states[:, 1] = 1 / 128, 1
    hidden_states[1::2].neg_()
    reference = hidden_states.float() @ weights.float().T / TEMPERATURE
    return weights, hidden_states, reference


def reference_support(scaled_logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Token ids kept by top-k then top-p; the most probable token is always kept."""
    vals, ids = scaled_logits.topk(top_k)
    probs = vals.softmax(dim=-1)
    keep = (probs.cumsum(dim=-1) - probs) < top_p
    keep[0] = True
    return ids[keep]
