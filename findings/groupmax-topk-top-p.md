# Sort-free fused top-k then top-p (group max)

Code: `src/fused_mm_sampling/tl_fused_mm_groupmax_topk.py` (Triton) and `src/fused_mm_sampling/gl_groupmax.py` (Gluon Stage 1 for Hopper).
Provider name: `fused-groupmax-topk`.
Tests: `tests/test_groupmax_topk.py`.

## Why a second top-k kernel

`tl_fused_mm_topk.py` keeps the top-k of every 128-entry tile, which needs a sort inside the GEMM epilogue.
On one H200 at V=151,936, D=4,096, k=20, p=0.95 it took 0.558, 0.579, 1.548, and 5.499 ms at B=1, 16, 64, and 256.
The group-max path below removes the sort from the epilogue.

## Algorithm

Stage 1 is the fused GEMM.
Its epilogue writes the largest logit of every 8 consecutive vocabulary entries (a group) and of every 128 (a tile).
Nothing is sorted, no index is stored, and the `[B, V]` logits tensor is never written.

Stage 2 runs four small kernels per batch.

1. `select_tiles_kernel` bisects a threshold that between k+2 and k+4 tile maxima reach, and keeps those tiles (at most 32).
2. `select_groups_kernel` does the same over the groups of the kept tiles, starting from the tile threshold.
3. `recompute_kernel` recomputes the logits of the kept groups with `tl.dot`, at most 32 groups of 8 per row.
4. `finish_kernel` sorts that short list, applies top-k and then top-p, and draws one token with Gumbel-Max.

Exactness: if k groups have a maximum of at least tau, then k logits are at least tau.
Every one of the k largest logits is therefore at least tau and lies in one of those groups.
The two extra groups cover a group maximum that moves by a rounding error between Stage 1 and the recomputation.

`top_k`, `top_p`, and `temperature` are read per row inside the kernels, so rows of one batch may use different values.
No step synchronizes with the host.

## Limits

- `top_k` is at most `MAX_TOP_K = 28`. Larger k is rejected for Python ints. Tensors are not checked, to avoid a host synchronization.
- One sample per row (`num_samples == 1`).
- Single GPU. There is no tensor-parallel version.
- Top-p without top-k and min-p are not covered.
- Above 64 rows on Hopper with D divisible by 64, Stage 1 switches to the Gluon kernel, which covers up to 256 rows per pass. It needs Triton 3.6 or newer.
  Its output was bit-identical to the Triton Stage 1 in every configuration tested on an H200.

## Measurements

One NVIDIA H200, V=151,936, D=4,096, T=0.6, top-k=20, top-p=0.95, synthetic inputs.
Median over five interleaved rounds of 100 timed iterations after 25 warm-up iterations, in ms.

| Method | B=1 | B=16 | B=64 | B=256 |
|---|---|---|---|---|
| Fused group max, top-k then top-p | 0.331 | 0.337 | 0.380 | 0.723 |
| FI1, same k and p | 0.440 | 0.476 | 0.593 | 1.114 |
| vLLM default filter and sampler | 0.566 | 0.638 | 0.743 | 1.528 |
| PyTorch sort, then Multinomial | 0.605 | 1.072 | 1.900 | 5.418 |
| `fused-topk` (per-tile sort) | 0.558 | 0.579 | 1.548 | 5.499 |
| FMMS, temperature only | 0.298 | 0.312 | 0.340 | 0.951 |

Stage 1 took 0.290, 0.293, 0.308, and 0.531 ms, and Stage 2 took 0.044, 0.049, 0.081, and 0.247 ms.
The buffers Stage 1 writes are 13.5% of the FP32 logits tensor: 20.09 MiB against 148.37 MiB at B=256.
The top-k set and the top-p support matched a reference computed from the full logits in every row at every batch size.
The largest logit difference from the reference was 9.5e-7.

These numbers were measured with the code before it moved into this package.
The tests in `tests/test_groupmax_topk.py` were written for this package and have not yet been run on a GPU here.
