"""Stage 1 of tl_fused_mm_groupmax_topk written in Gluon for Hopper (TMA loads, WGMMA).

Same outputs as tl_fused_mm_groupmax_topk.fused_mm_groupmax: the largest logit of every
GROUP consecutive vocabulary entries and of every 128. The GEMM loop follows
the pipelined matmul of Triton's Gluon tutorials 05 and 07 (release/3.6.x):
TMA copies tiles of the weights and of the hidden states into a ring of shared
memory buffers, and WGMMA consumes them asynchronously.

Requires an sm_90 GPU. Nothing here runs on Ampere or Blackwell.
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

TILE = 128  # BLOCK_M; also the granularity of the coarse maxima


@gluon.constexpr_function
def pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps):  # noqa: N803
    """NVMMADistributedLayout for a [BLOCK_M, BLOCK_N] accumulator (tutorial 05)."""
    m = 16
    k = 256 // dtype.primitive_bitwidth
    warps_per_cta = [4, 1]
    while warps_per_cta[0] * warps_per_cta[1] != num_warps:
        if BLOCK_M > m * warps_per_cta[0]:
            warps_per_cta[0] *= 2
        else:
            warps_per_cta[1] *= 2
    m_reps = triton.cdiv(BLOCK_M, m)
    n_reps = triton.cdiv(num_warps, m_reps)
    max_n = max(BLOCK_N // n_reps, 8)
    n = 256
    while n > max_n or BLOCK_N % n != 0:
        n -= 8
    assert n >= 8, "expected to find a valid n"
    return gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=warps_per_cta, instr_shape=[m, n, k]
    )


@gluon.jit
def issue_loads(
    producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers: gl.constexpr
):
    index = producer % num_buffers
    producer += 1
    bar = bars.index(index)
    mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
    tma.async_copy_global_to_shared(a_desc, [off_m, k], bar, a_bufs.index(index))
    tma.async_copy_global_to_shared(b_desc, [off_n, k], bar, b_bufs.index(index))
    return producer


@gluon.jit
def issue_mma(consumer, acc, bars, a_bufs, b_bufs, num_buffers: gl.constexpr):
    index = consumer % num_buffers
    phase = consumer // num_buffers & 1
    consumer += 1
    mbarrier.wait(bars.index(index), phase)
    done = warpgroup_mma_wait(0, (acc,))
    # The hidden-state tile is [BLOCK_N, BLOCK_K]; WGMMA reads it transposed.
    acc = warpgroup_mma(
        a_bufs.index(index), b_bufs.index(index).permute((1, 0)), done, is_async=True
    )
    return consumer, acc


@gluon.jit
def gluon_groupmax_kernel(
    a_desc,  # weights [V, D], blocks [BLOCK_M, BLOCK_K]
    b_desc,  # hidden states [H, D], blocks [BLOCK_N, BLOCK_K]
    group_out_ptr,  # [H, num_groups] float32
    tile_out_ptr,  # [H, num_tiles] float32
    vocab_size,
    n_rows,
    num_groups,
    num_tiles,
    GROUP: gl.constexpr,  # noqa: N803
    num_buffers: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = a_desc.block_type.shape[0]  # noqa: N806
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]  # noqa: N806
    BLOCK_N: gl.constexpr = b_desc.block_type.shape[0]  # noqa: N806
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]  # noqa: N806

    gl.static_assert(num_buffers >= 2, "expected at least 2 buffers")
    a_bufs = gl.allocate_shared_memory(
        dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout
    )
    b_bufs = gl.allocate_shared_memory(
        dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout
    )
    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    producer = 0
    consumer = 0

    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    mma_layout: gl.constexpr = pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps)
    # The loop carries the accumulator as an in-flight WGMMA result, so start it as one.
    acc = warpgroup_mma_init(gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout))

    # Prefetch num_buffers - 2 tiles so the MMA overlaps the loads.
    for k in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
        producer = issue_loads(
            producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers
        )
    for k in range(BLOCK_K * (num_buffers - 2), K, BLOCK_K):
        producer = issue_loads(
            producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers
        )
        consumer, acc = issue_mma(consumer, acc, bars, a_bufs, b_bufs, num_buffers)
    for _ in gl.static_range(num_buffers - 2):
        consumer, acc = issue_mma(consumer, acc, bars, a_bufs, b_bufs, num_buffers)
    logits = warpgroup_mma_wait(0, (acc,))

    # Epilogue. TMA zero-fills rows past the vocabulary; they must not win a max.
    rows = off_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, mma_layout))
    logits = gl.where(gl.expand_dims(rows, 1) < vocab_size, logits, float("-inf"))

    GROUPS: gl.constexpr = BLOCK_M // GROUP  # noqa: N806
    out_layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [num_warps, 1], [1, 0])
    grouped = gl.max(logits.reshape([GROUPS, GROUP, BLOCK_N]), axis=1)
    grouped = gl.convert_layout(grouped, out_layout)

    g_idx = pid_m * GROUPS + gl.arange(0, GROUPS, layout=gl.SliceLayout(1, out_layout))
    n_idx = off_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, out_layout))
    g_2d = gl.expand_dims(g_idx, 1)
    n_2d = gl.expand_dims(n_idx, 0)
    gl.store(
        group_out_ptr + n_2d * num_groups + g_2d,
        grouped,
        mask=(g_2d < num_groups) & (n_2d < n_rows),
    )
    tile = gl.max(grouped, axis=0)
    gl.store(tile_out_ptr + n_idx * num_tiles + pid_m, tile, mask=n_idx < n_rows)


def block_n(rows):
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    return 64


def gluon_groupmax(
    weights, hidden_states, group=8, block_k=64, num_buffers=3, num_warps=4, block_n_override=None
):
    """Stage 1. Returns (group_max [H, ceil(V / group)], tile_max [H, ceil(V / 128)])."""
    V, D = weights.shape  # noqa: N806
    H = hidden_states.shape[0]  # noqa: N806
    if TILE % group:
        raise ValueError(f"group ({group}) must divide {TILE}")
    if D % block_k:
        raise ValueError(f"hidden size ({D}) must be a multiple of block_k ({block_k})")
    bn = block_n_override or block_n(H)
    num_groups = triton.cdiv(V, group)
    num_tiles = triton.cdiv(V, TILE)
    group_max = torch.empty((H, num_groups), dtype=torch.float32, device=weights.device)
    tile_max = torch.empty((H, num_tiles), dtype=torch.float32, device=weights.device)

    a_layout = gl.NVMMASharedLayout.get_default_for([TILE, block_k], gl.bfloat16)
    b_layout = gl.NVMMASharedLayout.get_default_for([bn, block_k], gl.bfloat16)
    a_desc = TensorDescriptor.from_tensor(weights, [TILE, block_k], a_layout)
    b_desc = TensorDescriptor.from_tensor(hidden_states, [bn, block_k], b_layout)

    grid = (num_tiles, triton.cdiv(H, bn))
    gluon_groupmax_kernel[grid](
        a_desc,
        b_desc,
        group_max,
        tile_max,
        V,
        H,
        num_groups,
        num_tiles,
        group,
        num_buffers,
        num_warps=num_warps,
    )
    return group_max, tile_max
