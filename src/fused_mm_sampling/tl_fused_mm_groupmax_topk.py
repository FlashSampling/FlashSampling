"""Fused top-k then top-p without a per-tile sort.

Stage 1 is a GEMM whose epilogue writes one number per group of GROUP (default 8)
consecutive vocabulary entries, the largest logit in the group, and one number
per tile of TILE = 128 entries. Nothing is sorted and the [B, V] logits tensor is
never written.

Stage 2 finds the groups that can hold a top-k element and recomputes only
their logits. If at least k groups have a maximum >= tau, then at least k
logits are >= tau, so every element of the global top-k is >= tau and lies in a
group whose maximum is >= tau. Stage 2 picks tau by bisection so that between
NEED = k + slack and CAP groups qualify, first over tiles and then over the
groups of the qualifying tiles. No sort over the vocabulary is needed.

The recomputed logits (CAP * GROUP per row) are sorted once per row, top-k and
top-p are applied, and one token is drawn with Gumbel-Max over the survivors.

Stage 2 recomputes with tl.dot as Stage 1 does, but a group maximum can still
move by a rounding error. The slack groups cover that case.
"""

import random

import torch
import triton
import triton.language as tl

MIN_BLOCK_SIZE_V = 128
TILE = 128  # granularity of the coarse maxima
CAP = 32  # group slots per row; a power of two
WINDOW = 2  # Stage 2 aims for k + slack to k + slack + WINDOW groups
_RNG = random.Random(0)


def bsz_h(H: int) -> int:  # noqa: N803
    if H <= 16:
        return 16
    elif H <= 32:
        return 32
    return 64


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_V": bsz_v, "BLOCK_SIZE_D": bsz_d, "GROUP_SIZE_V": 4},
            num_warps=8,
            num_stages=4,
            maxnreg=128,
        )
        for bsz_v in [MIN_BLOCK_SIZE_V, 2 * MIN_BLOCK_SIZE_V]
        for bsz_d in [64, 128]
    ],
    key=["vocab_size", "hidden_size", "BLOCK_SIZE_H", "GROUP"],
    cache_results=True,
)
@triton.heuristics(values={"BLOCK_SIZE_H": lambda args: bsz_h(args["n_hidden_states"])})
@triton.jit
def fused_mm_groupmax_kernel(
    weights_ptr,  # [V, D]
    hidden_states_ptr,  # [H, D]
    out_ptr,  # [H, num_groups]
    vocab_size,
    hidden_size: tl.constexpr,
    n_hidden_states: int,
    num_groups: int,
    tile_out_ptr,  # [H, num_tiles]
    num_tiles: int,
    GROUP: tl.constexpr,  # noqa: N803
    TILE: tl.constexpr,  # noqa: N803
    BLOCK_SIZE_V: tl.constexpr,  # noqa: N803
    BLOCK_SIZE_D: tl.constexpr,  # noqa: N803
    BLOCK_SIZE_H: tl.constexpr,  # noqa: N803
    GROUP_SIZE_V: tl.constexpr,  # noqa: N803
):
    pid_v = tl.program_id(axis=0)
    pid_h = tl.program_id(axis=1)
    num_pid_v = tl.cdiv(vocab_size, BLOCK_SIZE_V)
    num_pid_h = tl.cdiv(n_hidden_states, BLOCK_SIZE_H)
    pid_v, pid_h = tl.swizzle2d(pid_v, pid_h, num_pid_v, num_pid_h, GROUP_SIZE_V)
    v_start = pid_v * BLOCK_SIZE_V
    h_start = pid_h * BLOCK_SIZE_H

    offsets_v = v_start + tl.arange(0, BLOCK_SIZE_V)
    mask_v = offsets_v < vocab_size
    offsets_h = h_start + tl.arange(0, BLOCK_SIZE_H)
    mask_h = offsets_h < n_hidden_states
    logits_blk = tl.zeros((BLOCK_SIZE_V, BLOCK_SIZE_H), dtype=tl.float32)

    for d_start in range(0, hidden_size, BLOCK_SIZE_D):
        offsets_d = d_start + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offsets_d < hidden_size
        w_blk = tl.load(
            weights_ptr + offsets_d[None, :] + hidden_size * offsets_v[:, None],
            mask=mask_v[:, None] & mask_d[None, :],
        )
        hidden_states_blk = tl.load(
            hidden_states_ptr + offsets_d[None, :] + hidden_size * offsets_h[:, None],
            mask=mask_h[:, None] & mask_d[None, :],
        )
        logits_blk = tl.dot(w_blk, hidden_states_blk.T, acc=logits_blk)

    logits_blk = tl.where(mask_v[:, None], logits_blk, -float("inf"))

    groups_per_block: tl.constexpr = BLOCK_SIZE_V // GROUP
    grouped = tl.reshape(logits_blk, (groups_per_block, GROUP, BLOCK_SIZE_H))
    group_max = tl.max(grouped, axis=1)  # [groups_per_block, BLOCK_SIZE_H]

    offsets_g = pid_v * groups_per_block + tl.arange(0, groups_per_block)
    mask_g = offsets_g < num_groups
    tl.store(
        out_ptr + offsets_h[None, :] * num_groups + offsets_g[:, None],
        group_max,
        mask=mask_g[:, None] & mask_h[None, :],
    )

    tiles_per_block: tl.constexpr = BLOCK_SIZE_V // TILE
    tile_max = tl.max(tl.reshape(group_max, (tiles_per_block, TILE // GROUP, BLOCK_SIZE_H)), axis=1)
    offsets_t = pid_v * tiles_per_block + tl.arange(0, tiles_per_block)
    mask_t = offsets_t < num_tiles
    tl.store(
        tile_out_ptr + offsets_h[None, :] * num_tiles + offsets_t[:, None],
        tile_max,
        mask=mask_t[:, None] & mask_h[None, :],
    )


_HOPPER = {}


def _is_hopper(device):
    index = device.index or 0
    if index not in _HOPPER:
        _HOPPER[index] = torch.cuda.get_device_capability(index)[0] == 9
    return _HOPPER[index]


def fused_mm_groupmax(weights, hidden_states, group=8):
    """Stage 1. Returns the largest unscaled logit per group and per tile.

    group_max: [H, ceil(V / group)] float32
    tile_max:  [H, ceil(V / TILE)] float32
    """
    V, D = weights.shape  # noqa: N806
    H = hidden_states.shape[0]  # noqa: N806
    if TILE % group:
        raise ValueError(f"group ({group}) must divide {TILE}")
    if H > 64 and D % 64 == 0 and _is_hopper(weights.device):
        # Above 64 rows the Triton kernel reads the weights once per 64-row
        # block. The Gluon kernel covers up to 256 rows per pass. It writes the
        # same values (checked bit for bit on an H200). The import is local because
        # Gluon ships only with Triton 3.6+ and the module is Hopper-only.
        from .gl_groupmax import gluon_groupmax

        block_n, num_warps = (128, 4) if H <= 128 else (256, 8)
        return gluon_groupmax(
            weights,
            hidden_states,
            group,
            block_k=64,
            num_buffers=3,
            num_warps=num_warps,
            block_n_override=block_n,
        )
    num_groups = triton.cdiv(V, group)
    num_tiles = triton.cdiv(V, TILE)
    group_max = torch.empty((H, num_groups), dtype=torch.float32, device=weights.device)
    tile_max = torch.empty((H, num_tiles), dtype=torch.float32, device=weights.device)

    def grid(meta):
        return (triton.cdiv(V, meta["BLOCK_SIZE_V"]), triton.cdiv(H, meta["BLOCK_SIZE_H"]))

    fused_mm_groupmax_kernel[grid](
        weights_ptr=weights,
        hidden_states_ptr=hidden_states,
        out_ptr=group_max,
        vocab_size=V,
        hidden_size=D,
        n_hidden_states=H,
        num_groups=num_groups,
        tile_out_ptr=tile_max,
        num_tiles=num_tiles,
        GROUP=group,
        TILE=TILE,
    )
    return group_max, tile_max


@triton.jit
def _bisect(x, lo, hi, need, want, cap):
    """A threshold tau in [lo, hi] with need <= count(x >= tau) <= want, if one exists.

    Requires count(x >= lo) >= need. Exact ties can leave no tau inside the
    window; the largest count seen in [need, cap] is used then. If even that
    does not exist the last lower bound is returned, the caller keeps cap
    entries, and the reported count exceeds cap.
    """
    count_lo = tl.sum((x >= lo).to(tl.int32), axis=0)
    tau = lo
    found = count_lo <= want
    fallback = lo
    has_fallback = count_lo <= cap
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        count = tl.sum((x >= mid).to(tl.int32), axis=0)
        too_many = count > want
        too_few = count < need
        hit = (not found) and (not too_many) and (not too_few)
        tau = tl.where(hit, mid, tau)
        found = found or hit
        usable = (not found) and too_many and (count <= cap)
        fallback = tl.where(usable, mid, fallback)
        has_fallback = has_fallback or usable
        lo = tl.where((not found) and too_many, mid, lo)
        hi = tl.where((not found) and too_few, mid, hi)
    tau = tl.where(found, tau, tl.where(has_fallback, fallback, lo))
    return tau


@triton.jit
def _compact_store(out_ptr, values, keep, cap, CAP_P2: tl.constexpr):  # noqa: N803
    """Store the kept int64 values contiguously at out_ptr[0:count]; pad with -1."""
    position = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    count = tl.sum(keep.to(tl.int32), axis=0)
    tl.store(out_ptr + position, values, mask=keep & (position < cap))
    slots = tl.arange(0, CAP_P2)
    tl.store(
        out_ptr + slots,
        tl.full((CAP_P2,), -1, dtype=tl.int64),
        mask=(slots >= count) & (slots < cap),
    )
    return count


@triton.jit
def select_tiles_kernel(
    tile_max_ptr,  # [H, num_tiles]
    tile_ids_ptr,  # [H, cap] int64, -1 padded
    tau_ptr,  # [H] float32
    count_ptr,  # [H] int32
    num_tiles: int,
    top_k_ptr,  # [H] int32
    slack: int,
    window: int,
    cap: int,
    NUM_TILES_P2: tl.constexpr,  # noqa: N803
    CAP_P2: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(axis=0)
    need = tl.minimum(tl.load(top_k_ptr + row) + slack, cap)
    want = tl.minimum(need + window, cap)
    idx = tl.arange(0, NUM_TILES_P2)
    valid = idx < num_tiles
    x = tl.load(tile_max_ptr + row * num_tiles + idx, mask=valid, other=-float("inf"))
    lo = tl.min(tl.where(valid, x, float("inf")), axis=0)
    hi = tl.max(x, axis=0)
    tau = _bisect(x, lo, hi, need, want, cap)
    count = _compact_store(tile_ids_ptr + row * cap, idx.to(tl.int64), x >= tau, cap, CAP_P2)
    tl.store(tau_ptr + row, tau)
    tl.store(count_ptr + row, count)


@triton.jit
def select_groups_kernel(
    group_max_ptr,  # [H, num_groups]
    tile_ids_ptr,  # [H, cap] int64
    tau_ptr,  # [H] float32, the tile threshold
    group_ids_ptr,  # [H, cap] int64, -1 padded
    count_ptr,  # [H] int32
    num_groups: int,
    top_k_ptr,  # [H] int32
    slack: int,
    window: int,
    cap: int,
    GROUPS_PER_TILE: tl.constexpr,  # noqa: N803
    CAP_P2: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(axis=0)
    need = tl.minimum(tl.load(top_k_ptr + row) + slack, cap)
    want = tl.minimum(need + window, cap)
    flat = tl.arange(0, CAP_P2 * GROUPS_PER_TILE)
    slot = flat // GROUPS_PER_TILE
    tile_id = tl.load(tile_ids_ptr + row * cap + slot, mask=slot < cap, other=-1)
    group_id = tile_id * GROUPS_PER_TILE + flat % GROUPS_PER_TILE
    valid = (tile_id >= 0) & (group_id < num_groups)
    x = tl.load(group_max_ptr + row * num_groups + group_id, mask=valid, other=-float("inf"))
    # Start at the tile threshold: every qualifying group then sits in a kept tile.
    lo = tl.load(tau_ptr + row)
    hi = tl.max(x, axis=0)
    tau = _bisect(x, lo, hi, need, want, cap)
    count = _compact_store(group_ids_ptr + row * cap, group_id, x >= tau, cap, CAP_P2)
    tl.store(count_ptr + row, count)


@triton.jit
def recompute_kernel(
    weights_ptr,  # [V, D]
    hidden_states_ptr,  # [H, D]
    group_ids_ptr,  # [H, cap] int64, -1 padded
    out_ptr,  # [H, cap * GROUP] float32
    vocab_size,
    hidden_size: tl.constexpr,
    cap: int,
    GROUP: tl.constexpr,  # noqa: N803
    BLOCK_SIZE_D: tl.constexpr,  # noqa: N803
):
    """One program recomputes 16 logits of one row: 16 // GROUP kept groups."""
    pid_h = tl.program_id(axis=0)
    pid_j = tl.program_id(axis=1)
    local = tl.arange(0, 16)
    slot = pid_j * (16 // GROUP) + local // GROUP
    group_id = tl.load(group_ids_ptr + pid_h * cap + slot)
    rows = group_id * GROUP + local % GROUP
    mask_r = (group_id >= 0) & (rows < vocab_size)
    # tl.dot, as in Stage 1, so the recomputed logits use the same tensor-core
    # accumulation as the fused GEMM. It needs at least 16 columns; only column 0
    # holds this row's hidden state and the rest are zero.
    cols = tl.arange(0, 16)
    acc = tl.zeros((16, 16), dtype=tl.float32)
    for d_start in range(0, hidden_size, BLOCK_SIZE_D):
        offsets_d = d_start + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offsets_d < hidden_size
        w = tl.load(
            weights_ptr + rows[:, None] * hidden_size + offsets_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
        )
        x = tl.load(
            hidden_states_ptr + pid_h * hidden_size + offsets_d[None, :] + 0 * cols[:, None],
            mask=mask_d[None, :] & (cols[:, None] == 0),
        )
        acc = tl.dot(w, x.T, acc=acc)
    logits = tl.sum(acc, axis=1)  # columns 1..15 are exactly zero
    logits = tl.where(mask_r, logits, -float("inf"))
    tl.store(out_ptr + pid_h * cap * GROUP + pid_j * 16 + local, logits)


@triton.jit
def finish_kernel(
    logits_ptr,  # [H, cap * GROUP] float32 unscaled
    group_ids_ptr,  # [H, cap] int64
    out_ptr,  # [H] int64
    temperature_ptr,  # scalar, or [H] when temperature_stride is 1
    temperature_stride: int,
    top_k_ptr,  # [H] int32
    top_p_ptr,  # [H] float32
    seed,
    cap: int,
    GROUP: tl.constexpr,  # noqa: N803
    NUM_CAND: tl.constexpr,  # noqa: N803
):
    """Top-k, top-p, and one Gumbel-Max draw over a row's recomputed logits."""
    row = tl.program_id(axis=0)
    idx = tl.arange(0, NUM_CAND)
    x = tl.load(logits_ptr + row * NUM_CAND + idx) / tl.load(
        temperature_ptr + row * temperature_stride
    )
    ordered = tl.sort(x, descending=True)
    in_top_k = idx < tl.load(top_k_ptr + row)
    weight = tl.where(in_top_k, tl.exp(ordered - tl.max(ordered, axis=0)), 0.0)
    prob = weight / tl.sum(weight, axis=0)
    before = tl.cumsum(prob, axis=0) - prob
    keep = in_top_k & ((before < tl.load(top_p_ptr + row)) | (idx == 0))
    cutoff = tl.min(tl.where(keep, ordered, float("inf")), axis=0)
    uniform = tl.maximum(tl.rand(seed, row * NUM_CAND + idx), 1e-37)
    gumbel = -tl.log(-tl.log(uniform))
    pick = tl.argmax(tl.where(x >= cutoff, x + gumbel, -float("inf")), axis=0)
    group_id = tl.load(group_ids_ptr + row * cap + pick // GROUP)
    tl.store(out_ptr + row, group_id * GROUP + pick % GROUP)


MAX_TOP_K = CAP - WINDOW - 2  # largest k that leaves two slack groups


def per_row(value, rows, dtype, device):
    """A [rows] tensor from a Python number or an existing per-row tensor."""
    if isinstance(value, torch.Tensor):
        return value.to(dtype)
    return torch.full((rows,), value, dtype=dtype, device=device)


def select_and_recompute(weights, hidden_states, group_max, tile_max, top_k, group, slack):
    """Group ids [H, CAP] (-1 padded), their logits [H, CAP * group], and the two counts.

    top_k is an int32 tensor [H]; rows may use different k, each at most MAX_TOP_K.
    """
    V, D = weights.shape  # noqa: N806
    H = hidden_states.shape[0]  # noqa: N806
    if group not in (4, 8, 16):
        raise ValueError("group must be 4, 8, or 16")
    device = weights.device
    num_tiles = tile_max.shape[1]
    tile_ids = torch.empty((H, CAP), dtype=torch.int64, device=device)
    group_ids = torch.empty((H, CAP), dtype=torch.int64, device=device)
    tau = torch.empty((H,), dtype=torch.float32, device=device)
    counts = torch.empty((2, H), dtype=torch.int32, device=device)
    logits = torch.empty((H, CAP * group), dtype=torch.float32, device=device)
    select_tiles_kernel[(H,)](
        tile_max,
        tile_ids,
        tau,
        counts[0],
        num_tiles,
        top_k,
        slack,
        WINDOW,
        CAP,
        NUM_TILES_P2=triton.next_power_of_2(num_tiles),
        CAP_P2=CAP,
        num_warps=4,
    )
    select_groups_kernel[(H,)](
        group_max,
        tile_ids,
        tau,
        group_ids,
        counts[1],
        group_max.shape[1],
        top_k,
        slack,
        WINDOW,
        CAP,
        GROUPS_PER_TILE=TILE // group,
        CAP_P2=CAP,
        num_warps=4,
    )
    recompute_kernel[(H, CAP * group // 16)](
        weights,
        hidden_states,
        group_ids,
        logits,
        V,
        D,
        CAP,
        GROUP=group,
        BLOCK_SIZE_D=128,
        num_warps=4,
    )
    return logits, group_ids, counts


def groupmax_topk(weights, hidden_states, temperature, top_k, group=8, slack=2):
    """Validation helper for one k: global top-k (scaled logits, vocab ids) and counts."""
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k ({top_k}) exceeds MAX_TOP_K ({MAX_TOP_K})")
    H = hidden_states.shape[0]  # noqa: N806
    group_max, tile_max = fused_mm_groupmax(weights, hidden_states, group)
    logits, group_ids, counts = select_and_recompute(
        weights,
        hidden_states,
        group_max,
        tile_max,
        per_row(top_k, H, torch.int32, weights.device),
        group,
        slack,
    )
    vals, local = (logits / temperature).topk(top_k, dim=-1)
    ids = group_ids.gather(-1, local // group) * group + local % group
    return vals, ids, counts


def stage2(weights, hidden_states, group_max, tile_max, temperature, top_k, top_p, group, slack):
    """top_k: int32 tensor [H]. top_p: float32 tensor [H]. No host synchronization."""
    H = hidden_states.shape[0]  # noqa: N806
    logits, group_ids, _ = select_and_recompute(
        weights, hidden_states, group_max, tile_max, top_k, group, slack
    )
    out = torch.empty((H,), dtype=torch.int64, device=weights.device)
    finish_kernel[(H,)](
        logits,
        group_ids,
        out,
        temperature,
        0 if temperature.ndim == 0 else 1,
        top_k,
        top_p,
        _RNG.getrandbits(31),
        CAP,
        GROUP=group,
        NUM_CAND=CAP * group,
        num_warps=4,
    )
    return out[:, None]


def groupmax_topk_and_sample(
    weights, hidden_states, num_samples, temperature, top_k, top_p=None, group=8, slack=2
):
    """Fused top-k then top-p sampling, one token per row.

    top_k and top_p are Python numbers or per-row tensors (int32 and float32).
    Every k must be at most MAX_TOP_K; tensors are not checked, to avoid a
    host synchronization.
    """
    if num_samples != 1:
        raise ValueError("groupmax_topk_and_sample draws one sample per row")
    H = hidden_states.shape[0]  # noqa: N806
    if not isinstance(top_k, torch.Tensor) and top_k > MAX_TOP_K:
        raise ValueError(f"top_k ({top_k}) exceeds MAX_TOP_K ({MAX_TOP_K})")
    top_k = per_row(top_k, H, torch.int32, weights.device)
    top_p = per_row(1.0 if top_p is None else top_p, H, torch.float32, weights.device)
    group_max, tile_max = fused_mm_groupmax(weights, hidden_states, group)
    return stage2(
        weights, hidden_states, group_max, tile_max, temperature, top_k, top_p, group, slack
    )
