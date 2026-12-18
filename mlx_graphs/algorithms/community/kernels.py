"""Custom Metal kernels (``mx.fast.metal_kernel``) and their launchers.

* segment starts / segment sums: contention-free sums over sorted groups
* move kernel: one SIMD group (32 threads) scores one node's neighbouring
  communities; rows with more than ``hub_threshold`` arcs are left to
* hub kernel: one threadgroup (256 threads) per hub row, with a hash table of
  community weights in threadgroup memory
* delta kernel: change of the community totals, atomics only for movers

Each ``_run_*`` function has a plain-MLX equivalent elsewhere, used by the
``"sort"`` backend.

The same kernels ship precompiled in ``mlx_cluster`` (``mlx_cluster.community``,
C++ primitives with a CPU implementation). When the installed ``mlx_cluster``
has them, the launchers call those; otherwise they JIT-compile the sources
below with ``mx.fast.metal_kernel``. The fallback can be removed once the
minimum ``mlx_cluster`` version includes the community ops.
"""

from functools import lru_cache

import mlx.core as mx

try:  # mlx_cluster >= the release that adds the community ops
    from mlx_cluster import community as _mc
except ImportError:  # pragma: no cover - depends on the installed version
    _mc = None

# Set to False to force the mx.fast.metal_kernel fallback (tests, debugging).
_USE_MLX_CLUSTER = _mc is not None

# Contention-free segmented reductions (metal)
# Scatter-adds where many elements hit the same slot serialise on Apple GPUs
# (float atomics): 145k adds into one slot take ~800 ms vs ~0.3 ms into
# distinct slots. Aggregation (all internal arcs of a community add into its
# self arc) and node degrees of hubs are exactly that case. Our data is
# sorted, so each group is a contiguous range: these kernels mark where each
# range starts and sum each range with one thread, without atomics.
_STARTS_SOURCE = """
    const uint i = thread_position_in_grid.x;
    if (i < uint(iparams[0]) && flag[i]) {
        start[idx[i]] = int(i);
    }
"""


_SEGSUM_SOURCE = """
    const uint j = thread_position_in_grid.x;
    if (j >= uint(iparams[0])) {
        return;
    }
    float acc = 0.0f;
    for (int t = start[j]; t < end[j]; ++t) {
        acc += vals[t];
    }
    sums[j] = acc;
"""


@lru_cache(maxsize=1)
def _starts_kernel():
    return mx.fast.metal_kernel(
        name="louvain_segment_starts",
        input_names=["idx", "flag", "iparams"],
        output_names=["start"],
        source=_STARTS_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _segsum_kernel():
    return mx.fast.metal_kernel(
        name="louvain_segment_sum",
        input_names=["vals", "start", "end", "iparams"],
        output_names=["sums"],
        source=_SEGSUM_SOURCE,
        ensure_row_contiguous=True,
    )


def _threads(count: int):
    count = max(count, 1)
    return (count, 1, 1), (min(256, count), 1, 1)


def _run_starts_kernel(idx, flag, size, total):
    if _USE_MLX_CLUSTER:
        return _mc.segment_starts(idx, flag, size, total)
    grid, tg = _threads(total)
    (start,) = _starts_kernel()(
        inputs=[idx, flag, mx.array([total], dtype=mx.int32)],
        output_shapes=[(size,)],
        output_dtypes=[mx.int32],
        grid=grid,
        threadgroup=tg,
        init_value=total,
    )
    return start


def _run_segsum_kernel(vals, start, end, size):
    if _USE_MLX_CLUSTER:
        return _mc.segment_sum(vals, start[:size], end[:size])
    grid, tg = _threads(size)
    (sums,) = _segsum_kernel()(
        inputs=[vals, start, end, mx.array([size], dtype=mx.int32)],
        output_shapes=[(size,)],
        output_dtypes=[mx.float32],
        grid=grid,
        threadgroup=tg,
    )
    return sums


# Tie-break hash shared by the kernels and the sort path (uint32 arithmetic
# wraps around): among equally good communities, the smallest hash wins.
_TIE_MULT = 2654435761
_TIE_HEADER = """
inline uint louvain_tie(int c, uint salt) {
    return uint(c) * 2654435761u + salt;
}
"""


_MOVE_SOURCE = """
    // One SIMD group (32 threads) per node u.
    const uint u = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const int hub = iparams[0];
    const uint n = uint(iparams[1]);
    if (u >= n) {
        return;
    }
    const int begin = rowptr[u];
    const int end = rowptr[u + 1];
    const int own = comm[u];
    if (end - begin > hub) {
        if (lane == 0) {
            out[u] = -2;  // hub: the hub kernel decides
            slack[u] = 0.0f;
        }
        return;
    }
    // Skip nodes whose neighbourhood did not change: u is active if it or a
    // neighbour changed community in the last 2 sweeps (age < 2), or if its
    // last proposed move was not applied (pending).
    bool act = pending[u] != 0 || age[u] < 2;
    if (!act) {
        bool seen = false;
        for (int j = begin + int(lane); j < end; j += 32) {
            seen = seen || age[col[j]] < 2;
        }
        act = simd_any(seen);
    }
    if (!act) {
        if (lane == 0) {
            out[u] = own;
            slack[u] = 0.0f;
        }
        return;
    }
    const int par = parity[0];
    const float g = fparams[0];
    const float ku = k[u];
    const int me = int(u);
    const int BIG = 2147483647;

    // weight from u to its own community (self arcs excluded)
    float w_own = 0.0f;
    for (int j = begin + int(lane); j < end; j += 32) {
        const int v = col[j];
        if (v != me && comm[v] == own) {
            w_own += w[j];
        }
    }
    w_own = simd_sum(w_own);
    const float stay = w_own - g * ku * (sigma[own] - ku);

    // each lane scores the communities of its neighbours; the weight to a
    // community is summed by rescanning the row: no hash table, no atomics,
    // deterministic
    // Every neighbouring community is scored; the up-down rule is applied
    // to the winner only (a node whose best community is on the wrong side
    // waits a sweep instead of taking its second best). Ties are broken by
    // a hash of the community id that changes every sweep (tiesalt), not by
    // the smallest id, which would make whole regions flood towards low ids.
    const uint salt = tiesalt[0];
    float best = -INFINITY;
    int best_c = BIG;
    uint best_h = 0xffffffffu;
    for (int j = begin + int(lane); j < end; j += 32) {
        const int v = col[j];
        if (v == me) {
            continue;
        }
        const int c = comm[v];
        if (c == own || c == best_c) {  // c == best_c: already scored
            continue;
        }
        float wc = 0.0f;
        for (int t = begin; t < end; ++t) {
            const int x = col[t];
            if (x != me && comm[x] == c) {
                wc += w[t];
            }
        }
        const float score = wc - g * ku * sigma[c];
        const uint h = louvain_tie(c, salt);
        if (score > best || (score == best && h < best_h)) {
            best = score;
            best_c = c;
            best_h = h;
        }
    }
    // best over the 32 lanes; ties go to the smallest hash
    const float bmax = simd_max(best);
    const uint hb = simd_min(best == bmax ? best_h : 0xffffffffu);
    const int bc = simd_min((best == bmax && best_h == hb) ? best_c : BIG);
    if (lane == 0) {
        const float eps = 1e-6f * (fabs(stay) + 1e-6f);
        const bool side = (par == 0) ? (bc < own) : (bc > own);
        const bool moves = bc != BIG && side && bmax > stay + eps;
        out[u] = moves ? bc : own;
        slack[u] = moves ? bmax - stay : 0.0f;  // margin of the move over staying
    }
"""


@lru_cache(maxsize=1)
def _move_kernel():
    return mx.fast.metal_kernel(
        name="louvain_local_move",
        input_names=[
            "rowptr",
            "col",
            "w",
            "comm",
            "k",
            "sigma",
            "parity",
            "fparams",
            "iparams",
            "age",
            "pending",
            "tiesalt",
        ],
        output_names=["out", "slack"],
        source=_MOVE_SOURCE,
        header=_TIE_HEADER,
        ensure_row_contiguous=True,
    )


def _all_active(n: int):
    return mx.zeros((n,), dtype=mx.int32), mx.zeros((n,), dtype=mx.int32)


def _run_move_kernel(
    rowptr,
    col,
    w,
    comm,
    k,
    sigma,
    parity,
    n,
    g,
    hub_threshold,
    age=None,
    pending=None,
    salt=None,
):
    """Proposed community of every node (``-2`` for hub rows) and the margin
    of each proposed move over staying (0 if it stays). Inactive nodes (see
    ``age`` / ``pending``) keep their community; ``None`` = all active."""
    if age is None:
        age, pending = _all_active(n)
    if salt is None:
        salt = mx.array(0, dtype=mx.uint32)
    if _USE_MLX_CLUSTER:
        return _mc.louvain_move(
            rowptr, col, w, comm, k, sigma, parity, g, hub_threshold, age, pending, salt
        )
    threads = n * 32
    out, slack = _move_kernel()(
        inputs=[
            rowptr,
            col,
            w,
            comm,
            k,
            sigma,
            parity.reshape(1),
            mx.array([g], dtype=mx.float32),
            mx.array([hub_threshold, n], dtype=mx.int32),
            age,
            pending,
            salt.reshape(1),
        ],
        output_shapes=[(n,), (n,)],
        output_dtypes=[mx.int32, mx.float32],
        grid=(threads, 1, 1),
        threadgroup=(min(256, threads), 1, 1),
    )
    return out, slack


def _metal_available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


# Hub rows: one threadgroup per row. The weight from the hub to each
# neighbouring community is accumulated in a hash table in threadgroup
# memory (cheap atomics even when many neighbours share a community). If the
# row has more distinct communities than the table holds (mostly early
# sweeps, when every node is alone) the threadgroup switches to a table in
# device memory sized 2 * degree: then the communities are many and
# contention is low. Same scores and tie-breaking as the main kernel.
_HUB_TG_SLOTS = 2048  # threadgroup hash table slots (power of two)


_HUB_THREADS = 256


_HUB_HEADER = """
inline void louvain_add_float(threadgroup atomic_uint* slot, float v) {
    uint old = atomic_load_explicit(slot, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        slot, &old, as_type<uint>(as_type<float>(old) + v),
        memory_order_relaxed, memory_order_relaxed)) {
    }
}
inline void louvain_add_float(device atomic_uint* slot, float v) {
    uint old = atomic_load_explicit(slot, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        slot, &old, as_type<uint>(as_type<float>(old) + v),
        memory_order_relaxed, memory_order_relaxed)) {
    }
}
"""


_HUB_SOURCE = """
    const uint hub_i = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const int EMPTY = -1;
    const int BIG = 2147483647;
    constexpr int NSIMD = TPB / 32;

    threadgroup atomic_int tkeys[TG_SLOTS];
    threadgroup atomic_uint tvals[TG_SLOTS];
    threadgroup atomic_int overflow;
    threadgroup atomic_int active;
    threadgroup float red_best[NSIMD];
    threadgroup int red_c[NSIMD];
    threadgroup uint red_h[NSIMD];
    threadgroup float red_own[NSIMD];

    const int u = hub_nodes[hub_i];
    const int begin = rowptr[u];
    const int end = rowptr[u + 1];
    const int own = comm[u];
    const float ku = k[u];
    const float g = fparams[0];
    const int par = parity[0];
    const int off = hub_off[hub_i];
    const int size = hub_size[hub_i];

    // skip the hub if neither it nor a neighbour changed lately (see the
    // main kernel)
    if (tid == 0) {
        atomic_store_explicit(
            &active, (pending[u] != 0 || age[u] < 2) ? 1 : 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&active, memory_order_relaxed) == 0) {
        bool seen = false;
        for (int j = begin + int(tid); j < end && !seen; j += TPB) {
            seen = age[col[j]] < 2;
        }
        if (seen) {
            atomic_store_explicit(&active, 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&active, memory_order_relaxed) == 0) {
        if (tid == 0) {
            atomic_store_explicit(&out[hub_i], own, memory_order_relaxed);
            atomic_store_explicit(&hslack[hub_i], 0.0f, memory_order_relaxed);
        }
        return;
    }

    for (int i = int(tid); i < TG_SLOTS; i += TPB) {
        atomic_store_explicit(&tkeys[i], EMPTY, memory_order_relaxed);
        atomic_store_explicit(&tvals[i], 0u, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&overflow, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. accumulate w(u, c) in the threadgroup table
    for (int j = begin + int(tid); j < end; j += TPB) {
        if (atomic_load_explicit(&overflow, memory_order_relaxed) != 0) {
            break;
        }
        const int v = col[j];
        if (v == u) {
            continue;
        }
        const int c = comm[v];
        uint h = (uint(c) * 2654435761u) & uint(TG_SLOTS - 1);
        bool placed = false;
        for (int probe = 0; probe < TG_SLOTS;) {
            int expected = EMPTY;
            if (atomic_compare_exchange_weak_explicit(
                    &tkeys[h], &expected, c,
                    memory_order_relaxed, memory_order_relaxed)
                || expected == c) {
                louvain_add_float(&tvals[h], w[j]);
                placed = true;
                break;
            }
            if (expected == EMPTY) {
                continue;  // spurious failure of the weak exchange: retry
            }
            h = (h + 1) & uint(TG_SLOTS - 1);
            ++probe;
        }
        if (!placed) {
            atomic_store_explicit(&overflow, 1, memory_order_relaxed);
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool use_dev = atomic_load_explicit(&overflow, memory_order_relaxed) != 0;

    // 2. overflow: redo it in this hub's device table (size >= 2 * degree)
    if (use_dev) {
        for (int i = int(tid); i < size; i += TPB) {
            atomic_store_explicit(&skeys[off + i], EMPTY, memory_order_relaxed);
            atomic_store_explicit(&svals[off + i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int j = begin + int(tid); j < end; j += TPB) {
            const int v = col[j];
            if (v == u) {
                continue;
            }
            const int c = comm[v];
            uint h = (uint(c) * 2654435761u) & uint(size - 1);
            while (true) {
                int expected = EMPTY;
                if (atomic_compare_exchange_weak_explicit(
                        &skeys[off + h], &expected, c,
                        memory_order_relaxed, memory_order_relaxed)
                    || expected == c) {
                    louvain_add_float(&svals[off + h], w[j]);
                    break;
                }
                if (expected != EMPTY) {
                    h = (h + 1) & uint(size - 1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 3. score every community in the table
    // same rule as the main kernel: score all, up-down on the winner only,
    // ties by a per-sweep hash
    const uint salt = tiesalt[0];
    float best = -INFINITY;
    int best_c = BIG;
    uint best_h = 0xffffffffu;
    float w_own = 0.0f;
    const int slots = use_dev ? size : TG_SLOTS;
    for (int i = int(tid); i < slots; i += TPB) {
        int c;
        float wc;
        if (use_dev) {
            c = atomic_load_explicit(&skeys[off + i], memory_order_relaxed);
            wc = as_type<float>(
                atomic_load_explicit(&svals[off + i], memory_order_relaxed));
        } else {
            c = atomic_load_explicit(&tkeys[i], memory_order_relaxed);
            wc = as_type<float>(atomic_load_explicit(&tvals[i], memory_order_relaxed));
        }
        if (c == EMPTY) {
            continue;
        }
        if (c == own) {
            w_own += wc;
            continue;
        }
        const float score = wc - g * ku * sigma[c];
        const uint h = louvain_tie(c, salt);
        if (score > best || (score == best && h < best_h)) {
            best = score;
            best_c = c;
            best_h = h;
        }
    }

    // 4. reduce over the threadgroup; ties go to the smallest hash
    const float sb = simd_max(best);
    const uint sh = simd_min(best == sb ? best_h : 0xffffffffu);
    const int sc = simd_min((best == sb && best_h == sh) ? best_c : BIG);
    const float so = simd_sum(w_own);
    if (lane == 0) {
        red_best[simd] = sb;
        red_c[simd] = sc;
        red_h[simd] = sh;
        red_own[simd] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bmax = -INFINITY;
        int bc = BIG;
        uint bh = 0xffffffffu;
        float wo = 0.0f;
        for (int s = 0; s < NSIMD; ++s) {
            wo += red_own[s];
            if (red_best[s] > bmax || (red_best[s] == bmax && red_h[s] < bh)) {
                bmax = red_best[s];
                bc = red_c[s];
                bh = red_h[s];
            }
        }
        const float stay = wo - g * ku * (sigma[own] - ku);
        const float eps = 1e-6f * (fabs(stay) + 1e-6f);
        const bool side = (par == 0) ? (bc < own) : (bc > own);
        const bool moves = bc != BIG && side && bmax > stay + eps;
        atomic_store_explicit(&out[hub_i], moves ? bc : own, memory_order_relaxed);
        atomic_store_explicit(
            &hslack[hub_i], moves ? bmax - stay : 0.0f, memory_order_relaxed);
    }
"""


@lru_cache(maxsize=1)
def _hub_kernel():
    return mx.fast.metal_kernel(
        name="louvain_hub_move",
        input_names=[
            "rowptr",
            "col",
            "w",
            "comm",
            "k",
            "sigma",
            "parity",
            "fparams",
            "hub_nodes",
            "hub_off",
            "hub_size",
            "age",
            "pending",
            "tiesalt",
        ],
        output_names=["out", "hslack", "skeys", "svals"],
        source=_HUB_SOURCE,
        header=_HUB_HEADER + _TIE_HEADER,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )


def _run_hub_kernel(
    rowptr,
    col,
    w,
    comm,
    k,
    sigma,
    parity,
    g,
    hub_nodes,
    hub_off,
    hub_size,
    scratch_total,
    tg_slots=None,
    age=None,
    pending=None,
    salt=None,
):
    """Proposed community of each hub row and its margin (``[num_hubs]``)."""
    tg_slots = _HUB_TG_SLOTS if tg_slots is None else tg_slots
    if age is None:
        age, pending = _all_active(comm.shape[0])
    if salt is None:
        salt = mx.array(0, dtype=mx.uint32)
    if _USE_MLX_CLUSTER:
        return _mc.louvain_hub(
            rowptr,
            col,
            w,
            comm,
            k,
            sigma,
            parity,
            g,
            hub_nodes,
            hub_off,
            hub_size,
            int(scratch_total),
            tg_slots,
            age,
            pending,
            salt,
        )
    h = hub_nodes.shape[0]
    total = max(int(scratch_total), 1)
    out, hslack, _, _ = _hub_kernel()(
        inputs=[
            rowptr,
            col,
            w,
            comm,
            k,
            sigma,
            parity.reshape(1),
            mx.array([g], dtype=mx.float32),
            hub_nodes,
            hub_off,
            hub_size,
            age,
            pending,
            salt.reshape(1),
        ],
        template=[("TG_SLOTS", tg_slots), ("TPB", _HUB_THREADS)],
        output_shapes=[(h,), (h,), (total,), (total,)],
        output_dtypes=[mx.int32, mx.float32, mx.int32, mx.uint32],
        grid=(h * _HUB_THREADS, 1, 1),
        threadgroup=(_HUB_THREADS, 1, 1),
    )
    return out, hslack


_DELTA_SOURCE = """
    // Change of the community totals when nodes move from old to new.
    // Only nodes that move do atomic adds, so late in a level (few movers)
    // there is almost no contention.
    const uint i = thread_position_in_grid.x;
    if (i >= uint(iparams[0])) {
        return;
    }
    const int a = old_comm[i];
    const int b = new_comm[i];
    if (a != b) {
        atomic_fetch_add_explicit(&delta[b], k[i], memory_order_relaxed);
        atomic_fetch_add_explicit(&delta[a], -k[i], memory_order_relaxed);
    }
"""


@lru_cache(maxsize=1)
def _delta_kernel():
    return mx.fast.metal_kernel(
        name="louvain_sigma_delta",
        input_names=["old_comm", "new_comm", "k", "iparams"],
        output_names=["delta"],
        source=_DELTA_SOURCE,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )


def _run_delta_kernel(old_comm, new_comm, k, n):
    if _USE_MLX_CLUSTER:
        return _mc.sigma_delta(old_comm, new_comm, k)
    grid, tg = _threads(n)
    (delta,) = _delta_kernel()(
        inputs=[old_comm, new_comm, k, mx.array([n], dtype=mx.int32)],
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
        grid=grid,
        threadgroup=tg,
        init_value=0,
    )
    return delta
