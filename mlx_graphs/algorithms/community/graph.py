"""How a graph is stored, and the sorted-group sums everything else uses.

A graph level is a list of *arcs* ``(src, dst, w)`` sorted by ``(src, dst)``:
each undirected edge is two arcs, and in aggregated graphs a super-node has a
self arc of twice its internal weight, so ``k[u]`` (sum of ``u``'s arcs) and
``2m = sum(k)`` stay the same at every level.

Sums over groups of equal keys are done on *sorted* data: each group is a
contiguous range, summed by one thread (metal), instead of a scatter-add
where many threads would queue on the same slot.
"""

from typing import NamedTuple, Optional

import mlx.core as mx

from .kernels import _run_segsum_kernel, _run_starts_kernel


class _Level(NamedTuple):
    src: mx.array  # int32 [A], sorted by (src, dst)
    dst: mx.array  # int32 [A]
    w: mx.array  # float32 [A]
    k: mx.array  # float32 [n], weighted degree
    n: int
    rowptr: mx.array  # int32 [n + 1], CSR row pointers of src


def _seg_starts(idx, flag, size: int, total: int, metal: bool):
    """``start[idx[i]] = i`` for every ``i`` with ``flag[i]``; other slots get
    ``total``. ``idx`` is non-decreasing, so flagged entries never collide."""
    if metal:
        return _run_starts_kernel(idx, flag, size, total)
    buf = mx.full((size + 1,), total, dtype=mx.int32)
    buf[mx.where(flag, idx, size)] = mx.arange(total, dtype=mx.int32)
    return buf[:size]


def _seg_sums(vals, seg, start, end, size: int, metal: bool):
    """Sum of ``vals`` over each contiguous range ``[start[j], end[j])``
    (``seg`` gives the range of each element, for the scatter fallback)."""
    if metal:
        return _run_segsum_kernel(vals, start, end, size)
    return mx.zeros((size,), dtype=mx.float32).at[seg].add(vals)


def _rowptr(src: mx.array, n: int, metal: bool) -> mx.array:
    """CSR row pointers of a sorted ``src`` (empty rows included)."""
    a = src.shape[0]
    if a == 0:
        return mx.zeros((n + 1,), dtype=mx.int32)
    flag = mx.concatenate([mx.array([True]), src[1:] != src[:-1]])
    start = _seg_starts(src, flag, n + 1, a, metal)
    # empty rows start where the next non-empty row starts
    return mx.cummin(start, reverse=True)


def _row_sums(vals, src, rowptr, n: int, metal: bool):
    return _seg_sums(vals, src, rowptr[:-1], rowptr[1:], n, metal)


def _group_sum(key: mx.array, w: mx.array, metal: bool = False):
    """Sorts by ``key`` and sums ``w`` per distinct key. Returns the distinct
    keys (increasing), their sums and their counts."""
    if key.size == 0:
        empty = mx.zeros((0,), dtype=mx.float32)
        return key, empty, empty
    a = key.shape[0]
    order = mx.argsort(key)
    key_s = key[order]
    flag = mx.concatenate([mx.array([True]), key_s[1:] != key_s[:-1]])
    seg = mx.cumsum(flag.astype(mx.int32)) - 1
    s = int(seg[-1].item()) + 1
    start = _seg_starts(seg, flag, s, a, metal)
    end = mx.concatenate([start[1:], mx.array([a], dtype=mx.int32)])
    sums = _seg_sums(w[order], seg, start, end, s, metal)
    counts = (end - start).astype(mx.float32)
    # GPU scatter has no int64 support, so the int64 keys are gathered
    return key_s[start], sums, counts


def _prepare(
    edge_index: mx.array,
    edge_weight: Optional[mx.array],
    num_nodes: Optional[int],
    metal: bool = False,
) -> _Level:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    # one host sync for both bounds; ids outside [0, n) would decode to wrong
    # edges (keys // n, keys % n) and index past the per-node buffers
    lo, hi = (
        mx.stack([edge_index.min(), edge_index.max()]).tolist()
        if edge_index.size
        else (0, -1)
    )
    if num_nodes is None:
        num_nodes = hi + 1
    n = int(num_nodes)
    if lo < 0 or hi >= n:
        raise ValueError(
            f"edge_index has node ids in [{lo}, {hi}], outside [0, {n}) "
            f"(num_nodes={n})"
        )
    u = edge_index[0].astype(mx.int64)
    v = edge_index[1].astype(mx.int64)
    if edge_weight is None:
        w = mx.ones(u.shape, dtype=mx.float32)
    else:
        w = edge_weight.reshape(-1).astype(mx.float32)
    # self-loops get weight 0: they stay as harmless zero arcs
    w = mx.where(u == v, 0.0, w)
    # both directions, then merge duplicates with the mean weight
    key = mx.concatenate([u * n + v, v * n + u])
    keys, sums, counts = _group_sum(key, mx.concatenate([w, w]), metal)
    weights = sums / mx.maximum(counts, 1.0)
    src = (keys // n).astype(mx.int32)
    dst = (keys % n).astype(mx.int32)
    rowptr = _rowptr(src, n, metal)
    k = _row_sums(weights, src, rowptr, n, metal)
    return _Level(src, dst, weights, k, n, rowptr)


def _relabel(comm: mx.array, n: int):
    """Relabels community ids (in ``[0, n)``) to ``0..C-1``, keeping order.
    Returns ``(C, new_comm)``."""
    used = mx.zeros((n,), dtype=mx.int32).at[comm].maximum(1)
    new_id = mx.cumsum(used) - 1
    return int(used.sum().item()), new_id[comm]


def _group_sums_fixed(key: mx.array, values, metal: bool = False):
    """Like :func:`_group_sum`, for several value arrays at once (one sort),
    and with no host sync: the outputs have one slot per input element
    (static shape). Slots past the number of distinct keys are padding:
    ``valid`` is false there and their sums are 0."""
    a = key.shape[0]
    order = mx.argsort(key)
    key_s = key[order]
    flag = mx.concatenate([mx.array([True]), key_s[1:] != key_s[:-1]])
    seg = mx.cumsum(flag.astype(mx.int32)) - 1
    start = _seg_starts(seg, flag, a, a, metal)  # padding slots: start = a
    end = mx.concatenate([start[1:], mx.array([a], dtype=mx.int32)])
    sums = [_seg_sums(v[order], seg, start, end, a, metal) for v in values]
    valid = start < a
    return key_s[mx.minimum(start, a - 1)], sums, valid


def _group_sum_fixed(key: mx.array, w: mx.array, metal: bool = False):
    """:func:`_group_sums_fixed` for one value array."""
    keys, (sums,), valid = _group_sums_fixed(key, (w,), metal)
    return keys, sums, valid


def _compact(mask: mx.array) -> mx.array:
    """Indices where ``mask`` is true, on device (prefix sum + scatter)."""
    pos = mx.cumsum(mask.astype(mx.int32)) - 1
    count = int(mask.astype(mx.int32).sum().item())
    buf = mx.zeros((count + 1,), dtype=mx.int32)
    buf[mx.where(mask, pos, count)] = mx.arange(mask.shape[0], dtype=mx.int32)
    return buf[:count]


def _community_totals(labels: mx.array, vals: mx.array, n: int, metal: bool):
    """``out[c] = sum(vals[labels == c])`` for labels in ``[0, n)``. Sorts the
    labels and sums contiguous ranges, so big communities do not serialise
    on atomics (metal)."""
    keys, sums, _ = _group_sum(labels.astype(mx.int64), vals, metal)
    out = mx.zeros((n,), dtype=mx.float32)
    out[keys.astype(mx.int32)] = sums  # distinct keys: plain scatter
    return out


def _aggregate(lv: _Level, comm: mx.array, c: int, metal: bool = False) -> _Level:
    """Merges each community (ids ``0..c-1``) into one node. All arcs inside
    a community become its self arc; with ``metal`` the merge sums contiguous
    sorted ranges instead of contended scatter-adds."""
    key = comm[lv.src].astype(mx.int64) * c + comm[lv.dst].astype(mx.int64)
    keys, w, _ = _group_sum(key, lv.w, metal)
    src = (keys // c).astype(mx.int32)
    dst = (keys % c).astype(mx.int32)
    rowptr = _rowptr(src, c, metal)
    k = _row_sums(w, src, rowptr, c, metal)
    return _Level(src, dst, w, k, c, rowptr)


def _split_disconnected(lv: _Level, membership: mx.array) -> mx.array:
    """Splits every community into its connected pieces (``0..C-1`` labels).

    A community whose nodes are not all connected to each other is worth
    splitting: no edge joins the pieces, so separating them always raises
    the modularity. Parallel moves (and Louvain's known flaw) can leave such
    communities behind; this final pass removes them.

    Connected pieces come from min-label propagation over the arcs that stay
    inside a community, with pointer jumping (``label = label[label]``) so it
    needs about as many rounds as the pieces are deep, not wide.
    """
    n = lv.n
    label = mx.arange(n, dtype=mx.int32)
    inside = membership[lv.src] == membership[lv.dst]
    while True:
        nb = (
            mx.full((n,), n, dtype=mx.int32)
            .at[lv.src]
            .minimum(mx.where(inside, label[lv.dst], n))
        )
        new = mx.minimum(label, nb)
        new = mx.minimum(new, new[new])  # pointer jumping
        if not bool((new != label).any().item()):
            break
        label = new
    _, out = _relabel(label, n)
    return out
