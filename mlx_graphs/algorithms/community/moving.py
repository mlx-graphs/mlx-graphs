"""Local moving: every node proposes its best neighbouring community, in
parallel, sweep after sweep.

* proposals: ``_propose_moves`` (sort backend) or ``_propose_metal``
* one sweep (``_make_sweep``): apply a fraction ``p`` of the proposals
  (up-down rule + damping), update the community totals, check the
  modularity and keep or reject the sweep, all on the device
* ``_local_moving``: sweeps until a level converges
"""

import warnings
from typing import Callable, Optional

import mlx.core as mx

from .graph import _community_totals, _compact, _group_sum_fixed, _Level
from .kernels import (
    _TIE_MULT,
    _all_active,
    _run_delta_kernel,
    _run_hub_kernel,
    _run_move_kernel,
)


def _propose_moves(
    src: mx.array,
    dst: mx.array,
    w: mx.array,
    k: mx.array,
    comm: mx.array,
    sigma: mx.array,
    parity: mx.array,
    n: int,
    g: float,
    metal: bool = False,
    salt: Optional[mx.array] = None,
):
    """Proposed community of every node for one parallel sweep, and the
    margin of the move over staying (0 if it stays). ``g = gamma / (2m)``.

    Every neighbouring community is scored and the best one wins; ties go to
    the smallest hash of the community id (``salt`` changes every sweep).
    The up-down rule is then applied to the winner only: with ``parity`` 0
    the node moves only if the winner's id is smaller than its own, with 1
    only if larger; otherwise it waits. (Restricting the candidates to one
    side instead makes nodes take their second-best community and lock it
    in, which over-merges.)"""
    if salt is None:
        salt = mx.array(0, dtype=mx.uint32)
    w = mx.where(src == dst, 0.0, w)  # self arcs never pull u away
    key = src.astype(mx.int64) * n + comm[dst].astype(mx.int64)
    keys, w_uc, valid = _group_sum_fixed(key, w, metal)
    # padding slots point at a dummy node n (row n of the [n + 1] arrays)
    node = mx.where(valid, (keys // n).astype(mx.int32), n)
    cand = (keys % n).astype(mx.int32)
    comm_x = mx.concatenate([comm, mx.array([n], dtype=mx.int32)])
    k_x = mx.concatenate([k, mx.zeros((1,), dtype=mx.float32)])
    own = comm_x[node]

    # score of staying: weight to the own community, Sigma without u
    w_own = (
        mx.zeros((n + 1,), dtype=mx.float32)
        .at[node]
        .add(mx.where(cand == own, w_uc, 0.0))[:n]
    )
    stay = w_own - g * k * (sigma[comm] - k)

    other = valid & (cand != own)
    score = mx.where(other, w_uc - g * k_x[node] * sigma[cand], -mx.inf)
    best = mx.full((n + 1,), -mx.inf, dtype=mx.float32).at[node].maximum(score)
    # ties: smallest hash (same hash as the kernels), then smallest id
    tie = other & (score == best[node])
    big = mx.array(0xFFFFFFFF, dtype=mx.uint32)
    h = cand.astype(mx.uint32) * mx.array(_TIE_MULT, dtype=mx.uint32) + salt
    h_best = (
        mx.full((n + 1,), 0xFFFFFFFF, dtype=mx.uint32)
        .at[node]
        .minimum(mx.where(tie, h, big))
    )
    tie = tie & (h == h_best[node])
    target = (
        mx.full((n + 1,), n, dtype=mx.int32).at[node].minimum(mx.where(tie, cand, n))
    )
    best, target = best[:n], target[:n]
    eps = 1e-6 * (mx.abs(stay) + 1e-6)
    side = mx.where(parity == 0, target < comm, target > comm)
    move = (target < n) & side & (best > stay + eps)
    return mx.where(move, target, comm), mx.where(move, best - stay, 0.0)


def _metal_graph(lv: "_Level", hub_threshold: int):
    """Per-level inputs of the metal backend: ``graph`` (arcs, CSR
    ``rowptr``, the hub rows and the offsets/sizes of their device hash
    tables), whether there are hubs, and the total device table size.
    At most two host syncs per level."""
    rowptr = lv.rowptr
    counts = rowptr[1:] - rowptr[:-1]
    hub_nodes = _compact(counts > hub_threshold)
    has_hubs = hub_nodes.shape[0] > 0
    if has_hubs:
        twice = mx.maximum(2 * counts[hub_nodes], 2)
        exp = mx.ceil(mx.log2(twice.astype(mx.float32))).astype(mx.int32)
        size = mx.left_shift(mx.ones_like(exp), exp)
        size = mx.where(size < twice, 2 * size, size)  # guard float rounding
        off = mx.cumsum(size) - size
        total = int(size.sum().item())
    else:
        size = off = mx.zeros((0,), dtype=mx.int32)
        total = 0
    graph = (lv.src, lv.dst, lv.w, lv.k, rowptr, hub_nodes, off, size)
    return graph, has_hubs, total


def _propose_metal(
    graph,
    comm,
    sigma,
    parity,
    n,
    g,
    hub_threshold,
    has_hubs,
    scratch_total,
    tg_slots=None,
    age=None,
    pending=None,
    salt=None,
):
    """Metal proposals and their margins: main kernel for ordinary rows, hub
    kernel for rows with more than ``hub_threshold`` arcs. Inactive nodes
    keep their community (``age`` / ``pending``; ``None`` = all active)."""
    src, dst, w, k, rowptr, hub_nodes, hub_off, hub_size = graph
    if age is None:
        age, pending = _all_active(n)
    out, slack = _run_move_kernel(
        rowptr,
        dst,
        w,
        comm,
        k,
        sigma,
        parity,
        n,
        g,
        hub_threshold,
        age,
        pending,
        salt,
    )
    if not has_hubs:
        return out, slack
    res, res_slack = _run_hub_kernel(
        rowptr,
        dst,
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
        tg_slots,
        age,
        pending,
        salt,
    )
    # hub ids are unique: an uncontended scatter
    hub_out = mx.full((n,), -3, dtype=mx.int32).at[hub_nodes].maximum(res)
    hub_slack = mx.zeros((n,), dtype=mx.float32).at[hub_nodes].add(res_slack)
    is_hub = out == -2
    return mx.where(is_hub, hub_out, out), mx.where(is_hub, hub_slack, slack)


def _safe_compile(fn: Callable) -> Callable:
    """``mx.compile(fn)``, falling back to ``fn`` (with a warning) if the
    compiled version fails on its first call."""
    compiled = mx.compile(fn)
    state = {"fn": None}

    def run(*args):
        if state["fn"] is not None:
            return state["fn"](*args)
        try:
            out = compiled(*args)
            mx.eval(out)
            state["fn"] = compiled
        except Exception as e:  # pragma: no cover - depends on MLX version
            warnings.warn(f"louvain: mx.compile failed ({e}); running uncompiled")
            state["fn"] = fn
            out = fn(*args)
        return out

    return run


# The metal kernels skip nodes whose neighbourhood did not change (see
# kernels.py): a node is re-scored if it, a neighbour, its community's total
# or a neighbour's community's total changed in the last two sweeps. (Without
# the community part, skipped nodes missed changes of the totals and
# communities over-merged: a 21k-node community on ogbn-arxiv instead of
# ~17k.) Skipping is only used on levels with at least this many nodes;
# small levels are cheap to re-score fully. On ogbn-arxiv skipping gives the
# identical partition, ~16% faster.
_SKIP_MIN_NODES = 50_000


def _make_sweep(
    n: int,
    two_m: float,
    gamma: float,
    tol: float,
    check_every: int,
    min_fraction: float,
    backend: str,
    hub_threshold: int,
    has_hubs: bool,
    scratch_total: int = 0,
    skip: bool = True,
):
    """One local-moving sweep as a pure function of arrays, compiled once per
    level (all shapes are fixed within a level).

    State: ``comm`` (partition), ``sigma`` (its community totals, updated
    incrementally), ``q`` (its modularity), ``p`` (fraction of
    the proposed moves that are applied), ``stalls`` (sweeps in a row
    without a real gain) and ``done``. The damping decision (keep the sweep
    only if the modularity did not drop) is made on the device with
    ``mx.where``, so a sweep needs no host sync.

    ``graph`` is ``(src, dst, w, k)`` for the sort backend and
    ``(src, dst, w, k, rowptr, hub_nodes, hub_off, hub_size)`` for metal.
    """
    g = gamma / two_m

    metal = backend == "metal"
    # gain per sweep below which a sweep counts as quiet
    quiet = tol / check_every

    def modularity_of(graph, comm, sigma):
        src, dst, w = graph[:3]
        inside = mx.where(comm[src] == comm[dst], w, 0.0).sum()
        return inside / two_m - gamma * (sigma * sigma).sum() / (two_m * two_m)

    def propose(graph, comm, sigma, parity, age, pending, salt):
        src, dst, w, k = graph[:4]
        if not metal:
            return _propose_moves(src, dst, w, k, comm, sigma, parity, n, g, salt=salt)
        return _propose_metal(
            graph,
            comm,
            sigma,
            parity,
            n,
            g,
            hub_threshold,
            has_hubs,
            scratch_total,
            None,
            age,
            pending,
            salt,
        )

    def sweep(
        graph, comm, sigma, q, p, stalls, done, age, cage, pending, parity, u, salt
    ):
        k = graph[3]
        # a node's best choice also depends on community totals: give each
        # node the younger of its own age and its community's age, so a
        # change of a community's total wakes its members and, through the
        # kernels' neighbour check, the nodes next to them
        eff_age = mx.minimum(age, cage[comm])
        proposal, slack = propose(graph, comm, sigma, parity, eff_age, pending, salt)
        moved = (proposal != comm) & (u < p)  # u in [0, 1): p = 1 keeps all
        candidate = mx.where(moved, proposal, comm)
        if metal:  # incremental: atomics only for the nodes that move
            sigma_new = sigma + _run_delta_kernel(comm, candidate, k, n)
        else:
            sigma_new = mx.zeros((n,), dtype=mx.float32).at[candidate].add(k)
        q_new = modularity_of(graph, candidate, sigma_new)
        accept = (q_new >= q) & ~done
        gain = q_new - q
        # activity for the next sweep (metal): nodes that changed restart
        # their age; nodes that wanted to move but did not stay pending
        changed = accept & (candidate != comm)
        age = mx.where(changed, 0, mx.minimum(age + 1, 2))
        # communities whose total changed restart their age too
        c_changed = accept & (sigma_new != sigma)
        cage = mx.where(c_changed, 0, mx.minimum(cage + 1, 2))
        if not skip:  # every node stays active
            age = mx.zeros_like(age)
        pending = (proposal != mx.where(accept, candidate, comm)).astype(mx.int32)
        comm = mx.where(accept, candidate, comm)
        sigma = mx.where(accept, sigma_new, sigma)
        q = mx.where(accept, q_new, q)
        stalls = mx.where(accept & (gain > quiet), 0, stalls + 1)
        # damp on a rejected sweep, relax on an accepted one
        p = mx.where(accept, mx.minimum(2.0 * p, 1.0), 0.5 * p)
        # two quiet sweeps in a row = both directions of the up-down rule
        done = done | ((stalls >= 2) & (p >= 1.0)) | (p < min_fraction)
        return comm, sigma, q, p, stalls, done, age, cage, pending

    return _safe_compile(sweep), modularity_of


def _local_moving(
    lv: "_Level",
    two_m: float,
    gamma: float,
    max_sweeps: int,
    tol: float,
    min_fraction: float,
    check_every: int,
    backend: str,
    hub_threshold: int,
    stats: Optional[dict] = None,
    start: Optional[mx.array] = None,
) -> mx.array:
    """Local moving phase of one level, from ``start`` (labels in
    ``[0, n)``; every node alone if ``None``). Returns the partition."""
    if backend == "metal":
        graph, has_hubs, scratch_total = _metal_graph(lv, hub_threshold)
    else:
        graph, has_hubs, scratch_total = (lv.src, lv.dst, lv.w, lv.k), False, 0
    sweep, modularity_of = _make_sweep(
        lv.n,
        two_m,
        gamma,
        tol,
        check_every,
        min_fraction,
        backend,
        hub_threshold,
        has_hubs,
        scratch_total,
        lv.n >= _SKIP_MIN_NODES,
    )
    if start is None:
        comm = mx.arange(lv.n, dtype=mx.int32)
        sigma = lv.k  # every node starts alone: totals = degrees
    else:
        comm = start
        sigma = _community_totals(start, lv.k, lv.n, backend == "metal")
    q = modularity_of(graph, comm, sigma)
    q_checked = float(q.item())
    p = mx.array(1.0, dtype=mx.float32)
    stalls = mx.array(0, dtype=mx.int32)
    done = mx.array(False)
    # every node and community starts active (age 0); see the metal kernels
    age, pending = _all_active(lv.n)
    cage = mx.zeros((lv.n,), dtype=mx.int32)
    parities = (mx.array(0, dtype=mx.int32), mx.array(1, dtype=mx.int32))
    for i in range(max_sweeps):
        u = mx.random.uniform(shape=(lv.n,))
        # tie-break salt for this sweep
        salt = mx.random.randint(0, 2**31 - 1, shape=()).astype(mx.uint32)
        comm, sigma, q, p, stalls, done, age, cage, pending = sweep(
            graph,
            comm,
            sigma,
            q,
            p,
            stalls,
            done,
            age,
            cage,
            pending,
            parities[i % 2],
            u,
            salt,
        )
        mx.async_eval(comm, sigma, q, p, stalls, done)  # GPU runs while we queue
        if stats is not None:
            stats["sweeps"] = stats.get("sweeps", 0) + 1
        # host sync only every `check_every` sweeps; after `done` the extra
        # sweeps of a chunk change nothing (`accept` is false). A level also
        # ends when a whole window of sweeps gained less than `tol`.
        if (i + 1) % check_every == 0 or i + 1 == max_sweeps:
            mx.eval(q, done)
            q_now = float(q.item())
            if bool(done.item()) or q_now - q_checked < tol:
                break
            q_checked = q_now
    return comm
