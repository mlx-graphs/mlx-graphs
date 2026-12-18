"""Public entry point :func:`louvain`: local moving and aggregation, repeated
level by level, then a final split of communities that are in pieces."""

from typing import Literal, NamedTuple, Optional

import mlx.core as mx

from .graph import (
    _aggregate,
    _community_totals,
    _prepare,
    _relabel,
    _split_disconnected,
)
from .kernels import _metal_available
from .modularity import _level_modularity
from .moving import _local_moving


class LouvainResult(NamedTuple):
    """Output of :func:`louvain`.

    Attributes:
        membership: ``int32 [num_nodes]`` community of each node, ``0..C-1``.
        modularity: modularity of ``membership``.
        num_levels: number of aggregation levels that merged something.
        num_sweeps: total number of local-moving sweeps over all levels.
    """

    membership: mx.array
    modularity: float
    num_levels: int
    num_sweeps: int = 0


def louvain(
    edge_index: mx.array,
    edge_weight: Optional[mx.array] = None,
    num_nodes: Optional[int] = None,
    resolution: float = 1.0,
    max_levels: int = 20,
    max_sweeps: int = 100,
    tol: float = 1e-5,
    min_fraction: float = 1.0 / 64,
    check_every: int = 4,
    backend: Literal["auto", "sort", "metal"] = "auto",
    hub_threshold: int = 256,
    seed: Optional[int] = None,
) -> LouvainResult:
    r"""Communities of an undirected graph with a parallel Louvain method
    (`Blondel et al., 2008 <https://arxiv.org/abs/0803.0476>`_).

    Every level, all nodes move in parallel to the neighbouring community
    that raises the modularity most (local moving), then each community is
    merged into one node (aggregation); levels repeat until nothing merges.
    Communities that end up in disconnected pieces are split at the end,
    which can only raise the modularity. See
    :mod:`mlx_graphs.algorithms.community` for the details.

    Args:
        edge_index: ``[2, num_edges]`` edges, read as undirected: ``(u, v)``
            and ``(v, u)`` are the same edge, duplicates are merged and
            self-loops are ignored.
        edge_weight: optional ``[num_edges]`` non-negative weights.
        num_nodes: number of nodes (inferred if ``None``).
        resolution: modularity resolution :math:`\gamma`; larger values give
            more, smaller communities.
        max_levels: maximum number of aggregation levels.
        max_sweeps: maximum number of local-moving sweeps per level.
        tol: a level ends when ``check_every`` sweeps in a row improve the
            modularity by less than this in total, or after two sweeps in a
            row that each improve it by less than ``tol / check_every``.
        min_fraction: a level also ends when damping has cut the fraction of
            applied moves below this.
        check_every: the host checks for convergence every this many sweeps;
            in between, sweeps run without any host sync.
        backend: ``"metal"`` (custom kernels, Apple GPU), ``"sort"`` (plain
            MLX, any device) or ``"auto"`` (metal when the default device is
            an Apple GPU).
        hub_threshold: with the metal backend, nodes with more arcs than this
            use the hub kernel (one threadgroup per node).
        seed: seed of the random choices (``mx.random``).

    Returns:
        A :class:`LouvainResult`.

    Example:

    .. code-block:: python

        import mlx.core as mx
        from mlx_graphs.algorithms.community import louvain

        # two triangles joined by one edge
        edge_index = mx.array([[0, 0, 1, 2, 3, 3, 4], [1, 2, 2, 3, 4, 5, 5]])
        res = louvain(edge_index)
        res.membership  # array([0, 0, 0, 1, 1, 1], dtype=int32)
        res.modularity  # 0.357...
    """
    if backend == "auto":
        backend = "metal" if _metal_available() else "sort"
    if backend == "metal" and not _metal_available():
        raise RuntimeError("backend='metal' needs an Apple GPU (mx.gpu)")
    if backend not in ("sort", "metal"):
        raise ValueError(f"unknown backend {backend!r}")
    if seed is not None:
        mx.random.seed(seed)
    metal = backend == "metal"

    lv = lv0 = _prepare(edge_index, edge_weight, num_nodes, metal)
    n0 = lv0.n
    two_m = float(lv0.k.sum().item())
    membership = mx.arange(n0, dtype=mx.int32)
    if n0 == 0 or two_m == 0:
        return LouvainResult(membership, 0.0, 0)

    stats: dict = {}
    levels = 0
    for _ in range(max_levels):
        part = _local_moving(
            lv,
            two_m,
            resolution,
            max_sweeps,
            tol,
            min_fraction,
            check_every,
            backend,
            hub_threshold,
            stats,
        )
        c, part = _relabel(part, lv.n)
        if c == lv.n:  # every node alone: nothing left to merge
            break
        membership = part[membership]
        lv = _aggregate(lv, part, c, metal)
        levels += 1

    # communities in pieces: split them (this can only raise the modularity)
    membership = _split_disconnected(lv0, membership)
    sigma = _community_totals(membership, lv0.k, n0, metal)
    q = float(_level_modularity(lv0, membership, two_m, resolution, sigma).item())
    return LouvainResult(membership, q, levels, stats.get("sweeps", 0))
