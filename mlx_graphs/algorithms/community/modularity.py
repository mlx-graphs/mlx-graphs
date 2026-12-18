"""Modularity of a partition: actual minus expected internal edges."""

from typing import Optional

import mlx.core as mx

from .graph import _Level, _prepare, _relabel


def _level_modularity(
    lv: _Level,
    comm: mx.array,
    two_m: float,
    gamma: float,
    sigma: Optional[mx.array] = None,
):
    inside = mx.where(comm[lv.src] == comm[lv.dst], lv.w, 0.0).sum()
    if sigma is None:
        sigma = mx.zeros((lv.n,), dtype=mx.float32).at[comm].add(lv.k)
    return inside / two_m - gamma * (sigma * sigma).sum() / (two_m * two_m)


def modularity(
    edge_index: mx.array,
    communities: mx.array,
    edge_weight: Optional[mx.array] = None,
    num_nodes: Optional[int] = None,
    resolution: float = 1.0,
) -> float:
    r"""Modularity of a partition of an undirected graph.

    .. math::
        Q = \frac{1}{2m} \sum_{ij} \left(A_{ij} - \gamma \frac{k_i k_j}{2m}
        \right) \delta(c_i, c_j)

    Same value as ``igraph.Graph.modularity`` on the same undirected graph.

    Args:
        edge_index: ``[2, num_edges]`` edges, read as undirected (see the
            module docstring).
        communities: ``[num_nodes]`` community id of each node, in
            ``[0, num_nodes)``.
        edge_weight: optional ``[num_edges]`` non-negative weights.
        num_nodes: number of nodes (``len(communities)`` if ``None``).
        resolution: :math:`\gamma`. Larger values favour smaller communities.
    """
    comm = communities.reshape(-1).astype(mx.int32)
    if num_nodes is None:
        num_nodes = comm.shape[0]
    lv = _prepare(edge_index, edge_weight, num_nodes)
    if comm.shape[0] != lv.n:
        raise ValueError(
            f"communities has {comm.shape[0]} entries, expected one per node "
            f"({lv.n})"
        )
    if comm.size:
        lo, hi = mx.stack([comm.min(), comm.max()]).tolist()
        if lo < 0 or hi >= lv.n:
            raise ValueError(
                f"community ids must be in [0, {lv.n}), found [{lo}, {hi}]"
            )
    two_m = float(lv.k.sum().item())
    if two_m == 0:
        return 0.0
    _, comm = _relabel(comm, lv.n)
    return float(_level_modularity(lv, comm, two_m, resolution).item())
