"""Community detection with modularity maximization (parallel Louvain).

Everything here runs on MLX arrays, so on Apple silicon the whole algorithm
stays on the GPU: there are no per-level copies to NumPy. The only host
syncs are scalars (segment counts, convergence checks).

Graph convention
----------------
``edge_index`` is read as an *undirected* graph. ``(u, v)`` and ``(v, u)``
are the same edge, so both the PyG style (both directions stored) and a
plain edge list (one direction) give the same result. Duplicate arcs are
merged with the mean of their weights. Self-loops in the input are ignored.

Internally a graph is a list of *arcs* ``(src, dst, w)`` sorted by
``(src, dst)``. Each undirected edge is two arcs. In aggregated graphs a
super-node has a self arc whose weight is twice its internal edge weight, so
``k[u] = sum of the weights of u's arcs`` holds at every level and
``2m = sum(k)`` stays constant.

Algorithm
---------
:func:`louvain` alternates the two classic phases:

1. **Local moving**, for all nodes in parallel. For node ``u`` in community
   ``a`` and a neighbouring community ``c`` the (scaled) gain is

   ``score(c) = w(u, c) - gamma * k_u * Sigma_c / (2m)``

   where ``w(u, c)`` is the weight from ``u`` to ``c`` and ``Sigma_c`` the
   total degree of ``c`` (without ``u`` when ``c == a``). The weights
   ``w(u, c)`` come from one sort of the arcs by ``(src, comm[dst])`` and a
   segmented sum. Each node finds its best community (ties broken by a
   hash of the community id that changes every sweep, so no region floods
   towards low ids) and proposes it if that beats staying. Two safeguards
   make the parallel moves converge:

   * *up-down rule* (as in cuGraph and Grappolo): on even sweeps a node
     moves only if its best community has a smaller id than its own, on odd
     sweeps only if larger; otherwise it waits. Two neighbours never swap
     with each other, and nobody settles for a second-best community.
   * *damping*: all nodes decide with the same, stale ``Sigma``, so many can
     pile into one community at once. If a sweep lowers the modularity it is
     rejected and the next sweeps only apply a random fraction ``p`` of the
     proposed moves (``p`` halves on every rejection, doubles on success).

2. **Aggregation**: communities are relabelled ``0..C-1`` with a prefix sum
   and merged into super-nodes with a sort and a segmented sum.

Levels repeat until nothing merges. Finally, communities whose nodes are not
all connected to each other are split into their connected pieces (no edge
joins the pieces, so this always raises the modularity).

Sums over groups of equal keys run on *sorted* data: each group is a
contiguous range, summed by one thread. Scatter-adds where many threads hit
the same slot serialise on Apple GPUs (145k float adds into one slot take
~800 ms, into distinct slots ~0.3 ms), and merging communities is exactly
that pattern.

Backends for the moving phase
-----------------------------
* ``"sort"``: pure MLX, any device. Each sweep sorts all arcs.
* ``"metal"``: a custom Metal kernel (``mx.fast.metal_kernel``), Apple GPU
  only. One SIMD group (32 threads) per node scores the communities of the
  node's neighbours without any sort; the weight to a community is summed by
  rescanning the node's row, ``O(deg^2 / 32)`` per node. Rows with more than
  ``hub_threshold`` arcs ("hubs") go to a second kernel instead: one
  threadgroup per hub, with a hash table of community weights in threadgroup
  memory. Same scores and tie-breaking as the sort backend. To make late
  sweeps cheap, both kernels skip *inactive* nodes: a node is re-scored only
  if it or a neighbour changed community, or the total of its community or
  of a neighbour's community changed, in the last two sweeps, or if its last
  proposed move was not applied. Skipping is only used on levels with at
  least 50,000 nodes, where it saves most of the time.

Modules
-------
* ``api``: :func:`louvain` and its level loop
* ``modularity``: :func:`modularity`
* ``moving``: local moving (proposals, sweeps, damping, stopping)
* ``graph``: graph storage, sorted-group sums, aggregation
* ``kernels``: the Metal kernels
"""

from .api import LouvainResult, louvain
from .modularity import modularity

__all__ = ["LouvainResult", "louvain", "modularity"]
