import mlx.core as mx
import numpy as np
import pytest

from mlx_graphs.algorithms.community import graph as G
from mlx_graphs.algorithms.community import kernels as K
from mlx_graphs.algorithms.community import louvain, modularity
from mlx_graphs.algorithms.community import moving as M

# two triangles joined by the edge 2-3
TWO_TRIANGLES = mx.array([[0, 0, 1, 2, 3, 3, 4], [1, 2, 2, 3, 4, 5, 5]])


def _symmetric(edge_index: mx.array) -> mx.array:
    return mx.concatenate([edge_index, edge_index[::-1]], axis=1)


def _planted_partition(num_blocks, block_size, p_in, p_out, seed=0):
    rng = np.random.default_rng(seed)
    n = num_blocks * block_size
    block = np.arange(n) // block_size
    iu, ju = np.triu_indices(n, k=1)
    p = np.where(block[iu] == block[ju], p_in, p_out)
    keep = rng.random(iu.size) < p
    return mx.array(np.stack([iu[keep], ju[keep]])), block


def test_modularity_two_triangles():
    # worked example: 2 * (3/7 - (7/14)^2)
    expected = 2 * (3 / 7 - 0.25)
    q = modularity(TWO_TRIANGLES, mx.array([0, 0, 0, 1, 1, 1]))
    assert q == pytest.approx(expected, abs=1e-6)
    # one community never scores above 0
    assert modularity(TWO_TRIANGLES, mx.zeros((6,), dtype=mx.int32)) == pytest.approx(
        0.0, abs=1e-6
    )


def test_modularity_direction_and_duplicates_do_not_matter():
    comm = mx.array([0, 0, 0, 1, 1, 1])
    q = modularity(TWO_TRIANGLES, comm)
    assert modularity(_symmetric(TWO_TRIANGLES), comm) == pytest.approx(q, abs=1e-6)
    assert modularity(TWO_TRIANGLES[::-1], comm) == pytest.approx(q, abs=1e-6)


def test_modularity_ignores_self_loops_and_arbitrary_labels():
    comm = mx.array([0, 0, 0, 1, 1, 1])
    q = modularity(TWO_TRIANGLES, comm)
    loops = mx.concatenate([TWO_TRIANGLES, mx.array([[0, 4], [0, 4]])], axis=1)
    assert modularity(loops, comm) == pytest.approx(q, abs=1e-6)
    assert modularity(TWO_TRIANGLES, mx.array([5, 5, 5, 2, 2, 2])) == pytest.approx(
        q, abs=1e-6
    )


def test_modularity_rejects_out_of_range_communities():
    with pytest.raises(ValueError, match="community ids"):
        modularity(TWO_TRIANGLES, mx.array([0, 0, 0, 6, 6, 6]))
    with pytest.raises(ValueError, match="community ids"):
        modularity(TWO_TRIANGLES, mx.array([-1, -1, -1, 5, 5, 5]))
    with pytest.raises(ValueError, match="entries"):
        modularity(TWO_TRIANGLES, mx.array([0, 0, 0, 1]), num_nodes=6)


@pytest.mark.parametrize("backend", ["sort", "metal"])
def test_louvain_rejects_out_of_range_edge_index(backend):
    if backend == "metal" and not mx.metal.is_available():
        pytest.skip("needs Metal")
    with pytest.raises(ValueError, match="outside"):
        louvain(TWO_TRIANGLES, num_nodes=4, backend=backend)
    with pytest.raises(ValueError, match="outside"):
        louvain(mx.array([[0, 1, -1], [1, 2, 0]]), num_nodes=3, backend=backend)


def test_modularity_weighted():
    # heavier bridge lowers the modularity of the two-triangle split
    w = mx.array([1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0])
    comm = mx.array([0, 0, 0, 1, 1, 1])
    m = 9.0
    expected = 2 * (3 / m - (9 / 18) ** 2)
    assert modularity(TWO_TRIANGLES, comm, edge_weight=w) == pytest.approx(
        expected, abs=1e-6
    )


def test_louvain_two_triangles():
    res = louvain(TWO_TRIANGLES)
    assert res.membership.tolist() == [0, 0, 0, 1, 1, 1]
    assert res.modularity == pytest.approx(2 * (3 / 7 - 0.25), abs=1e-6)


def test_louvain_recovers_planted_partition():
    edge_index, block = _planted_partition(8, 40, p_in=0.3, p_out=0.005)
    res = louvain(edge_index, seed=0)
    membership = np.array(res.membership)
    # every block maps to exactly one community and vice versa
    pairs = set(zip(block.tolist(), membership.tolist()))
    assert len(pairs) == 8
    assert len(set(membership.tolist())) == 8
    q_planted = modularity(edge_index, mx.array(block))
    assert res.modularity >= q_planted - 1e-6


def test_louvain_reported_modularity_is_exact():
    edge_index, _ = _planted_partition(5, 30, p_in=0.2, p_out=0.02, seed=1)
    res = louvain(edge_index, seed=0)
    q = modularity(edge_index, res.membership)
    assert res.modularity == pytest.approx(q, abs=1e-5)
    # labels are consecutive
    c = int(res.membership.max().item()) + 1
    assert sorted(set(np.array(res.membership).tolist())) == list(range(c))


def test_louvain_isolated_nodes_and_empty_graph():
    res = louvain(TWO_TRIANGLES, num_nodes=8)
    m = res.membership.tolist()
    assert len(m) == 8 and m[6] != m[7] and m[6] not in m[:6]
    empty = louvain(mx.zeros((2, 0), dtype=mx.int32), num_nodes=3)
    assert empty.membership.tolist() == [0, 1, 2]
    assert empty.modularity == 0.0


def test_louvain_resolution():
    edge_index, _ = _planted_partition(4, 30, p_in=0.3, p_out=0.02, seed=2)
    few = louvain(edge_index, resolution=0.1, seed=0).membership
    many = louvain(edge_index, resolution=3.0, seed=0).membership
    assert int(few.max().item()) < int(many.max().item())


def test_louvain_matches_igraph_quality():
    ig = pytest.importorskip("igraph")
    g = ig.Graph.Famous("Zachary")
    edge_index = mx.array(np.array(g.get_edgelist()).T)
    res = louvain(edge_index, seed=0)
    # same value as igraph's own modularity for our partition
    assert res.modularity == pytest.approx(
        g.modularity(np.array(res.membership).tolist()), abs=1e-5
    )
    # within 2% of igraph's Louvain on Zachary's karate club
    assert res.modularity >= 0.98 * g.modularity(g.community_multilevel())


# ---------------------------------------------------------------------------
# Connected communities
# ---------------------------------------------------------------------------


def _disconnected_communities(edge_index, membership):
    """Number of communities whose nodes do not form one connected piece."""
    e = np.array(edge_index)
    m = np.array(membership)
    keep = m[e[0]] == m[e[1]]
    parent = np.arange(m.size)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(e[0][keep], e[1][keep]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(x) for x in range(m.size)])
    pieces = {}
    for c, r in zip(m.tolist(), roots.tolist()):
        pieces.setdefault(c, set()).add(r)
    return sum(len(v) > 1 for v in pieces.values())


def test_split_disconnected_separates_pieces_and_raises_modularity():
    # one "community" holding both triangles (no edge between them) and an
    # isolated pair: splitting must give 3 connected communities
    edge_index = mx.array([[0, 0, 1, 3, 3, 4, 6], [1, 2, 2, 4, 5, 5, 7]])
    membership = mx.array([0, 0, 0, 0, 0, 0, 1, 1])
    lv = G._prepare(edge_index, None, 8)
    split = np.array(G._split_disconnected(lv, membership))
    assert len(set(split.tolist())) == 3
    assert split[0] == split[1] == split[2] != split[3] == split[4] == split[5]
    assert modularity(edge_index, mx.array(split)) > modularity(edge_index, membership)


def test_louvain_communities_are_connected():
    rng = np.random.default_rng(11)
    n = 1500
    u = rng.integers(0, n, 3000)
    v = (u + rng.geometric(0.02, 3000)) % n  # mostly local edges
    hubs = rng.integers(0, n, 40)
    u = np.concatenate([u, hubs, rng.integers(0, n, 400)])
    v = np.concatenate([v, rng.integers(0, n, 40), rng.integers(0, 20, 400)])
    edge_index = mx.array(np.stack([u, v]))
    res = louvain(edge_index, num_nodes=n, seed=0)
    assert _disconnected_communities(edge_index, res.membership) == 0


# ---------------------------------------------------------------------------
# Metal backend
# ---------------------------------------------------------------------------

HAS_METAL = K._metal_available()
needs_metal = pytest.mark.skipif(not HAS_METAL, reason="needs an Apple GPU")
HAS_MLX_CLUSTER = K._mc is not None

# Kernel implementations: the precompiled mlx_cluster ops (CPU or GPU) and the
# mx.fast.metal_kernel fallback (GPU only). On a Mac with a recent
# mlx_cluster both run, which checks one against the other via the sort path.
_IMPLS = [
    pytest.param(
        "mlx_cluster",
        marks=pytest.mark.skipif(not HAS_MLX_CLUSTER, reason="mlx_cluster too old"),
    ),
    pytest.param(
        "jit", marks=pytest.mark.skipif(not HAS_METAL, reason="needs an Apple GPU")
    ),
]


@pytest.fixture(params=_IMPLS)
def kernel_impl(request, monkeypatch):
    monkeypatch.setattr(K, "_USE_MLX_CLUSTER", request.param == "mlx_cluster")
    return request.param


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        louvain(TWO_TRIANGLES, backend="cuda")


@pytest.mark.skipif(HAS_METAL, reason="Metal is available")
def test_metal_backend_without_gpu_raises():
    with pytest.raises(RuntimeError):
        louvain(TWO_TRIANGLES, backend="metal")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("tg_slots", [2048, 8])  # 8: hubs overflow to device
def test_metal_proposals_match_sort(kernel_impl, weighted, tg_slots):
    rng = np.random.default_rng(3)
    n = 400
    u = rng.integers(0, n, 2000)
    v = rng.integers(0, n, 2000)
    # nodes 0, 1, 2 are hubs, so the hub kernel runs too
    for hub in (0, 1, 2):
        u = np.concatenate([u, np.full(300, hub)])
        v = np.concatenate([v, rng.integers(3, n, 300)])
    w = mx.array(rng.integers(1, 4, u.size).astype(np.float32)) if weighted else None
    lv = G._prepare(mx.array(np.stack([u, v])), w, n, metal=True)
    comm = mx.array(rng.integers(0, 60, n).astype(np.int32))
    sigma = mx.zeros((n,)).at[comm].add(lv.k)
    g = 1.0 / float(lv.k.sum().item())
    graph, has_hubs, total = M._metal_graph(lv, 64)
    assert has_hubs
    for par in (0, 1):
        parity = mx.array(par, dtype=mx.int32)
        ref, ref_slack = M._propose_moves(
            lv.src, lv.dst, lv.w, lv.k, comm, sigma, parity, n, g
        )
        out, slack = M._propose_metal(
            graph, comm, sigma, parity, n, g, 64, has_hubs, total, tg_slots
        )
        # same scores and tie-breaking; allow a few nodes of float rounding
        # (hub weights are summed with atomics, in no fixed order)
        same = np.array(out) == np.array(ref)
        assert (~same).sum() <= 3
        assert np.allclose(np.array(slack)[same], np.array(ref_slack)[same], atol=1e-3)


def test_metal_skips_inactive_nodes(kernel_impl):
    rng = np.random.default_rng(8)
    n = 300
    u = rng.integers(0, n, 1200)
    v = rng.integers(0, n, 1200)
    u = np.concatenate([u, np.zeros(200, dtype=np.int64)])  # node 0: hub
    v = np.concatenate([v, rng.integers(1, n, 200)])
    lv = G._prepare(mx.array(np.stack([u, v])), None, n, metal=True)
    comm = mx.array(rng.integers(0, 50, n).astype(np.int32))
    sigma = mx.zeros((n,)).at[comm].add(lv.k)
    g = 1.0 / float(lv.k.sum().item())
    graph, has_hubs, total = M._metal_graph(lv, 64)
    age = mx.array(np.where(rng.random(n) < 0.05, 0, 2).astype(np.int32))
    pending = mx.array((rng.random(n) < 0.05).astype(np.int32))
    young = np.array(age) < 2
    nb_young = np.zeros(n, dtype=bool)
    np.logical_or.at(nb_young, np.array(lv.src), young[np.array(lv.dst)])
    active = (np.array(pending) != 0) | young | nb_young
    assert (~active).sum() > 0
    parity = mx.array(0, dtype=mx.int32)
    ref, _ = M._propose_moves(lv.src, lv.dst, lv.w, lv.k, comm, sigma, parity, n, g)
    ref = np.where(active, np.array(ref), np.array(comm))
    out, _ = M._propose_metal(
        graph, comm, sigma, parity, n, g, 64, has_hubs, total, None, age, pending
    )
    assert (np.array(out) != ref).sum() <= 3


def test_metal_prepare_and_aggregate_match_scatter(kernel_impl):
    edge_index, _ = _planted_partition(6, 30, p_in=0.3, p_out=0.02, seed=4)
    a = G._prepare(edge_index, None, 180, metal=False)
    b = G._prepare(edge_index, None, 180, metal=True)
    for x, y in zip(a[:4] + (a.rowptr,), b[:4] + (b.rowptr,)):
        assert np.allclose(np.array(x), np.array(y))
    comm = mx.array((np.arange(180) // 7).astype(np.int32))
    c, comm = G._relabel(comm, 180)
    a2 = G._aggregate(a, comm, c, metal=False)
    b2 = G._aggregate(b, comm, c, metal=True)
    for x, y in zip(a2[:4] + (a2.rowptr,), b2[:4] + (b2.rowptr,)):
        assert np.allclose(np.array(x), np.array(y), atol=1e-4)


@needs_metal
def test_louvain_metal_matches_sort(kernel_impl):
    edge_index, block = _planted_partition(8, 40, p_in=0.3, p_out=0.005)
    res_sort = louvain(edge_index, backend="sort", seed=0)
    res_metal = louvain(edge_index, backend="metal", seed=0)
    assert res_metal.modularity == pytest.approx(res_sort.modularity, abs=1e-3)
    pairs = set(zip(block.tolist(), np.array(res_metal.membership).tolist()))
    assert len(pairs) == 8
    # a small hub threshold sends most rows to the sort fallback
    res_hubs = louvain(edge_index, backend="metal", hub_threshold=4, seed=0)
    assert res_hubs.modularity == pytest.approx(res_sort.modularity, abs=1e-3)
