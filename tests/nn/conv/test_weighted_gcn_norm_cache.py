"""The GCN-normalized layers reuse the self-looped edge index of a graph with
edge weights, and recompute only the normalized weights at every call."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mlx_graphs.nn.conv.appnp as appnp_module
import mlx_graphs.nn.conv.gcn_conv as gcn_module
import mlx_graphs.nn.conv.sg_conv as sg_module
import mlx_graphs.nn.conv.tag_conv as tag_module
import mlx_graphs.nn.message_passing as mp
from mlx_graphs.nn import APPNP, GCNConv, SGConv, TAGConv, clear_csr_cache
from mlx_graphs.nn.conv import _norm
from mlx_graphs.nn.conv._norm import cached_gcn_norm, clear_norm_cache, gcn_norm

# On the GPU, scatter sums use atomics, so the order of the additions changes
# from run to run: values are compared with a tolerance, the cached structure
# exactly.
TOL = {"rtol": 1e-4, "atol": 1e-5}

# (layer factory, module that imports cached_gcn_norm, number of cached
# structures: TAGConv adds no self-loops, so it gets the input edge_index back
# and has nothing to cache)
LAYERS = {
    "gcn": (lambda: GCNConv(12, 8), gcn_module, 1),
    "gcn-improved": (lambda: GCNConv(12, 8, improved=True), gcn_module, 1),
    "sg": (lambda: SGConv(12, 8, K=2), sg_module, 1),
    "tag": (lambda: TAGConv(12, 8, K=2), tag_module, 0),
    "appnp": (lambda: APPNP(K=3, alpha=0.1), appnp_module, 1),  # no parameters
}


def _graph(num_nodes=30, num_edges=120, seed=0, with_loops=True):
    rng = np.random.default_rng(seed)
    edges = rng.integers(0, num_nodes, (2, num_edges))
    if with_loops:  # a few input self-loops (one duplicated), which keep theirs
        edges[1, :5] = edges[0, :5]
        edges[:, 5] = edges[:, 4]
    weights = rng.uniform(0.5, 1.5, num_edges).astype(np.float32)
    x = rng.normal(size=(num_nodes, 12)).astype(np.float32)
    return mx.array(edges.astype(np.int32)), mx.array(weights), mx.array(x)


def _loop_entries():
    return [k for k in _norm._norm_cache._entries if k[1] == "gcn_loops"]


def test_same_edge_index_gives_same_self_looped_array():
    clear_norm_cache()
    edge_index, weights, _ = _graph()
    first, _ = cached_gcn_norm(edge_index, 30, weights)
    second, _ = cached_gcn_norm(edge_index, 30, weights * 2)  # new weights
    assert first is second
    assert len(_loop_entries()) == 1

    expected = np.concatenate(
        [np.array(edge_index), np.stack([np.arange(30), np.arange(30)])], axis=1
    )
    np.testing.assert_array_equal(np.array(first), expected)


@pytest.mark.parametrize("fill_value", [1.0, 2.0])
@pytest.mark.parametrize("with_loops", [True, False])
def test_weights_follow_the_values(fill_value, with_loops):
    """Only the structure is cached: every call must use its own weights."""
    clear_norm_cache()
    edge_index, _, _ = _graph(with_loops=with_loops)
    rng = np.random.default_rng(3)
    for _ in range(3):
        weights = mx.array(rng.uniform(0.1, 3.0, 120).astype(np.float32))
        looped, cached = cached_gcn_norm(edge_index, 30, weights, True, fill_value)
        fresh_index, fresh = gcn_norm(edge_index, 30, weights, True, fill_value)
        np.testing.assert_array_equal(np.array(looped), np.array(fresh_index))
        np.testing.assert_allclose(np.array(cached), np.array(fresh), **TOL)
    assert len(_loop_entries()) == 1


def test_column_weights_are_accepted():
    clear_norm_cache()
    edge_index, weights, _ = _graph()
    _, a = cached_gcn_norm(edge_index, 30, weights.reshape(-1, 1))
    _, b = gcn_norm(edge_index, 30, weights)
    np.testing.assert_allclose(np.array(a), np.array(b), **TOL)


def test_without_self_loops_returns_the_input_edge_index():
    clear_norm_cache()
    edge_index, weights, _ = _graph()
    out, norm = cached_gcn_norm(edge_index, 30, weights, add_self_loops=False)
    assert out is edge_index
    assert not _norm._norm_cache._entries
    _, expected = gcn_norm(edge_index, 30, weights, add_self_loops=False)
    np.testing.assert_allclose(np.array(norm), np.array(expected), **TOL)


def test_different_graphs_and_node_counts_are_cached_separately():
    clear_norm_cache()
    edge_index, weights, _ = _graph(seed=0)
    other, _, _ = _graph(seed=1)
    a, _ = cached_gcn_norm(edge_index, 30, weights)
    b, _ = cached_gcn_norm(other, 30, weights)
    c, _ = cached_gcn_norm(edge_index, 40, weights)
    assert len(_loop_entries()) == 3
    assert not np.array_equal(np.array(a), np.array(b))
    assert c.shape[1] == edge_index.shape[1] + 40


def test_clear_norm_cache_drops_the_structure():
    edge_index, weights, _ = _graph()
    first, _ = cached_gcn_norm(edge_index, 30, weights)
    clear_norm_cache()
    assert not _loop_entries()
    second, _ = cached_gcn_norm(edge_index, 30, weights)
    assert second is not first
    np.testing.assert_array_equal(np.array(first), np.array(second))


@pytest.mark.parametrize("name", list(LAYERS))
def test_layer_outputs_and_gradients_unchanged(monkeypatch, name):
    """Same outputs, parameter gradients and edge weight gradients as the
    uncached normalization, over several calls (the later ones hit the
    cache)."""
    make, module, num_structures = LAYERS[name]
    edge_index, weights, x = _graph()
    layer = make()
    mx.eval(layer.parameters())

    def loss(model, w):
        return (model(edge_index, x, w) ** 2).sum()

    def run():
        if layer.trainable_parameters():
            value, grads = nn.value_and_grad(layer, loss)(layer, weights)
        else:
            value, grads = loss(layer, weights), {}
        weight_grad = mx.grad(lambda w: loss(layer, w))(weights)
        return value, grads, weight_grad

    clear_norm_cache()
    cached = [run() for _ in range(3)]
    assert len(_loop_entries()) == num_structures

    monkeypatch.setattr(module, "cached_gcn_norm", gcn_norm)
    value, grads, weight_grad = run()
    for c_value, c_grads, c_weight_grad in cached:
        np.testing.assert_allclose(np.array(c_value), np.array(value), **TOL)
        np.testing.assert_allclose(
            np.array(c_weight_grad), np.array(weight_grad), **TOL
        )
        for (_, a), (_, b) in zip(
            nn.utils.tree_flatten(c_grads), nn.utils.tree_flatten(grads)
        ):
            np.testing.assert_allclose(np.array(a), np.array(b), **TOL)


def test_layer_under_compile():
    edge_index, weights, x = _graph()
    layer = GCNConv(12, 8)
    expected = layer(edge_index, x, weights)

    clear_norm_cache()
    compiled = mx.compile(lambda e, x, w: layer(e, x, w))
    for scale in (1.0, 1.0, 2.0):
        np.testing.assert_allclose(
            np.array(compiled(edge_index, x, weights * scale)),
            np.array(layer(edge_index, x, weights * scale)),
            **TOL,
        )
    # a real (not traced) call afterwards still gives the right result
    np.testing.assert_allclose(
        np.array(layer(edge_index, x, weights)), np.array(expected), **TOL
    )


def test_aggregation_sees_the_same_edge_index(monkeypatch):
    """The CSR cache recognises graphs by edge_index identity, so the
    aggregation must get the same array on every call, whatever the weights
    (runs without mlx_cluster; the next test counts the CSR conversions)."""
    seen = []
    original = mp.MessagePassing.propagate

    def recording(self, *args, **kwargs):
        seen.append(kwargs["edge_index"] if "edge_index" in kwargs else args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(mp.MessagePassing, "propagate", recording)
    clear_norm_cache()
    edge_index, weights, x = _graph()
    layer = GCNConv(12, 8)
    for scale in (1.0, 2.0, 0.5, 3.0):
        mx.eval(layer(edge_index, x, weights * scale))
    assert len(seen) == 4
    assert all(e is seen[0] for e in seen)


@pytest.mark.skipif(not mp.HAS_FUSED_KERNELS, reason="needs mlx_cluster")
@pytest.mark.parametrize("fmt", ["csr", "auto"])
def test_csr_converted_once(monkeypatch, fmt):
    """Training with edge weights on the same edge_index converts it to CSR
    once ("csr" at the first use, "auto" after a few uses of the same graph),
    even when the weights change at every step."""
    from mlx_graphs.nn import fused_message_passing_mode

    conversions = []
    original = mp._coo_to_csr

    def counting(*args, **kwargs):
        conversions.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mp, "_coo_to_csr", counting)
    clear_norm_cache()
    clear_csr_cache()

    edge_index, _, _ = _graph(num_nodes=2_000, num_edges=20_000, with_loops=False)
    x = mx.random.normal((2_000, 12))
    layer = GCNConv(12, 8)
    rng = np.random.default_rng(0)

    def loss(model, w):
        return (model(edge_index, x, w) ** 2).sum()

    grad_fn = nn.value_and_grad(layer, loss)
    with fused_message_passing_mode(True, format=fmt):
        for _ in range(8):
            w = mx.array(rng.uniform(0.5, 1.5, 20_000).astype(np.float32))
            mx.eval(grad_fn(layer, w))
    assert len(conversions) == 1
