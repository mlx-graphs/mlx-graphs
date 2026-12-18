"""The attention layers reuse the self-looped edge index of a graph (#234)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mlx_graphs.nn.message_passing as mp
from mlx_graphs.nn import GATConv, GATv2Conv, clear_csr_cache
from mlx_graphs.nn.conv import _norm
from mlx_graphs.nn.conv._norm import attention_self_loops, clear_norm_cache

LAYERS = [GATConv, GATv2Conv]

# Value comparisons: on the GPU, scatter sums use atomics, so the order of
# the additions changes from run to run. Two uncached runs of these layers
# differ by up to ~1.5e-4 in their gradients, so the tolerance leaves room
# for that. The cached structure itself is compared exactly.
TOL = {"rtol": 1e-3, "atol": 1e-3}


def _graph(num_nodes=30, num_edges=120, seed=0, with_loops=True):
    rng = np.random.default_rng(seed)
    edges = rng.integers(0, num_nodes, (2, num_edges))
    if with_loops:  # a few input self-loops, which the layers replace
        edges[1, :5] = edges[0, :5]
    x = rng.normal(size=(num_nodes, 12)).astype(np.float32)
    return mx.array(edges.astype(np.int32)), mx.array(x)


def _attention_entries():
    return [k for k in _norm._norm_cache._entries if k[1] == "attention_loops"]


def test_same_edge_index_gives_same_arrays():
    clear_norm_cache()
    edge_index, _ = _graph()
    first, _, mask1 = attention_self_loops(edge_index, 30)
    second, _, mask2 = attention_self_loops(edge_index, 30)
    assert first is second and mask1 is mask2
    assert len(_attention_entries()) == 1

    # the cached structure is the self-looped graph and the input-loop mask
    expected = np.concatenate(
        [np.array(edge_index), np.stack([np.arange(30), np.arange(30)])], axis=1
    )
    np.testing.assert_array_equal(np.array(first), expected)
    is_loop = expected[0] == expected[1]
    is_loop[-30:] = False
    np.testing.assert_array_equal(np.array(mask1), is_loop)


def test_different_graphs_and_node_counts_are_cached_separately():
    clear_norm_cache()
    edge_index, _ = _graph(seed=0)
    other, _ = _graph(seed=1)  # same shape, different edges
    a, _, _ = attention_self_loops(edge_index, 30)
    b, _, _ = attention_self_loops(other, 30)
    c, _, _ = attention_self_loops(edge_index, 40)
    assert len(_attention_entries()) == 3
    assert not np.array_equal(np.array(a), np.array(b))
    assert c.shape[1] == edge_index.shape[1] + 40


def test_clear_norm_cache_drops_attention_entries():
    edge_index, _ = _graph()
    first, _, _ = attention_self_loops(edge_index, 30)
    clear_norm_cache()
    assert not _attention_entries()
    second, _, _ = attention_self_loops(edge_index, 30)
    assert second is not first
    np.testing.assert_array_equal(np.array(first), np.array(second))


@pytest.mark.parametrize("fill_value", ["mean", "add", "max", "min", "mul", 0.5])
def test_self_loop_edge_features_follow_the_values(fill_value):
    """Only the structure is cached: new edge feature values must give new
    self-loop features for the same edge_index."""
    edge_index, _ = _graph()
    rng = np.random.default_rng(3)
    for _ in range(2):
        feats = mx.array(rng.normal(size=(edge_index.shape[1], 4)).astype(np.float32))
        _, cached, _ = attention_self_loops(edge_index, 30, feats, fill_value)
        clear_norm_cache()
        _, fresh, _ = attention_self_loops(edge_index, 30, feats, fill_value)
        np.testing.assert_allclose(np.array(cached), np.array(fresh), **TOL)


@pytest.mark.parametrize("layer_cls", LAYERS)
@pytest.mark.parametrize("edge_dim", [None, 3])
def test_layer_outputs_and_gradients_unchanged(layer_cls, edge_dim):
    edge_index, x = _graph()
    edge_features = (
        mx.array(np.random.default_rng(1).normal(size=(120, 3)).astype(np.float32))
        if edge_dim
        else None
    )
    kwargs = {"edge_features_dim": edge_dim} if edge_dim else {}
    layer = layer_cls(12, 8, heads=2, **kwargs)

    def loss(model, x):
        return (model(edge_index, x, edge_features) ** 2).sum()

    grad_fn = nn.value_and_grad(layer, loss)

    clear_norm_cache()
    cached = [grad_fn(layer, x) for _ in range(3)]  # later calls hit the cache
    assert len(_attention_entries()) == 1

    for value, grads in cached:
        clear_norm_cache()
        fresh_value, fresh_grads = grad_fn(layer, x)
        np.testing.assert_allclose(np.array(value), np.array(fresh_value), **TOL)
        for (_, a), (_, b) in zip(
            nn.utils.tree_flatten(grads), nn.utils.tree_flatten(fresh_grads)
        ):
            np.testing.assert_allclose(np.array(a), np.array(b), **TOL)


@pytest.mark.parametrize("layer_cls", LAYERS)
def test_layer_under_compile(layer_cls):
    edge_index, x = _graph()
    layer = layer_cls(12, 8, heads=2)
    expected = layer(edge_index, x)

    clear_norm_cache()
    compiled = mx.compile(lambda e, x: layer(e, x))
    for _ in range(2):
        np.testing.assert_allclose(
            np.array(compiled(edge_index, x)), np.array(expected), **TOL
        )
    # a real (not traced) call afterwards still gives the right result
    np.testing.assert_allclose(
        np.array(layer(edge_index, x)), np.array(expected), **TOL
    )


@pytest.mark.parametrize("layer_cls", LAYERS)
def test_aggregation_sees_the_same_edge_index(monkeypatch, layer_cls):
    """The CSR cache recognises graphs by edge_index identity, so the
    aggregation must get the same array on every call (runs without
    mlx_cluster; the next test counts the actual CSR conversions)."""
    seen = []
    original = mp.MessagePassing._softmax_aggregate

    def recording(self, edge_index, *args, **kwargs):
        seen.append(edge_index)
        return original(self, edge_index, *args, **kwargs)

    monkeypatch.setattr(mp.MessagePassing, "_softmax_aggregate", recording)
    clear_norm_cache()
    edge_index, x = _graph()
    layer = layer_cls(12, 8, heads=2)
    for _ in range(4):
        mx.eval(layer(edge_index, x))
    assert len(seen) == 4
    assert all(e is seen[0] for e in seen)


@pytest.mark.skipif(not mp.HAS_FUSED_KERNELS, reason="needs mlx_cluster")
@pytest.mark.parametrize("layer_cls", LAYERS)
@pytest.mark.parametrize("fmt", ["csr", "auto"])
def test_csr_converted_once(monkeypatch, layer_cls, fmt):
    """The reproduction of #234: the same edge_index over several training
    steps converts to CSR once ("csr" converts at the first use, "auto" after
    a few uses of the same graph)."""
    from mlx_graphs.nn import fused_message_passing_mode

    conversions = []
    original = mp._coo_to_csr

    def counting(*args, **kwargs):
        conversions.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mp, "_coo_to_csr", counting)
    clear_norm_cache()
    clear_csr_cache()

    edge_index, x = _graph(num_nodes=2_000, num_edges=20_000, with_loops=False)
    layer = layer_cls(12, 8, heads=2)

    def loss(model, x):
        return (model(edge_index, x) ** 2).sum()

    grad_fn = nn.value_and_grad(layer, loss)
    with fused_message_passing_mode(True, format=fmt):
        for _ in range(8):
            mx.eval(grad_fn(layer, x))
    assert len(conversions) == 1
