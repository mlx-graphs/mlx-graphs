"""GATv2Conv with the fused attention kernel (mlx_cluster.gatv2_attention),
opt-in through set_gatv2_attention_kernel / gatv2_attention_kernel_mode."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_graphs.nn import (
    GATv2Conv,
    fused_message_passing_mode,
    gatv2_attention_kernel_mode,
    set_gatv2_attention_kernel,
)
from mlx_graphs.nn.conv import gatv2_conv

needs_fused = pytest.mark.skipif(
    not gatv2_conv.HAS_GATV2_ATTENTION or not gatv2_conv._on_metal(),
    reason="needs an mlx-cluster with gatv2_attention and the Metal GPU",
)
TOL = {"rtol": 1e-4, "atol": 1e-4}


def _graph(num_nodes=60, num_edges=500, seed=0, with_loops=True, num_src=None):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, num_src or num_nodes, num_edges)
    dst = rng.integers(0, num_nodes, num_edges)
    if with_loops:  # input self-loops, which add_self_loops replaces
        src[:6] = dst[:6]
    return mx.array(np.stack([src, dst]).astype(np.int32))


@pytest.fixture
def count_fused(monkeypatch):
    calls = []
    if gatv2_conv.HAS_GATV2_ATTENTION:
        original = gatv2_conv._mlx_cluster_gatv2_attention

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(gatv2_conv, "_mlx_cluster_gatv2_attention", counting)
    return calls


def _outputs_and_grads(layer, edge_index, x):
    def loss(model, x):
        out = model(edge_index, x)
        return (out * mx.cos(mx.arange(out.size).reshape(out.shape))).sum(), out

    (value, out), grads = nn.value_and_grad(layer, loss)(layer, x)
    return out, grads


def _assert_same(a, b):
    out_a, grads_a = a
    out_b, grads_b = b
    np.testing.assert_allclose(np.array(out_a), np.array(out_b), **TOL)
    for (name, ga), (_, gb) in zip(
        nn.utils.tree_flatten(grads_a), nn.utils.tree_flatten(grads_b)
    ):
        np.testing.assert_allclose(np.array(ga), np.array(gb), err_msg=name, **TOL)


@needs_fused
@pytest.mark.parametrize("add_self_loops", [True, False])
@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("heads", [1, 4])
def test_fused_matches_default(count_fused, add_self_loops, concat, heads):
    edge_index = _graph()
    x = mx.random.normal((60, 24), key=mx.random.key(1))
    layer = GATv2Conv(24, 16, heads=heads, concat=concat, add_self_loops=add_self_loops)
    with fused_message_passing_mode(True, format="csr"):
        default = _outputs_and_grads(layer, edge_index, x)
        assert not count_fused
        with gatv2_attention_kernel_mode("fused"):
            fused = _outputs_and_grads(layer, edge_index, x)
    assert count_fused, "the fused kernel did not run"
    _assert_same(fused, default)


@needs_fused
def test_fused_bipartite(count_fused):
    edge_index = _graph(num_nodes=30, num_src=50, with_loops=False)
    xs = mx.random.normal((50, 12), key=mx.random.key(2))
    xd = mx.random.normal((30, 8), key=mx.random.key(3))
    layer = GATv2Conv((12, 8), 16, heads=2, add_self_loops=False)
    with fused_message_passing_mode(True, format="csr"):
        default = layer(edge_index, (xs, xd))
        with gatv2_attention_kernel_mode("fused"):
            fused = layer(edge_index, (xs, xd))
    assert count_fused
    np.testing.assert_allclose(np.array(fused), np.array(default), **TOL)


@needs_fused
def test_fused_in_auto_format(count_fused):
    edge_index = _graph()
    x = mx.random.normal((60, 24), key=mx.random.key(4))
    layer = GATv2Conv(24, 16, heads=2)
    with fused_message_passing_mode(True, format="auto"):
        default = layer(edge_index, x)
        with gatv2_attention_kernel_mode("fused"):
            fused = layer(edge_index, x)
    assert count_fused
    np.testing.assert_allclose(np.array(fused), np.array(default), **TOL)


@needs_fused
def test_edge_features_use_the_default_path(count_fused):
    edge_index = _graph()
    x = mx.random.normal((60, 24), key=mx.random.key(5))
    e = mx.random.normal((500, 3), key=mx.random.key(6))
    layer = GATv2Conv(24, 16, heads=2, edge_features_dim=3)
    with (
        fused_message_passing_mode(True, format="csr"),
        gatv2_attention_kernel_mode("fused"),
    ):
        mx.eval(layer(edge_index, x, e))
    assert not count_fused


@needs_fused
def test_attention_dropout_in_training_uses_the_default_path(count_fused):
    edge_index = _graph()
    x = mx.random.normal((60, 24), key=mx.random.key(7))
    layer = GATv2Conv(24, 16, heads=2, dropout=0.5)
    with (
        fused_message_passing_mode(True, format="csr"),
        gatv2_attention_kernel_mode("fused"),
    ):
        layer.train()
        mx.eval(layer(edge_index, x))
        assert not count_fused
        layer.eval()  # dropout off: the fused kernel applies
        mx.eval(layer(edge_index, x))
    assert count_fused


@needs_fused
def test_coo_format_uses_the_default_path(count_fused):
    edge_index = _graph()
    x = mx.random.normal((60, 24), key=mx.random.key(8))
    layer = GATv2Conv(24, 16, heads=2)
    with (
        fused_message_passing_mode(True, format="coo"),
        gatv2_attention_kernel_mode("fused"),
    ):
        mx.eval(layer(edge_index, x))
    assert not count_fused


def test_default_kernel_is_unchanged():
    assert gatv2_conv._attention_kernel == "default"


def test_bad_kernel_name():
    with pytest.raises(ValueError):
        set_gatv2_attention_kernel("flash")


def test_mode_restores_the_previous_kernel():
    if not gatv2_conv.HAS_GATV2_ATTENTION:
        with pytest.raises(ValueError):
            set_gatv2_attention_kernel("fused")
        return
    with gatv2_attention_kernel_mode("fused"):
        assert gatv2_conv._attention_kernel == "fused"
    assert gatv2_conv._attention_kernel == "default"
