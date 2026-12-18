import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
import torch_geometric.nn as pyg_nn
from mlx.utils import tree_flatten

import mlx_graphs.nn.message_passing as mp
from mlx_graphs.nn import HypergraphConv, fused_message_passing_mode

NUM_NODES, NUM_HYPEREDGES, DIM = 30, 10, 12
PYG_TOL = 2e-2
FUSED_TOL = 1e-4


def assert_close(actual, expected, tol):
    actual, expected = np.array(actual), np.array(expected)
    scale = max(1.0, float(np.abs(expected).max()))
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol * scale)


def make_hypergraph(seed=0):
    """Random memberships with duplicates; the last 3 nodes belong to no
    hyperedge and the last hyperedge has no node."""
    rng = np.random.default_rng(seed)
    nodes = rng.integers(0, NUM_NODES - 3, 80)
    hyperedges = rng.integers(0, NUM_HYPEREDGES - 1, 80)
    hyperedge_index = np.stack([nodes, hyperedges])
    hyperedge_index = np.concatenate([hyperedge_index, hyperedge_index[:, :5]], axis=1)
    x = rng.normal(size=(NUM_NODES, DIM)).astype(np.float32)
    weights = rng.uniform(0.5, 2.0, NUM_HYPEREDGES).astype(np.float32)
    return hyperedge_index, x, weights


def to_mx(tensor):
    return mx.array(tensor.detach().numpy())


def from_pyg(ref, bias=True):
    layer = HypergraphConv(ref.in_channels, ref.out_channels, bias=bias)
    layer.lin.weight = to_mx(ref.lin.weight)
    if bias:
        layer.bias = to_mx(ref.bias)
    return layer


@pytest.mark.parametrize("bias", [True, False])
def test_hypergraph_conv_shape(bias):
    layer = HypergraphConv(8, 20, bias=bias)
    hyperedge_index = mx.array([[0, 1, 2, 2, 3], [0, 0, 0, 1, 1]])

    out = layer(hyperedge_index, mx.random.normal((6, 8)))

    assert out.shape == (6, 20)
    assert ("bias" in layer) == bias


# out_dim 6 projects before propagating, out_dim 20 after
@pytest.mark.parametrize("out_dim", [6, 20])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("use_weights", [False, True])
def test_hypergraph_conv_matches_pyg(out_dim, bias, use_weights):
    hyperedge_index, x, weights = make_hypergraph()
    torch.manual_seed(0)
    ref = pyg_nn.HypergraphConv(DIM, out_dim, bias=bias)
    if bias:
        torch.nn.init.normal_(ref.bias)
    layer = from_pyg(ref, bias=bias)

    expected = ref(
        torch.tensor(x),
        torch.tensor(hyperedge_index),
        hyperedge_weight=torch.tensor(weights) if use_weights else None,
        num_edges=NUM_HYPEREDGES,
    )
    out = layer(
        mx.array(hyperedge_index),
        mx.array(x),
        hyperedge_weights=mx.array(weights) if use_weights else None,
        num_hyperedges=NUM_HYPEREDGES,
    )

    assert_close(out, expected.detach().numpy(), PYG_TOL)


@pytest.mark.parametrize("aggr", ["mean", "max", "var", "std", "mul"])
@pytest.mark.parametrize("use_weights", [False, True])
def test_hypergraph_conv_aggregations_match_pyg(aggr, use_weights):
    """Normalizing after the aggregation is only exact for add/mean/max/min;
    the other aggregations must still match PyG's per-membership weights."""
    hyperedge_index, x, weights = make_hypergraph()
    torch.manual_seed(0)
    ref = pyg_nn.HypergraphConv(DIM, 6, aggr=aggr)
    torch.nn.init.normal_(ref.bias)
    layer = HypergraphConv(DIM, 6, aggr=aggr)
    layer.lin.weight = to_mx(ref.lin.weight)
    layer.bias = to_mx(ref.bias)

    expected = ref(
        torch.tensor(x),
        torch.tensor(hyperedge_index),
        hyperedge_weight=torch.tensor(weights) if use_weights else None,
        num_edges=NUM_HYPEREDGES,
    )
    out = layer(
        mx.array(hyperedge_index),
        mx.array(x),
        hyperedge_weights=mx.array(weights) if use_weights else None,
        num_hyperedges=NUM_HYPEREDGES,
    )

    assert_close(out, expected.detach().numpy(), PYG_TOL)


@pytest.mark.parametrize("use_weights", [False, True])
def test_hypergraph_conv_gradients_match_pyg(use_weights):
    hyperedge_index, x, weights = make_hypergraph(seed=1)
    torch.manual_seed(0)
    ref = pyg_nn.HypergraphConv(DIM, 7)
    torch.nn.init.normal_(ref.bias)
    layer = from_pyg(ref)

    x_torch = torch.tensor(x, requires_grad=True)
    ref(
        x_torch,
        torch.tensor(hyperedge_index),
        hyperedge_weight=torch.tensor(weights) if use_weights else None,
        num_edges=NUM_HYPEREDGES,
    ).square().sum().backward()

    def loss_fn(model, features):
        return (
            model(
                mx.array(hyperedge_index),
                features,
                hyperedge_weights=mx.array(weights) if use_weights else None,
                num_hyperedges=NUM_HYPEREDGES,
            )
            .square()
            .sum()
        )

    _, grads = nn.value_and_grad(layer, loss_fn)(layer, mx.array(x))
    grad_x = mx.grad(lambda f: loss_fn(layer, f))(mx.array(x))
    grads = dict(tree_flatten(grads))

    assert set(grads) == {"lin.weight", "bias"}
    assert_close(grads["lin.weight"], ref.lin.weight.grad.numpy(), PYG_TOL)
    assert_close(grads["bias"], ref.bias.grad.numpy(), PYG_TOL)
    assert_close(grad_x, x_torch.grad.numpy(), PYG_TOL)


def test_hypergraph_conv_empty_and_isolated():
    hyperedge_index, x, _ = make_hypergraph()
    layer = HypergraphConv(DIM, 5, bias=False)

    out = np.array(
        layer(mx.array(hyperedge_index), mx.array(x), num_hyperedges=NUM_HYPEREDGES)
    )

    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[-3:], 0)  # nodes without hyperedges


def test_hypergraph_conv_no_memberships_gives_the_bias():
    layer = HypergraphConv(4, 3)
    layer.bias = mx.array([1.0, 2.0, 3.0])
    empty = mx.zeros((2, 0), dtype=mx.int32)

    out = layer(empty, mx.random.normal((5, 4)))

    np.testing.assert_array_equal(np.array(out), np.tile([1.0, 2.0, 3.0], (5, 1)))


def test_hypergraph_conv_default_num_hyperedges():
    hyperedge_index, x, _ = make_hypergraph()
    layer = HypergraphConv(DIM, 5)
    # the last hyperedge is empty, so the default (largest id + 1) leaves it out,
    # which does not change the node outputs
    default = layer(mx.array(hyperedge_index), mx.array(x))
    explicit = layer(
        mx.array(hyperedge_index), mx.array(x), num_hyperedges=NUM_HYPEREDGES
    )

    assert_close(default, explicit, FUSED_TOL)


def test_hypergraph_conv_weights_only_normalize_nodes():
    """As in PyG: doubling every weight halves the output (without bias)."""
    hyperedge_index, x, weights = make_hypergraph()
    layer = HypergraphConv(DIM, 5, bias=False)
    args = dict(num_hyperedges=NUM_HYPEREDGES)

    out = layer(mx.array(hyperedge_index), mx.array(x), mx.array(weights), **args)
    doubled = layer(
        mx.array(hyperedge_index), mx.array(x), mx.array(2 * weights), **args
    )

    assert_close(doubled, 0.5 * np.array(out), FUSED_TOL)


@pytest.mark.skipif(not mp.HAS_FUSED_KERNELS, reason="mlx_cluster SpMM not installed")
@pytest.mark.parametrize("fmt", ["coo", "csr", "auto"])
@pytest.mark.parametrize("aggr", ["max", "min"])
def test_hypergraph_conv_max_min_gradients(fmt, aggr):
    """The two passes have different numbers of destination rows; the
    backward of the first one used to take the size of the second."""
    hyperedge_index, x, weights = make_hypergraph()
    hyperedge_index, x = mx.array(hyperedge_index), mx.array(x)
    layer = HypergraphConv(DIM, 6, aggr=aggr)

    def loss_fn(features):
        out = layer(hyperedge_index, features, mx.array(weights), NUM_HYPEREDGES)
        return out.square().sum()

    with fused_message_passing_mode(False):
        reference = mx.grad(loss_fn)(x)
    with fused_message_passing_mode(True, format=fmt):
        for _ in range(5):  # "auto" switches to CSR after a few calls
            assert_close(mx.grad(loss_fn)(x), reference, FUSED_TOL)


def test_hypergraph_conv_invalid_inputs():
    layer = HypergraphConv(4, 3)
    x = mx.random.normal((4, 4))
    with pytest.raises(ValueError, match="hyperedge_index"):
        layer(mx.array([0, 1, 2]), x)
    with pytest.raises(ValueError, match="hyperedge_weights"):
        layer(mx.array([[0, 1], [0, 1]]), x, hyperedge_weights=mx.ones((3,)))


@pytest.mark.skipif(not mp.HAS_FUSED_KERNELS, reason="mlx_cluster SpMM not installed")
@pytest.mark.parametrize("fmt", ["coo", "csr", "auto"])
@pytest.mark.parametrize("out_dim", [6, 20])
@pytest.mark.parametrize("use_weights", [False, True])
def test_hypergraph_conv_fused_matches_gather_scatter(fmt, out_dim, use_weights):
    hyperedge_index, x, weights = make_hypergraph()
    hyperedge_index = mx.array(hyperedge_index)  # the same array every call
    layer = HypergraphConv(DIM, out_dim)
    args = dict(
        hyperedge_weights=mx.array(weights) if use_weights else None,
        num_hyperedges=NUM_HYPEREDGES,
    )

    def loss_fn(features):
        return layer(hyperedge_index, features, **args).square().sum()

    mp.clear_csr_cache()
    with fused_message_passing_mode(True, format=fmt):
        # "auto" switches to the CSR (both directions) after a few uses
        for _ in range(mp._AUTO_CSR_MIN_USES):
            layer(hyperedge_index, mx.array(x), **args)
        fused = layer(hyperedge_index, mx.array(x), **args)
        fused_grad = mx.grad(loss_fn)(mx.array(x))
    with fused_message_passing_mode(False):
        reference = layer(hyperedge_index, mx.array(x), **args)
        reference_grad = mx.grad(loss_fn)(mx.array(x))

    assert_close(fused, reference, FUSED_TOL)
    assert_close(fused_grad, reference_grad, FUSED_TOL)


@pytest.mark.skipif(not mp.HAS_FUSED_KERNELS, reason="mlx_cluster SpMM not installed")
@pytest.mark.parametrize("fmt", ["csr", "auto"])
def test_hypergraph_conv_converts_once(monkeypatch, fmt):
    """Both passes, forward and backward, use one CSR conversion of
    hyperedge_index: the hyperedges -> nodes pass reads its transpose."""
    conversions = {"n": 0}
    original = mp._coo_to_csr

    def counting(*args, **kwargs):
        conversions["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mp, "_coo_to_csr", counting)
    monkeypatch.setattr(mp, "_AUTO_CSR_MIN_EDGES", 1)  # "auto": as a large graph
    hyperedge_index, x, _ = make_hypergraph()
    hyperedge_index, x = mx.array(hyperedge_index), mx.array(x)
    layer = HypergraphConv(DIM, 6)

    def loss_fn(features):
        return layer(hyperedge_index, features).square().sum()

    mp.clear_csr_cache()
    with fused_message_passing_mode(True, format=fmt):
        for _ in range(6):
            mx.eval(layer(hyperedge_index, x), mx.grad(loss_fn)(x))
    assert conversions["n"] == 1
    assert len(mp._csr_cache._entries) == 1
