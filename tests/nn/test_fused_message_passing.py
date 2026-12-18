"""Fused (SpMM) message passing must match gather-scatter exactly.

Every decorated layer is run twice on the same parameters, once with
fused message passing and once with it disabled, comparing outputs and
gradients. Skipped when mlx-cluster with SpMM kernels is not installed.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mlx_graphs.nn.message_passing as mp
from mlx_graphs.nn import (
    GCNConv,
    GINConv,
    MessagePassing,
    SAGEConv,
    SimpleConv,
    clear_csr_cache,
    fused_message_passing,
    fused_message_passing_mode,
)

pytestmark = pytest.mark.skipif(
    not mp.HAS_FUSED_KERNELS, reason="mlx_cluster with SpMM kernels not installed"
)

NUM_NODES, NUM_EDGES, DIM = 60, 400, 16


@pytest.fixture
def graph():
    rng = np.random.default_rng(0)
    edge_index = mx.array(rng.integers(0, NUM_NODES, (2, NUM_EDGES)))
    x = mx.random.normal((NUM_NODES, DIM), key=mx.random.key(0))
    weights = mx.random.uniform(shape=(NUM_EDGES,), key=mx.random.key(1))
    return edge_index, x, weights


@pytest.fixture
def count_fused(monkeypatch):
    """Counts calls to message_and_aggregate, to prove which path ran."""
    calls = {"n": 0}
    original = MessagePassing.message_and_aggregate

    def spy(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MessagePassing, "message_and_aggregate", spy)
    return calls


def make_layer(name):
    mx.random.seed(0)
    return {
        "gcn": lambda: GCNConv(DIM, 8),
        "gcn_self_loops": lambda: GCNConv(DIM, 8, add_self_loops=True),
        "sage_down": lambda: SAGEConv(DIM, 8),  # projection before propagate
        "sage_up": lambda: SAGEConv(DIM, 32),  # projection after propagate
        "simple_add": lambda: SimpleConv(aggr="add"),
        "simple_max": lambda: SimpleConv(aggr="max"),
        "simple_min": lambda: SimpleConv(aggr="min"),
        "simple_mean_self_loop": lambda: SimpleConv(
            aggr="mean", combine_root_func="self_loop"
        ),
        "gin": lambda: GINConv(nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU())),
    }[name]()


LAYERS = [
    "gcn",
    "gcn_self_loops",
    "sage_down",
    "sage_up",
    "simple_add",
    "simple_max",
    "simple_min",
    "simple_mean_self_loop",
    "gin",
]


def close(a, b):
    # Both paths end in a dense matmul (the layer's Linear). MLX's GPU matmul
    # is only accurate to ~1e-3 relative on some chips, and it turns the
    # float-rounding differences between the two aggregation orders into
    # differences of that size, so the tolerance cannot be tighter than this.
    np.testing.assert_allclose(np.array(a), np.array(b), atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("fmt", ["coo", "csr"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", LAYERS)
def test_layer_matches_gather_scatter(graph, count_fused, name, weighted, fmt):
    edge_index, x, weights = graph
    layer = make_layer(name)
    w = weights if weighted else None
    has_params = len(nn.utils.tree_flatten(layer.trainable_parameters())) > 0
    clear_csr_cache()

    def loss(model, x):
        return (model(edge_index, x, edge_weights=w) ** 2).sum()

    def grad_fn(model, x):
        if not has_params:
            return None, {}
        return nn.value_and_grad(model, loss)(model, x)

    x_grad_fn = mx.grad(lambda x: loss(layer, x))

    with fused_message_passing_mode(True, format=fmt):
        out_f = layer(edge_index, x, edge_weights=w)
        _, g_f = grad_fn(layer, x)
        gx_f = x_grad_fn(x)
    assert count_fused["n"] > 0, "fused path was not taken"

    count_fused["n"] = 0
    with fused_message_passing_mode(False):
        out_r = layer(edge_index, x, edge_weights=w)
        _, g_r = grad_fn(layer, x)
        gx_r = x_grad_fn(x)
    assert count_fused["n"] == 0, "gather-scatter path was not taken"

    close(out_f, out_r)
    close(gx_f, gx_r)
    for (k, a), (_, b) in zip(nn.utils.tree_flatten(g_f), nn.utils.tree_flatten(g_r)):
        close(a, b)


def test_falls_back_for_unsupported_aggr(graph, count_fused):
    edge_index, x, _ = graph
    # "softmax" is SoftmaxAggregation (an aggregation module), "std" a scatter
    # reduction without a fused kernel
    for aggr in ("softmax", "std"):
        out = SimpleConv(aggr=aggr)(edge_index, x)
        assert count_fused["n"] == 0
        assert out.shape == x.shape
        with fused_message_passing_mode(False):
            close(out, SimpleConv(aggr=aggr)(edge_index, x))


def test_falls_back_for_edge_features(graph, count_fused):
    # GINE: messages are relu(x_j + proj(e)), not a weighted sum
    edge_index, x, _ = graph
    mx.random.seed(0)
    layer = GINConv(
        nn.Sequential(nn.Linear(DIM, DIM)), node_features_dim=DIM, edge_features_dim=4
    )
    edge_features = mx.random.normal((NUM_EDGES, 4), key=mx.random.key(3))
    out = layer(edge_index, x, edge_features=edge_features)
    assert count_fused["n"] == 0
    with fused_message_passing_mode(False):
        close(out, layer(edge_index, x, edge_features=edge_features))


def test_disabled_globally(graph, count_fused):
    edge_index, x, _ = graph
    with fused_message_passing_mode(False):
        GCNConv(DIM, 8)(edge_index, x)
    assert count_fused["n"] == 0


def test_undecorated_layer_unchanged(graph, count_fused):
    class Plain(MessagePassing):
        def __call__(self, edge_index, node_features):
            return self.propagate(edge_index, node_features)

    edge_index, x, _ = graph
    Plain(aggr="add")(edge_index, x)
    assert count_fused["n"] == 0


def test_multi_head_weights_are_fused(graph, count_fused):
    # GAT-style: [num_nodes, heads, channels] features with one weight per
    # (edge, head) run as one SpMM per head.
    edge_index, x, _ = graph
    heads = 4
    x = x.reshape(NUM_NODES, heads, DIM // heads)
    alpha = mx.random.uniform(shape=(NUM_EDGES, heads), key=mx.random.key(2))
    layer = SimpleConv(aggr="add")

    def run(x, alpha):
        return layer.propagate(edge_index, x, message_kwargs={"edge_weights": alpha})

    def loss(x, alpha):
        return (run(x, alpha) ** 2).sum()

    results = {}
    for fmt in ("coo", "csr"):
        clear_csr_cache()
        with fused_message_passing_mode(True, format=fmt):
            results[fmt] = (run(x, alpha), *mx.grad(loss, argnums=[0, 1])(x, alpha))
    assert count_fused["n"] > 0
    count_fused["n"] = 0
    with fused_message_passing_mode(False):
        reference = (run(x, alpha), *mx.grad(loss, argnums=[0, 1])(x, alpha))
    assert count_fused["n"] == 0

    assert reference[0].shape == (NUM_NODES, heads, DIM // heads)
    for fmt in ("coo", "csr"):
        for a, b in zip(results[fmt], reference):
            np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("aggr", ["max", "min"])
@pytest.mark.parametrize("weights", [None, "edge", "head"])
def test_max_min_gradient_of_duplicate_edges(count_fused, aggr, weights):
    # Duplicate edges send identical messages: the gradient of the maximum is
    # split among them on both paths. The fused kernels gave each duplicate
    # the full gradient.
    rng = np.random.default_rng(0)
    edges = rng.integers(0, 20, (2, 60))
    edges = np.concatenate([edges, edges[:, :20]], axis=1)
    edge_index = mx.array(edges)
    heads = 2
    x = mx.random.normal((25, heads, 3), key=mx.random.key(0))
    w = None
    if weights == "edge":
        w = mx.random.uniform(0.5, 1.5, (60,), key=mx.random.key(1))
        w = mx.concatenate([w, w[:20]])
    elif weights == "head":
        w = mx.random.uniform(0.5, 1.5, (60, heads), key=mx.random.key(1))
        w = mx.concatenate([w, w[:20]])
    layer = SimpleConv(aggr=aggr)
    scale = mx.arange(1, heads * 3 + 1).reshape(heads, 3)

    def loss(x, w):
        out = layer.propagate(edge_index, x, message_kwargs={"edge_weights": w})
        return (out * scale).sum()

    def grads(grad_fn):
        out = grad_fn(x, w)
        return out if isinstance(out, (tuple, list)) else (out,)

    argnums = [0] if w is None else [0, 1]
    with fused_message_passing_mode(False):
        reference = grads(mx.grad(loss, argnums=argnums))
    assert count_fused["n"] == 0
    for fmt in ("coo", "csr"):
        clear_csr_cache()
        with fused_message_passing_mode(True, format=fmt):
            for grad_fn in (
                mx.grad(loss, argnums=argnums),
                mx.compile(mx.grad(loss, argnums=argnums)),
            ):
                for a, b in zip(grads(grad_fn), reference):
                    np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-5)
    assert count_fused["n"] > 0
    # each of the two copies of an edge gets half of its gradient: the source
    # nodes of the duplicated edges get the gradient of a single edge
    single = SimpleConv(aggr=aggr)
    with fused_message_passing_mode(False):
        expected = mx.grad(
            lambda x: (
                single.propagate(
                    mx.array(edges[:, :60]),
                    x,
                    message_kwargs={"edge_weights": None if w is None else w[:60]},
                )
                * scale
            ).sum()
        )(x)
    np.testing.assert_allclose(np.array(reference[0]), np.array(expected), atol=1e-5)


@pytest.mark.parametrize("fmt", ["coo", "csr", "auto"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("aggr", ["max", "min"])
def test_max_min_gradient_of_two_bipartite_passes(count_fused, aggr, weighted, fmt):
    # One layer, two propagates with different numbers of destination nodes
    # (nodes -> groups -> nodes, as in HypergraphConv). The backward pass of
    # the first runs after the second has set layer.num_nodes, and used to
    # take that size: "[vjp] Output shape ... does not match cotangent shape".
    rng = np.random.default_rng(0)
    num_nodes, num_groups, num_edges = 25, 9, 80
    edge_index = mx.array(
        np.stack(
            [
                rng.integers(0, num_nodes, num_edges),
                rng.integers(0, num_groups, num_edges),
            ]
        )
    )
    reverse = edge_index[::-1]
    x = mx.random.normal((num_nodes, DIM), key=mx.random.key(0))
    w = (
        mx.random.uniform(0.5, 1.5, (num_edges,), key=mx.random.key(1))
        if weighted
        else None
    )
    layer = SimpleConv(aggr=aggr)

    def loss(x):
        kwargs = {"edge_weights": w}
        groups = layer.propagate(
            edge_index, (x, mx.zeros((num_groups, 1))), message_kwargs=kwargs
        )
        out = layer.propagate(
            reverse, (groups, mx.zeros((num_nodes, 1))), message_kwargs=kwargs
        )
        return (out**2).sum()

    with fused_message_passing_mode(False):
        reference = mx.grad(loss)(x)
    assert count_fused["n"] == 0
    clear_csr_cache()
    with fused_message_passing_mode(True, format=fmt):
        for _ in range(5):  # "auto" switches to CSR after a few calls
            np.testing.assert_allclose(
                np.array(mx.grad(loss)(x)), np.array(reference), rtol=1e-5, atol=1e-5
            )
    assert count_fused["n"] > 0


def test_auto_format_switches_to_csr(graph, monkeypatch):
    edge_index, x, _ = graph
    layer = SimpleConv(aggr="add")
    clear_csr_cache()
    with fused_message_passing_mode(True, format="auto"):
        outs = [layer(edge_index, x) for _ in range(mp._AUTO_CSR_MIN_USES + 1)]
    entry = next(iter(mp._csr_cache._entries.values()))
    assert entry.uses == mp._AUTO_CSR_MIN_USES + 1
    assert entry.csr is not None  # built once the edge_index was reused enough
    for out in outs[1:]:
        np.testing.assert_allclose(np.array(out), np.array(outs[0]), atol=1e-5)

    # a large graph converts on first use
    clear_csr_cache()
    monkeypatch.setattr(mp, "_AUTO_CSR_MIN_EDGES", NUM_EDGES)
    with fused_message_passing_mode(True, format="auto"):
        layer(edge_index, x)
    assert next(iter(mp._csr_cache._entries.values())).csr is not None


def test_auto_format_inside_compile(graph, monkeypatch):
    # The CSR conversion cannot run while tracing; "auto" must fall back to COO.
    edge_index, x, _ = graph
    layer = SimpleConv(aggr="add")
    clear_csr_cache()
    monkeypatch.setattr(mp, "_AUTO_CSR_MIN_EDGES", 1)
    with fused_message_passing_mode(True, format="auto"):
        out = mx.compile(lambda e, x: layer(e, x))(edge_index, x)
        mx.eval(out)
    with fused_message_passing_mode(False):
        close(out, layer(edge_index, x))


def test_decorator_rejects_message_override():
    with pytest.raises(TypeError, match="overrides message"):

        @fused_message_passing
        class Bad(MessagePassing):
            def message(self, src_features, dst_features, **kwargs):
                return src_features * dst_features


def test_decorator_accepts_custom_fused_impl():
    @fused_message_passing
    class Custom(MessagePassing):
        def message(self, src_features, dst_features, **kwargs):
            return 2 * src_features

        def message_and_aggregate(self, edge_index, node_features, **kwargs):
            return 2 * super().message_and_aggregate(edge_index, node_features)

    assert Custom._fused_format == "auto"


class DoubledConv(SimpleConv):
    """Sends twice the source features along each edge."""

    def message(self, src_features, dst_features, **kwargs):
        return 2 * src_features


def test_subclass_message_override_falls_back(graph, count_fused):
    edge_index, x, _ = graph
    assert DoubledConv._fused_format is None
    assert SimpleConv._fused_format == "auto"  # parent untouched
    out = DoubledConv(aggr="add")(edge_index, x)
    assert count_fused["n"] == 0
    with fused_message_passing_mode(False):
        close(out, 2 * SimpleConv(aggr="add")(edge_index, x))


def test_subclass_aggregate_override_falls_back():
    class MaxConv(SimpleConv):
        def aggregate(self, messages, indices, **kwargs):
            return super().aggregate(messages, indices, **kwargs)

    assert MaxConv._fused_format is None


def test_subclass_without_override_stays_fused(graph, count_fused):
    class PlainGCN(GCNConv):
        pass

    class PlainGIN(GINConv):  # GINConv's own allowed message override
        pass

    assert PlainGCN._fused_format == "auto"
    assert PlainGIN._fused_format == "auto"
    edge_index, x, _ = graph
    mx.random.seed(0)
    PlainGCN(DIM, 8)(edge_index, x)
    assert count_fused["n"] == 1


def test_subclass_with_custom_fused_impl_stays_fused():
    class Custom(SimpleConv):
        def message(self, src_features, dst_features, **kwargs):
            return 2 * src_features

        def message_and_aggregate(self, edge_index, node_features, **kwargs):
            return 2 * super().message_and_aggregate(edge_index, node_features)

    assert Custom._fused_format == "auto"


def test_redecorated_subclass_uses_decorator_format():
    @fused_message_passing(format="csr", allow_message_override=True)
    class Redecorated(SimpleConv):
        def message(self, src_features, dst_features, **kwargs):
            return src_features

    assert Redecorated._fused_format == "csr"


def test_decorator_rejects_non_message_passing():
    with pytest.raises(TypeError):

        @fused_message_passing
        class NotALayer:
            pass


def test_decorator_bad_format():
    with pytest.raises(ValueError):
        fused_message_passing(format="ell")


def test_csr_cache_reused(graph):
    edge_index, x, _ = graph
    clear_csr_cache()
    layer = SimpleConv(aggr="add")
    with fused_message_passing_mode(True, format="csr"):
        layer(edge_index, x)
        layer(edge_index, x)
    assert len(mp._csr_cache._entries) == 1


@pytest.mark.parametrize("aggr", ["add", "max"])
def test_fused_without_nodes(count_fused, aggr):
    # The features were reshaped with an inferred size, which fails on 0 nodes.
    layer = SimpleConv(aggr=aggr)
    edge_index = mx.zeros((2, 0), dtype=mx.int32)
    assert layer(edge_index, mx.zeros((0, 4))).shape == (0, 4)
    out = layer.propagate(
        edge_index,
        mx.zeros((0, 2, 3)),
        message_kwargs={"edge_weights": mx.zeros((0, 2))},
    )
    assert out.shape == (0, 2, 3)
    assert count_fused["n"] > 0


def test_csr_format_compiles_with_edge_index_as_input(graph):
    """Regression: ``format="csr"`` read the graph back on the host while
    tracing and failed under mx.compile; it now falls back to the COO
    kernel, as ``format="auto"`` does."""

    @mp.fused_message_passing(format="csr")
    class SumConv(mp.MessagePassing):
        def __init__(self):
            super().__init__(aggr="add")

        def __call__(self, edge_index, node_features):
            return self.propagate(edge_index, node_features)

    conv = SumConv()
    edge_index, x = graph[0], graph[1]
    expected = conv(edge_index, x)
    compiled = mx.compile(lambda ei, h: conv(ei, h))
    out = compiled(mx.array(np.array(edge_index)), x)
    np.testing.assert_allclose(np.array(out), np.array(expected), atol=1e-5)


# --- propagate_reversed: the reversed graph from the CSR of edge_index -------

NUM_DST = 25  # a bipartite graph: NUM_NODES sources, NUM_DST destinations


@fused_message_passing
class BothWays(MessagePassing):
    """Messages forward on edge_index, then back on the same edge_index."""

    def __init__(self, aggr="add"):
        super().__init__(aggr=aggr)

    def __call__(self, edge_index, x, edge_weights=None):
        h = self.forward(edge_index, x, edge_weights)
        return self.backward(edge_index, h, x.shape[0], edge_weights)

    def forward(self, edge_index, x, edge_weights=None):
        return self.propagate(
            edge_index,
            (x, mx.zeros((NUM_DST, 1))),
            message_kwargs={"edge_weights": edge_weights},
        )

    def backward(self, edge_index, h, num_src, edge_weights=None):
        return self.propagate_reversed(
            edge_index,
            (h, mx.zeros((num_src, 1))),
            message_kwargs={"edge_weights": edge_weights},
        )


@pytest.fixture
def bipartite():
    rng = np.random.default_rng(1)
    edge_index = mx.array(
        np.stack(
            [rng.integers(0, NUM_NODES, NUM_EDGES), rng.integers(0, NUM_DST, NUM_EDGES)]
        )
    )
    h = mx.random.normal((NUM_DST, DIM), key=mx.random.key(2))
    weights = mx.random.uniform(shape=(NUM_EDGES,), key=mx.random.key(3))
    return edge_index, h, weights


@pytest.fixture
def count_conversions(monkeypatch):
    calls = {"n": 0}
    original = mp._coo_to_csr

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mp, "_coo_to_csr", counting)
    return calls


@pytest.mark.parametrize("fmt", ["coo", "csr", "auto"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("aggr", ["add", "mean"])
def test_propagate_reversed_matches_reversed_graph(bipartite, fmt, weighted, aggr):
    edge_index, h, weights = bipartite
    layer = BothWays(aggr)
    w = weights if weighted else None
    clear_csr_cache()

    def reversed_out(h, w):
        return layer.backward(edge_index, h, NUM_NODES, w)

    def reference(h, w):
        return layer.propagate(
            edge_index[::-1],
            (h, mx.zeros((NUM_NODES, 1))),
            message_kwargs={"edge_weights": w},
        )

    def loss(f):
        return lambda h, w: (f(h, w) ** 2).sum()

    with fused_message_passing_mode(True, format=fmt):
        # "auto" converts edge_index once the forward direction used it enough
        for _ in range(mp._AUTO_CSR_MIN_USES):
            layer.forward(edge_index, mx.zeros((NUM_NODES, DIM)))
        out = reversed_out(h, w)
        grads = mx.grad(loss(reversed_out), argnums=(0, 1) if weighted else 0)(h, w)
    if fmt != "coo":
        assert len(mp._csr_cache._entries) == 1  # no entry for a reversed copy
    with fused_message_passing_mode(False):
        expected = reference(h, w)
        expected_grads = mx.grad(loss(reference), argnums=(0, 1) if weighted else 0)(
            h, w
        )

    assert out.shape == (NUM_NODES, DIM)
    close(out, expected)
    for a, b in zip(
        grads if weighted else [grads], expected_grads if weighted else [expected_grads]
    ):
        close(a, b)


def test_propagate_reversed_reuses_the_forward_csr(bipartite, count_conversions):
    edge_index, h, weights = bipartite
    layer = BothWays()
    x = mx.random.normal((NUM_NODES, DIM), key=mx.random.key(4))
    clear_csr_cache()

    def loss(x):
        return (layer(edge_index, x, edge_weights=weights) ** 2).sum()

    with fused_message_passing_mode(True, format="csr"):
        for _ in range(5):
            mx.eval(layer(edge_index, x, edge_weights=weights), mx.grad(loss)(x))
    # one conversion serves both directions, forward and backward
    assert count_conversions["n"] == 1
    assert len(mp._csr_cache._entries) == 1


def test_propagate_reversed_auto_waits_for_the_forward_direction(
    bipartite, count_conversions
):
    edge_index, h, _ = bipartite
    layer = BothWays()
    clear_csr_cache()
    with fused_message_passing_mode(True, format="auto"):
        # alone, the reversed direction neither converts nor counts a use
        for _ in range(mp._AUTO_CSR_MIN_USES + 1):
            layer.backward(edge_index, h, NUM_NODES)
        assert count_conversions["n"] == 0
        assert len(mp._csr_cache._entries) == 0
        for _ in range(mp._AUTO_CSR_MIN_USES):
            layer.forward(edge_index, mx.zeros((NUM_NODES, DIM)))
        layer.backward(edge_index, h, NUM_NODES)
    assert count_conversions["n"] == 1
    entry = next(iter(mp._csr_cache._entries.values()))
    assert entry.reversed is not None and entry.uses == mp._AUTO_CSR_MIN_USES


@pytest.mark.parametrize("aggr", ["max", "min"])
def test_propagate_reversed_falls_back_for_max_min(bipartite, aggr):
    edge_index, h, _ = bipartite
    layer = BothWays(aggr)
    with fused_message_passing_mode(True, format="csr"):
        out = layer.backward(edge_index, h, NUM_NODES)
    with fused_message_passing_mode(False):
        expected = layer.propagate(edge_index[::-1], (h, mx.zeros((NUM_NODES, 1))))
    close(out, expected)
