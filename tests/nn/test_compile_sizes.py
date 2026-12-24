"""Layers that infer a size from indices compile when given the size, and
raise an error naming the argument to pass when they are not."""

import mlx.core as mx
import mlx.nn as nn
import pytest

import mlx_graphs.nn as gnn
from mlx_graphs.nn.pooling import (
    avg_pool_x,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from mlx_graphs.utils import degree, softmax
from mlx_graphs.utils._infer import infer_size

NUM_NODES, NUM_FEATURES, NUM_GRAPHS = 7, 4, 3


@pytest.fixture
def graph():
    mx.random.seed(0)
    return {
        "x": mx.random.normal((NUM_NODES, NUM_FEATURES)),
        "batch": mx.array([0, 0, 0, 1, 1, 2, 2]),
        "edge_index": mx.array([[0, 1, 2, 3, 4, 5, 6, 1], [1, 2, 0, 4, 3, 6, 5, 0]]),
        "edge_features": mx.random.normal((8, 3)),
        "hyperedge_index": mx.array([[0, 1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 1, 2, 2]]),
        "labels": mx.array([0, 1, 2, 0, 1, 2, 0]),
        "cluster": mx.array([0, 0, 1, 0, 1, 0, 1]),
    }


# name: (owner and argument in the error, inputs, call with size, call without)
CASES = {
    "degree": (
        "degree",
        "num_nodes",
        lambda g: (g["edge_index"][1],),
        lambda: lambda i: degree(i, NUM_NODES),
        lambda: lambda i: degree(i),
    ),
    "softmax": (
        "softmax",
        "num_nodes",
        lambda g: (g["edge_features"][:, 0], g["edge_index"][1]),
        lambda: lambda s, i: softmax(s, i, num_nodes=NUM_NODES),
        lambda: lambda s, i: softmax(s, i),
    ),
    **{
        pool.__name__: (
            pool.__name__,
            "num_graphs",
            lambda g: (g["x"], g["batch"]),
            lambda pool=pool: lambda h, b: pool(h, b, NUM_GRAPHS),
            lambda pool=pool: lambda h, b: pool(h, b),
        )
        for pool in (global_add_pool, global_max_pool, global_mean_pool)
    },
    "avg_pool_x": (
        "avg_pool_x and max_pool_x",
        "batch_size",
        lambda g: (g["cluster"], g["x"], g["batch"]),
        lambda: lambda c, h, b: avg_pool_x(c, h, b, batch_size=NUM_GRAPHS, size=2)[0],
        lambda: lambda c, h, b: avg_pool_x(c, h, b, size=2)[0],
    ),
    "SumAggregation": (
        "SumAggregation",
        "dim_size",
        lambda g: (g["x"], g["batch"]),
        lambda: (lambda m: lambda h, b: m(h, b, dim_size=NUM_GRAPHS))(
            gnn.SumAggregation()
        ),
        lambda: (lambda m: lambda h, b: m(h, b))(gnn.SumAggregation()),
    ),
}

NUM_GRAPHS_MODULES = {
    "Set2Set": lambda: gnn.Set2Set(NUM_FEATURES, 2),
    "AttentionalAggregation": lambda: gnn.AttentionalAggregation(
        nn.Linear(NUM_FEATURES, 1)
    ),
    "GraphNormalization": lambda: gnn.GraphNormalization(NUM_FEATURES),
    "GraphSizeNormalization": lambda: gnn.GraphSizeNormalization(),
    "PairNormalization": lambda: gnn.PairNormalization(),
    "MeanSubtractionNormalization": lambda: gnn.MeanSubtractionNormalization(),
}
for name, make in NUM_GRAPHS_MODULES.items():
    CASES[name] = (
        name,
        "num_graphs",
        lambda g: (g["x"], g["batch"]),
        lambda make=make: (lambda m: lambda h, b: m(h, b, num_graphs=NUM_GRAPHS))(
            make()
        ),
        lambda make=make: (lambda m: lambda h, b: m(h, b))(make()),
    )

BATCH_SIZE_MODULES = {
    "InstanceNormalization": lambda: gnn.InstanceNormalization(NUM_FEATURES),
    "LayerNormalization": lambda: gnn.LayerNormalization(NUM_FEATURES, mode="graph"),
}
for name, make in BATCH_SIZE_MODULES.items():
    CASES[name] = (
        name,
        "batch_size",
        lambda g: (g["x"], g["batch"]),
        lambda make=make: (lambda m: lambda h, b: m(h, b, NUM_GRAPHS))(make()),
        lambda make=make: (lambda m: lambda h, b: m(h, b))(make()),
    )

CASES["HypergraphConv"] = (
    "HypergraphConv",
    "num_hyperedges",
    lambda g: (g["hyperedge_index"], g["x"]),
    lambda: (lambda m: lambda e, h: m(e, h, num_hyperedges=3))(
        gnn.HypergraphConv(NUM_FEATURES, 8)
    ),
    lambda: (lambda m: lambda e, h: m(e, h))(gnn.HypergraphConv(NUM_FEATURES, 8)),
)


def _attentive_fp():
    return gnn.AttentiveFP(
        NUM_FEATURES, 8, 2, edge_dim=3, num_layers=2, num_timesteps=2
    )


CASES["AttentiveFP"] = (
    "AttentiveFP",
    "num_graphs",
    lambda g: (g["x"], g["edge_index"], g["edge_features"], g["batch"]),
    lambda: (lambda m: lambda h, e, f, b: m(h, e, f, b, num_graphs=NUM_GRAPHS))(
        _attentive_fp()
    ),
    lambda: (lambda m: lambda h, e, f, b: m(h, e, f, b))(_attentive_fp()),
)


@pytest.mark.parametrize("name", sorted(CASES))
def test_compiles_with_size_and_matches_eager(graph, name):
    _, _, inputs, with_size, _ = CASES[name]
    mx.random.seed(1)
    fn = with_size()
    args = inputs(graph)
    eager = fn(*args)
    compiled = mx.compile(fn)(*args)
    assert mx.allclose(compiled, eager, atol=1e-5).item()


@pytest.mark.parametrize("name", sorted(CASES))
def test_error_names_the_argument_without_size(graph, name):
    owner, arg, inputs, _, without_size = CASES[name]
    with pytest.raises(ValueError, match=f"{owner} cannot infer `{arg}`") as info:
        mx.compile(without_size())(*inputs(graph))
    assert f"Pass `{arg}` explicitly" in str(info.value)


@pytest.mark.parametrize("name", ["degree", "global_add_pool", "SumAggregation"])
def test_eager_inference_is_unchanged(graph, name):
    _, _, inputs, with_size, without_size = CASES[name]
    args = inputs(graph)
    assert mx.allclose(without_size()(*args), with_size()(*args)).item()


def test_label_propagation_suggests_one_hot_labels(graph):
    model = gnn.LabelPropagation(num_layers=2, alpha=0.9)
    labels = graph["labels"]
    one_hot = (labels[:, None] == mx.arange(3)[None, :]).astype(mx.float32)
    edge_index = graph["edge_index"]

    compiled = mx.compile(lambda e, y: model(e, y))(edge_index, one_hot)
    assert mx.allclose(compiled, model(edge_index, labels), atol=1e-5).item()
    with pytest.raises(ValueError, match="Pass `y` one-hot encoded"):
        mx.compile(lambda e, y: model(e, y))(edge_index, labels)


def test_vmap_gets_the_same_error():
    with pytest.raises(ValueError, match="degree cannot infer `num_nodes`"):
        mx.vmap(lambda index: degree(index))(mx.array([[0, 1], [1, 0]]))


def test_infer_size():
    assert infer_size(mx.array([2, 0, 5]), "f", "n") == 6
    assert infer_size(mx.array([], dtype=mx.int32), "f", "n", empty=1) == 1
    # without `empty`, an empty index fails as it did before
    with pytest.raises(ValueError, match="max"):
        infer_size(mx.array([], dtype=mx.int32), "f", "n")
