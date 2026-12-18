import mlx.core as mx
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data.hypergraph_data import HyperGraphData as PyGHyperGraphData

from mlx_graphs.data import (
    GraphData,
    GraphDataBatch,
    HyperGraphData,
    HyperGraphDataBatch,
    batch,
)


def random_hypergraph(seed, num_nodes=None, with_features=True):
    """Random memberships; each hypergraph has its own numbers of nodes and
    hyperedges, and its last node belongs to no hyperedge."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 9))
    m = int(rng.integers(2, 5))
    nodes = rng.integers(0, n - 1, 3 * m)
    hyperedges = np.concatenate([np.arange(m), rng.integers(0, m, 2 * m)])
    edge_index = np.stack([nodes, hyperedges])
    arrays = dict(
        edge_index=edge_index,
        x=rng.normal(size=(n, 3)).astype(np.float32),
        edge_attr=rng.normal(size=(m, 2)).astype(np.float32),
    )
    kwargs = dict(edge_index=mx.array(edge_index))
    if with_features:
        kwargs["node_features"] = mx.array(arrays["x"])
        kwargs["edge_features"] = mx.array(arrays["edge_attr"])
    if num_nodes is not None:
        kwargs["num_nodes"] = n
    return HyperGraphData(**kwargs), arrays


def test_example_from_the_docs():
    # A = {0, 1, 2}; B = {0, 1}, {2, 3}
    a = HyperGraphData(mx.array([[0, 1, 2], [0, 0, 0]]), node_features=mx.ones((3, 1)))
    b = HyperGraphData(
        mx.array([[0, 1, 2, 3], [0, 0, 1, 1]]), node_features=mx.ones((4, 1))
    )

    batched = batch([a, b])

    assert batched.edge_index.tolist() == [[0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 1, 2, 2]]
    assert batched.num_nodes == 7
    assert batched.num_edges == 3


# ---------------------------------------------------------------- counts


def test_num_edges_counts_hyperedges():
    edge_index = mx.array([[0, 1, 2, 1, 2, 3, 4], [0, 0, 0, 1, 1, 1, 1]])
    assert HyperGraphData(edge_index).num_edges == 2
    # empty hyperedges after the largest id are counted through edge_features...
    graph = HyperGraphData(edge_index, edge_features=mx.ones((4, 3)))
    assert graph.num_edges == 4
    # ...or edge_labels
    assert HyperGraphData(edge_index, edge_labels=mx.zeros((3,))).num_edges == 3
    assert HyperGraphData(mx.zeros((2, 0), dtype=mx.int32)).num_edges == 0


def test_num_nodes_ignores_hyperedge_ids():
    # hyperedge id 5 is not a node: 2 nodes (GraphData would count 3 ids)
    edge_index = mx.array([[0, 1], [5, 5]])
    assert HyperGraphData(edge_index).num_nodes == 2
    assert GraphData(edge_index).num_nodes == 3
    assert HyperGraphData(edge_index, num_nodes=4).num_nodes == 4
    assert HyperGraphData(edge_index, node_features=mx.ones((6, 1))).num_nodes == 6
    assert HyperGraphData(mx.zeros((2, 0), dtype=mx.int32)).num_nodes == 0


def test_edge_attributes_are_per_hyperedge():
    edge_index = mx.array([[0, 1, 2, 2, 3], [0, 0, 0, 1, 1]])  # 4 nodes, 2 hyperedges
    graph = HyperGraphData(
        edge_index,
        node_features=mx.ones((4, 2)),
        edge_features=mx.ones((2, 3)),
        hyperedge_weight=mx.ones((2,)),
    )
    assert graph.is_edge_attr("edge_features")
    assert graph.is_edge_attr("hyperedge_weight")
    assert graph.is_node_attr("node_features")
    assert not graph.is_edge_attr("edge_index")


def test_has_isolated_nodes():
    edge_index = mx.array([[0, 1, 2], [0, 0, 1]])
    assert not HyperGraphData(edge_index).has_isolated_nodes()
    assert HyperGraphData(edge_index, num_nodes=4).has_isolated_nodes()
    assert HyperGraphData(
        mx.zeros((2, 0), dtype=mx.int32), num_nodes=2
    ).has_isolated_nodes()


def test_inc():
    graph = HyperGraphData(mx.array([[0, 1, 2], [0, 0, 1]]), num_nodes=5)
    assert graph.__inc__("edge_index") == [5, 2]
    assert graph.__inc__("other_index") == 5
    assert graph.__inc__("node_features") is None


# ------------------------------------------------------------ validation


def test_validate():
    edge_index = mx.array([[0, 1, 2], [0, 0, 1]])
    assert HyperGraphData(edge_index, node_features=mx.ones((3, 1))).validate()

    cases = {
        "larger node indices": HyperGraphData(
            edge_index, node_features=mx.ones((2, 1))
        ),
        "larger hyperedge indices": HyperGraphData(
            edge_index, edge_features=mx.ones((1, 2))
        ),
        "negative": HyperGraphData(mx.array([[0, -1], [0, 0]])),
        "one row per hyperedge": HyperGraphData(
            edge_index, edge_features=mx.ones((2, 1)), edge_labels=mx.ones((3,))
        ),
        "shape": HyperGraphData(mx.array([0, 1, 2])),
        "integer dtype": HyperGraphData(mx.array([[0.0, 1.0], [0.0, 0.0]])),
    }
    for message, graph in cases.items():
        with pytest.raises(ValueError, match=message):
            graph.validate()
        with pytest.warns(UserWarning, match=message):
            assert graph.validate(raise_on_error=False) is False


@pytest.mark.parametrize(
    "method, args",
    [
        ("subgraph", ([0],)),
        ("edge_subgraph", ([0],)),
        ("coalesce", ()),
        ("is_coalesced", ()),
        ("has_self_loops", ()),
        ("is_undirected", ()),
        ("is_directed", ()),
    ],
)
def test_pairwise_methods_are_not_implemented(method, args):
    graph = HyperGraphData(mx.array([[0, 1], [0, 0]]))
    with pytest.raises(NotImplementedError, match=method):
        getattr(graph, method)(*args)


# -------------------------------------------------------------- batching


@pytest.mark.parametrize("with_features", [True, False])
def test_batch_matches_pyg(with_features):
    graphs, pyg_graphs = [], []
    for seed in range(4):
        # without features, the counts come from explicit num_nodes and ids
        graph, arrays = random_hypergraph(
            seed, num_nodes=None if with_features else True, with_features=with_features
        )
        graphs.append(graph)
        pyg_kwargs = dict(edge_index=torch.tensor(arrays["edge_index"]))
        if with_features:
            pyg_kwargs["x"] = torch.tensor(arrays["x"])
            pyg_kwargs["edge_attr"] = torch.tensor(arrays["edge_attr"])
        else:
            pyg_kwargs["num_nodes"] = graph.num_nodes
        pyg_graphs.append(PyGHyperGraphData(**pyg_kwargs))

    batched = batch(graphs)
    expected = PyGBatch.from_data_list(pyg_graphs)

    assert isinstance(batched, HyperGraphDataBatch)
    np.testing.assert_array_equal(
        np.array(batched.edge_index), expected.edge_index.numpy()
    )
    np.testing.assert_array_equal(np.array(batched.batch), expected.batch.numpy())
    np.testing.assert_array_equal(np.array(batched.ptr), expected.ptr.numpy())
    assert batched.num_nodes == expected.num_nodes
    assert batched.num_edges == sum(g.num_edges for g in graphs)
    if with_features:
        np.testing.assert_array_equal(
            np.array(batched.edge_features), expected.edge_attr.numpy()
        )


def test_unbatch_round_trip_and_rebatch():
    graphs = [random_hypergraph(seed)[0] for seed in range(3)]
    batched = batch(graphs)

    unbatched = batched[:]

    for original, restored in zip(graphs, unbatched, strict=True):
        assert type(restored) is HyperGraphData
        assert restored.num_nodes == original.num_nodes
        assert restored.num_edges == original.num_edges
        for key in ("edge_index", "node_features", "edge_features"):
            assert mx.array_equal(getattr(restored, key), getattr(original, key))
    # unbatched hypergraphs batch again exactly as before
    assert mx.array_equal(batch(unbatched).edge_index, batched.edge_index)
    assert type(batched[1]) is HyperGraphData


def test_batch_hyperedge_ids_stay_within_each_graph():
    graphs = [random_hypergraph(seed)[0] for seed in range(5)]
    batched = batch(graphs)
    ptr_edges = np.cumsum([0] + [g.num_edges for g in graphs])
    graph_of_node = np.array(batched.batch)
    node_ids, hyperedge_ids = np.array(batched.edge_index)
    graph_of_hyperedge = np.searchsorted(ptr_edges, hyperedge_ids, side="right") - 1
    # every membership links a node and a hyperedge of the same graph
    np.testing.assert_array_equal(graph_of_node[node_ids], graph_of_hyperedge)


def test_mixed_batch_raises():
    hyper = HyperGraphData(mx.array([[0, 1], [0, 0]]))
    plain = GraphData(mx.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="HyperGraphData together"):
        batch([hyper, plain])
    with pytest.raises(ValueError, match="HyperGraphData together"):
        batch([plain, hyper])


def test_dataloader():
    # mlx_graphs.loaders needs mlx_cluster to import
    loaders = pytest.importorskip("mlx_graphs.loaders")
    graphs = [random_hypergraph(seed)[0] for seed in range(6)]
    seen = 0
    for batched in loaders.Dataloader(graphs, batch_size=4):
        assert isinstance(batched, HyperGraphDataBatch)
        assert int(mx.max(batched.edge_index[1]).item()) < batched.num_edges
        seen += batched.num_graphs
    assert seen == 6


def test_plain_graphs_still_batch_as_before():
    a = GraphData(mx.array([[0, 1], [1, 0]]), node_features=mx.ones((2, 1)))
    b = GraphData(mx.array([[0, 2], [1, 0]]), node_features=mx.ones((3, 1)))
    batched = batch([a, b])
    assert type(batched) is GraphDataBatch
    assert batched.edge_index.tolist() == [[0, 1, 2, 4], [1, 0, 3, 2]]
    assert type(batched[0]) is GraphData


def test_unbatch_keeps_custom_classes():
    class MyGraph(GraphData):
        pass

    graphs = [MyGraph(mx.array([[0, 1], [1, 0]]), node_features=mx.ones((2, 1)))] * 2
    assert all(type(g) is MyGraph for g in batch(graphs)[:])


def test_per_row_increments_need_a_2d_axis_1_attribute():
    class Bad(GraphData):
        def __inc__(self, key, *args, **kwargs):
            if key == "node_index_list":
                return [1, 2]
            return super().__inc__(key, *args, **kwargs)

        def __cat_dim__(self, key, *args, **kwargs):
            return 0 if key == "node_index_list" else super().__cat_dim__(key)

    graphs = [
        Bad(mx.array([[0], [1]]), node_index_list=mx.array([[0, 1]]), num_nodes=2)
    ] * 2
    with pytest.raises(ValueError, match="one increment per row"):
        batch(graphs)
