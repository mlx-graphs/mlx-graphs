import numpy as np
import pytest

from mlx_graphs.data import HyperGraphData, HyperGraphDataBatch, batch
from mlx_graphs.datasets import FakeHyperGraphDataset
from mlx_graphs.nn import HypergraphConv


def test_fake_hypergraph_node_task():
    dataset = FakeHyperGraphDataset(
        avg_num_nodes=100, avg_num_hyperedges=40, avg_hyperedge_size=5, seed=0
    )
    assert len(dataset) == 1
    graph = dataset[0]
    assert isinstance(graph, HyperGraphData)
    assert 75 <= graph.num_nodes <= 125
    assert 30 <= graph.num_edges <= 50
    edge_index = np.array(graph.edge_index)
    sizes = np.bincount(edge_index[1])
    assert sizes.min() >= 2 and sizes.max() <= 8
    for e in range(graph.num_edges):  # distinct nodes in a hyperedge
        members = edge_index[0, edge_index[1] == e]
        assert len(set(members.tolist())) == members.size
    assert graph.node_features.shape == (graph.num_nodes, 64)
    assert graph.node_labels.shape == (graph.num_nodes,)
    assert graph.graph_labels is None
    assert graph.validate()


def test_fake_hypergraph_graph_task_batches():
    dataset = FakeHyperGraphDataset(
        num_graphs=6, avg_num_nodes=30, avg_num_hyperedges=10, num_classes=3, seed=1
    )
    assert dataset.num_graphs == 6
    assert all(g.graph_labels.shape == (1,) for g in dataset)
    assert dataset.num_classes <= 3
    b = batch(list(dataset))
    assert isinstance(b, HyperGraphDataBatch)
    assert b.num_nodes == sum(g.num_nodes for g in dataset)
    assert b.num_edges == sum(g.num_edges for g in dataset)
    out = HypergraphConv(64, 8)(b.edge_index, b.node_features)
    assert out.shape == (b.num_nodes, 8)


def test_fake_hypergraph_options():
    graph = FakeHyperGraphDataset(
        avg_num_nodes=20, num_channels=0, edge_dim=3, num_classes=0, seed=2
    )[0]
    assert graph.node_features is None and graph.node_labels is None
    assert graph.num_nodes >= 15
    assert graph.edge_features.shape == (graph.num_edges, 3)
    assert graph.validate()


def test_fake_hypergraph_is_deterministic():
    a, b = FakeHyperGraphDataset(seed=3)[0], FakeHyperGraphDataset(seed=3)[0]
    assert np.array_equal(np.array(a.edge_index), np.array(b.edge_index))
    assert np.array_equal(np.array(a.node_features), np.array(b.node_features))


def test_fake_hypergraph_invalid_task():
    with pytest.raises(ValueError, match="Invalid task"):
        FakeHyperGraphDataset(task="edge")
