import os
import pickle

import numpy as np
import pytest

from mlx_graphs.data import HyperGraphData
from mlx_graphs.datasets import HyperGCNDataset


def _write_raw(base_dir: str, kind: str, name: str, hyperedges: dict, splits=None):
    """Raw files of HyperGCN's format: a CSR matrix of features, a dict of
    hyperedges, a list of labels and 10 {"train", "test"} splits."""
    sparse = pytest.importorskip("scipy.sparse")
    raw = os.path.join(base_dir, f"hypergcn_{kind}_{name}", "raw")
    os.makedirs(os.path.join(raw, "splits"))
    features = np.eye(5, 3, dtype=np.float32) * 2
    objects = {
        "features.pickle": sparse.csr_matrix(features),
        "hypergraph.pickle": hyperedges,
        "labels.pickle": [0, 1, 2, 1, 0],
    }
    for i in range(1, 11):
        split = splits or {"train": [np.int64(i % 5)], "test": [np.int64((i + 1) % 5)]}
        objects[f"splits/{i}.pickle"] = split
    for file, obj in objects.items():
        with open(os.path.join(raw, file), "wb") as f:
            pickle.dump(obj, f, protocol=4)
    return features


def test_hypergcn_processes_raw_files(tmp_path):
    hyperedges = {
        np.int32(4): {np.int32(2), np.int32(0), np.int32(1)},
        np.int32(0): {np.int32(3), np.int32(1)},
    }
    features = _write_raw(str(tmp_path), "cocitation", "cora", hyperedges)
    dataset = HyperGCNDataset("cora", base_dir=str(tmp_path))
    graph = dataset[0]

    assert isinstance(graph, HyperGraphData)
    # hyperedges in file order, nodes sorted
    assert graph.edge_index.tolist() == [[0, 1, 2, 1, 3], [0, 0, 0, 1, 1]]
    assert graph.num_nodes == 5 and graph.num_edges == 2
    assert graph.has_isolated_nodes()  # node 4
    assert np.array_equal(np.array(graph.node_features), features)
    assert graph.node_labels.tolist() == [0, 1, 2, 1, 0]
    assert graph.train_mask.shape == graph.test_mask.shape == (5, 10)
    assert np.array(graph.train_mask[:, 0]).nonzero()[0].tolist() == [1]
    assert np.array(graph.test_mask[:, 0]).nonzero()[0].tolist() == [2]
    assert dataset.num_classes == 3
    assert graph.validate()

    # processed once, then loaded from disk as a HyperGraphData
    again = HyperGCNDataset("cora", base_dir=str(tmp_path))[0]
    assert isinstance(again, HyperGraphData)
    assert again.edge_index.tolist() == graph.edge_index.tolist()


def test_hypergcn_coauthorship_author_keys(tmp_path):
    hyperedges = {"A Author": [3, 0], "B Author": [1, 2, 4]}
    _write_raw(str(tmp_path), "coauthorship", "cora", hyperedges)
    graph = HyperGCNDataset("cora", kind="coauthorship", base_dir=str(tmp_path))[0]
    assert graph.edge_index.tolist() == [[0, 3, 1, 2, 4], [0, 0, 1, 1, 1]]
    assert not graph.has_isolated_nodes()


def test_hypergcn_rejects_unknown_nodes(tmp_path):
    _write_raw(str(tmp_path), "cocitation", "cora", {0: [1, 9]})
    with pytest.raises(ValueError, match="unknown nodes"):
        HyperGCNDataset("cora", base_dir=str(tmp_path))


def test_hypergcn_invalid_names(tmp_path):
    with pytest.raises(ValueError, match="Unknown kind"):
        HyperGCNDataset("cora", kind="cociting", base_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Unknown coauthorship dataset"):
        HyperGCNDataset("pubmed", kind="coauthorship", base_dir=str(tmp_path))


EXPECTED = {
    # (kind, name): nodes, hyperedges, memberships, features, classes, train size
    ("cocitation", "cora"): (2708, 1579, 4786, 1433, 7, 140),
    ("cocitation", "citeseer"): (3312, 1079, 3453, 3703, 6, 138),
    ("cocitation", "pubmed"): (19717, 7963, 34629, 500, 3, 78),
    ("coauthorship", "cora"): (2708, 1072, 4585, 1433, 7, 140),
    ("coauthorship", "dblp"): (41302, 22363, 99561, 1425, 6, 1740),
}


@pytest.mark.slow
@pytest.mark.parametrize("kind, name", list(EXPECTED))
def test_hypergcn_download(tmp_path, kind, name):
    dataset = HyperGCNDataset(name, kind=kind, base_dir=str(tmp_path))
    graph = dataset[0]
    nodes, hyperedges, memberships, features, classes, train = EXPECTED[(kind, name)]
    assert graph.num_nodes == nodes
    assert graph.num_edges == hyperedges
    assert graph.edge_index.shape == (2, memberships)
    assert graph.num_node_features == features
    assert dataset.num_classes == classes
    train_mask, test_mask = np.array(graph.train_mask), np.array(graph.test_mask)
    assert (train_mask.sum(0) == train).all()
    assert not (train_mask & test_mask).any()
    assert (train_mask | test_mask).all()  # every node is in train or test
    assert graph.validate()

    # features equal SciPy's unpickling of the raw file
    sparse = pytest.importorskip("scipy.sparse")  # noqa: F841
    with open(os.path.join(dataset.raw_path, "features.pickle"), "rb") as f:
        reference = pickle.load(f).toarray()  # nosec B301 - checked file, test only
    assert np.array_equal(np.array(graph.node_features), reference)
