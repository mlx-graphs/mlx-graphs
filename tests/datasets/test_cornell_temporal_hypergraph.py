import os

import mlx.core as mx
import numpy as np
import pytest

from mlx_graphs.data import HyperGraphData, batch
from mlx_graphs.datasets import CornellTemporalHyperGraphDataset

SPLITS = {
    "train": [
        ("[3, 7]", "100"),
        ("[7, 8, 9]", "200"),
        ("[3]", "250"),
        ("[7, 3]", "300"),
    ],
    "val": [("[2, 12]", "350")],
    "test": [("[1, 5]", "400.5"), ("[5, 1, 9]", "401.0")],
}


def _write_raw(base_dir, name="email-Enron", setting="transductive", splits=SPLITS):
    raw = os.path.join(base_dir, f"cornell_{name}", "raw", setting)
    os.makedirs(raw)
    for split, rows in splits.items():
        with open(os.path.join(raw, f"{split}_df.csv"), "w") as f:
            f.write("hyperedge,nodes,timestamp\n")
            for i, (nodes, timestamp) in enumerate(rows):
                f.write(f'{i + 1},"{nodes}",{timestamp}\n')


def _load(tmp_path, split, **kwargs):
    return CornellTemporalHyperGraphDataset(
        "email-Enron", split=split, base_dir=str(tmp_path), **kwargs
    )[0]


def test_cornell_one_hypergraph_per_split(tmp_path):
    _write_raw(str(tmp_path))
    train = _load(tmp_path, "train")
    assert isinstance(train, HyperGraphData)
    # simplex i is hyperedge i, nodes in file order
    assert train.edge_index.tolist() == [
        [3, 7, 7, 8, 9, 3, 7, 3],
        [0, 0, 1, 1, 1, 2, 3, 3],
    ]
    assert train.num_edges == 4
    assert train.edge_timestamp.tolist() == [100, 200, 250, 300]
    assert train.edge_timestamp.dtype == mx.int64
    # node ids shared by the three splits: largest id (12, in val) + 1
    assert train.num_nodes == 13
    assert train.validate()

    test = _load(tmp_path, "test")
    assert test.num_nodes == 13
    assert test.edge_index.tolist() == [[1, 5, 5, 1, 9], [0, 0, 1, 1, 1]]
    assert test.edge_timestamp.dtype == mx.float32  # 400.5 is not an integer
    assert np.allclose(np.array(test.edge_timestamp), [400.5, 401.0])


def test_cornell_batches(tmp_path):
    _write_raw(str(tmp_path))
    train, val = _load(tmp_path, "train"), _load(tmp_path, "val")
    b = batch([train, val])
    assert b.num_nodes == 26 and b.num_edges == 5
    # val's nodes are offset by 13 nodes, its hyperedge by 4 hyperedges
    assert b.edge_index[:, -2:].tolist() == [[15, 25], [4, 4]]


def test_cornell_settings_are_separate(tmp_path):
    _write_raw(str(tmp_path))
    _write_raw(
        str(tmp_path),
        setting="inductive",
        splits={
            "train": [("[1, 2]", "1")],
            "val": [("[2]", "2")],
            "test": [("[3]", "3")],
        },
    )
    graph = _load(tmp_path, "train", setting="inductive")
    assert graph.edge_index.tolist() == [[1, 2], [0, 0]]
    assert graph.num_nodes == 4
    assert _load(tmp_path, "train").num_edges == 4


def test_cornell_does_not_evaluate_code(tmp_path):
    splits = dict(SPLITS, train=[("__import__('os').getcwd()", "1")])
    _write_raw(str(tmp_path), splits=splits)
    with pytest.raises(ValueError):
        _load(tmp_path, "train")


def test_cornell_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset"):
        CornellTemporalHyperGraphDataset("email", base_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Unknown split"):
        CornellTemporalHyperGraphDataset(
            "email-Enron", split="dev", base_dir=str(tmp_path)
        )
    with pytest.raises(ValueError, match="Unknown setting"):
        CornellTemporalHyperGraphDataset(
            "email-Enron", setting="online", base_dir=str(tmp_path)
        )


@pytest.mark.slow
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_cornell_matches_pyg_content(tmp_path, split):
    """Same simplices and timestamps as PyG, whose layout is one graph per
    simplex (see the docstring)."""
    from torch_geometric.datasets import CornellTemporalHyperGraphDataset as Ref

    name = "contact-primary-school"
    graph = CornellTemporalHyperGraphDataset(
        name, split=split, base_dir=str(tmp_path / "mxg")
    )[0]
    ref = Ref(str(tmp_path / "pyg"), name, split=split)

    assert graph.num_edges == len(ref)
    edge_index = np.array(graph.edge_index)
    starts = np.searchsorted(edge_index[1], np.arange(graph.num_edges + 1))
    for i, data in enumerate(ref):
        nodes = edge_index[0, starts[i] : starts[i + 1]]
        assert nodes.tolist() == data.edge_index[0].tolist(), i
    timestamps = np.array(graph.edge_timestamp, dtype=np.float32)
    assert np.array_equal(timestamps, np.concatenate([d.x.numpy()[0] for d in ref]))
    assert graph.validate()
