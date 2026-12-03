import os
from typing import Callable, Literal, Optional

import mlx.core as mx
import numpy as np

from mlx_graphs.data import HyperGraphData
from mlx_graphs.datasets.dataset import Dataset
from mlx_graphs.datasets.utils import download
from mlx_graphs.datasets.utils.safe_pickle import restricted_pickle_load

HYPERGCN_KINDS = Literal["cocitation", "coauthorship"]


class HyperGCNDataset(Dataset):
    """The co-citation and co-authorship hypergraphs of the `"HyperGCN: A New
    Method of Training Graph Convolutional Networks on Hypergraphs"
    <https://arxiv.org/abs/1809.02589>`_ paper, the standard node
    classification benchmarks of hypergraph neural networks (HyperGCN, HNHN,
    AllSet, ED-HNN, DHG-Bench).

    Nodes are papers, with bag-of-words (TF-IDF for PubMed) features, and the
    task is to predict their topic. A hyperedge groups:

    - ``kind="cocitation"`` (Cora, CiteSeer, PubMed): the papers cited by one
      paper;
    - ``kind="coauthorship"`` (Cora, DBLP): the papers written by one author.

    Each dataset is one :class:`~mlx_graphs.data.HyperGraphData`, whose
    ``edge_index`` holds the node-hyperedge memberships (row 0: nodes, row 1:
    hyperedges). The hyperedges keep the order of the original files, with
    their nodes sorted. The 10 train/test splits of HyperGCN are stored as
    masks of shape ``[num_nodes, 10]`` in ``train_mask`` and ``test_mask``
    (they have no validation set). The data is read from the `HyperGCN
    repository <https://github.com/malllabiisc/HyperGCN>`_, at a fixed commit.

    Note:
        The co-citation hypergraphs leave many nodes in no hyperedge (1,274
        of the 2,708 nodes of Cora). Hypergraph models commonly add one
        self-loop hyperedge ``{v}`` per node (as AllSet does), which a model
        can do on ``edge_index`` before training.

    .. list-table::
        :widths: 14 14 10 12 12 10 10
        :header-rows: 1

        * - kind
          - name
          - #nodes
          - #hyperedges
          - #memberships
          - #features
          - #classes
        * - cocitation
          - cora
          - 2,708
          - 1,579
          - 4,786
          - 1,433
          - 7
        * - cocitation
          - citeseer
          - 3,312
          - 1,079
          - 3,453
          - 3,703
          - 6
        * - cocitation
          - pubmed
          - 19,717
          - 7,963
          - 34,629
          - 500
          - 3
        * - coauthorship
          - cora
          - 2,708
          - 1,072
          - 4,585
          - 1,433
          - 7
        * - coauthorship
          - dblp
          - 41,302
          - 22,363
          - 99,561
          - 1,425
          - 6

    Args:
        name: ``"cora"``, ``"citeseer"`` or ``"pubmed"`` for co-citation;
            ``"cora"`` or ``"dblp"`` for co-authorship.
        kind: ``"cocitation"`` or ``"coauthorship"``. Default:
            ``"cocitation"``.
        base_dir: Directory where to store dataset files. Default is
            in the local directory ``.mlx_graphs_data/``.
        pre_transform: A function/transform applied to the graph once, before
            it is saved.
        transform: A function/transform applied to the graph at every access.

    Example:

    .. code-block:: python

        from mlx_graphs.datasets import HyperGCNDataset

        dataset = HyperGCNDataset("cora", kind="cocitation")
        >>> hypergcn_cocitation_cora(num_graphs=1)

        dataset[0]
        >>> HyperGraphData(
                edge_index(shape=(2, 4786), int32)
                node_features(shape=(2708, 1433), float32)
                node_labels(shape=(2708,), int32)
                train_mask(shape=(2708, 10), bool)
                test_mask(shape=(2708, 10), bool))

        # the nodes of split 0 to train on
        train_mask = dataset[0].train_mask[:, 0]

    References:
        - `Yadati et al., "HyperGCN: A New Method of Training Graph
          Convolutional Networks on Hypergraphs", NeurIPS 2019
          <https://arxiv.org/abs/1809.02589>`_
    """

    _commit = "de049387d8d8c9fe6ebab83cb4b49cacfd4ed534"
    _url = f"https://raw.githubusercontent.com/malllabiisc/HyperGCN/{_commit}/data"
    names = {
        "cocitation": ("cora", "citeseer", "pubmed"),
        "coauthorship": ("cora", "dblp"),
    }
    num_splits = 10

    def __init__(
        self,
        name: str,
        kind: HYPERGCN_KINDS = "cocitation",
        base_dir: Optional[str] = None,
        pre_transform: Optional[Callable] = None,
        transform: Optional[Callable] = None,
    ):
        name = name.lower()
        if kind not in self.names:
            raise ValueError(
                f"Unknown kind '{kind}', expected one of {list(self.names)}"
            )
        if name not in self.names[kind]:
            raise ValueError(
                f"Unknown {kind} dataset '{name}', expected one of "
                f"{list(self.names[kind])}"
            )
        self.kind = kind
        self.dataset_name = name
        super().__init__(
            name=f"hypergcn_{kind}_{name}",
            base_dir=base_dir,
            pre_transform=pre_transform,
            transform=transform,
        )

    @property
    def _files(self) -> list[str]:
        splits = [f"splits/{i}.pickle" for i in range(1, self.num_splits + 1)]
        return ["features.pickle", "hypergraph.pickle", "labels.pickle", *splits]

    def download(self):
        for file in self._files:
            download(
                f"{self._url}/{self.kind}/{self.dataset_name}/{file}",
                path=os.path.join(self.raw_path, file),
            )

    def _load_raw(self, file: str):
        return restricted_pickle_load(os.path.join(self.raw_path, file))

    def process(self):
        features = self._load_raw("features.pickle").toarray(np.float32)
        num_nodes = features.shape[0]
        labels = np.array([int(y) for y in self._load_raw("labels.pickle")])
        hyperedges = self._load_raw("hypergraph.pickle")

        nodes, ids = [], []
        for hyperedge_id, members in enumerate(hyperedges.values()):
            members = np.unique(np.fromiter((int(v) for v in members), np.int64))
            nodes.append(members)
            ids.append(np.full(members.size, hyperedge_id, dtype=np.int64))
        edge_index = np.stack([np.concatenate(nodes), np.concatenate(ids)])

        if labels.shape[0] != num_nodes:
            raise ValueError(
                f"{labels.shape[0]} labels for {num_nodes} nodes in {self.name}"
            )
        if edge_index.size and (
            edge_index[0].min() < 0 or edge_index[0].max() >= num_nodes
        ):
            raise ValueError(f"Hyperedges with unknown nodes in {self.name}")

        train_mask = np.zeros((num_nodes, self.num_splits), dtype=bool)
        test_mask = np.zeros((num_nodes, self.num_splits), dtype=bool)
        for i in range(self.num_splits):
            split = self._load_raw(f"splits/{i + 1}.pickle")
            train_mask[np.array(split["train"], dtype=np.int64), i] = True
            test_mask[np.array(split["test"], dtype=np.int64), i] = True

        self.graphs = [
            HyperGraphData(
                edge_index=mx.array(edge_index.astype(np.int32)),
                node_features=mx.array(features),
                node_labels=mx.array(labels.astype(np.int32)),
                train_mask=mx.array(train_mask),
                test_mask=mx.array(test_mask),
                num_nodes=num_nodes,
            )
        ]
