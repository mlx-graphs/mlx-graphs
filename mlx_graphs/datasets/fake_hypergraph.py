from typing import Callable, Literal, Optional

import mlx.core as mx
import numpy as np

from mlx_graphs.data import HyperGraphData
from mlx_graphs.datasets.dataset import Dataset

FAKE_HYPERGRAPH_TASKS = Literal["auto", "node", "graph"]


def _around(rng: np.random.Generator, average: int, minimum: int = 1) -> int:
    """An integer drawn uniformly in ``[3/4 * average, 5/4 * average]``."""
    low = max(3 * average // 4, minimum)
    high = max(5 * average // 4, low)
    return int(rng.integers(low, high, endpoint=True))


class FakeHyperGraphDataset(Dataset):
    """A fake dataset of randomly generated
    :class:`~mlx_graphs.data.HyperGraphData`, to test hypergraph models and
    pipelines without downloading anything.

    Every graph gets about ``avg_num_nodes`` nodes and ``avg_num_hyperedges``
    hyperedges, whose sizes are drawn uniformly in
    ``[2, 2 * avg_hyperedge_size - 2]`` (capped at the number of nodes), and
    whose nodes are distinct and drawn uniformly. As in
    :class:`~mlx_graphs.datasets.FakeDataset`, node features are standard
    normal samples shifted by the (node or graph) label, so that the
    classification task is learnable. Graphs are generated once at
    construction and are deterministic for a given ``seed``.

    Args:
        num_graphs: The number of graphs. Default: ``1``.
        avg_num_nodes: The average number of nodes of a graph; the number of
            nodes of each graph is drawn uniformly in
            ``[3/4 * avg_num_nodes, 5/4 * avg_num_nodes]``. Default: ``1000``.
        avg_num_hyperedges: The average number of hyperedges of a graph, drawn
            the same way. Default: ``250``.
        avg_hyperedge_size: The average number of nodes of a hyperedge (at
            least 2). Default: ``4``.
        num_channels: The number of node features. If ``0``, the graphs have
            no node features and ``num_nodes`` is set instead.
            Default: ``64``.
        edge_dim: The number of hyperedge features (one row per hyperedge, in
            ``edge_features``). Default: ``0``.
        num_classes: The number of classes. Default: ``10``.
        task: Whether to return node-level (``"node"``) or graph-level
            (``"graph"``) labels. If ``"auto"``, graph-level labels are used
            when ``num_graphs > 1``, node-level labels otherwise.
            Default: ``"auto"``.
        seed: Seed of the random number generator. Default: ``None``
            (non-deterministic).
        pre_transform: A function/transform applied to each graph once, after
            generation.
        transform: A function/transform applied to the graph at every access.

    Example:

    .. code-block:: python

        from mlx_graphs.datasets import FakeHyperGraphDataset

        dataset = FakeHyperGraphDataset(
            num_graphs=8, avg_num_nodes=50, avg_num_hyperedges=12, seed=0
        )
        >>> fake_hypergraph(num_graphs=8)

        dataset[0]
        >>> HyperGraphData(
                edge_index(shape=(2, 50), int32)
                node_features(shape=(54, 64), float32)
                graph_labels(shape=(1,), int32))
    """

    def __init__(
        self,
        num_graphs: int = 1,
        avg_num_nodes: int = 1000,
        avg_num_hyperedges: int = 250,
        avg_hyperedge_size: int = 4,
        num_channels: int = 64,
        edge_dim: int = 0,
        num_classes: int = 10,
        task: FAKE_HYPERGRAPH_TASKS = "auto",
        seed: Optional[int] = None,
        pre_transform: Optional[Callable] = None,
        transform: Optional[Callable] = None,
    ):
        if task == "auto":
            task = "graph" if num_graphs > 1 else "node"
        if task not in ("node", "graph"):
            raise ValueError(f"Invalid task '{task}', expected 'node' or 'graph'")
        self._num_graphs = max(num_graphs, 1)
        self.avg_hyperedge_size = max(avg_hyperedge_size, 2)
        self.avg_num_nodes = max(avg_num_nodes, self.avg_hyperedge_size)
        self.avg_num_hyperedges = max(avg_num_hyperedges, 1)
        self.num_channels = num_channels
        self.edge_dim = edge_dim
        self._num_classes_ = num_classes
        self.task = task
        self.seed = seed
        super().__init__(
            name="fake_hypergraph", pre_transform=pre_transform, transform=transform
        )

    def _load(self):
        # generated in memory, nothing is downloaded or saved
        self._process()

    def download(self):
        pass

    def process(self):
        rng = np.random.default_rng(self.seed)
        self.graphs = [self._generate_graph(rng) for _ in range(self._num_graphs)]

    def _generate_graph(self, rng: np.random.Generator) -> HyperGraphData:
        num_nodes = _around(rng, self.avg_num_nodes, minimum=2)
        num_hyperedges = _around(rng, self.avg_num_hyperedges)
        max_size = min(2 * self.avg_hyperedge_size - 2, num_nodes)
        sizes = rng.integers(2, max_size, num_hyperedges, endpoint=True)
        nodes = np.concatenate(
            [rng.choice(num_nodes, size, replace=False) for size in sizes]
        )
        ids = np.repeat(np.arange(num_hyperedges), sizes)
        graph = HyperGraphData(
            edge_index=mx.array(np.stack([nodes, ids]).astype(np.int32))
        )

        node_labels = graph_labels = None
        if self._num_classes_ > 0 and self.task == "node":
            node_labels = rng.integers(0, self._num_classes_, num_nodes).astype(
                np.int32
            )
        elif self._num_classes_ > 0:
            graph_labels = rng.integers(0, self._num_classes_, 1).astype(np.int32)

        if self.num_channels > 0:
            x = rng.standard_normal((num_nodes, self.num_channels), dtype=np.float32)
            if node_labels is not None:
                x = x + node_labels[:, None]
            elif graph_labels is not None:
                x = x + graph_labels
            graph.node_features = mx.array(x)
        else:
            graph.num_nodes = num_nodes
        if node_labels is not None:
            graph.node_labels = mx.array(node_labels)
        if graph_labels is not None:
            graph.graph_labels = mx.array(graph_labels)
        if self.edge_dim > 0:
            graph.edge_features = mx.array(
                rng.random((num_hyperedges, self.edge_dim), dtype=np.float32)
            )
        return graph
