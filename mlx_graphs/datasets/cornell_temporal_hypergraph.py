import ast
import csv
import os
from typing import Callable, Literal, Optional

import mlx.core as mx
import numpy as np

from mlx_graphs.data import HyperGraphData
from mlx_graphs.datasets.dataset import Dataset
from mlx_graphs.datasets.utils import download

CORNELL_SPLITS = Literal["train", "val", "test"]
CORNELL_SETTINGS = Literal["transductive", "inductive"]


class CornellTemporalHyperGraphDataset(Dataset):
    """The temporal higher-order networks of the `"Simplicial Closure and
    Higher-Order Link Prediction" <https://arxiv.org/abs/1802.06916>`_ paper:
    timestamped sequences of simplices (sets of nodes), such as the recipients
    of an email, the people in a face-to-face contact, the sponsors of a bill
    or the tags of a question. See the `original datasets page
    <https://www.cs.cornell.edu/~arb/data/>`_ for details.

    The data is the train / validation / test split of PyG's
    ``CornellTemporalHyperGraphDataset`` (read from the same files), in a
    different layout. PyG makes every simplex a graph of its own, whose
    hyperedge id is the row number of the simplex and whose ``x`` is the
    timestamp, so its graphs do not have consistent numbers of nodes and
    hyperedges and cannot be batched. Here, a split is **one**
    :class:`~mlx_graphs.data.HyperGraphData`:

    - hyperedge ``i`` is the ``i``-th simplex of the split file, with its
      nodes in the order of the file (row 0 of ``edge_index``: node ids, row
      1: hyperedge ids);
    - ``edge_timestamp`` (one entry per hyperedge) is its timestamp, as
      ``int64`` when all the timestamps of the split are integers and as
      ``float32`` otherwise;
    - node ids are the original ids, shared by the three splits, and
      ``num_nodes`` is the largest node id of the three splits + 1, so that
      the splits of a setting use the same node numbering. (The original ids
      start at 1, so node 0 belongs to no hyperedge.)

    A simplex that occurs several times is one hyperedge per occurrence.

    Args:
        name: The name of the dataset, one of :attr:`names`.
        split: ``"train"``, ``"val"`` or ``"test"``. Default: ``"train"``.
        setting: ``"transductive"`` or ``"inductive"``. Default:
            ``"transductive"``.
        base_dir: Directory where to store dataset files. Default is
            in the local directory ``.mlx_graphs_data/``.
        pre_transform: A function/transform applied to the graph once, before
            it is saved.
        transform: A function/transform applied to the graph at every access.

    Example:

    .. code-block:: python

        from mlx_graphs.datasets import CornellTemporalHyperGraphDataset

        train = CornellTemporalHyperGraphDataset("email-Enron", split="train")
        graph = train[0]
        graph.num_edges  # number of simplices of the training split
        graph.edge_timestamp  # their timestamps

    References:
        - `Benson et al., "Simplicial Closure and Higher-Order Link
          Prediction", PNAS 2018 <https://arxiv.org/abs/1802.06916>`_
    """

    names = (
        "email-Eu",
        "email-Enron",
        "NDC-classes",
        "tags-math-sx",
        "email-Eu-25",
        "NDC-substances",
        "congress-bills",
        "tags-ask-ubuntu",
        "email-Enron-25",
        "NDC-classes-25",
        "threads-ask-ubuntu",
        "contact-high-school",
        "NDC-substances-25",
        "congress-bills-25",
        "contact-primary-school",
    )
    splits = ("train", "val", "test")
    _url = "https://huggingface.co/datasets/SauravMaheshkar/{}/resolve/main/processed/{}/{}"

    def __init__(
        self,
        name: str,
        split: CORNELL_SPLITS = "train",
        setting: CORNELL_SETTINGS = "transductive",
        base_dir: Optional[str] = None,
        pre_transform: Optional[Callable] = None,
        transform: Optional[Callable] = None,
    ):
        if name not in self.names:
            raise ValueError(f"Unknown dataset '{name}', expected one of {self.names}")
        if split not in self.splits:
            raise ValueError(f"Unknown split '{split}', expected one of {self.splits}")
        if setting not in ("transductive", "inductive"):
            raise ValueError(
                f"Unknown setting '{setting}', expected 'transductive' or 'inductive'"
            )
        self.dataset_name = name
        self.split = split
        self.setting = setting
        super().__init__(
            name=f"cornell_{name}",
            base_dir=base_dir,
            pre_transform=pre_transform,
            transform=transform,
        )

    @property
    def raw_path(self) -> str:
        return os.path.join(super().raw_path, self.setting)

    @property
    def processed_path(self) -> str:
        return os.path.join(super().processed_path, self.setting, self.split)

    def _raw_file(self, split: str) -> str:
        return os.path.join(self.raw_path, f"{split}_df.csv")

    def download(self):
        for split in self.splits:
            download(
                self._url.format(self.dataset_name, self.setting, f"{split}_df.csv"),
                path=self._raw_file(split),
            )

    @staticmethod
    def _read_split(path: str) -> tuple[list[list[int]], list[str]]:
        simplices, timestamps = [], []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                # "[3, 7, 9]" -> [3, 7, 9], without evaluating code
                nodes = ast.literal_eval(row["nodes"])
                if not isinstance(nodes, (list, tuple)):
                    raise ValueError(f"Invalid simplex {row['nodes']!r} in {path}")
                simplices.append([int(v) for v in nodes])
                timestamps.append(row["timestamp"])
        return simplices, timestamps

    def process(self):
        all_splits = {s: self._read_split(self._raw_file(s)) for s in self.splits}
        max_node = max(
            (
                max(nodes)
                for simplices, _ in all_splits.values()
                for nodes in simplices
                if nodes
            ),
            default=-1,
        )
        simplices, raw_timestamps = all_splits[self.split]

        sizes = np.array([len(nodes) for nodes in simplices], dtype=np.int64)
        nodes = np.fromiter(
            (v for simplex in simplices for v in simplex), np.int64, int(sizes.sum())
        )
        ids = np.repeat(np.arange(len(simplices), dtype=np.int64), sizes)

        values = np.array([float(t) for t in raw_timestamps], dtype=np.float64)
        integral = values.size == 0 or (
            np.all(np.isfinite(values))
            and np.all(values == np.round(values))
            and np.all(np.abs(values) < 2**53)
        )
        timestamp = (
            mx.array(values.astype(np.int64))
            if integral
            else mx.array(values.astype(np.float32))
        )

        self.graphs = [
            HyperGraphData(
                edge_index=mx.array(np.stack([nodes, ids]).astype(np.int32)),
                edge_timestamp=timestamp,
                num_nodes=max_node + 1,
            )
        ]
