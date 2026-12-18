"""PGExplainer, following ``torch_geometric.explain.algorithm.PGExplainer``."""

from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from mlx_graphs.explain.algorithm.base import (
    ExplainerAlgorithm,
    Index,
    explanation_loss,
    forward,
    select,
    select_target,
)
from mlx_graphs.explain.algorithm.embeddings import (
    get_embeddings,
    message_passing_layers,
)
from mlx_graphs.explain.config import ExplainerConfig, ModelConfig
from mlx_graphs.explain.explanation import Explanation
from mlx_graphs.utils import k_hop_subgraph

DEFAULT_COEFFS = {
    "edge_size": 0.05,
    "edge_ent": 1.0,
    "temp": (5.0, 2.0),
    "bias": 0.01,
}


class PGExplainer(ExplainerAlgorithm):
    """PGExplainer from `"Parameterized Explainer for Graph Neural Network"
    <https://arxiv.org/abs/2011.04573>`_.

    Instead of optimizing a mask for every prediction like
    :class:`GNNExplainer`, PGExplainer trains a small MLP once. The MLP
    predicts the importance of an edge from the embeddings of its two nodes
    (and of the explained node, for node-level tasks). After training, an
    explanation is a single forward pass, also for nodes and graphs not seen
    during training.

    It must be trained with :meth:`train` before explaining:

    .. code-block:: python

        explainer = Explainer(
            model=model,
            algorithm=PGExplainer(epochs=30, lr=0.003),
            explanation_type="phenomenon",
            edge_mask_type="object",
            model_config=dict(
                mode="multiclass_classification", task_level="node", return_type="raw"
            ),
        )
        for epoch in range(30):
            for index in train_nodes:  # node-level: one node per step
                loss = explainer.algorithm.train(
                    epoch, model, edge_index, node_features, target=target, index=index
                )
        explanation = explainer(edge_index, node_features, target=target, index=10)

    Only ``explanation_type="phenomenon"`` and edge masks (no node mask) are
    supported, as in PyG. Edge masks are passed to the model as
    ``edge_weights``, so the model must accept that keyword (see
    :func:`~mlx_graphs.explain.algorithm.base.forward`).

    The node embeddings are the output of the last
    :class:`~mlx_graphs.nn.MessagePassing` layer called by the model, recorded
    with :func:`~mlx_graphs.explain.algorithm.embeddings.get_embeddings` (not
    thread-safe). Pass ``embedding_fn`` to compute them yourself instead.
    For node-level tasks, edges outside the receptive field of the explained
    node get a mask of 0; the receptive field has as many hops as the model
    has message passing layer calls (or layers, with ``embedding_fn``).

    Note:
        With the default coefficients, training usually pushes the MLP's
        outputs far into the flat part of the sigmoid, so the returned mask
        values tend to be all close to 0 (sometimes all close to 1) and only
        their order is informative. Select edges by rank
        (``explanation.threshold("topk", k)``) or relative to the maximum,
        rather than with an absolute cutoff.

    Args:
        epochs: number of training epochs. Explaining is only possible once
            :meth:`train` has been called with ``epoch = epochs - 1``.
        lr: Adam learning rate of the MLP. Default: 0.003
        hidden_dim: hidden size of the MLP. Default: 64
        embedding_fn: optional ``fn(model, edge_index, node_features, **kwargs)``
            returning the ``[N, D]`` node embeddings.
        seed: optional seed, applied when the MLP is created.
        **coeffs: overrides of the coefficients ``edge_size`` (0.05),
            ``edge_ent`` (1.0), ``temp`` (start and end temperature,
            ``(5.0, 2.0)``) and ``bias`` (0.01).
    """

    def __init__(
        self,
        epochs: int,
        lr: float = 0.003,
        hidden_dim: int = 64,
        embedding_fn: Optional[Callable[..., mx.array]] = None,
        seed: Optional[int] = None,
        **coeffs,
    ):
        unknown = set(coeffs) - set(DEFAULT_COEFFS)
        if unknown:
            raise ValueError(f"Unknown coefficients: {sorted(unknown)}")
        if epochs <= 0:
            raise ValueError(f"`epochs` must be positive (got {epochs})")
        self.epochs = epochs
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.embedding_fn = embedding_fn
        self.seed = seed
        self.coeffs = {**DEFAULT_COEFFS, **coeffs}
        self.reset_parameters()

    def reset_parameters(self):
        """Forgets the trained MLP, to train again from scratch."""
        self.mlp: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self._curr_epoch = -1
        self._num_hops: Optional[int] = None

    # ------------------------------------------------------------- config

    def connect(self, explainer_config: ExplainerConfig, model_config: ModelConfig):
        if explainer_config.explanation_type != "phenomenon":
            raise ValueError(
                "PGExplainer only supports explanation_type='phenomenon' "
                f"(got {explainer_config.explanation_type!r})"
            )
        if explainer_config.node_mask_type is not None:
            raise ValueError(
                "PGExplainer does not explain node features: node_mask_type "
                f"must be None (got {explainer_config.node_mask_type!r})"
            )
        super().connect(explainer_config, model_config)

    def supports(self) -> bool:
        return (
            self.explainer_config.explanation_type == "phenomenon"
            and self.explainer_config.node_mask_type is None
            and self.explainer_config.edge_mask_type == "object"
        )

    # ------------------------------------------------------------ training

    def train(
        self,
        epoch: int,
        model: Callable,
        edge_index: mx.array,
        node_features: mx.array,
        *,
        target: mx.array,
        index: Index = None,
        **kwargs: Any,
    ) -> float:
        """Runs one optimization step of the MLP and returns the loss.

        Call it for every epoch in ``range(epochs)``, and for node-level tasks
        once per node to train on (``index`` must be a single node).

        Args:
            epoch: the current epoch, which sets the sampling temperature.
            model: the model to explain.
            edge_index: graph connectivity, shape ``[2, E]``.
            node_features: node features, shape ``[N, F]``.
            target: the target of the model (e.g. the node or graph labels).
            index: the node to train on (node-level tasks only).
            **kwargs: extra arguments passed to the model.
        """
        index = self._check_index(index)
        was_training = getattr(model, "training", False)
        if hasattr(model, "eval"):
            model.eval()
        try:
            z = self._embeddings(model, edge_index, node_features, **kwargs)
            hard = self._hard_mask(edge_index, node_features.shape[0], index)
            inputs = self._inputs(z, edge_index, index)
            self._build(inputs.shape[-1])

            temperature = self._temperature(epoch)
            bias = self.coeffs["bias"]
            eps = (1 - 2 * bias) * mx.random.uniform(
                shape=(edge_index.shape[1],)
            ) + bias
            noise = mx.log(eps) - mx.log(1 - eps)
            target_sel = select_target(target, index, self.model_config)

            def loss_fn():
                logits = self.mlp(inputs).reshape(-1)
                edge_mask = mx.sigmoid((noise + logits) / temperature)
                out = forward(model, edge_index, node_features, edge_mask, **kwargs)
                out = select(out, index, self.model_config)
                loss = explanation_loss(out, target_sel, self.model_config)
                return loss + self._regularization(edge_mask, hard)

            loss, grads = nn.value_and_grad(self.mlp, loss_fn)()
            self.optimizer.update(self.mlp, grads)
            mx.eval(self.mlp.parameters(), self.optimizer.state, loss)
        finally:
            if was_training and hasattr(model, "train"):
                model.train()
        self._curr_epoch = epoch
        return float(loss)

    # --------------------------------------------------------- explanation

    def forward(
        self,
        model: Callable,
        edge_index: mx.array,
        node_features: mx.array,
        *,
        target: mx.array,
        index: Index = None,
        **kwargs: Any,
    ) -> Explanation:
        if self.mlp is None or self._curr_epoch < self.epochs - 1:
            raise ValueError(
                f"PGExplainer is not fully trained yet (trained for "
                f"{self._curr_epoch + 1} of {self.epochs} epochs). Train it first "
                "with `explainer.algorithm.train(epoch, model, edge_index, "
                "node_features, target=..., index=...)` for every epoch."
            )
        index = self._check_index(index)
        z = self._embeddings(model, edge_index, node_features, **kwargs)
        logits = self.mlp(self._inputs(z, edge_index, index)).reshape(-1)
        edge_mask = mx.sigmoid(logits)
        hard = self._hard_mask(edge_index, node_features.shape[0], index)
        if hard is not None:
            edge_mask = edge_mask * hard
        return Explanation(
            edge_mask=edge_mask,
            edge_index=edge_index,
            node_features=node_features,
            target=target,
            index=index,
        )

    # ------------------------------------------------------------- helpers

    def _check_index(self, index: Index) -> Optional[int]:
        if self.model_config.task_level != "node":
            return index
        if index is None:
            raise ValueError("`index` is required for node-level PGExplainer")
        if isinstance(index, mx.array):
            if index.size != 1:
                raise ValueError(
                    "PGExplainer explains one node at a time: `index` must be a "
                    f"single node (got {index.size} nodes)"
                )
            index = index.item()
        return int(index)

    def _embeddings(self, model, edge_index, node_features, **kwargs) -> mx.array:
        if self.embedding_fn is not None:
            z = self.embedding_fn(model, edge_index, node_features, **kwargs)
            if self._num_hops is None:
                self._num_hops = len(message_passing_layers(model))
        else:
            embeddings = get_embeddings(model, edge_index, node_features, **kwargs)
            if not embeddings:
                raise ValueError(
                    "No embeddings were recorded: the model has no "
                    "`MessagePassing` layers. Pass `embedding_fn` to PGExplainer."
                )
            z = embeddings[-1]
            self._num_hops = len(embeddings)
        if z.ndim != 2 or z.shape[0] != node_features.shape[0]:
            raise ValueError(
                f"Node embeddings must have shape [num_nodes, dim] (got {z.shape})"
            )
        return mx.stop_gradient(z)

    def _inputs(self, z: mx.array, edge_index: mx.array, index) -> mx.array:
        zs = [z[edge_index[0]], z[edge_index[1]]]
        if self.model_config.task_level == "node":
            zs.append(mx.broadcast_to(z[index], zs[0].shape))
        return mx.concatenate(zs, axis=-1)

    def _hard_mask(self, edge_index, num_nodes, index) -> Optional[mx.array]:
        """1 for the edges in the receptive field of node ``index``, else 0."""
        if self.model_config.task_level != "node" or not self._num_hops:
            return None
        *_, in_field = k_hop_subgraph(
            index, self._num_hops, edge_index, num_nodes=num_nodes
        )
        return in_field.astype(mx.float32)

    def _build(self, in_dim: int):
        if self.mlp is not None:
            return
        if self.seed is not None:
            mx.random.seed(self.seed)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim), nn.ReLU(), nn.Linear(self.hidden_dim, 1)
        )
        self.optimizer = optim.Adam(learning_rate=self.lr)
        mx.eval(self.mlp.parameters())

    def _temperature(self, epoch: int) -> float:
        start, end = self.coeffs["temp"]
        return start * (end / start) ** (epoch / self.epochs)

    def _regularization(self, edge_mask: mx.array, hard: Optional[mx.array]):
        keep = mx.ones_like(edge_mask) if hard is None else hard
        count = mx.maximum(keep.sum(), 1)
        size = self.coeffs["edge_size"] * (edge_mask * keep).sum()
        m = 0.99 * edge_mask + 0.005
        ent = -m * mx.log(m) - (1 - m) * mx.log(1 - m)
        return size + self.coeffs["edge_ent"] * (ent * keep).sum() / count

    def __repr__(self) -> str:
        return f"PGExplainer(epochs={self.epochs}, lr={self.lr})"
