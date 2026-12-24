from typing import Optional

import mlx.core as mx

from mlx_graphs.nn.linear import Linear
from mlx_graphs.nn.message_passing import MessagePassing, fused_message_passing
from mlx_graphs.utils import scatter
from mlx_graphs.utils._infer import infer_size

# Aggregations that commute with scaling each output row by a value >= 0
_ROW_SCALABLE_AGGRS = ("add", "mean", "max", "min")


def _safe_inverse(x: mx.array) -> mx.array:
    """``1 / x``, with 0 where ``x`` is 0 (empty hyperedges, isolated nodes)."""
    is_zero = x == 0
    return mx.where(is_zero, 0, 1 / mx.where(is_zero, 1, x))


@fused_message_passing
class HypergraphConv(MessagePassing):
    r"""Hypergraph convolution from the `"Hypergraph Convolution and Hypergraph
    Attention" <https://arxiv.org/abs/1901.08150>`_ paper (without attention),
    computed as in PyG's ``HypergraphConv``.

    In a hypergraph, one hyperedge connects any number of nodes. The layer
    first averages the (projected) features of the nodes of each hyperedge,
    then gives every node the average of its hyperedges:

    .. math::
        \mathbf{X}^{\prime} = \mathbf{D}^{-1} \mathbf{H} \mathbf{B}^{-1}
        \mathbf{H}^{\top} \mathbf{X} \mathbf{\Theta}

    where :math:`\mathbf{H} \in \{0, 1\}^{N \times M}` is the node-hyperedge
    incidence matrix, :math:`B_{ee} = \sum_{i} H_{ie}` the number of nodes of
    hyperedge :math:`e` and :math:`D_{ii} = \sum_{e} w_e H_{ie}` the weighted
    number of hyperedges of node :math:`i`. Empty hyperedges and nodes without
    hyperedges get 0 instead of a division by zero.

    Note:
        As in PyG, the hyperedge weights :math:`w_e` only enter the node
        normalization :math:`\mathbf{D}`; they do not scale the messages (the
        formula of the paper and of PyG's documentation has an extra
        :math:`\mathbf{W}` between :math:`\mathbf{H}` and
        :math:`\mathbf{B}^{-1}`). For example, doubling all the weights halves
        the output. Without weights, both give the same result.

    The hypergraph is given by ``hyperedge_index`` of shape
    ``[2, num_memberships]``: column ``k`` means that node
    ``hyperedge_index[0, k]`` belongs to hyperedge ``hyperedge_index[1, k]``.

    Args:
        node_features_dim: Size of input node features
        out_features_dim: Size of output node embeddings
        bias: Whether to add a bias to the output. Default: ``True``
        **kwargs: Arguments of :class:`MessagePassing`

    Example:

    .. code-block:: python

        import mlx.core as mx
        from mlx_graphs.nn import HypergraphConv

        # 4 nodes, 2 hyperedges: e0 = {0, 1, 2}, e1 = {2, 3}
        hyperedge_index = mx.array([[0, 1, 2, 2, 3], [0, 0, 0, 1, 1]])
        node_features = mx.random.normal((4, 16))

        conv = HypergraphConv(16, 32)
        h = conv(hyperedge_index, node_features)
        >>> h.shape
        (4, 32)

    References:
        [1] `Bai et al. Hypergraph Convolution and Hypergraph Attention.
        <https://arxiv.org/abs/1901.08150>`_
    """

    # what follows the aggregation expects the size of one aggregation (as in PyG)
    supports_concat_aggr = False

    def __init__(
        self,
        node_features_dim: int,
        out_features_dim: int,
        bias: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super(HypergraphConv, self).__init__(**kwargs)

        self.node_features_dim = node_features_dim
        self.out_features_dim = out_features_dim

        # Same names as PyG.
        self.lin = Linear(node_features_dim, out_features_dim, bias=False)
        if bias:
            self.bias = mx.zeros((out_features_dim,))

    def __call__(
        self,
        hyperedge_index: mx.array,
        node_features: mx.array,
        hyperedge_weights: Optional[mx.array] = None,
        num_hyperedges: Optional[int] = None,
    ) -> mx.array:
        """Computes the forward pass of HypergraphConv.

        Args:
            hyperedge_index: Node-hyperedge memberships of shape
                ``[2, num_memberships]`` (row 0: node ids, row 1: hyperedge ids)
            node_features: Input node features of shape ``[num_nodes, features]``
            hyperedge_weights: Optional weights of shape ``[num_hyperedges]``.
                They only enter the node normalization (see the note above).
            num_hyperedges: Number of hyperedges. Defaults to the largest
                hyperedge id + 1; pass it when the last hyperedges are empty
                (or to avoid reading the largest id back from the device).

        Returns:
            mx.array: The computed node embeddings, ``[num_nodes, out_features]``
        """
        if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
            raise ValueError(
                "hyperedge_index should be an array with shape (2, num_memberships)"
            )
        num_nodes = node_features.shape[0]
        node_idx, edge_idx = hyperedge_index[0], hyperedge_index[1]
        if num_hyperedges is None:
            num_hyperedges = infer_size(
                edge_idx, "HypergraphConv", "num_hyperedges", empty=0
            )
        dtype = node_features.dtype
        if edge_idx.size == 0:
            # no memberships: every node gets 0 (plus the bias), as in PyG
            out = mx.zeros((num_nodes, self.out_features_dim), dtype)
            return out + self.bias if "bias" in self else out
        if hyperedge_weights is None:
            hyperedge_weights = mx.ones((num_hyperedges,), dtype)
        elif hyperedge_weights.shape != (num_hyperedges,):
            raise ValueError(
                f"hyperedge_weights should have shape ({num_hyperedges},), "
                f"found {hyperedge_weights.shape}"
            )

        # D: weighted number of hyperedges of each node, B: size of each hyperedge
        node_deg = scatter(hyperedge_weights[edge_idx], node_idx, num_nodes, "add")
        edge_size = scatter(mx.ones(edge_idx.shape, dtype), edge_idx, num_hyperedges)
        node_norm = _safe_inverse(node_deg).astype(dtype)
        edge_norm = _safe_inverse(edge_size).astype(dtype)

        # Propagation and the weight matrix commute, so propagate the smaller
        # of the two feature sizes (the bias is added after propagation).
        project_first = self.node_features_dim > self.out_features_dim
        x = self.lin(node_features) if project_first else node_features

        # Both normalizations depend only on the receiving row and are >= 0, so
        # for add/mean/max/min each pass is an unweighted aggregation followed
        # by a scaling of its rows. Other aggregations (e.g. "var", "mul") do
        # not commute with that scaling: they weight each membership instead.
        scale_rows = isinstance(self.aggr, str) and self.aggr in _ROW_SCALABLE_AGGRS
        # nodes -> hyperedges: mean of the member nodes (a (src, dst) tuple:
        # the dst array only gives the number of hyperedges)
        hyperedge_features = self.propagate(
            edge_index=hyperedge_index,
            node_features=(x, mx.zeros((num_hyperedges, 1), dtype)),
            message_kwargs=None
            if scale_rows
            else {"edge_weights": edge_norm[edge_idx]},
        )
        if scale_rows:
            hyperedge_features = hyperedge_features * edge_norm[:, None]
        # hyperedges -> nodes, normalized by D. The same memberships read the
        # other way: propagate_reversed reuses the CSR of hyperedge_index (its
        # transpose) instead of converting a reversed copy at every call.
        out = self.propagate_reversed(
            edge_index=hyperedge_index,
            node_features=(hyperedge_features, mx.zeros((num_nodes, 1), dtype)),
            message_kwargs=None
            if scale_rows
            else {"edge_weights": node_norm[node_idx]},
        )
        if scale_rows:
            out = out * node_norm[:, None]

        if not project_first:
            out = self.lin(out)
        if "bias" in self:
            out = out + self.bias
        return out
