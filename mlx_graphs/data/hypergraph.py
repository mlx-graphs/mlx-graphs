import warnings
from typing import Any, NoReturn

import mlx.core as mx
import numpy as np

from mlx_graphs.data.data import GraphData


class HyperGraphData(GraphData):
    """A hypergraph: a graph whose edges (*hyperedges*) connect any number of
    nodes. Follows PyG's ``torch_geometric.data.HyperGraphData``.

    As in PyG, the hyperedges are stored in ``edge_index``, with shape
    ``[2, num_memberships]``: column ``k`` means that node ``edge_index[0, k]``
    belongs to hyperedge ``edge_index[1, k]``. Edge-level attributes
    (``edge_features``, ``edge_labels``) have one row per **hyperedge**.

    .. code-block:: python

        import mlx.core as mx
        from mlx_graphs.data import HyperGraphData

        # two hyperedges: {0, 1, 2} and {1, 2, 3, 4}
        edge_index = mx.array([[0, 1, 2, 1, 2, 3, 4], [0, 0, 0, 1, 1, 1, 1]])
        graph = HyperGraphData(edge_index, node_features=mx.ones((5, 8)))
        >>> graph.num_nodes, graph.num_edges
        (5, 2)

    Batching keeps the hyperedges of each graph apart: the node ids (row 0 of
    ``edge_index``) are offset by the number of nodes of the previous graphs
    and the hyperedge ids (row 1) by their number of hyperedges, as in PyG.
    A batch of hypergraphs is a :class:`~mlx_graphs.data.HyperGraphDataBatch`,
    and unbatching gives back :class:`HyperGraphData`.

    The topology methods of :class:`GraphData` that assume pairwise edges
    (:meth:`subgraph`, :meth:`edge_subgraph`, :meth:`coalesce`,
    :meth:`is_coalesced`, :meth:`has_self_loops`, :meth:`is_undirected`,
    :meth:`is_directed`) raise ``NotImplementedError``.

    Args:
        edge_index: Node-hyperedge memberships, shape ``[2, num_memberships]``
            (row 0: node ids, row 1: hyperedge ids).
        node_features: Array of shape ``[num_nodes, num_node_features]``.
        edge_features: Array of shape ``[num_hyperedges, num_edge_features]``.
        **kwargs: The other arguments of :class:`GraphData` (labels, graph
            features, ``num_nodes``, custom attributes).
    """

    # ------------------------------------------------------------------
    # Counts
    # ------------------------------------------------------------------

    @property
    def num_edges(self) -> int:
        """Number of hyperedges (not of memberships).

        The first available source is used:

        1. the number of rows of ``edge_features``;
        2. the number of rows of ``edge_labels``;
        3. the largest hyperedge id in ``edge_index`` + 1 (as in PyG).

        Empty hyperedges after the largest id are only counted through
        ``edge_features`` or ``edge_labels``.
        """
        for key in ("edge_features", "edge_labels"):
            value = self.__dict__.get(key)
            if isinstance(value, mx.array) and value.ndim > 0:
                return value.shape[0]
        return self._max_id(row=1) + 1

    @property
    def num_nodes(self) -> int:
        """Number of nodes.

        The first available source is used:

        1. an explicit count, e.g. ``HyperGraphData(edge_index, num_nodes=4)``;
        2. the number of rows of ``node_features``;
        3. the number of rows of ``pos``;
        4. the largest node id in ``edge_index`` (row 0) + 1, as in PyG.

        The last fallback cannot see nodes after the largest id that belong to
        no hyperedge, so set ``num_nodes`` explicitly for such graphs without
        node features.
        """
        explicit = getattr(self, "_num_nodes", None)
        if explicit is not None:
            return explicit
        if self.node_features is not None:
            return self.node_features.shape[0]
        pos = self.__dict__.get("pos")
        if isinstance(pos, mx.array) and pos.ndim > 0:
            return pos.shape[0]
        return self._max_id(row=0) + 1

    @num_nodes.setter
    def num_nodes(self, value):
        self._num_nodes = None if value is None else int(value)

    def _max_id(self, row: int) -> int:
        """Largest id in a row of ``edge_index``, or -1 if there is none."""
        edge_index = self.edge_index
        if edge_index is None or edge_index.ndim != 2 or edge_index.shape[1] == 0:
            return -1
        return int(mx.max(edge_index[row]).item())

    def _full_num_nodes(self) -> int:
        return max(self.num_nodes, self._max_id(row=0) + 1)

    # ------------------------------------------------------------------
    # Batching
    # ------------------------------------------------------------------

    def __inc__(self, key: str, *args, **kwargs) -> Any:
        """``edge_index`` is offset per row when batching: node ids by the
        number of nodes and hyperedge ids by the number of hyperedges (as in
        PyG). Other attributes behave as in :class:`GraphData`."""
        if key == "edge_index":
            return [self.num_nodes, self.num_edges]
        return super().__inc__(key, *args, **kwargs)

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def has_isolated_nodes(self) -> bool:
        """Whether some nodes belong to no hyperedge."""
        if self.edge_index is None or self.edge_index.shape[1] == 0:
            return self.num_nodes > 0
        members = np.unique(np.array(self.edge_index[0]))
        return members.size < self.num_nodes

    def validate(self, raise_on_error: bool = True) -> bool:
        """Checks the consistency of the hypergraph.

        The following properties are checked:

        - ``edge_index`` has shape ``[2, num_memberships]`` and an integer dtype;
        - ``edge_index`` has no negative id, no node id greater than or equal
          to the number of nodes when it is known (set explicitly or given by
          ``node_features``), and no hyperedge id greater than or equal to the
          number of hyperedges;
        - ``edge_features`` and ``edge_labels`` have the same number of rows
          (one per hyperedge);
        - node-level default attributes (``node_features``, ``node_labels``)
          have one entry per node, if the number of nodes is set explicitly.

        Args:
            raise_on_error: If ``True``, raises a ``ValueError`` on the first
                failed check. Otherwise, emits a warning for every failed check.
                Default: ``True``

        Returns:
            ``True`` if every check passed, ``False`` otherwise.
        """
        name = type(self).__name__
        errors = []
        edge_index = self.edge_index
        known_num_nodes = getattr(self, "_num_nodes", None)
        if known_num_nodes is None and self.node_features is not None:
            known_num_nodes = self.node_features.shape[0]

        if edge_index is None:
            errors.append(f"'edge_index' is undefined in '{name}'")
        elif edge_index.ndim != 2 or edge_index.shape[0] != 2:
            errors.append(
                f"'edge_index' needs to be of shape [2, num_memberships] in "
                f"'{name}' (found {tuple(edge_index.shape)})"
            )
        else:
            if not mx.issubdtype(edge_index.dtype, mx.integer):
                errors.append(
                    f"'edge_index' needs an integer dtype in '{name}' "
                    f"(found {edge_index.dtype})"
                )
            if edge_index.size > 0:
                min_id = int(mx.min(edge_index).item())
                if min_id < 0:
                    errors.append(
                        f"'edge_index' contains negative indices in '{name}' "
                        f"(found {min_id})"
                    )
                max_node = self._max_id(row=0)
                if known_num_nodes is not None and max_node >= known_num_nodes:
                    errors.append(
                        "'edge_index' contains larger node indices than the "
                        f"number of nodes ({known_num_nodes}) in '{name}' "
                        f"(found {max_node})"
                    )
                max_hyperedge = self._max_id(row=1)
                if max_hyperedge >= self.num_edges:
                    errors.append(
                        "'edge_index' contains larger hyperedge indices than "
                        f"the number of hyperedges ({self.num_edges}) in "
                        f"'{name}' (found {max_hyperedge})"
                    )

        sizes = {
            key: getattr(self, key).shape[0]
            for key in ("edge_features", "edge_labels")
            if getattr(self, key) is not None and getattr(self, key).ndim > 0
        }
        if len(set(sizes.values())) > 1:
            errors.append(
                "'edge_features' and 'edge_labels' need one row per hyperedge "
                f"in '{name}' (found {sizes['edge_features']} and "
                f"{sizes['edge_labels']} rows)"
            )

        explicit = getattr(self, "_num_nodes", None)
        if explicit is not None:
            for key in ("node_features", "node_labels"):
                value = getattr(self, key)
                if value is not None and (
                    value.ndim == 0 or value.shape[0] != explicit
                ):
                    errors.append(
                        f"'{key}' needs one entry per node ({explicit}) in "
                        f"'{name}' (found shape {tuple(value.shape)})"
                    )

        for error in errors:
            if raise_on_error:
                raise ValueError(error)
            warnings.warn(error, stacklevel=2)
        return len(errors) == 0

    # ------------------------------------------------------------------
    # Pairwise-edge methods that do not apply to hypergraphs
    # ------------------------------------------------------------------

    def _not_for_hypergraphs(self, method: str) -> NoReturn:
        raise NotImplementedError(
            f"{type(self).__name__}.{method}() is not implemented: it assumes "
            "pairwise edges, while edge_index holds hyperedge memberships."
        )

    def subgraph(self, subset) -> NoReturn:
        self._not_for_hypergraphs("subgraph")

    def edge_subgraph(self, subset) -> NoReturn:
        self._not_for_hypergraphs("edge_subgraph")

    def coalesce(self, reduce: str = "add") -> NoReturn:
        self._not_for_hypergraphs("coalesce")

    def is_coalesced(self) -> NoReturn:
        self._not_for_hypergraphs("is_coalesced")

    def has_self_loops(self) -> NoReturn:
        self._not_for_hypergraphs("has_self_loops")

    def is_undirected(self) -> NoReturn:
        self._not_for_hypergraphs("is_undirected")

    def is_directed(self) -> NoReturn:
        self._not_for_hypergraphs("is_directed")
