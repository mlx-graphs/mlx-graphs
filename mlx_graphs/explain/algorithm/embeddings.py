"""Node embeddings computed by the message passing layers of a model.

The counterpart of ``torch_geometric.utils.get_embeddings``. MLX modules have
no forward hooks, so the outputs are recorded by wrapping ``__call__`` of the
classes of the model's :class:`~mlx_graphs.nn.MessagePassing` layers while the
model runs, and restoring them afterwards.
"""

import warnings
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List

import mlx.core as mx
import mlx.nn as nn

from mlx_graphs.nn.message_passing import MessagePassing


def message_passing_layers(model: Callable) -> List[MessagePassing]:
    """The :class:`~mlx_graphs.nn.MessagePassing` layers of ``model``.

    Returns an empty list if ``model`` is not an :class:`mlx.nn.Module`.
    """
    if not isinstance(model, nn.Module):
        return []
    return [m for m in model.modules() if isinstance(m, MessagePassing)]


@contextmanager
def record_outputs(layers: List[MessagePassing], store: list) -> Iterator[None]:
    """Appends the output of each call of ``layers`` to ``store``, in call order.

    Only the given layer instances are recorded, even though their classes are
    wrapped. The classes are restored on exit, also when an error is raised.
    A layer that calls itself again (e.g. a subclass calling
    ``super().__call__``) is recorded once.

    Note:
        Wrapping a class affects all its instances for the duration of the
        ``with`` block, so this is not thread-safe.
    """
    ids = {id(layer) for layer in layers}
    classes = list(dict.fromkeys(type(layer) for layer in layers))
    # resolve every call before wrapping anything, so that a class inheriting
    # its __call__ from another wrapped class is not wrapped twice
    resolved = {cls: cls.__call__ for cls in classes}
    own = {cls: cls.__dict__.get("__call__") for cls in classes}
    active = set()

    def wrap(call):
        def wrapped(self, *args, **kwargs):
            if id(self) not in ids or id(self) in active:
                return call(self, *args, **kwargs)
            active.add(id(self))
            try:
                out = call(self, *args, **kwargs)
            finally:
                active.discard(id(self))
            store.append(out[0] if isinstance(out, tuple) else out)
            return out

        return wrapped

    try:
        for cls in classes:
            cls.__call__ = wrap(resolved[cls])
        yield
    finally:
        for cls in classes:
            if own[cls] is None:
                if "__call__" in cls.__dict__:
                    delattr(cls, "__call__")
            else:
                cls.__call__ = own[cls]


def get_embeddings(
    model: Callable, edge_index: mx.array, node_features: mx.array, **kwargs: Any
) -> List[mx.array]:
    """Returns the outputs of all the message passing layers of ``model``.

    Runs ``model(edge_index, node_features, **kwargs)`` in eval mode and
    returns the output of each :class:`~mlx_graphs.nn.MessagePassing` layer
    call, in the order of the calls (the last one is usually the final node
    embedding).

    Args:
        model: an :class:`mlx.nn.Module` built with mlx-graphs layers.
        edge_index: graph connectivity, shape ``[2, E]``.
        node_features: node features, shape ``[N, F]``.
        **kwargs: extra arguments passed to the model.

    Note:
        This temporarily wraps ``__call__`` of the layer classes, so it is not
        thread-safe.
    """
    layers = message_passing_layers(model)
    if not layers:
        warnings.warn(
            "The model has no `MessagePassing` layers, no embeddings are recorded",
            stacklevel=2,
        )
        return []
    was_training = getattr(model, "training", False)
    model.eval()
    embeddings: List[mx.array] = []
    try:
        with record_outputs(layers, embeddings):
            model(edge_index, node_features, **kwargs)
    finally:
        if was_training:
            model.train()
    return embeddings
