"""Inference of sizes (numbers of nodes, graphs, ...) from index arrays."""

from typing import Optional

import mlx.core as mx


def infer_size(
    index: mx.array,
    owner: str,
    arg: str,
    empty: Optional[int] = None,
    hint: Optional[str] = None,
) -> int:
    """Returns ``index.max() + 1``, the size of the dimension ``index`` points into.

    Reading the maximum back to the host fails inside ``mx.compile`` and
    ``mx.vmap``, whose tracers have no values. MLX's message for that names
    neither the layer nor the fix, so this re-raises it with both.

    Args:
        index: Integer array of indices.
        owner: Name of the function or layer, used in the error message.
        arg: Name of the argument that gives the size explicitly.
        empty: Size returned for an empty ``index``. If ``None``, an empty
            ``index`` is not special-cased (and ``max`` fails as before).
        hint: Text that replaces the default advice in the error message.
    """
    if empty is not None and index.size == 0:
        return empty
    try:
        return int(index.max().item()) + 1
    except ValueError as error:
        if "transformation" not in str(error):
            raise
        advice = hint or (
            f"Pass `{arg}` explicitly, which also saves a device-to-host "
            "synchronization in eager mode."
        )
        raise ValueError(
            f"{owner} cannot infer `{arg}` from the indices inside mx.compile "
            f"or mx.vmap, because that needs their values. {advice}"
        ) from None
