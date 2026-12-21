"""Loading of pickle files that were not written by mlx-graphs.

Some datasets are only published as pickles. Unpickling runs whatever code
the file names, so :func:`restricted_pickle_load` only lets a file build
plain Python containers, NumPy arrays and scalars and SciPy CSR matrices, and
refuses every other class or function with a ``pickle.UnpicklingError``.

SciPy is not needed: a pickled CSR matrix is read as a :class:`CSRMatrix`,
which only keeps its arrays (``data``, ``indices``, ``indptr``, ``shape``).
"""

import importlib
import pickle  # nosec B403 - restricted to the allowlist below
from typing import Any, Callable

import numpy as np


class CSRMatrix:
    """The arrays of a pickled ``scipy.sparse.csr_matrix``, without SciPy."""

    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray

    def __setstate__(self, state: dict) -> None:
        for key in ("data", "indices", "indptr"):
            if not isinstance(state.get(key), np.ndarray):
                raise pickle.UnpicklingError(f"CSR matrix without a '{key}' array")
        self.data = state["data"]
        self.indices = state["indices"]
        self.indptr = state["indptr"]
        shape = state.get("_shape", state.get("shape"))
        if shape is None:
            shape = (len(self.indptr) - 1, int(self.indices.max(initial=-1)) + 1)
        self.shape = tuple(int(s) for s in shape)

    def toarray(self, dtype=np.float32) -> np.ndarray:
        """The dense ``[rows, columns]`` array."""
        rows, cols = self.shape
        if len(self.indptr) != rows + 1:
            raise ValueError(
                f"CSR matrix of shape {self.shape} with {len(self.indptr)} row pointers"
            )
        dense = np.zeros((rows, cols), dtype=dtype)
        row_ids = np.repeat(np.arange(rows), np.diff(self.indptr))
        # duplicate entries are summed, as in SciPy
        np.add.at(dense, (row_ids, self.indices), self.data)
        return dense


def _numpy_core(name: str) -> Callable:
    # NumPy 2 renamed numpy.core to numpy._core (numpy.core warns)
    for module in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(f"numpy multiarray.{name} not found")


def _allowed() -> dict[tuple[str, str], Any]:
    reconstruct, scalar = _numpy_core("_reconstruct"), _numpy_core("scalar")
    allowed: dict[tuple[str, str], Any] = {
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("builtins", "set"): set,
        ("builtins", "frozenset"): frozenset,
        ("__builtin__", "set"): set,  # pickles written by Python 2
        ("__builtin__", "frozenset"): frozenset,
    }
    for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
        allowed[(module, "_reconstruct")] = reconstruct
        allowed[(module, "scalar")] = scalar
    for module in ("scipy.sparse.csr", "scipy.sparse._csr", "scipy.sparse"):
        allowed[(module, "csr_matrix")] = CSRMatrix
    return allowed


class _RestrictedUnpickler(pickle.Unpickler):
    _allowed = _allowed()

    def find_class(self, module: str, name: str) -> Any:
        try:
            return self._allowed[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(
                f"refusing to load '{module}.{name}' from an untrusted pickle"
            ) from None


def restricted_pickle_load(path: str) -> Any:
    """Loads a pickle file that may only contain built-in containers and
    values, NumPy arrays and scalars, and SciPy CSR matrices (returned as
    :class:`CSRMatrix`).

    Args:
        path: Path of the pickle file.

    Returns:
        The unpickled object.

    Raises:
        pickle.UnpicklingError: If the file refers to any other class or
            function.
    """
    with open(path, "rb") as f:
        # latin1 reads the NumPy arrays of Python 2 pickles
        return _RestrictedUnpickler(f, encoding="latin1").load()
