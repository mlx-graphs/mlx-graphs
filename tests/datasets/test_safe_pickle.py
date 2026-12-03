import os
import pickle

import numpy as np
import pytest

from mlx_graphs.datasets.utils.safe_pickle import CSRMatrix, restricted_pickle_load


def _dump(tmp_path, obj, protocol=4) -> str:
    path = os.path.join(tmp_path, "obj.pickle")
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=protocol)
    return path


def test_loads_containers_and_numpy(tmp_path):
    obj = {
        np.int32(3): {np.int32(1), np.int32(2)},
        "author": [1, 2, 3],
        "train": [np.int64(4), np.int64(5)],
        "x": np.arange(6, dtype=np.float32).reshape(2, 3),
    }
    loaded = restricted_pickle_load(_dump(tmp_path, obj))
    assert loaded[3] == {1, 2}
    assert loaded["author"] == [1, 2, 3]
    assert loaded["train"] == [4, 5]
    assert np.array_equal(loaded["x"], obj["x"])


def test_loads_protocol_2_containers(tmp_path):
    # as the protocol 2 hypergraph files of HyperGCN (sets and lists of ints)
    obj = {0: {1, 2}, "author": [3, 4]}
    assert restricted_pickle_load(_dump(tmp_path, obj, protocol=2)) == obj


def test_reads_scipy_csr_without_scipy_types(tmp_path):
    sparse = pytest.importorskip("scipy.sparse")
    dense = np.array([[0, 1.5, 0], [2, 0, 0], [0, 0, 0], [0, 3, 4]], np.float32)
    loaded = restricted_pickle_load(_dump(tmp_path, sparse.csr_matrix(dense)))
    assert isinstance(loaded, CSRMatrix)
    assert loaded.shape == (4, 3)
    assert np.array_equal(loaded.toarray(), dense)


def test_csr_sums_duplicates():
    matrix = CSRMatrix()
    matrix.__setstate__(
        {
            "data": np.array([1.0, 2.0, 5.0]),
            "indices": np.array([1, 1, 0]),
            "indptr": np.array([0, 2, 3]),
            "_shape": (2, 2),
        }
    )
    assert np.array_equal(matrix.toarray(), [[0, 3], [5, 0]])


def test_python2_set(tmp_path):
    # protocol 2 pickle of a set as written by Python 2 (__builtin__.set)
    data = b"\x80\x02c__builtin__\nset\nq\x00]q\x01(K\x01K\x02e\x85q\x02Rq\x03."
    path = os.path.join(tmp_path, "py2.pickle")
    with open(path, "wb") as f:
        f.write(data)
    assert restricted_pickle_load(path) == {1, 2}


class _Payload:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_refuses_other_globals(tmp_path):
    with pytest.raises(pickle.UnpicklingError, match="refusing to load"):
        restricted_pickle_load(_dump(tmp_path, _Payload()))
    with pytest.raises(pickle.UnpicklingError, match="refusing to load"):
        restricted_pickle_load(_dump(tmp_path, {"f": np.load}))
