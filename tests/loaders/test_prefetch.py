"""prefetch=N on NeighborLoader and LinkNeighborLoader: the same batches as
without prefetching, built on a background thread."""

import gc
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_graphs.data import GraphData, HeteroGraphData
from mlx_graphs.loaders import LinkNeighborLoader, NeighborLoader
from mlx_graphs.loaders import neighbor_loader as neighbor_loader_module


def _graph(num_nodes=200, num_edges=2000, seed=0):
    rng = np.random.default_rng(seed)
    edge_index = rng.integers(0, num_nodes, (2, num_edges)).astype(np.int32)
    return GraphData(
        edge_index=mx.array(edge_index),
        node_features=mx.array(rng.standard_normal((num_nodes, 8), dtype=np.float32)),
        node_labels=mx.array(rng.integers(0, 4, num_nodes)),
        time=mx.array(rng.integers(0, 50, num_nodes)),
    )


def _as_lists(batch):
    """Every array of a batch, as nested lists (for exact comparison)."""
    return {
        k: np.asarray(v).tolist()
        for k, v in sorted(vars(batch).items())
        if isinstance(v, mx.array)
    }


def _epochs(make_loader, prefetch, epochs=2, seed=0):
    np.random.seed(seed)
    loader = make_loader(prefetch)
    out = [[_as_lists(b) for b in loader] for _ in range(epochs)]
    loader.close()
    return out


NODE_LOADERS = {
    "plain": lambda data, p: NeighborLoader(
        data, [4, 3], batch_size=32, shuffle=True, prefetch=p
    ),
    "temporal": lambda data, p: NeighborLoader(
        data, [4, 3], batch_size=32, shuffle=True, time_attr="time", prefetch=p
    ),
    "temporal-last": lambda data, p: NeighborLoader(
        data,
        [4, 3],
        batch_size=32,
        time_attr="time",
        temporal_strategy="last",
        prefetch=p,
    ),  # fmt: skip
    "disjoint": lambda data, p: NeighborLoader(
        data, [4, 3], batch_size=32, shuffle=True, disjoint=True, prefetch=p
    ),
}


@pytest.mark.parametrize("kind", list(NODE_LOADERS))
@pytest.mark.parametrize("prefetch", [1, 2, 5])
def test_neighbor_loader_same_batches(kind, prefetch):
    data = _graph()
    make = lambda p: NODE_LOADERS[kind](data, p)  # noqa: E731
    expected, got = _epochs(make, 0), _epochs(make, prefetch)
    assert len(got[0]) == len(expected[0]) == len(make(prefetch))
    if kind == "plain":
        # mlx_cluster.neighbor_sample draws from C's rand(), which
        # np.random.seed does not control: its batches differ between two
        # runs even without prefetching. The seeds (shuffled by NumPy) and
        # the batch sizes must still match.
        def seeds(epochs):  # the seeds are the first nodes of every batch
            return [[b["n_id"][: min(32, 200 - 32 * i)] for i, b in enumerate(e)]
                    for e in epochs]  # fmt: skip

        assert seeds(got) == seeds(expected)
    else:
        assert got == expected


@pytest.mark.parametrize("neg", [None, "binary", "triplet"])
@pytest.mark.parametrize("temporal", [False, True])
def test_link_loader_same_batches(neg, temporal):
    data = _graph()
    rng = np.random.default_rng(3)
    label_index = mx.array(rng.integers(0, 200, (2, 120)))
    label_time = mx.array(rng.integers(10, 50, 120)) if temporal else None

    def make(p):
        return LinkNeighborLoader(
            data, [3, 2], edge_label_index=label_index, neg_sampling=neg,
            batch_size=16, shuffle=True, edge_label_time=label_time,
            time_attr="time" if temporal else None, prefetch=p,
        )  # fmt: skip

    expected, got = _epochs(make, 0), _epochs(make, 2)
    if temporal:
        assert got == expected
    else:
        # Without time, the neighbors come from mlx_cluster.neighbor_sample
        # (C's rand(), not reproducible: see test_neighbor_loader_same_batches).
        # The supervision edges of every batch, and the negatives (NumPy),
        # must still match.
        keys = ("input_id", "edge_label", "src_index", "dst_pos_index")

        def labels(epochs):
            return [[{k: b[k] for k in keys if k in b} for b in e] for e in epochs]

        assert labels(got) == labels(expected)


def test_batches_usable_in_training():
    """The batches come from another thread's MLX stream: a training step on
    the main thread must work with them."""
    data = _graph()
    loader = NeighborLoader(data, [4, 3], batch_size=32, time_attr="time", prefetch=2)
    model = nn.Linear(8, 4)
    optimizer_step = nn.value_and_grad(
        model,
        lambda m, b: nn.losses.cross_entropy(
            m(b.node_features)[: b.batch_size], b.node_labels[: b.batch_size],
            reduction="mean",
        ),
    )  # fmt: skip
    for batch in loader:
        loss, grads = optimizer_step(model, batch)
        mx.eval(loss, grads)
        assert np.isfinite(loss.item())


def test_lazy_input_arrays():
    """Arrays of the data that are not evaluated yet (built on the main
    thread's stream) are evaluated before the background thread uses them."""

    def lazy_graph():
        data = _graph()
        data.node_features = data.node_features * 2 + 1  # not evaluated
        return data

    def features(prefetch):
        loader = NeighborLoader(
            lazy_graph(),
            [3],
            batch_size=50,
            time_attr="time",
            temporal_strategy="last",
            prefetch=prefetch,
        )
        return [np.asarray(b.node_features).tolist() for b in loader]

    assert features(2) == features(0)


def test_generator_expression_iterates_twice():
    """`sum(1 for _ in loader)` calls __iter__ twice: the background thread
    must start only once the epoch's shuffle is final."""
    data = _graph()

    def run(prefetch):
        np.random.seed(0)
        loader = NODE_LOADERS["temporal"](data, prefetch)
        out = [list(_as_lists(b) for b in loader) for _ in range(2)]
        counts = [sum(1 for _ in loader) for _ in range(2)]
        out.append([_as_lists(b) for b in loader])
        loader.close()
        return out, counts

    assert run(2) == run(0)


def test_errors_are_raised_in_the_loop(monkeypatch):
    data = _graph()
    loader = NeighborLoader(data, [3], batch_size=20, time_attr="time", prefetch=2)
    original = neighbor_loader_module.disjoint_neighbor_sample
    calls = [0]

    def failing(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("sampler failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(neighbor_loader_module, "disjoint_neighbor_sample", failing)
    seen = 0
    with pytest.raises(RuntimeError, match="sampler failed"):
        for _ in loader:
            seen += 1
    assert seen == 2
    with pytest.raises(StopIteration):  # the epoch is over
        next(loader)


def _prefetch_threads():
    return [t for t in threading.enumerate() if t.name == "mlx-graphs-prefetch"]


def _wait_for_no_threads(timeout=5.0):
    deadline = time.time() + timeout
    while _prefetch_threads() and time.time() < deadline:
        time.sleep(0.02)
    return not _prefetch_threads()


def test_early_break_then_new_epoch():
    data = _graph()
    loader = NeighborLoader(data, [3], batch_size=10, shuffle=True, prefetch=2)
    np.random.seed(1)
    for i, _ in enumerate(loader):
        if i == 1:
            break
    assert _prefetch_threads()  # still building ahead
    full = [_as_lists(b) for b in loader]  # a new epoch stops the old thread
    assert len(full) == len(loader)
    assert _wait_for_no_threads()


def test_close_and_delete_stop_the_thread():
    data = _graph()
    loader = NeighborLoader(data, [3], batch_size=10, prefetch=2)
    next(iter(loader))
    loader.close()
    assert _wait_for_no_threads()

    link = LinkNeighborLoader(
        data, [3], edge_label_index=data.edge_index[:, :100], batch_size=10,
        prefetch=2,
    )  # fmt: skip
    next(iter(link))
    assert _prefetch_threads()
    del link
    gc.collect()
    assert _wait_for_no_threads()


def test_next_without_iter_starts_an_epoch():
    data = _graph()

    def first_batch(prefetch):
        np.random.seed(0)
        loader = NeighborLoader(data, [3], batch_size=10, shuffle=True,
                                time_attr="time", prefetch=prefetch)  # fmt: skip
        batch = _as_lists(next(loader))
        loader.close()
        return batch

    assert first_batch(2) == first_batch(0)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "2"])
def test_invalid_prefetch(bad):
    with pytest.raises(ValueError, match="prefetch"):
        NeighborLoader(_graph(), [3], prefetch=bad)
    with pytest.raises(ValueError, match="prefetch"):
        LinkNeighborLoader(_graph(), [3], prefetch=bad)


def test_heterogeneous_graphs_not_supported():
    hetero = HeteroGraphData(
        edge_index_dict={("a", "to", "a"): mx.array([[0, 1], [1, 0]])},
        node_features_dict={"a": mx.zeros((2, 3))},
    )
    with pytest.raises(NotImplementedError, match="prefetch"):
        NeighborLoader(hetero, {("a", "to", "a"): [2]}, input_nodes="a", prefetch=2)
    with pytest.raises(NotImplementedError, match="prefetch"):
        LinkNeighborLoader(hetero, {("a", "to", "a"): [2]},
                           edge_label_index=("a", "to", "a"), prefetch=2)  # fmt: skip
