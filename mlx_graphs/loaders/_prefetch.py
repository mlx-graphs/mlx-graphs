"""Building the next mini-batches on a background thread (``prefetch=N``).

While the training loop runs on the GPU, a background thread samples and
builds the next ``N`` mini-batches, so that sampling (on the CPU) overlaps
with training instead of adding to it.

MLX streams belong to the thread that created them, so the background
thread uses a stream of its own and evaluates every batch before handing it
over: the training loop receives plain, already computed arrays. For the same
reason, the arrays the batches are built from are evaluated on the calling
thread before the background thread starts (they may still be lazy, e.g.
``data.node_features * 2``).
"""

import queue
import threading
from typing import Any, Callable, Iterator, List

import mlx.core as mx

# How long the background thread waits for room in the queue before checking
# whether it should stop.
_POLL_SECONDS = 0.05
# How long closing waits for the background thread to finish its batch.
_JOIN_SECONDS = 30.0


def check_prefetch(prefetch: Any) -> int:
    """Validates the ``prefetch`` argument of a loader."""
    if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch < 0:
        raise ValueError(
            "`prefetch` must be a non-negative integer (the number of "
            f"mini-batches built ahead), got {prefetch!r}"
        )
    return prefetch


def _collect_arrays(obj: Any, out: List[mx.array], depth: int) -> None:
    """MLX arrays reachable from ``obj`` (attributes, dicts, lists, tuples),
    up to ``depth`` levels."""
    if isinstance(obj, mx.array):
        out.append(obj)
        return
    if depth == 0:
        return
    if isinstance(obj, dict):
        values = obj.values()
    elif isinstance(obj, (list, tuple)):
        values = obj
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        values = vars(obj).values()
    else:
        return
    for value in values:
        _collect_arrays(value, out, depth - 1)


def evaluate_arrays(obj: Any, depth: int = 4) -> None:
    """Evaluates the MLX arrays reachable from ``obj`` (see above)."""
    arrays: List[mx.array] = []
    _collect_arrays(obj, arrays, depth)
    if arrays:
        mx.eval(*arrays)


def _put(items: queue.Queue, stop: threading.Event, item: Any) -> bool:
    """Puts ``item`` once there is room, unless asked to stop first."""
    while not stop.is_set():
        try:
            items.put(item, timeout=_POLL_SECONDS)
            return True
        except queue.Full:
            continue
    return False


def _produce(
    next_batch: Callable[[], Any],
    items: queue.Queue,
    stop: threading.Event,
    device: Any,
) -> None:
    # Holds no reference to the Prefetcher or to the loader object the user
    # holds, so dropping them stops this thread (see Prefetcher.__del__).
    try:
        mx.set_default_stream(mx.new_stream(device))
        while not stop.is_set():
            try:
                batch = next_batch()
            except StopIteration:
                _put(items, stop, ("end", None))
                return
            evaluate_arrays(batch, depth=3)
            if not _put(items, stop, ("batch", batch)):
                return
    except BaseException as error:  # re-raised in the training loop
        _put(items, stop, ("error", error))


class Prefetcher(Iterator):
    """Iterates over the batches returned by ``next_batch`` (until it raises
    StopIteration), building up to ``depth`` of them ahead on a background
    thread. Exceptions are re-raised by ``__next__``."""

    def __init__(self, next_batch: Callable[[], Any], depth: int):
        self._items: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._done = False
        self._thread = threading.Thread(
            target=_produce,
            args=(next_batch, self._items, self._stop, mx.default_device()),
            name="mlx-graphs-prefetch",
            daemon=True,
        )
        self._thread.start()

    def __next__(self) -> Any:
        if self._done:
            raise StopIteration
        kind, value = self._items.get()
        if kind == "batch":
            return value
        self._done = True
        self.close()
        if kind == "error":
            raise value
        raise StopIteration

    def close(self) -> None:
        """Stops the background thread and drops the batches built ahead."""
        self._done = True
        self._stop.set()
        while True:  # free the batches built ahead, and room for a last put
            try:
                self._items.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=_JOIN_SECONDS)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # pragma: no cover (interpreter shutdown)
            pass
