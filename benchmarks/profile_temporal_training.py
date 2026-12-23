"""Where does the time go when training a GNN with temporal neighbor sampling?

Trains a GraphSAGE model on a random temporal graph with
NeighborLoader(time_attr="edge_time"), and times every batch in three parts:

  sampling   disjoint_neighbor_sample (NumPy, on the CPU)
  loader     the rest of building the batch (index arrays, seed lookup, ...)
  train step forward + backward + optimizer update, evaluated (this also
             runs the lazy feature gathers of the batch on the GPU)

Then the same epoch is run with the next batch built on a background thread
(with its own MLX stream, gathers included) while the GPU trains on the
current one ("prefetch"), to see whether the two overlap. If they do, an
epoch takes about max(loader, train step) per batch instead of their sum.

Run on a Mac with mlx-graphs and a working mlx_cluster:

    python benchmarks/profile_temporal_training.py
    python benchmarks/profile_temporal_training.py --fanout 10 5 --batches 50

Nothing in the library is changed.
"""

import argparse
import inspect
import queue
import statistics
import sys
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mlx_graphs.loaders.neighbor_loader as neighbor_loader_module
import mlx_graphs.nn.message_passing as mp
from mlx_graphs.data import GraphData
from mlx_graphs.loaders import NeighborLoader
from mlx_graphs.nn import SAGEConv

# --- time spent inside the sampler -------------------------------------------
_original_sampler = neighbor_loader_module.disjoint_neighbor_sample
_sampler_seconds = threading.local()


def _timed_sampler(*args, **kwargs):
    start = time.perf_counter()
    out = _original_sampler(*args, **kwargs)
    _sampler_seconds.value = getattr(_sampler_seconds, "value", 0.0) + (
        time.perf_counter() - start
    )
    return out


neighbor_loader_module.disjoint_neighbor_sample = _timed_sampler


def take_sampler_seconds():
    value = getattr(_sampler_seconds, "value", 0.0)
    _sampler_seconds.value = 0.0
    return value


# --- model --------------------------------------------------------------------
class SAGE(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_layers):
        super().__init__()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        self.convs = [SAGEConv(a, b) for a, b in zip(dims[:-1], dims[1:])]

    def __call__(self, edge_index, x):
        for i, conv in enumerate(self.convs):
            x = conv(edge_index, x)
            if i < len(self.convs) - 1:
                x = nn.relu(x)
        return x


def make_graph(args):
    rng = np.random.default_rng(0)
    n, e = args.nodes, args.edges
    graph = GraphData(
        edge_index=mx.array(rng.integers(0, n, (2, e)).astype(np.int32)),
        node_features=mx.array(
            rng.standard_normal((n, args.features), dtype=np.float32)
        ),
        node_labels=mx.array(rng.integers(0, args.classes, n).astype(np.int32)),
        edge_time=mx.array(rng.integers(0, 1000, e).astype(np.int32)),
    )
    mx.eval(graph.edge_index, graph.node_features, graph.node_labels, graph.edge_time)
    num_seeds = args.batch_size * (args.batches + args.warmup)
    seeds = rng.integers(0, n, num_seeds)
    seed_time = rng.integers(500, 1000, num_seeds)  # half of the edges valid
    return graph, seeds, seed_time


def make_loader(graph, seeds, seed_time, args, prefetch=0):
    extra = {"prefetch": prefetch} if prefetch else {}
    return NeighborLoader(
        graph,
        args.fanout,
        input_nodes=mx.array(seeds),
        batch_size=args.batch_size,
        time_attr="edge_time",
        input_time=seed_time,
        temporal_strategy=args.strategy,
        **extra,
    )


def make_trainer(args):
    model = SAGE(args.features, args.hidden, args.classes, len(args.fanout))
    mx.eval(model.parameters())
    optimizer = optim.Adam(learning_rate=0.01)

    def loss_fn(model, batch):
        logits = model(batch.edge_index, batch.node_features)
        seeds = batch.batch_size  # the seeds come first
        return nn.losses.cross_entropy(
            logits[:seeds], batch.node_labels[:seeds], reduction="mean"
        )

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step(batch):
        loss, grads = loss_and_grad(model, batch)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)

    return step


# --- the two ways to run an epoch ---------------------------------------------
def run_sequential(graph, seeds, seed_time, args):
    loader, step = make_loader(graph, seeds, seed_time, args), make_trainer(args)
    it = iter(loader)
    rows = []
    for i in range(args.warmup + args.batches):
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        step(batch)
        t2 = time.perf_counter()
        sampling = take_sampler_seconds()
        if i >= args.warmup:
            rows.append((sampling, (t1 - t0) - sampling, t2 - t1, t2 - t0,
                         batch.num_nodes, batch.edge_index.shape[1]))  # fmt: skip
    return rows


def run_prefetch(graph, seeds, seed_time, args):
    loader, step = make_loader(graph, seeds, seed_time, args), make_trainer(args)
    batches: queue.Queue = queue.Queue(maxsize=args.prefetch)
    error = []

    device = mx.default_device()

    def producer():
        try:
            # MLX streams belong to the thread that made them: this thread
            # gets its own, and finishes every batch (gathers included) before
            # handing it over, so the main thread receives plain arrays.
            mx.set_default_stream(mx.new_stream(device))
            for batch in loader:
                mx.eval(batch.edge_index, batch.node_features, batch.node_labels)
                batches.put(batch)
        except BaseException as exc:  # reported in the main thread
            error.append(exc)
        batches.put(None)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    times, waits = [], []
    for i in range(args.warmup + args.batches):
        t0 = time.perf_counter()
        batch = batches.get()
        t1 = time.perf_counter()
        if batch is None:
            break
        step(batch)
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
            waits.append(t1 - t0)
    thread.join(timeout=60)
    if error:
        raise error[0]
    return times, waits


def run_library_prefetch(graph, seeds, seed_time, args):
    """The loader's own prefetch=N (mlx-graphs with the prefetch patch)."""
    loader = make_loader(graph, seeds, seed_time, args, prefetch=args.prefetch)
    step = make_trainer(args)
    it = iter(loader)
    times = []
    for i in range(args.warmup + args.batches):
        t0 = time.perf_counter()
        step(next(it))
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
    loader.close()
    return times


def ms(seconds):
    return seconds * 1e3


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nodes", type=int, default=200_000)
    p.add_argument("--edges", type=int, default=5_000_000)
    p.add_argument("--features", type=int, default=128)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--classes", type=int, default=16)
    p.add_argument("--fanout", type=int, nargs="+", default=[15, 10, 5])
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--batches", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--strategy", choices=["uniform", "last"], default="uniform")
    p.add_argument("--prefetch", type=int, default=2,
                   help="batches built ahead on the background thread")  # fmt: skip
    p.add_argument("--allow-fallback", action="store_true",
                   help="run even without mlx_cluster's fused kernels")  # fmt: skip
    args = p.parse_args()

    print(f"mlx {mx.__version__}, device {mx.default_device()}, "
          f"fused kernels: {mp.HAS_FUSED_KERNELS}")  # fmt: skip
    if not mp.HAS_FUSED_KERNELS:
        print(f"  mlx_cluster import error: {mp.FUSED_KERNELS_IMPORT_ERROR}")
        if not args.allow_fallback:
            print("The fused kernels are not loading, so the train step would be "
                  "slower than it should. Rebuild mlx_cluster against your mlx "
                  "(pip install -e . --no-build-isolation in its folder).")  # fmt: skip
            return 1

    print(f"graph: {args.nodes:,} nodes, {args.edges:,} edges, "
          f"{args.features} features | fan-out {args.fanout}, {args.strategy}, "
          f"batches of {args.batch_size} | {args.batches} batches, "
          f"{args.warmup} warm-up")  # fmt: skip
    graph, seeds, seed_time = make_graph(args)

    # 1. sequential: build a batch, then train on it
    rows = run_sequential(graph, seeds, seed_time, args)
    sampling, loader_rest, train, total, nodes, edges = (
        [r[i] for r in rows] for i in range(6)
    )
    med = {name: statistics.median(v) for name, v in
           (("sampling", sampling), ("loader", loader_rest), ("train", train),
            ("total", total))}  # fmt: skip
    print(f"\nper batch: {statistics.median(nodes):,.0f} nodes, "
          f"{statistics.median(edges):,.0f} edges (median)")  # fmt: skip
    print("\n== sequential (median ms per batch) ==")
    for name, label in (("sampling", "sampling"), ("loader", "rest of loader"),
                        ("train", "train step")):  # fmt: skip
        share = 100 * med[name] / med["total"]
        print(f"  {label:<16} {ms(med[name]):8.1f} ms  {share:5.1f}%")
    print(f"  {'total':<16} {ms(med['total']):8.1f} ms")
    epoch_seq = sum(total)

    # 2. prefetch: build the next batch on a background thread
    print("\n== prefetch (next batch built on a background thread) ==")
    try:
        times, waits = run_prefetch(graph, seeds, seed_time, args)
    except Exception as exc:  # e.g. if MLX objects to the second thread
        print(f"  failed: {type(exc).__name__}: {exc}")
        return 0
    epoch_pre = sum(times)
    loader_ms = ms(med["sampling"] + med["loader"])
    ideal = max(loader_ms, ms(med["train"]))
    print(f"  per batch        {ms(statistics.median(times)):8.1f} ms "
          f"(waiting for a batch: {ms(statistics.median(waits)):.1f} ms)")  # fmt: skip
    print(f"  ideal overlap    {ideal:8.1f} ms  (max of loader and train step)")

    has_prefetch = "prefetch" in inspect.signature(NeighborLoader).parameters
    epoch_lib = None
    if has_prefetch:
        lib_times = run_library_prefetch(graph, seeds, seed_time, args)
        epoch_lib = sum(lib_times)
        print(f"\n== NeighborLoader(prefetch={args.prefetch}) ==")
        print(f"  per batch        {ms(statistics.median(lib_times)):8.1f} ms")

    print("\n== summary ==")
    print(f"  epoch of {args.batches} batches: sequential {epoch_seq:.2f} s, "
          f"prefetch {epoch_pre:.2f} s ({epoch_seq / epoch_pre:.2f}x)")  # fmt: skip
    if epoch_lib is not None:
        print(f"  NeighborLoader(prefetch={args.prefetch}): {epoch_lib:.2f} s "
              f"({epoch_seq / epoch_lib:.2f}x)")  # fmt: skip
    saved = ms(med["total"]) - ms(statistics.median(times))
    hideable = min(loader_ms, ms(med["train"]))
    if hideable > 0:
        print(f"  overlap achieved: {100 * saved / hideable:.0f}% of the time "
              "that could be hidden")  # fmt: skip
    print("\n  ~0% overlap: the background thread waits for the GPU (no gain "
          "from prefetching as is).\n  ~100%: prefetching hides the shorter of "
          "sampling and training.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
