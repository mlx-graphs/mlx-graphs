"""Benchmark mlx-graphs Louvain against igraph (Louvain and Leiden).

Methods: ``mlx-sort`` and ``mlx-metal`` (the two moving-phase backends of
``mlx_graphs.algorithms.community.louvain``; metal needs an Apple GPU),
``igraph-louvain`` and ``igraph-leiden`` (run until stable) as references.

Every method runs on the same undirected, simple graph, and every partition
is scored with ``igraph.Graph.modularity`` so the quality numbers come from
one referee. Times are wall-clock medians after warm-up runs.

The MLX time includes turning ``edge_index`` into the internal graph (sort
and merge of the arcs); building the ``igraph.Graph`` is not timed.

Usage (repo root, Apple silicon)::

    pip install igraph
    python -m benchmarks.community.bench_louvain
    python -m benchmarks.community.bench_louvain --graphs karate cora ogbn-arxiv
    python -m benchmarks.community.bench_louvain --device cpu --out louvain.json

Graphs: ``karate``, ``sbm-10k``, ``sbm-100k``, ``sbm-1m`` (planted
partitions with mean in-block degree 20 and out-block degree 5),
``sbm-weak-10k`` (more edges between blocks than inside: hard), and the
mlx-graphs datasets ``cora``, ``citeseer``, ``pubmed``, ``ogbn-arxiv``
(downloaded on first use). ``--edge-file`` adds a graph from a ``.npy``
(``[2, E]`` or ``[E, 2]``) or a whitespace-separated text edge list.
"""

import argparse
import json
import platform
import statistics
import time
from typing import Callable, Dict, List, Optional

import mlx.core as mx
import numpy as np

try:
    import igraph as ig
except ImportError as e:  # pragma: no cover
    raise SystemExit("this benchmark needs igraph: pip install igraph") from e

from mlx_graphs.algorithms.community import louvain

# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


def _simple_undirected(edges: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    """``[2, E]`` int64 array of unique undirected edges ``u < v``."""
    edges = np.asarray(edges, dtype=np.int64)
    if edges.shape[0] != 2:
        edges = edges.T
    u, v = np.minimum(edges[0], edges[1]), np.maximum(edges[0], edges[1])
    keep = u != v
    pairs = np.unique(np.stack([u[keep], v[keep]], axis=1), axis=0)
    return pairs.T


def _sbm(n: int, blocks: int, deg_in: float, deg_out: float, seed: int) -> np.ndarray:
    """Planted partition with given expected in/out-block degrees, sampled in
    O(E) (no n^2 matrix)."""
    rng = np.random.default_rng(seed)
    b = n // blocks
    n = b * blocks
    block = np.arange(n) // b
    m_in = rng.poisson(n * deg_in / 2)
    m_out = rng.poisson(n * deg_out / 2)
    # in-block: random block, two random members
    blk = rng.integers(0, blocks, m_in)
    u_in = blk * b + rng.integers(0, b, m_in)
    v_in = blk * b + rng.integers(0, b, m_in)
    # out-block: two random nodes in different blocks
    u_out = rng.integers(0, n, m_out)
    v_out = rng.integers(0, n, m_out)
    diff = block[u_out] != block[v_out]
    u = np.concatenate([u_in, u_out[diff]])
    v = np.concatenate([v_in, v_out[diff]])
    return _simple_undirected(np.stack([u, v]))


def _dataset(name: str) -> np.ndarray:
    if name == "ogbn-arxiv":
        from mlx_graphs.datasets import OGBDataset

        g = OGBDataset("ogbn-arxiv").graphs[0]
    else:
        from mlx_graphs.datasets import PlanetoidDataset

        g = PlanetoidDataset(name=name).graphs[0]
    return _simple_undirected(np.array(g.edge_index))


GRAPHS: Dict[str, Callable[[int], np.ndarray]] = {
    "karate": lambda s: _simple_undirected(
        np.array(ig.Graph.Famous("Zachary").get_edgelist()).T
    ),
    "sbm-10k": lambda s: _sbm(10_000, 20, 20, 5, s),
    "sbm-100k": lambda s: _sbm(100_000, 100, 20, 5, s),
    "sbm-1m": lambda s: _sbm(1_000_000, 1000, 20, 5, s),
    "sbm-weak-10k": lambda s: _sbm(10_000, 20, 15, 38, s),
    "cora": lambda s: _dataset("cora"),
    "citeseer": lambda s: _dataset("citeseer"),
    "pubmed": lambda s: _dataset("pubmed"),
    "ogbn-arxiv": lambda s: _dataset("ogbn-arxiv"),
}


def _load_edge_file(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return _simple_undirected(np.load(path))
    return _simple_undirected(np.loadtxt(path, dtype=np.int64, comments="#"))


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def _mlx_louvain(edges: np.ndarray, n: int, seed: int, backend: str, hub: int):
    edge_index = mx.array(edges.astype(np.int32))
    mx.eval(edge_index)
    info = {}

    def run():
        res = louvain(
            edge_index, num_nodes=n, seed=seed, backend=backend, hub_threshold=hub
        )
        mx.eval(res.membership)
        info["sweeps"] = res.num_sweeps
        return np.array(res.membership).tolist()

    return run, info


def _igraph_multilevel(g: "ig.Graph", seed: int):
    def run():
        return g.community_multilevel().membership

    return run


def _igraph_leiden(g: "ig.Graph", seed: int):
    def run():
        # n_iterations=-1: iterate until the partition is stable
        return g.community_leiden(
            objective_function="modularity", n_iterations=-1
        ).membership

    return run


METHODS = ["mlx-sort", "mlx-metal", "igraph-louvain", "igraph-leiden"]


def _time(run: Callable[[], List[int]], repeats: int, warmup: int):
    for _ in range(warmup):
        membership = run()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        membership = run()
        times.append(time.perf_counter() - t)
    return statistics.median(times), membership


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--graphs",
        nargs="+",
        default=["karate", "sbm-10k", "sbm-100k", "sbm-weak-10k"],
        choices=sorted(GRAPHS),
    )
    parser.add_argument("--edge-file", action="append", default=[])
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--device", choices=["gpu", "cpu"], default=None)
    parser.add_argument(
        "--hub-threshold",
        type=int,
        default=256,
        help="mlx-metal: rows with more arcs use the sort path",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="write results as JSON")
    args = parser.parse_args(argv)

    if args.device is not None:
        mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
    import random

    random.seed(args.seed)
    ig.set_random_number_generator(random)

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mlx": mx.__version__,
        "mlx_device": str(mx.default_device()),
        "igraph": ig.__version__,
    }
    print(" | ".join(f"{k}: {v}" for k, v in info.items()))
    has_metal = mx.metal.is_available() and mx.default_device() == mx.gpu
    methods = [m for m in args.methods if m != "mlx-metal" or has_metal]
    if len(methods) < len(args.methods):
        print("note: mlx-metal skipped (needs an Apple GPU as default device)")

    inputs = [(name, GRAPHS[name]) for name in args.graphs]
    inputs += [(path, lambda s, p=path: _load_edge_file(p)) for path in args.edge_file]

    rows = []
    header = (
        f"| {'graph':<14} | {'nodes':>9} | {'edges':>10} | {'method':<15} "
        f"| {'time (s)':>9} | {'modularity':>10} | {'communities':>11} "
        f"| {'sweeps':>6} |"
    )
    print(header)
    print("|" + "|".join("-" * (len(c)) for c in header.split("|")[1:-1]) + "|")
    for name, make in inputs:
        edges = make(args.seed)
        n = int(edges.max()) + 1 if edges.size else 0
        g = ig.Graph(n=n, edges=edges.T)
        for method in methods:
            info_run = {}
            if method.startswith("mlx-"):
                run, info_run = _mlx_louvain(
                    edges, n, args.seed, method[4:], args.hub_threshold
                )
            elif method == "igraph-louvain":
                run = _igraph_multilevel(g, args.seed)
            else:
                run = _igraph_leiden(g, args.seed)
            t, membership = _time(run, args.repeats, args.warmup)
            row = {
                "graph": name,
                "nodes": n,
                "edges": int(edges.shape[1]),
                "method": method,
                "time_s": t,
                "modularity": g.modularity(membership),
                "communities": len(set(membership)),
                "sweeps": info_run.get("sweeps"),
            }
            sweeps = "-" if row["sweeps"] is None else str(row["sweeps"])
            rows.append(row)
            print(
                f"| {name:<14} | {n:>9,} | {row['edges']:>10,} | {method:<15} "
                f"| {t:>9.3f} | {row['modularity']:>10.4f} | {row['communities']:>11,} "
                f"| {sweeps:>6} |",
                flush=True,
            )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {"system": info, "args": vars(args), "results": rows}, f, indent=2
            )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
