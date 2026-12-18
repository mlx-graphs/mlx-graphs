"""Where does the time of mlx-graphs Louvain go? Per level and per step.

Runs Louvain once normally (for the real total), then once more with every
step synchronised and timed:

* ``setup``: per-level inputs of the metal backend (CSR, hub arcs)
* ``kernel``: the metal moving kernel, or the whole sort-based proposal
  with ``--backend sort``
* ``hub``: the hub kernel, one threadgroup per row with more than
  ``--hub-threshold`` arcs (metal backend only)
* ``check``: applying the moves, updating the community totals (metal:
  incremental, atomics only for moved nodes) and the modularity for the
  damping check
* ``aggregate``: relabel + merge of communities into super-nodes (the whole
  merged graph is evaluated here, so its cost is not counted elsewhere)

The timed run is uncompiled and syncs after every step, so its total is
larger than the real one; the *shares* are what matter. It also checks for
convergence after every sweep (the real run checks every ``check_every``),
so its sweep count can be a little lower; the stopping rules are the same.
``active`` is the mean share of nodes the metal kernels actually re-score
per sweep (the others are skipped: no change in their neighbourhood).

Usage (repo root)::

    python -m benchmarks.community.profile_louvain --graph sbm-100k
    python -m benchmarks.community.profile_louvain --graph ogbn-arxiv
    python -m benchmarks.community.profile_louvain --graph sbm-100k --backend sort
"""

import argparse
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

from benchmarks.community.bench_louvain import GRAPHS, _load_edge_file
from mlx_graphs.algorithms.community import graph as G
from mlx_graphs.algorithms.community import kernels as K
from mlx_graphs.algorithms.community import louvain
from mlx_graphs.algorithms.community import moving as M
from mlx_graphs.algorithms.community.modularity import _level_modularity

STEPS = ["setup", "kernel", "hub", "check", "aggregate"]


def _timed(acc, key, fn):
    t = time.perf_counter()
    out = fn()
    mx.eval(out)
    acc[key] += time.perf_counter() - t
    return out


def _profile(edge_index, n, backend, hub_threshold, args):
    rows = []
    metal = backend == "metal"
    lv = G._prepare(edge_index, None, n, metal)
    two_m = float(lv.k.sum().item())
    g = args.resolution / two_m
    quiet = args.tol / args.check_every
    membership = mx.arange(n, dtype=mx.int32)
    parities = (mx.array(0, dtype=mx.int32), mx.array(1, dtype=mx.int32))
    for level in range(args.max_levels):
        acc = defaultdict(float)
        row = {"level": level, "nodes": lv.n, "arcs": int(lv.src.shape[0])}
        if metal:
            graph, has_hubs, total = _timed(
                acc, "setup", lambda: M._metal_graph(lv, hub_threshold)
            )
            counts = graph[4][1:] - graph[4][:-1]
            row["hub_arcs"] = int(
                mx.where(counts > hub_threshold, counts, 0).sum().item()
            )
        else:
            row["hub_arcs"] = 0

        comm = mx.arange(lv.n, dtype=mx.int32)
        sigma = lv.k
        q = float(_level_modularity(lv, comm, two_m, args.resolution, sigma).item())
        q_checked = q
        p, stalls, sweeps = 1.0, 0, 0
        age, pending = K._all_active(lv.n)
        cage = mx.zeros((lv.n,), dtype=mx.int32)  # ages of community totals
        active_sum = 0.0
        for i in range(args.max_sweeps):
            parity = parities[i % 2]
            salt = mx.random.randint(0, 2**31 - 1, shape=()).astype(mx.uint32)
            if metal:
                eff = mx.minimum(age, cage[comm])  # as in moving._make_sweep
                young = (eff < 2).astype(mx.int32)
                nb = mx.zeros((lv.n,), dtype=mx.int32).at[lv.src].maximum(young[lv.dst])
                act = (pending != 0) | (young > 0) | (nb > 0)
                active_sum += float(act.astype(mx.float32).mean().item())
                out, slack = _timed(
                    acc,
                    "kernel",
                    lambda: K._run_move_kernel(
                        graph[4],
                        lv.dst,
                        lv.w,
                        comm,
                        lv.k,
                        sigma,
                        parity,
                        lv.n,
                        g,
                        hub_threshold,
                        eff,
                        pending,
                        salt,
                    ),
                )
                if has_hubs:
                    res, res_slack = _timed(
                        acc,
                        "hub",
                        lambda: K._run_hub_kernel(
                            graph[4],
                            lv.dst,
                            lv.w,
                            comm,
                            lv.k,
                            sigma,
                            parity,
                            g,
                            graph[5],
                            graph[6],
                            graph[7],
                            total,
                            None,
                            eff,
                            pending,
                            salt,
                        ),
                    )
                    hub_out = (
                        mx.full((lv.n,), -3, dtype=mx.int32).at[graph[5]].maximum(res)
                    )
                    hub_slack = mx.zeros((lv.n,)).at[graph[5]].add(res_slack)
                    slack = mx.where(out == -2, hub_slack, slack)
                    out = mx.where(out == -2, hub_out, out)
                proposal = out
            else:
                proposal, slack = _timed(
                    acc,
                    "kernel",
                    lambda: M._propose_moves(
                        lv.src,
                        lv.dst,
                        lv.w,
                        lv.k,
                        comm,
                        sigma,
                        parity,
                        lv.n,
                        g,
                        salt=salt,
                    ),
                )

            def check():
                moved = proposal != comm
                if p < 1.0:
                    moved = moved & (mx.random.uniform(shape=(lv.n,)) < p)
                cand = mx.where(moved, proposal, comm)
                if metal:
                    sig = sigma + K._run_delta_kernel(comm, cand, lv.k, lv.n)
                else:
                    sig = mx.zeros((lv.n,)).at[cand].add(lv.k)
                qn = _level_modularity(lv, cand, two_m, args.resolution, sig)
                return cand, sig, qn

            cand, sig, q_new = _timed(acc, "check", check)
            q_new = float(q_new.item())
            sweeps += 1
            accepted = q_new >= q
            new_comm = cand if accepted else comm
            changed = new_comm != comm
            age = mx.where(changed, 0, mx.minimum(age + 1, 2))
            c_changed = (
                (sig != sigma) if accepted else mx.zeros((lv.n,), dtype=mx.bool_)
            )
            cage = mx.where(c_changed, 0, mx.minimum(cage + 1, 2))
            if lv.n < M._SKIP_MIN_NODES:  # skipping only on big levels
                age = mx.zeros_like(age)
            pending = (proposal != new_comm).astype(mx.int32)
            if accepted:
                gain = q_new - q
                comm, sigma, q = cand, sig, q_new
                p = min(1.0, 2.0 * p)
                stalls = 0 if gain > quiet else stalls + 1
            else:
                p *= 0.5
                stalls += 1
            if (stalls >= 2 and p >= 1.0) or p < args.min_fraction:
                break
            if (i + 1) % args.check_every == 0:
                if q - q_checked < args.tol:
                    break
                q_checked = q
        row["sweeps"] = sweeps
        row["active"] = active_sum / max(sweeps, 1) if metal else 1.0

        t = time.perf_counter()
        c, new = G._relabel(comm, lv.n)
        merged = c < lv.n
        if merged:
            membership = new[membership]
            lv = G._aggregate(lv, new, c, metal)
            mx.eval(lv.src, lv.dst, lv.w, lv.k, lv.rowptr, membership)
        acc["aggregate"] += time.perf_counter() - t
        row.update({s: acc[s] for s in STEPS})
        rows.append(row)
        if not merged:
            break
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--graph", default="sbm-100k", choices=sorted(GRAPHS))
    parser.add_argument("--edge-file", default=None)
    parser.add_argument("--backend", choices=["metal", "sort"], default=None)
    parser.add_argument("--hub-threshold", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--max-levels", type=int, default=20)
    parser.add_argument("--max-sweeps", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--check-every", type=int, default=4)
    parser.add_argument("--min-fraction", type=float, default=1.0 / 64)
    args = parser.parse_args(argv)

    backend = args.backend or ("metal" if K._metal_available() else "sort")
    if args.edge_file:
        name, edges = args.edge_file, _load_edge_file(args.edge_file)
    else:
        name, edges = args.graph, GRAPHS[args.graph](args.seed)
    n = int(edges.max()) + 1
    edge_index = mx.array(edges.astype(np.int32))
    mx.eval(edge_index)
    print(
        f"graph: {name} | nodes: {n:,} | edges: {edges.shape[1]:,} | "
        f"backend: {backend} | hub_threshold: {args.hub_threshold} | "
        f"device: {mx.default_device()}"
    )

    # real run (after a warm-up that compiles the kernel)
    kw = dict(
        num_nodes=n,
        backend=backend,
        hub_threshold=args.hub_threshold,
    )
    louvain(edge_index, seed=args.seed, **kw)
    t = time.perf_counter()
    res = louvain(edge_index, seed=args.seed, **kw)
    real = time.perf_counter() - t
    print(
        f"real run: {real:.3f} s | sweeps: {res.num_sweeps} | "
        f"levels: {res.num_levels} | modularity: {res.modularity:.4f}\n"
    )

    mx.random.seed(args.seed)
    t = time.perf_counter()
    prep = G._prepare(edge_index, None, n, backend == "metal")
    mx.eval(prep.src, prep.dst, prep.w, prep.k, prep.rowptr)
    t_prep = time.perf_counter() - t
    rows = _profile(edge_index, n, backend, args.hub_threshold, args)

    hdr = (
        f"| {'lvl':>3} | {'nodes':>9} | {'arcs':>10} | {'hub arcs':>8} | "
        f"{'sweeps':>6} | {'active':>6} | "
        + " | ".join(f"{s:>9}" for s in STEPS)
        + f" | {'ms/sweep':>8} |"
    )
    print("timed run, milliseconds per level")
    print(hdr)
    print("|" + "|".join("-" * len(c) for c in hdr.split("|")[1:-1]) + "|")
    totals = defaultdict(float)
    for r in rows:
        level_total = sum(r[s] for s in STEPS)
        per_sweep = (level_total - r["setup"] - r["aggregate"]) / max(r["sweeps"], 1)
        hub_pct = 100.0 * r["hub_arcs"] / max(r["arcs"], 1)
        print(
            f"| {r['level']:>3} | {r['nodes']:>9,} | {r['arcs']:>10,} | "
            f"{hub_pct:>7.1f}% | {r['sweeps']:>6} | {100 * r['active']:>5.0f}% | "
            + " | ".join(f"{1e3 * r[s]:>9.1f}" for s in STEPS)
            + f" | {1e3 * per_sweep:>8.2f} |"
        )
        for s in STEPS:
            totals[s] += r[s]
    grand = sum(totals.values()) + t_prep
    print(f"\nprepare (edge_index -> arcs): {1e3 * t_prep:.1f} ms")
    print(f"timed total: {grand:.3f} s (real run: {real:.3f} s)")
    print("share of the timed total:")
    shares = [("prepare", t_prep)] + [(s, totals[s]) for s in STEPS]
    for s, v in sorted(shares, key=lambda x: -x[1]):
        print(f"  {s:<10} {100 * v / grand:5.1f}%  ({v:.3f} s)")


if __name__ == "__main__":
    main()
