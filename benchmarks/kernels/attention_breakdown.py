"""Time each piece of a GATv2 layer on its own, to bound what fusing the
attention scores, softmax and weighted sum into one kernel could save.

Pieces (4 heads x 32 channels, as in the other layer benchmarks):

- ``proj``: the two linear projections ``W_src x`` and ``W_dst x``. Fusion
  does not touch them.
- ``scores_mlx_cluster``: ``mlx_cluster.gatv2_scores`` (GATv2Conv's choice
  at 1M+ edges).
- ``scores_metal``: the in-tree ``gatv2_edge_scores`` kernel (its choice
  below 1M edges).
- ``softmax_spmm``: scatter softmax, then one ``spmm_csr`` per head (the
  default path).
- ``csr_softmax_spmm``: the fused softmax + weighted sum kernel
  (``softmax_spmm=True``).
- ``floor``: one ``spmm_csr`` pass over all heads' features without weights.
  A fused kernel still reads every source row once, so this is roughly the
  fastest it could be.
- ``layer``: the whole GATv2 layer as it runs by default.
- ``layer_csr_softmax``: the whole layer with ``softmax_spmm=True`` (the
  in-tree ``csr_softmax_spmm`` for the softmax and weighted sum).
- ``layer_attention``: the whole layer with
  ``set_gatv2_attention_kernel("fused")`` (``mlx_cluster.gatv2_attention``;
  needs an mlx-graphs and mlx-cluster that have it).
- ``layer_pyg_mps``: PyG's ``GATv2Conv`` on the same graph and sizes, on
  PyTorch's MPS backend (opt-in: needs torch and torch_geometric).
- ``fused``: ``mlx_cluster.gatv2_attention``, the fused scores + softmax +
  weighted sum kernel, forward and backward (needs an mlx-cluster that has
  it).

Each piece runs in its own process, on the same graph and the same random
inputs. ``fwd+bwd`` takes the gradient of every input that has one in the
layer (the projection weights; the features, ``att`` and logits upstream of
them).

    python -m benchmarks.kernels.attention_breakdown --large --memory-gb 4

``--datasets`` runs on real graphs instead (their edges, random features of
the same size), e.g. ``--datasets ogbn-arxiv coauthor-physics``.
"""

import argparse
import json
import sys
from math import isfinite

from benchmarks.common import random_graph, run_worker, system_info, time_fn

HEADS, CHANNELS = 4, 32
DIM = HEADS * CHANNELS
PIECES = (
    "proj",
    "scores_mlx_cluster",
    "scores_metal",
    "softmax_spmm",
    "csr_softmax_spmm",
    "floor",
    "layer",
    "layer_csr_softmax",
    "layer_attention",
    "fused",
    "layer_pyg_mps",
)
# PyG is opt-in (it needs torch): the default runs every mlx piece
DEFAULT_PIECES = PIECES[:-1]


def _arrays(tree):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    return [v for _, v in tree_flatten(tree) if isinstance(v, mx.array)]


def _graph_edges(args):
    """[2, E] edges: a real graph's (``args.dataset``) or uniform random."""
    if getattr(args, "dataset", None):
        from benchmarks.workloads import load_node_dataset

        return load_node_dataset(args.dataset, seed=0)["edge_index"]
    return random_graph(args.num_nodes, args.num_edges)


def _time_piece(fn, inputs, args, backward=True):
    """Median forward and forward + backward times of ``fn(*inputs)``,
    backpropagating a fixed random cotangent into every input."""
    import mlx.core as mx

    out = fn(*inputs)
    mx.eval(out)
    if not backward:
        fwd = time_fn(lambda: mx.eval(fn(*inputs)), args.repeats, args.warmup)
        return {"forward_ms": fwd["ms"], "forward_backward_ms": None}
    cotangent = mx.random.normal(out.shape)
    loss_and_grad = mx.value_and_grad(
        lambda *xs: (fn(*xs) * cotangent).sum(), argnums=tuple(range(len(inputs)))
    )

    fwd = time_fn(lambda: mx.eval(fn(*inputs)), args.repeats, args.warmup)
    both = time_fn(lambda: mx.eval(loss_and_grad(*inputs)), args.repeats, args.warmup)
    return {"forward_ms": fwd["ms"], "forward_backward_ms": both["ms"]}


def measure(config):
    import mlx.core as mx
    import numpy as np

    from benchmarks.workloads import run_layer
    from mlx_graphs.nn import fused_message_passing_mode
    from mlx_graphs.nn.kernels.csr_softmax_spmm import csr_softmax_spmm
    from mlx_graphs.nn.kernels.gatv2_edge_scores import gatv2_edge_scores
    from mlx_graphs.utils import scatter

    if mx.default_device().type != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("This benchmark requires the Metal GPU")
    from mlx_cluster import coo_to_csr, gatv2_scores, spmm_csr

    args = argparse.Namespace(repeats=12, warmup=5, **config)
    mx.random.seed(0)
    mx.set_cache_limit(4 * 1024**3)
    n, piece = args.num_nodes, args.piece

    if piece == "layer_pyg_mps":
        layer_args = argparse.Namespace(
            framework="pyg-mps",
            layer="gatv2",
            dim=DIM,
            repeats=args.repeats,
            warmup=args.warmup,
            num_nodes=n,
            num_edges=args.num_edges,
            dataset=getattr(args, "dataset", None),
        )
        result = run_layer(layer_args)
        result = {
            k: result[k] for k in ("forward_ms", "forward_backward_ms", "num_edges")
        }
        print(json.dumps({**config, **result, "peak_mlx_gb": None}))
        return
    if piece in ("layer", "layer_csr_softmax", "layer_attention"):
        from contextlib import nullcontext

        from mlx_graphs.nn.conv import gatv2_conv

        layer_args = argparse.Namespace(
            framework="mlx-graphs",
            layer="gatv2",
            dim=DIM,
            repeats=args.repeats,
            warmup=args.warmup,
            num_nodes=n,
            num_edges=args.num_edges,
            dataset=getattr(args, "dataset", None),
        )
        attention = nullcontext()
        if piece == "layer_attention":
            if not hasattr(gatv2_conv, "gatv2_attention_kernel_mode"):
                raise RuntimeError("this mlx-graphs has no fused attention option")
            attention = gatv2_conv.gatv2_attention_kernel_mode("fused")
        with (
            fused_message_passing_mode(
                True, format="csr", softmax_spmm=piece == "layer_csr_softmax"
            ),
            attention,
        ):
            result = run_layer(layer_args)
        result = {
            k: result[k] for k in ("forward_ms", "forward_backward_ms", "num_edges")
        }
    else:
        edges = _graph_edges(args).astype(np.int32)
        edge_index = mx.array(edges)
        src, dst = edge_index[0], edge_index[1]
        csr = coo_to_csr(dst, src, n, num_cols=n)  # rows = destinations
        mx.eval(edge_index, *_arrays(csr))

        def normal(*shape):
            return mx.random.normal(shape) * 0.1

        x = normal(n, DIM)
        feats_src, feats_dst = normal(n, HEADS, CHANNELS), normal(n, HEADS, CHANNELS)
        att = normal(1, HEADS, CHANNELS)
        logits = normal(args.num_edges, HEADS)
        mx.eval(x, feats_src, feats_dst, att, logits)

        if piece == "proj":
            w_src, w_dst = normal(DIM, DIM), normal(DIM, DIM)
            mx.eval(w_src, w_dst)

            def fn(w_src, w_dst):
                return mx.stack([x @ w_src.T, x @ w_dst.T])

            inputs = (w_src, w_dst)
        elif piece == "scores_mlx_cluster":

            def fn(fd, fs, a):
                return gatv2_scores(dst, src, fd, fs, a, 0.2, csr=csr)

            inputs = (feats_dst, feats_src, att)
        elif piece == "scores_metal":

            def fn(fs, fd, a):
                return gatv2_edge_scores(fs, fd, a, edge_index, 0.2)

            inputs = (feats_src, feats_dst, att)
        elif piece == "softmax_spmm":

            def fn(lg, v):
                weights = scatter(lg, dst, n, aggr="softmax")[csr.perm]
                return mx.stack(
                    [
                        spmm_csr(
                            csr.rowptr,
                            csr.col,
                            v[:, h],
                            weights[:, h],
                            long_rows=csr.long_rows,
                            transpose=csr.transpose,
                        )
                        for h in range(HEADS)
                    ],
                    axis=1,
                )

            inputs = (logits, feats_src)
        elif piece == "csr_softmax_spmm":

            def fn(lg, v):
                return csr_softmax_spmm(
                    csr.rowptr, csr.col, lg, v, permutation=csr.perm
                )

            inputs = (logits, feats_src)
        elif piece == "floor":

            def fn(v):
                return spmm_csr(
                    csr.rowptr,
                    csr.col,
                    v.reshape(n, DIM),
                    long_rows=csr.long_rows,
                    transpose=csr.transpose,
                )

            inputs = (feats_src,)
        elif piece == "fused":
            import mlx_cluster

            if not hasattr(mlx_cluster, "gatv2_attention"):
                raise RuntimeError("this mlx-cluster has no gatv2_attention")

            def fn(fd, fs, a):
                return mlx_cluster.gatv2_attention(fd, fs, a, 0.2, csr=csr)

            inputs = (feats_dst, feats_src, att)
        else:
            raise ValueError(f"unknown piece {piece}")
        result = _time_piece(fn, inputs, args)

    print(json.dumps({**config, **result, "peak_mlx_gb": mx.get_peak_memory() / 1e9}))


def _summary(rows):
    """The share of the layer that fusion could remove, at most."""
    t = {p: r for p, r in rows.items() if r is not None}
    if "layer" in t and "layer_attention" in t:
        for key, label in (
            ("forward_ms", "forward"),
            ("forward_backward_ms", "fwd+bwd"),
        ):
            before, after = t["layer"][key], t["layer_attention"][key]
            print(
                f"  whole layer {label}: {before:.2f} ms default -> {after:.2f} ms "
                f"with the fused kernel ({before / after:.2f}x)"
            )
    if "layer_pyg_mps" in t:
        for key, label in (
            ("forward_ms", "forward"),
            ("forward_backward_ms", "fwd+bwd"),
        ):
            pyg = t["layer_pyg_mps"][key]
            line = f"  vs PyG MPS {label} ({pyg:.2f} ms):"
            for piece, name in (("layer", "default"), ("layer_attention", "fused")):
                if piece in t:
                    line += f" {name} {pyg / t[piece][key]:.2f}x"
            print(line)
    needed = ("softmax_spmm", "csr_softmax_spmm", "floor", "layer")
    if not all(p in t for p in needed):
        return
    large = t["layer"]["num_edges"] >= 1_000_000
    scores = "scores_mlx_cluster" if large else "scores_metal"
    if scores not in t:
        return
    print(f"  (the layer uses {scores} at this size)")
    for key, label in (("forward_ms", "forward"), ("forward_backward_ms", "fwd+bwd")):
        best_c = min(t["softmax_spmm"][key], t["csr_softmax_spmm"][key])
        today = t[scores][key] + best_c
        saving = today - t["floor"][key]
        layer = t["layer"][key]
        print(
            f"  {label}: scores + best softmax/sum {today:.2f} ms, floor "
            f"{t['floor'][key]:.2f} ms -> at most {saving:.2f} ms saved, "
            f"{100 * saving / layer:.0f}% of the layer ({layer:.2f} ms)"
        )
    if "fused" in t:
        for key, label in (
            ("forward_ms", "forward"),
            ("forward_backward_ms", "fwd+bwd"),
        ):
            today = t[scores][key] + min(
                t["softmax_spmm"][key], t["csr_softmax_spmm"][key]
            )
            fused, floor = t["fused"][key], t["floor"][key]
            print(
                f"  fused {label}: {fused:.2f} ms vs today {today:.2f} ms "
                f"({today / fused:.2f}x), floor {floor:.2f} ms"
                + (
                    f"; it recovers {100 * (today - fused) / (today - floor):.0f}% "
                    "of the possible saving"
                    if today > floor
                    else ""
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--large", action="store_true", help="include 2M edges")
    parser.add_argument("--memory-gb", type=float, default=8.0)
    parser.add_argument(
        "--pieces", nargs="+", choices=PIECES, default=list(DEFAULT_PIECES)
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="real graphs instead of random ones, e.g. ogbn-arxiv coauthor-physics",
    )
    parser.add_argument("--out", help="write all results to this JSON file")
    args = parser.parse_args()
    if not isfinite(args.memory_gb) or args.memory_gb <= 0:
        parser.error("memory cap must be positive and finite")

    system = system_info()
    print(f"{system['chip']}, MLX {system['mlx']}, mlx-cluster {system['mlx-cluster']}")
    graphs = []  # (label, base config)
    if args.datasets:
        import numpy as np

        from benchmarks.workloads import load_node_dataset

        for name in args.datasets:
            data = load_node_dataset(name, seed=0)
            edges, n = data["edge_index"], data["y"].shape[0]
            degree = np.bincount(edges[1], minlength=n)
            label = (
                f"{name}: {n:,} nodes, {edges.shape[1]:,} edges, "
                f"max in-degree {int(degree.max()):,}"
            )
            graphs.append(
                (label, dict(dataset=name, num_nodes=n, num_edges=edges.shape[1]))
            )
    else:
        sizes = [(10_000, 100_000)]
        if args.large:
            sizes.append((200_000, 2_000_000))
        graphs = [
            (f"{e:,} random edges", dict(num_nodes=n, num_edges=e)) for n, e in sizes
        ]

    results, failed = [], False
    for label, base in graphs:
        print(f"GATv2 pieces, {label}, {HEADS} heads x {CHANNELS} channels")
        print(f"  {'piece':<20}{'forward ms':>12}{'fwd+bwd ms':>12}{'peak GB':>10}")
        rows = {}
        for piece in args.pieces:
            config = dict(piece=piece, **base)
            result, status = run_worker(
                "benchmarks.kernels.attention_breakdown",
                ["--worker", json.dumps(config)],
                args.memory_gb,
                300,
            )
            rows[piece] = result
            if result is None:
                failed = True
                print(f"  {piece:<20}{status}", flush=True)
                continue
            results.append(result)
            both = result["forward_backward_ms"]
            print(
                f"  {piece:<20}{result['forward_ms']:>12.2f}"
                + (f"{both:>12.2f}" if both is not None else f"{'n/a':>12}")
                + (
                    f"{result['peak_mlx_gb']:>10.3f}"
                    if result["peak_mlx_gb"] is not None
                    else f"{'n/a':>10}"
                ),
                flush=True,
            )
        _summary(rows)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"system": system, "results": results}, f, indent=2)
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        measure(json.loads(sys.argv[2]))
    else:
        raise SystemExit(main())
