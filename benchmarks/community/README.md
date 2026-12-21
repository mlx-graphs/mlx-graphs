# Community detection

Benchmarks of `mlx_graphs.algorithms.community.louvain` against igraph.

```shell
pip install igraph
python -m benchmarks.community.bench_louvain --graphs karate sbm-100k cora ogbn-arxiv
python -m benchmarks.community.profile_louvain --graph sbm-100k
```

ogbn-arxiv is downloaded through the `ogb` package. With PyTorch 2.6 or later,
its cached file only loads with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in front of
the command (use it only for the official OGB download).

## Scripts

- `bench_louvain.py`: wall-clock median after a warm-up, for `mlx-metal`
  (custom Metal kernels), `mlx-sort` (plain MLX), igraph's Louvain and igraph's
  Leiden (run until stable). Every partition is scored with
  `igraph.Graph.modularity`, so all modularity values come from one referee.
  Graphs: `karate`, `sbm-10k`, `sbm-100k`, `sbm-1m` (planted partitions),
  `sbm-weak-10k` (more edges between blocks than inside), the Planetoid
  datasets and `ogbn-arxiv`; `--edge-file` adds any edge list.
- `profile_louvain.py`: the time of each step (setup, move kernel, hub kernel,
  modularity check, aggregation) per level, with the share of active nodes.
  The timed run syncs after every step, so read the shares, not the total.

## Results

M-series Mac, macOS 26.1, MLX 0.32.4, igraph 1.0.0; median of 3 runs.

| Graph | Edges | Method | Time (s) | Modularity | Communities |
|---|---:|---|---:|---:|---:|
| sbm-100k | 1,235,710 | mlx-metal | **0.35** | 0.7907 | 100 |
| | | igraph Louvain | 1.75 | 0.7907 | 100 |
| | | igraph Leiden | 0.98 | 0.7907 | 100 |
| ogbn-arxiv | 1,157,799 | mlx-metal | **1.20** | **0.7073** | 139 |
| | | igraph Louvain | 2.60 | 0.7064 | 150 |
| | | igraph Leiden | 16.40 | 0.7138 | 189 |

On small graphs (a few thousand edges) igraph is faster: each GPU sweep has a
fixed cost. Leiden reaches a higher modularity than either Louvain.

## How it works, briefly

- **Local moving** runs for all nodes at once. Each node scores its
  neighbouring communities and moves to the best one if it beats staying;
  ties are broken by a hash that changes every sweep. Two safeguards make the
  parallel moves converge: an up-down rule (even sweeps only towards smaller
  community ids, odd sweeps towards larger ones; a node whose best community
  is on the other side waits) and damping (a sweep that lowers modularity is
  rejected and the next ones apply only a random fraction of the moves).
- **Metal kernels**: one SIMD group per node scores its neighbours in place,
  without sorting; nodes with more than 256 neighbours get a threadgroup with
  an on-chip hash table. On levels with at least 50,000 nodes, nodes whose
  neighbourhood and community totals did not change are skipped.
- **No contended atomics**: merging communities makes many threads add into
  the same slot, which serialises on Apple GPUs (145k float adds into one slot:
  ~800 ms; into distinct slots: ~0.3 ms). Sums over groups therefore run on
  sorted data, one thread per contiguous range.
- Communities left in disconnected pieces are split at the end.
