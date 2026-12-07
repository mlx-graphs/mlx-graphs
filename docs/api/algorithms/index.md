# Algorithms { #mlx_graphs.algorithms }

<!-- api mlx_graphs.algorithms -->
Node2Vec
MetaPath2Vec
<!-- /api -->

## Community detection

Parallel Louvain modularity maximization on MLX arrays
(`mlx_graphs.algorithms.community`). With an Apple GPU as the default
device, local moving runs as custom Metal kernels; on any other device it
falls back to plain MLX. On ogbn-arxiv (1.2M edges) it finds partitions of
the same or higher modularity as igraph's Louvain, about 2× faster on an
M-series GPU.

<!-- api mlx_graphs.algorithms.community -->
louvain
modularity
LouvainResult
<!-- /api -->
