# mlx-graphs vs PyTorch Geometric

Machine: Apple M1, 8 GB, macOS 26.1. mlx 0.32.4, mlx-graphs unknown, mlx-cluster 0.1.5, torch 2.15.0, torch_geometric 2.8.1, Python 3.13.5.

Times are medians in milliseconds; lower is better. Speedup is the PyG time divided by the mlx-graphs time.

## One layer, forward + backward

Random graphs, 128 input and output features, 4 heads for the attention layers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/layers_speedup_dark.png">
  <img alt="Forward and backward time per layer and graph size, relative to mlx-graphs, for mlx-graphs, PyG on MPS and PyG on CPU" src="figures/layers_speedup_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/layers_time_dark.png">
  <img alt="Time of one forward and backward pass per layer and graph size, for mlx-graphs, PyG on MPS and PyG on CPU" src="figures/layers_time_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/layers_memory_dark.png">
  <img alt="Peak memory per layer on the largest graph, for mlx-graphs, PyG on MPS and PyG on CPU" src="figures/layers_memory_light.png">
</picture>

| graph | layer | mlx-graphs | PyG MPS | PyG CPU | speedup vs MPS | speedup vs CPU | peak GB mlx / MPS / CPU |
|---|---|---:|---:|---:|---:|---:|---|
| 10,000 nodes, 100,000 edges | HypergraphConv | 4.49 | 299.54 | 36.81 | 66.8× | 8.2× | 0.1 / 1.3 / 0.4 |
| 50,000 nodes, 500,000 edges | HypergraphConv | 44.46 | 1,669.20 | 224.29 | 37.5× | 5.0× | 0.4 / 1.4 / 1.0 |
| 200,000 nodes, 2,000,000 edges | HypergraphConv | 221.88 | 7,447.65 | 965.09 | 33.6× | 4.3× | 2.4 / 3.4 / 3.2 |

## Hypergraph node classification

Median time per training epoch over 3 seeds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hypergraph_classification_dark.png">
  <img alt="Hypergraph node classification: time per training epoch per dataset and model, for mlx-graphs, PyG on MPS and PyG on CPU" src="figures/hypergraph_classification_light.png">
</picture>

| dataset | model | mlx-graphs | PyG MPS | PyG CPU | speedup vs MPS | speedup vs CPU |
|---|---|---:|---:|---:|---:|---:|
| Cora (co-citation) | HypergraphConv | 3.09 | 13.53 | 8.91 | 4.4× | 2.9× |
| CiteSeer (co-citation) | HypergraphConv | 7.73 | 16.10 | 16.52 | 2.1× | 2.1× |
| PubMed (co-citation) | HypergraphConv | 13.12 | 98.14 | 36.70 | 7.5× | 2.8× |
| Cora (co-authorship) | HypergraphConv | 2.84 | 12.46 | 8.85 | 4.4× | 3.1× |
| DBLP (co-authorship) | HypergraphConv | 52.98 | 415.20 | 115.66 | 7.8× | 2.2× |

### Hypergraph node classification: training quality

Do the models train the same in both frameworks? Training loss at every epoch, and test accuracy at the last epoch, on HyperGCN's train/test split number `seed` (the splits have no validation set), mean ± standard deviation over 3 seeds. Final loss is the mean training loss over the last 10 epochs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hypergraph_loss_dark.png">
  <img alt="Hypergraph node classification: training loss per epoch for each dataset and model, mlx-graphs, PyG on MPS and PyG on CPU overlaid" src="figures/hypergraph_loss_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hypergraph_accuracy_dark.png">
  <img alt="Hypergraph node classification: test accuracy per dataset and model, mean and range over seeds, for mlx-graphs, PyG on MPS and PyG on CPU" src="figures/hypergraph_accuracy_light.png">
</picture>

| dataset | model | test acc. mlx-graphs | PyG MPS | PyG CPU | final loss mlx-graphs | PyG MPS | PyG CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| Cora (co-citation) | HypergraphConv | 0.654 ± 0.024 | 0.647 ± 0.016 | 0.648 ± 0.019 | 0.001 | 0.000 | 0.001 |
| CiteSeer (co-citation) | HypergraphConv | 0.588 ± 0.010 | 0.593 ± 0.004 | 0.582 ± 0.011 | 0.000 | 0.000 | 0.000 |
| PubMed (co-citation) | HypergraphConv | 0.730 ± 0.008 | 0.733 ± 0.007 | 0.732 ± 0.009 | 0.002 | 0.002 | 0.002 |
| Cora (co-authorship) | HypergraphConv | 0.703 ± 0.007 | 0.702 ± 0.006 | 0.702 ± 0.009 | 0.001 | 0.001 | 0.001 |
| DBLP (co-authorship) | HypergraphConv | 0.873 ± 0.004 | 0.873 ± 0.002 | 0.873 ± 0.002 | 0.002 | 0.002 | 0.002 |
