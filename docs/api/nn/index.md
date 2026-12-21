# Neural networks { #mlx_graphs.nn }

Layers, models, aggregations, normalization and pooling of `mlx_graphs.nn`, under the names of `torch_geometric.nn`.

## Building blocks

<!-- api mlx_graphs.nn -->
Linear
HeteroDictLinear
MessagePassing
GraphNetworkBlock
<!-- /api -->

## Convolution layers

<!-- api mlx_graphs.nn -->
GCNConv
SAGEConv
GINConv
GATConv
GATv2Conv
TransformerConv
GraphConv
SGConv
APPNP
ChebConv
TAGConv
EdgeConv
RGCNConv
FastRGCNConv
RGATConv
GENConv
MixHopConv
FAConv
GeneralConv
DirGNNConv
HANConv
HGTConv
SimpleConv
HeteroConv
GeneralizedRelationalConv
GINEConv
GCN2Conv
SSGConv
LGConv
ARMAConv
GatedGraphConv
ResGatedGraphConv
NNConv
CGConv
MFConv
LEConv
FiLMConv
AGNNConv
ClusterGCNConv
DynamicEdgeConv
PNAConv
GPSConv
<!-- /api -->

## Point cloud and mesh layers

Layers for point clouds and meshes, which take node positions `pos` (and
normals or pseudo-coordinates), e.g. from
[`ModelNet`][mlx_graphs.datasets.ModelNet] with
[`SamplePoints`][mlx_graphs.transforms.SamplePoints]. `PointConv` is an alias
of [`PointNetConv`][mlx_graphs.nn.PointNetConv].

<!-- api mlx_graphs.nn -->
PointNetConv
PointTransformerConv
PPFConv
XConv
SplineConv
GMMConv
FeaStConv
<!-- /api -->

## Dense convolution layers

Layers on batched dense adjacency matrices `[batch_size, num_nodes, num_nodes]`
(e.g. from [`to_dense_adj`][mlx_graphs.utils.to_dense_adj] or a
[`DenseDataLoader`][mlx_graphs.loaders.DenseDataLoader]), called as
`conv(adj, node_features, mask)`.

<!-- api mlx_graphs.nn -->
DenseGCNConv
DenseSAGEConv
DenseGINConv
DenseGraphConv
<!-- /api -->

## Hypergraph layers

Layers on hypergraphs, where one hyperedge connects any number of nodes. The
hypergraph is given as `hyperedge_index` of shape `[2, num_memberships]`
(row 0: node ids, row 1: hyperedge ids, as in PyG), called as
`conv(hyperedge_index, node_features)`.

<!-- api mlx_graphs.nn -->
HypergraphConv
<!-- /api -->

## Models

Ready-to-use multi-layer models, with optional normalization, dropout and
Jumping Knowledge.

<!-- api mlx_graphs.nn -->
GCN
GraphSAGE
GIN
GAT
MLP
BasicGNN
PNA
<!-- /api -->

Other models and building blocks:

<!-- api mlx_graphs.nn -->
EdgeCNN
LINKX
DeepGCNLayer
MaskLabel
RECT_L
DeepGraphInfomax
LightGCN
SGFormer
Polynormer
<!-- /api -->

## Molecular and 3D models

Models for molecules, on atom types and 3D positions `pos`
([`SchNet`][mlx_graphs.nn.SchNet], [`DimeNet`][mlx_graphs.nn.DimeNet],
[`DimeNetPlusPlus`][mlx_graphs.nn.DimeNetPlusPlus]) or on the atom and bond
features of [`from_smiles`][mlx_graphs.utils.from_smiles]
([`AttentiveFP`][mlx_graphs.nn.AttentiveFP]), e.g. on
[`QM9`][mlx_graphs.datasets.QM9] or [`MoleculeNet`][mlx_graphs.datasets.MoleculeNet].

<!-- api mlx_graphs.nn -->
SchNet
DimeNet
DimeNetPlusPlus
AttentiveFP
<!-- /api -->

## Graph auto-encoders

<!-- api mlx_graphs.nn -->
InnerProductDecoder
GAE
VGAE
ARGA
ARGVA
<!-- /api -->

## Label propagation

<!-- api mlx_graphs.nn -->
LabelPropagation
CorrectAndSmooth
<!-- /api -->

## Knowledge graph embeddings

<!-- api mlx_graphs.nn -->
KGEModel
TransE
DistMult
ComplEx
RotatE
KGTripletLoader
<!-- /api -->

## Normalization

<!-- api mlx_graphs.nn -->
BatchNormalization
HeteroBatchNormalization
InstanceNormalization
LayerNormalization
HeteroLayerNormalization
GraphNormalization
PairNormalization
GraphSizeNormalization
MeanSubtractionNormalization
MessageNormalization
DiffGroupNormalization
<!-- /api -->

Each normalization layer is also available under its PyG name, as an alias
of the same class:

| PyG name | Class |
|---|---|
| `BatchNorm` | [`BatchNormalization`][mlx_graphs.nn.BatchNormalization] |
| `HeteroBatchNorm` | [`HeteroBatchNormalization`][mlx_graphs.nn.HeteroBatchNormalization] |
| `InstanceNorm` | [`InstanceNormalization`][mlx_graphs.nn.InstanceNormalization] |
| `LayerNorm` | [`LayerNormalization`][mlx_graphs.nn.LayerNormalization] |
| `HeteroLayerNorm` | [`HeteroLayerNormalization`][mlx_graphs.nn.HeteroLayerNormalization] |
| `GraphNorm` | [`GraphNormalization`][mlx_graphs.nn.GraphNormalization] |
| `PairNorm` | [`PairNormalization`][mlx_graphs.nn.PairNormalization] |
| `GraphSizeNorm` | [`GraphSizeNormalization`][mlx_graphs.nn.GraphSizeNormalization] |
| `MeanSubtractionNorm` | [`MeanSubtractionNormalization`][mlx_graphs.nn.MeanSubtractionNormalization] |
| `MessageNorm` | [`MessageNormalization`][mlx_graphs.nn.MessageNormalization] |
| `DiffGroupNorm` | [`DiffGroupNormalization`][mlx_graphs.nn.DiffGroupNormalization] |

## Pooling and readout

<!-- api mlx_graphs.nn -->
JumpingKnowledge
AttentionalAggregation
Set2Set
TopKPooling
SAGPooling
<!-- /api -->

<!-- api mlx_graphs.nn -->
global_add_pool
global_mean_pool
global_max_pool
global_sort_pool
topk
filter_adj
knn
knn_graph
radius
radius_graph
<!-- /api -->

Point cloud sampling and cluster pooling (`fps`, `voxel_grid`, `graclus` and
`nearest` are also in [`mlx_graphs.utils`](../utils/spatial.md)):

<!-- api mlx_graphs.nn -->
fps
voxel_grid
graclus
nearest
avg_pool
max_pool
avg_pool_x
max_pool_x
<!-- /api -->

## Hierarchical and dense pooling

Dense pooling learns soft cluster assignments on dense batched graphs and
returns auxiliary losses; sparse hierarchical pooling coarsens a batch of
graphs given by `edge_index` and `batch_indices`.

<!-- api mlx_graphs.nn -->
dense_diff_pool
dense_mincut_pool
DMoNPooling
EdgePooling
UnpoolInfo
ASAPooling
MemPooling
PANPooling
PANConv
GraphUNet
<!-- /api -->

## Aggregations { #mlx_graphs.nn.aggr }

Aggregation operators of `mlx_graphs.nn.aggr` (as `torch_geometric.nn.aggr`).
They reduce a set of elements given by an `index` (`aggr(x, index,
dim_size)`) and can be used as readouts, or passed as `aggr` to any
[`MessagePassing`][mlx_graphs.nn.MessagePassing] layer, alone or as a list (e.g.
`SAGEConv(16, 32, aggr=["mean", "max"])`).

<!-- api mlx_graphs.nn.aggr -->
Aggregation
SumAggregation
MeanAggregation
MaxAggregation
MinAggregation
MulAggregation
VarAggregation
StdAggregation
SoftmaxAggregation
PowerMeanAggregation
MedianAggregation
QuantileAggregation
MultiAggregation
DegreeScalerAggregation
SortAggregation
DeepSetsAggregation
LSTMAggregation
GRUAggregation
SetTransformerAggregation
GraphMultisetTransformer
MLPAggregation
LCMAggregation
EquilibriumAggregation
VariancePreservingAggregation
<!-- /api -->

Set transformer building blocks:

<!-- api mlx_graphs.nn.aggr -->
MultiheadAttentionBlock
SetAttentionBlock
InducedSetAttentionBlock
PoolingByMultiheadAttention
<!-- /api -->

Dense layout of grouped elements (used by the set and graph transformers):

<!-- api mlx_graphs.nn.aggr -->
DenseLayout
<!-- /api -->

<!-- api mlx_graphs.nn.aggr -->
aggregation_resolver
<!-- /api -->

## Positional encodings

Encodings of positions and times (`torch_geometric.nn.encoding`), and the
projections of the random-walk / Laplacian positional encodings used by graph
transformers such as [`GPSConv`][mlx_graphs.nn.GPSConv].

<!-- api mlx_graphs.nn -->
PositionalEncoding
TemporalEncoding
RWSEEncoder
LapPEEncoder
<!-- /api -->

## Attention { #mlx_graphs.nn.attention }

Global attention mechanisms of `mlx_graphs.nn.attention` (as
`torch_geometric.nn.attention`), applied to dense batches of node features
`[batch_size, num_nodes, channels]` with a mask of the real nodes. They are
also exported by `mlx_graphs.nn`, as in PyG.

<!-- api mlx_graphs.nn.attention -->
MultiheadAttention
PerformerAttention
SGFormerAttention
PolynormerAttention
<!-- /api -->

## Fused message passing

Layers decorated with [`fused_message_passing()`][mlx_graphs.nn.fused_message_passing] aggregate neighbours
with a single sparse-dense matmul (SpMM) from `mlx-cluster` instead of
gather-scatter, so the `[num_edges, features]` message array is never
created. `GCNConv`, `SAGEConv`, `GINConv`, `GATConv`, `GATv2Conv`,
`GraphConv`, `SGConv`, `APPNP`, `ChebConv`, `TAGConv`, `HypergraphConv`
and `SimpleConv` use it out of the box (the attention layers aggregate with one
SpMM per head). Layers whose messages can't be fused (e.g. GINE with edge
features) fall back to gather-scatter automatically.

The default `format="auto"` starts with the COO kernel and switches to the
faster, deterministic CSR kernel once converting the graph pays off: right
away for graphs with a million edges or more, and after a few calls on the
same `edge_index` otherwise (e.g. full-batch training). Conversions are
cached by `edge_index` identity; call [`clear_csr_cache()`][mlx_graphs.nn.clear_csr_cache] after
modifying an `edge_index` in place.

```python
import mlx_graphs.nn as gnn

# Turn it off globally, or force a format for every layer
gnn.set_fused_message_passing(True, format="csr")

# Or only for a block of code (handy for comparing both paths)
with gnn.fused_message_passing_mode(False):
    reference = model(edge_index, x)
```

### GATv2 attention scores

On the fused path, `GATv2Conv` computes its attention scores with one of two
kernels, which give the same results. On the Metal GPU, graphs with **at least
1M edges** use `mlx_cluster.gatv2_scores`, whose backward pass sums each node's
edges on the CSR instead of adding them with atomics: it was 1.4–1.7× faster
per layer on an M1 and 1.06–1.21× on an M3 Pro on such graphs. Smaller graphs
use the in-tree Metal kernel, as do layers with edge features. 1M edges is also
where `format="auto"` converts a graph to CSR on first use, so the CSR that
`gatv2_scores` needs costs no extra sort. It requires an `mlx-cluster` with
`gatv2_scores`; with an older one, every graph uses the in-tree kernel.

```python
# Force a kernel for every GATv2Conv ("auto" is the default)
gnn.set_gatv2_score_kernel("mlx_cluster")  # or "metal"

# Or only for a block of code
with gnn.gatv2_score_kernel_mode("metal"):
    out = model(edge_index, x)
```

`"mlx_cluster"` uses it on graphs of any size. It converts a graph to CSR
on its first call and reuses the conversion while the same `edge_index` array
is passed (with `add_self_loops=True`, the self-looped `edge_index` is cached
per input array too, see [`clear_norm_cache()`][mlx_graphs.nn.clear_norm_cache]),
so only graphs seen once, such as mini-batches, pay a sort of their edges per
call.

**Fused attention (experimental, opt-in).** `set_gatv2_attention_kernel("fused")`
makes `GATv2Conv` compute the scores, their softmax and the weighted sum in a
single kernel, `mlx_cluster.gatv2_attention`: the per-edge scores and weights
are never written to memory and each neighbour's features are read once. Its
backward pass runs in two passes over the CSR and its transpose, without
atomics. It applies on the Metal GPU with fused message passing (CSR or auto
format), without edge features and without active attention dropout; other
calls use the default path. It needs an `mlx-cluster` with `gatv2_attention`.

```python
gnn.set_gatv2_attention_kernel("fused")  # "default" turns it off

with gnn.gatv2_attention_kernel_mode("fused"):
    loss, grads = loss_and_grad(model, edge_index, x)
```

<!-- api mlx_graphs.nn -->
fused_message_passing
set_fused_message_passing
fused_message_passing_mode
is_fused_message_passing_enabled
set_gatv2_score_kernel
gatv2_score_kernel_mode
set_gatv2_attention_kernel
gatv2_attention_kernel_mode
clear_csr_cache
gcn_norm
clear_norm_cache
<!-- /api -->

## Temporal graph networks

The TGN memory model and its building blocks (`mlx_graphs.nn.models.tgn`, as
`torch_geometric.nn.models.tgn`). See `examples/tgn_jodie.py`.

<!-- api mlx_graphs.nn -->
TGNMemory
<!-- /api -->

<!-- api mlx_graphs.nn.models.tgn -->
IdentityMessage
LastAggregator
MeanAggregator
TimeEncoder
GRUCell
LastNeighborLoader
<!-- /api -->

## Heterogeneous models

[`to_hetero()`][mlx_graphs.nn.to_hetero] converts a homogeneous model (e.g. a [`GraphSAGE`][mlx_graphs.nn.GraphSAGE], or
a model written with message passing layers, `Linear` layers and
activations) into a heterogeneous one, with one copy of every message passing
layer per edge type and of every other layer per node type, like PyG's
`to_hetero`. The converted model takes dicts keyed by node and edge types.

```python
from mlx_graphs.nn import GraphSAGE, to_hetero

model = to_hetero(
    GraphSAGE(64, 64, num_layers=2, out_features_dim=4),
    data.metadata(),
    input_dims=data.num_node_features,  # no lazy sizes in MLX
)
out = model(data.edge_index_dict, data.node_features_dict)
```

<!-- api mlx_graphs.nn -->
to_hetero
to_hetero_with_bases
ToHeteroModel
<!-- /api -->
