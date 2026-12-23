Changelog
=========

..
   Optional hand-written notes. The release notes of every version are the
   text of its GitHub release, shown on the Changelog page of the docs by
   docs/scripts/gen.py. Add a section titled with a version number
   (e.g. "0.6.0: Large graphs") for highlights or migration notes of that
   version: the page shows it above the release notes. Items under
   "Unreleased" are shown under the release that ships the commit that
   wrote them.

Unreleased
----------

Temporal sampling
~~~~~~~~~~~~~~~~~

- The temporal (and ``disjoint=True``) neighbor sampler of ``NeighborLoader``
  and ``LinkNeighborLoader`` no longer sorts its table of sampled nodes after
  the last hop, where it is never used, and merges the new nodes of the
  other hops into it instead of sorting the whole table again. Sampling was
  1.1x faster with 2 hops and 1.2x with 3 (5M edges, batches of 512).
  Batches are unchanged.
- With an ``mlx_cluster`` that has ``temporal_neighbor_sample`` (0.1.6), the
  same sampler runs in C++ instead: 2.3-3.1x faster than the NumPy one
  (5M edges, batches of 512, 2 or 3 hops), and without holding the GIL, so
  a training loop can run while the next batch is sampled. With all
  neighbors or ``temporal_strategy="last"`` the batches are the same as
  before; random (``"uniform"``) samples follow the same distribution but
  are drawn differently. ``np.random.seed`` still makes them reproducible.
  The NumPy sampler is used with older ``mlx_cluster`` versions.
- ``NeighborLoader`` and ``LinkNeighborLoader`` take ``prefetch=N``: a
  background thread builds the next ``N`` mini-batches while the training
  loop runs, so sampling on the CPU overlaps with training on the GPU. Off
  by default. On an M1 (temporal sampling, 5M edges, 3 hops, GraphSAGE),
  overlapping sampling with training made an epoch 1.14x faster with the
  C++ sampler and 1.31x with the NumPy one. The batches are the same as
  without prefetching, and
  every batch built ahead is held in memory. Homogeneous graphs only.

Community detection
~~~~~~~~~~~~~~~~~~~

- **Louvain**: ``mlx_graphs.algorithms.community.louvain`` finds communities
  by modularity maximization, with all levels on the GPU. Local moving runs
  as custom Metal kernels (one SIMD group per node, one threadgroup with an
  on-chip hash table per high-degree node) with a plain-MLX fallback on other
  devices; sums over groups run on sorted ranges instead of contended
  atomics. Communities in disconnected pieces are split at the end. On
  ogbn-arxiv it matches or beats igraph's Louvain in modularity, about 2×
  faster (``benchmarks/community``).
- ``mlx_graphs.algorithms.community.modularity`` scores any partition (same
  value as ``igraph.Graph.modularity``).

Hypergraph datasets
~~~~~~~~~~~~~~~~~~~

- **Datasets**: ``HyperGCNDataset``, the co-citation (Cora, CiteSeer,
  PubMed) and co-authorship (Cora, DBLP) hypergraphs of HyperGCN with their
  10 train/test splits, the standard node classification benchmarks of
  hypergraph neural networks; ``CornellTemporalHyperGraphDataset``, the
  temporal higher-order networks of PyG's dataset of that name, with one
  ``HyperGraphData`` per split (timestamps in ``edge_timestamp``) instead of
  PyG's one graph per simplex; and ``FakeHyperGraphDataset``, random
  hypergraphs for tests. All return ``HyperGraphData``.
- HyperGCN only publishes pickles: they are read by
  ``datasets.utils.safe_pickle.restricted_pickle_load``, which only builds
  containers, NumPy arrays and SciPy CSR matrices (without needing SciPy)
  and refuses anything else.
- ``examples/compute_dataset_stats.py`` counts the hyperedges of a hypergraph
  as its edges, with ``memberships / nodes`` as its average degree.
- **Benchmarks**: ``benchmarks/pyg_comparison`` compares ``HypergraphConv``
  with PyG's (the ``hypergraph`` layer of the ``layer`` task, on random
  hypergraphs) and trains it on the HyperGCN datasets (the new ``hypergraph``
  task: time per epoch, loss curves, test accuracy at the last epoch).
  Versions without ``HypergraphConv`` / ``HyperGCNDataset`` record those runs
  as unsupported. ``plot.py`` fits long row labels and draws runs with a
  single graph size (``--quick``), which it could not before.

HypergraphConv: one CSR conversion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``HypergraphConv`` converts its hypergraph to CSR **once**, for both of
  its passes, forward and backward. The hyperedges -> nodes pass used to give
  fused message passing a reversed copy of ``hyperedge_index``, a new array
  at every call, so it never used a cached CSR: below 1M memberships it
  always ran the atomic COO kernel, and from 1M memberships it converted the
  hypergraph again (a sort and a read-back to the host) at every call, keeping
  every conversion in the CSR cache. It now reads the transpose that the
  conversion of ``hyperedge_index`` already builds. Both passes are also an
  unweighted SpMM followed by a scaling of the rows (``1/B_e``, ``1/D_i``)
  instead of a weight per membership. Outputs are unchanged.
- ``MessagePassing.propagate_reversed(edge_index, ...)``: ``propagate`` on the
  reversed graph (messages from ``edge_index[1]`` to ``edge_index[0]``),
  which, with fused message passing, reuses the CSR of ``edge_index`` (its
  transpose) instead of converting a reversed copy.

Large graphs
~~~~~~~~~~~~

- **Datasets**: ``Reddit``, ``Reddit2``, ``Flickr``, ``Yelp``,
  ``AmazonProducts`` and ``PPI``, with PyG's files, edges, labels and splits
  (checked equal to PyG's, ``benchmarks/quality/dataset_parity.py``). Single
  large graphs are stored as safetensors after processing. ``PPI`` is read
  from the GraphSAGE release, as DGL's server is down.
- **Temporal sampling**: ``NeighborLoader`` and ``LinkNeighborLoader`` take
  PyG's ``time_attr``, ``input_time`` / ``edge_label_time`` and
  ``temporal_strategy`` (``"uniform"`` / ``"last"``): only neighbors not later
  than their seed are sampled, with node- or edge-level timestamps, each seed
  getting its own subgraph (``disjoint=True``, also available without time).
  Implemented as a vectorized numpy sampler; ``"last"`` gives the same
  mini-batches as PyG with pyg-lib.
- **Feature and graph stores**: ``FeatureStore`` / ``GraphStore`` (PyG's
  remote backend API) with in-memory and on-disk (``MemmapFeatureStore``,
  ``MemmapGraphStore``) implementations. ``NeighborLoader((feature_store,
  graph_store), ...)`` gathers only the rows of the sampled nodes, so node
  features larger than the memory can be used for training.

Performance
~~~~~~~~~~~

- ``GATv2Conv`` computes its attention scores with ``mlx_cluster.gatv2_scores``
  on the Metal GPU for graphs with at least 1M edges (needs an mlx-cluster
  with ``gatv2_scores``), and with the in-tree Metal kernel otherwise. The
  mlx-cluster kernel's backward pass sums each node's edges on the CSR
  instead of using atomics: 1.4-1.7x faster per layer on an M1 and
  1.06-1.21x on an M3 Pro on such graphs, with the same results.
  ``set_gatv2_score_kernel`` / ``gatv2_score_kernel_mode`` force either
  kernel. ``benchmarks/kernels/gatv2_scores.py`` compares the kernels, on
  real graphs too (``--datasets``).
- ``GATConv`` and ``GATv2Conv`` with ``add_self_loops=True`` (the default)
  reuse the self-looped edge index of a graph instead of building a new one
  on every call, so fused message passing converts the graph to CSR once
  instead of never (under 1M edges) or on every call (1M+ edges). Outputs
  are unchanged; ``clear_norm_cache`` drops the cached graphs (#234).

Features
~~~~~~~~

- Temporal Graph Benchmark (TGB) datasets: ``TGBLinkPropPredDataset``
  (``tgbl-wiki``, ``tgbl-review``, ``tgbl-coin``, ``tgbl-comment``,
  ``tgbl-flight``) with TGB's chronological splits and precomputed
  one-vs-many negative samples (``TGBNegativeEdgeSampler``), and
  ``TGBNodePropPredDataset`` (``tgbn-trade``, ``tgbn-genre``,
  ``tgbn-reddit``, ``tgbn-token``) with its label stream. ``TGBEvaluator``
  computes MRR / Hits@k and NDCG@10 as py-tgb. The events, splits, negative
  samples and labels of ``tgbl-wiki``, ``tgbl-review``, ``tgbn-trade`` and
  ``tgbn-genre`` were checked to be identical to py-tgb's. New examples
  ``tgn_tgbl.py`` and ``tgn_tgbn.py`` train TGN with the TGB protocol
  (compared with py-tgb's PyG examples in ``benchmarks/tgn_comparison``).

New API
~~~~~~~

- Hierarchical and dense pooling, checked against PyG (outputs, auxiliary
  losses and gradients) and by training on PROTEINS in both frameworks
  (``benchmarks/quality/pooling_quality.py``):

  - dense pooling ``dense_diff_pool``, ``dense_mincut_pool`` and
    ``DMoNPooling``, with the dense layers ``DenseGCNConv``,
    ``DenseSAGEConv``, ``DenseGINConv`` and ``DenseGraphConv``;
  - sparse hierarchical pooling ``EdgePooling`` (with ``unpool``),
    ``ASAPooling``, ``MemPooling`` and ``PANPooling`` (with ``PANConv``),
    and the ``GraphUNet`` model;
  - ``GCNConv(improved=True)`` (self-loops of weight 2).

Point clouds and meshes
~~~~~~~~~~~~~~~~~~~~~~~

- Layers ``PointNetConv`` (alias ``PointConv``), ``PointTransformerConv``,
  ``PPFConv``, ``XConv``, ``SplineConv`` (B-spline basis in MLX, any degree up
  to 3), ``GMMConv`` and ``FeaStConv``, checked against PyG with copied weights
  (outputs and gradients).
- Sampling and clustering: ``fps`` (farthest point sampling, one Metal
  threadgroup per point cloud; the same points as PyG with
  ``random_start=False``), ``voxel_grid``, ``nearest``, ``graclus`` (parallel
  matching), ``consecutive_cluster``, and the cluster poolings ``avg_pool``,
  ``max_pool``, ``avg_pool_x`` and ``max_pool_x``.
- Transforms ``SamplePoints``, ``FixedPoints``, ``NormalizeScale``, ``Center``,
  ``LinearTransformation``, ``RandomJitter``, ``RandomRotate``,
  ``RandomScale``, ``FaceToEdge``, ``Cartesian``, ``Distance``, ``Polar`` and
  ``PointPairFeatures``.
- Datasets ``ModelNet`` (ModelNet10 and ModelNet40) and ``ShapeNet`` (part
  segmentation, downloaded from a Hugging Face mirror since the original URL is
  offline).
- ``GraphData`` gets its number of nodes from ``pos`` when it has no node
  features, and offsets mesh triangles ``face`` in batches, as PyG does.
- ``benchmarks/quality/pointcloud_quality.py`` trains PointNet++ and DGCNN on
  ModelNet10 with mlx-graphs and PyG.

Added
~~~~~

- Molecular and 3D models, checked against PyG with copied weights (outputs and
  gradients) and by training both on QM9 and ESOL
  (``benchmarks/quality/molecular_quality.py``): ``SchNet``, ``DimeNet``,
  ``DimeNetPlusPlus`` and ``AttentiveFP``.
- Molecular datasets matching PyG's: ``QM9``, ``ZINC`` (subset and full) and
  ``MoleculeNet`` (ESOL, FreeSolv, Lipophilicity, BACE, BBBP, HIV, Tox21, ...).
- ``from_smiles``, ``to_smiles``, ``from_rdmol`` and ``to_rdmol`` with PyG's
  ``x_map`` / ``e_map`` featurization (``rdkit`` is an optional dependency).

0.5.2
-----

Documentation
~~~~~~~~~~~~~

- The G-reasoner and QM9 notebooks are now listed with the other tutorials.
  The Examples page only lists the scripts of the ``examples/`` folder.

0.2.3
-----

Documentation
~~~~~~~~~~~~~

- A Graph RAG tutorial that runs the released G-reasoner checkpoint with a
  custom Metal kernel and uses it as the retriever of a local LLM.

0.2.2
-----

Documentation
~~~~~~~~~~~~~

- A cybersecurity tutorial with four cases: host intrusion detection on DARPA
  TC E3 CADETS provenance graphs (Orthrus, Velox), anti-money laundering on
  Elliptic, network intrusion detection on NF-UNSW-NB15-v3 (E-GraphSAGE) and
  malware classification on MalNet-Tiny (GIN, GraphGPS).

0.2.0: PyG parity
------------------

This release brings mlx-graphs close to PyTorch Geometric in features and API:
about 235 new public classes and functions, samplers and loaders for mini-batch
training, heterogeneous and temporal graphs, graph transformers, and 18 new
datasets. Every addition was checked against PyG: layers with copied weights
(outputs and gradients), samplers statistically, and models by training them in
both frameworks on the same data (``benchmarks/quality/``).

Highlights
~~~~~~~~~~

- **Samplers and loaders**: ``LinkNeighborLoader``, ``HGTLoader``, ``ClusterData`` /
  ``ClusterLoader``, the GraphSAINT samplers, ``ShaDowKHopSampler``,
  ``RandomNodeLoader``, ``ImbalancedSampler``, ``DynamicBatchSampler``,
  ``DataListLoader``, ``DenseDataLoader``; ``Dataloader`` gains ``drop_last``,
  ``follow_batch``, ``sampler``, ``batch_sampler``, ``transform`` and ``collate_fn``.
- **Heterogeneous graphs**: ``to_hetero`` and ``to_hetero_with_bases`` turn a
  homogeneous model into a heterogeneous one, as in PyG (without ``torch.fx``:
  see the docstring for the supported model patterns); ``HANConv``, ``HGTConv``,
  ``RGATConv``, ``FastRGCNConv``; the ``OGBMAG`` dataset.
- **Temporal graphs**: ``TemporalData``, ``TemporalDataLoader``, ``TGNMemory`` and
  its building blocks, ``LastNeighborLoader``, ``JODIEDataset``, and the new
  ``mlx_graphs.metrics`` package (link prediction ranking metrics, AUC, AP).
- **Graph transformers**: ``GPSConv``, ``SGFormer``, ``Polynormer``,
  ``MultiheadAttention``, ``PerformerAttention``, positional encodings
  (``LapPEEncoder``, ``RWSEEncoder``, ``PositionalEncoding``, ``TemporalEncoding``),
  ``LRGBDataset`` and ``GNNBenchmarkDataset``.
- **Aggregations**: the ``mlx_graphs.nn.aggr`` module (sum, mean, max, min, mul,
  var, std, median, quantile, softmax, power mean, LSTM, GRU, set transformer,
  graph multiset transformer, sort, MLP, LCM, deep sets, equilibrium, degree
  scaler, ...). ``MessagePassing(aggr=...)`` accepts a name, a list of
  aggregations (concatenated or combined with ``aggr_kwargs={"mode": ...}``) or an
  ``Aggregation`` module.
- **PyG names**: ``GraphData`` has the ``x``, ``edge_attr`` and ``y`` aliases,
  ``GraphDataBatch`` has ``batch`` and ``ptr``, and the norm layers are also exported
  under their PyG names (``GraphNorm``, ``PairNorm``, ...).
- **Documentation**:

  - new tutorials, each compared with PyG on accuracy and runtime: mini-batch
    training on large graphs, link prediction, temporal graph networks,
    heterogeneous graphs with ``to_hetero``, and graph transformers with GPS;
    node2vec is now a single tutorial;
  - new pages: "Creating message passing layers" (user guide) and
    "Validation against PyG"; an updated "Coming from PyTorch Geometric";
    an overview figure at the top of every tutorial.

New API
~~~~~~~

- ``mlx_graphs.nn``:

  - Message passing layers:

    - ``AGNNConv``, ``ARMAConv``, ``CGConv``, ``ClusterGCNConv``, ``DirGNNConv``,
      ``DynamicEdgeConv``, ``ECConv``, ``FAConv``, ``FastRGCNConv``, ``FiLMConv``;
    - ``GCN2Conv``, ``GENConv``, ``GINEConv``, ``GPSConv``, ``GatedGraphConv``,
      ``GeneralConv``, ``HANConv``, ``HGTConv``, ``LEConv``, ``LGConv``, ``MFConv``;
    - ``MixHopConv``, ``NNConv``, ``PNAConv``, ``RGATConv``, ``ResGatedGraphConv``,
      ``SSGConv``.

  - Models:

    - ``PNA``, ``EdgeCNN``, ``DeepGCNLayer``, ``LINKX``, ``LightGCN``, ``LabelPropagation``,
      ``CorrectAndSmooth``, ``MaskLabel``, ``RECT_L``;
    - graph autoencoders: ``GAE``, ``VGAE``, ``ARGA``, ``ARGVA``, ``InnerProductDecoder``;
    - ``DeepGraphInfomax``;
    - knowledge graph embeddings: ``KGEModel``, ``TransE``, ``DistMult``, ``ComplEx``,
      ``RotatE``, ``KGTripletLoader``;
    - ``SGFormer``, ``Polynormer``, ``TGNMemory``.

  - Norms: ``BatchNorm``, ``InstanceNorm``, ``LayerNorm``, ``GraphNorm``, ``PairNorm``,
    ``DiffGroupNorm``, ``MessageNorm``, ``MeanSubtractionNorm``, ``GraphSizeNorm``,
    ``HeteroBatchNorm``, ``HeteroLayerNorm``.
  - Pooling and graph construction: ``TopKPooling``, ``SAGPooling``,
    ``global_sort_pool``, ``knn``, ``knn_graph``, ``radius``, ``radius_graph``.

- ``mlx_graphs.transforms``: ``AddLaplacianEigenvectorPE``, ``AddRemainingSelfLoops``,
  ``FeaturePropagation``, ``IndexToMask``, ``KNNGraph``, ``LineGraph``,
  ``LocalDegreeProfile``, ``MaskToIndex``, ``NormalizeFeatures``, ``RadiusGraph``,
  ``RemoveDuplicatedEdges``, ``RemoveTrainingClasses``, ``SIGN``,
  ``SVDFeatureReduction``, ``TargetIndegree``, ``ToDense``, ``TwoHop``, ``VirtualNode``.
- ``mlx_graphs.utils``:

  - graph generators;
  - subgraph, mask and self-loop helpers;
  - negative sampling for batches;
  - ``get_ppr``;
  - ``assortativity``, ``normalized_cut``;
  - scipy conversions;
  - the ``scatter`` reductions ``var``, ``std``, ``mul``, ``median`` and ``quantile``.

- ``mlx_graphs.datasets``:

  - citation and web graphs: ``CitationFull``, ``CoraFull``, ``WikiCS``, ``WebKB``,
    ``WikipediaNetwork``, ``Actor``, ``HeterophilousGraphDataset``;
  - knowledge graphs: ``FB15k_237``, ``WordNet18``, ``WordNet18RR``;
  - synthetic graphs: ``FakeDataset``, ``FakeHeteroDataset``;
  - ``JODIEDataset``, ``LRGBDataset``, ``GNNBenchmarkDataset``, ``OGBMAG``;
  - a torch-free reader for ``.pt`` files (``load_torch_file``), which uses a
    restricted unpickler.

- ``Dataset``, ``GraphData`` and ``HeteroGraphData`` gain PyG conveniences, among
  them ``num_classes`` (inferred as in PyG), ``shuffle``, ``to_homogeneous`` and
  the feature counts.

Changes that can affect existing code
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Self-loops now default to PyG's behaviour.**

  - ``GCNConv`` defaults to ``add_self_loops=True`` (it was ``False``).
  - ``GATConv`` and ``GATv2Conv`` gain ``add_self_loops=True`` and
    ``fill_value="mean"``.
  - To keep the previous results, pass ``add_self_loops=False``.

- **``GIN``**: the ``act`` and ``norm`` arguments now also apply to the MLP inside
  every ``GINConv``, as in PyG. Before, that MLP always used ReLU and no
  normalization.

  - Models with the defaults (``act="relu"``, ``norm=None``) are unchanged.
  - With ``norm="batch"`` or ``"layer"``, the MLPs gain norm layers, so weights
    saved before this change will not load as-is.

- **``GAT``**: ``dropout`` now also applies to the attention coefficients of
  every ``GATConv`` / ``GATv2Conv``, as in PyG's ``GAT``. Before, it only
  applied between layers. Models with ``dropout=0`` are unchanged.
- **``LayerNormalization``**:

  - ``mode="graph"`` (the default) was broken and now matches PyG's ``LayerNorm``.
  - ``mode="node"`` now uses the layer's own ``weight`` and ``bias``. Its unused
    ``layernorm.*`` parameters are gone, so older checkpoints do not load
    strictly.

- **Index dtypes are int32 throughout.** This covers:

  - the ``n_id``, ``e_id`` and ``edge_index`` returned by ``NeighborLoader``;
  - ``GraphDataBatch.batch_indices``, ``batch`` and ``ptr``;
  - the ``follow_batch`` vectors.

  Indexing with them works as before. int64 is used only for graphs with more
  than 2^31 - 1 nodes or edges.

- **``GraphDataBatch`` indexes like a Python list of graphs.**

  - Slices are clipped instead of raising: ``batch[:101]`` on a smaller batch, or
    ``batch[3:2]``, which gives ``[]``.
  - Negative steps work.
  - ``batch[num_graphs]`` raises ``IndexError``.
  - Index arrays, lists and boolean masks are accepted.

- **``MessagePassing(aggr="softmax")``** is now the softmax aggregation
  (``SoftmaxAggregation``), as in PyG and as ``aggr=["softmax", ...]`` already was.
  Plain string aggregations given with ``aggr_kwargs`` now use them instead of
  ignoring them.

- **Max and min aggregations split the gradient equally among tied values**, as
  PyG does (e.g. with duplicate edges). Before, every tied value got the full
  gradient. The backward pass of the fused max/min kernels is slower as a
  result; forward passes are unchanged.

- **Initialization**: ``HeteroDictLinear`` now initializes like
  ``torch.nn.Linear``, as in PyG, instead of Glorot.

Fixes to previously released code
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``SAGEConv`` with a max, min, std or list aggregation and more input than
  output features projected before aggregating (``max(Wx)`` instead of
  ``W max(x)``).
- ``SAGEConv`` gains PyG's ``root_weight``. Without it, ``DirGNNConv(SAGEConv)``
  kept a root projection in both directions and trained 2-3 points below PyG.
- ``TUDataset`` dropped edge labels.
- ``IMDB`` keyed its labels by ``"movies"`` instead of the ``"movie"`` node type.
- ``NeighborLoader`` with out-of-range seed nodes read past the sampler's
  buffers. It now raises ``IndexError``.
- Batching graphs whose first graph has no nodes broke the edge offsets.
- Unbatching turned int32 ``edge_index`` into int64.
- QM7b downloads failed: the old http URL returns 400. It now uses PyG's
  https URL.
- Tar extraction is now protected against path traversal and symlink escapes.

Tips when porting PyG code
~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``mlx.optimizers.Adam`` has no bias correction by default, unlike
  ``torch.optim.Adam``. Use ``Adam(learning_rate=..., bias_correction=True)`` to
  train the same way.
- Batches of graphs of varying sizes create arrays of many different shapes.
  To bound memory, cap MLX's buffer cache with ``mx.set_cache_limit(...)``.

Known limitations
~~~~~~~~~~~~~~~~~

- ``to_hetero``:

  - It does not detect operations that mix rows across node types inside the
    model's ``__call__`` (e.g. ``x.mean(0)``, sorting). PyG traces these per node
    type.
  - Copies without a ``reset_parameters()`` method are re-initialized by
    shuffling their weights.

- GPS, SGFormer, Polynormer and the LSTM, GRU, set transformer and sort
  aggregations read the batch layout on the host. They work with
  ``nn.value_and_grad`` but not with ``mx.compile``, unless the precomputed
  ``layout=`` argument is given (GPS, SGFormer, Polynormer).
- ``TGNMemory``'s memory is not saved by ``save_weights``. Use ``memory_state()`` and
  ``load_memory_state()``.
- MLX 0.32.4 crashes when a compiled activation is applied to an empty matmul
  result. ``CGConv``, ``NNConv`` and ``EdgeConv`` are guarded against it. Most layers
  still fail on graphs with zero nodes.
