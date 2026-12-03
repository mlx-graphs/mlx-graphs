Apple M1
--------

*Apple M1, 8 GB, macOS 26.1 · mlx-graphs unknown (0b55a41) · mlx 0.32.4 · PyTorch 2.15.0 · PyG 2.8.1*

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/headline_light.png
   :alt: Time of PyG on MPS and on CPU relative to mlx-graphs for one layer, node classification and graph classification, and the test accuracy of each framework
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/headline_dark.png
   :alt: Time of PyG on MPS and on CPU relative to mlx-graphs for one layer, node classification and graph classification, and the test accuracy of each framework
   :class: only-dark
   :width: 100%

One layer
~~~~~~~~~

One convolution layer, forward + backward, on random graphs with 128 input and output features (4 heads for the attention layers).

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/layers_speedup_light.png
   :alt: Forward and backward time per layer and graph size, relative to mlx-graphs, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/layers_speedup_dark.png
   :alt: Forward and backward time per layer and graph size, relative to mlx-graphs, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-dark
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/layers_memory_light.png
   :alt: Peak memory per layer on the largest graph, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/layers_memory_dark.png
   :alt: Peak memory per layer on the largest graph, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-dark
   :width: 100%

Hypergraph node classification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Full-batch training of 2 HypergraphConv layers (64 hidden units, Adam, lr 0.01) on the HyperGCN co-citation and co-authorship hypergraphs, with one self-loop hyperedge per node.

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_classification_light.png
   :alt: Hypergraph node classification: time per training epoch per dataset and model, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_classification_dark.png
   :alt: Hypergraph node classification: time per training epoch per dataset and model, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-dark
   :width: 100%

**Same training, same results.** The training loss of every framework at every epoch, overlaid, and the test accuracy reached at the last epoch (no validation set).

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_loss_light.png
   :alt: Hypergraph node classification: training loss per epoch for each dataset and model, mlx-graphs, PyG on MPS and PyG on CPU overlaid
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_loss_dark.png
   :alt: Hypergraph node classification: training loss per epoch for each dataset and model, mlx-graphs, PyG on MPS and PyG on CPU overlaid
   :class: only-dark
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_accuracy_light.png
   :alt: Hypergraph node classification: test accuracy per dataset and model, mean and range over seeds, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-light
   :width: 100%

.. image:: /../../benchmarks/pyg_comparison/results/Apple_M1/unknown-0b55a41/figures/hypergraph_accuracy_dark.png
   :alt: Hypergraph node classification: test accuracy per dataset and model, mean and range over seeds, for mlx-graphs, PyG on MPS and PyG on CPU
   :class: only-dark
   :width: 100%
