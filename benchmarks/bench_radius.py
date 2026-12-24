"""radius_graph: dense search (main) vs NumPy and C++ cell lists vs scipy's cKDTree.

Run from the mlx-graphs folder:  python benchmarks/bench_radius.py
"""

import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mlx_graphs.utils.spatial as sp
from mlx_graphs.nn.models import SchNet
from mlx_graphs.utils import radius_graph

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

HAS_CELLS = hasattr(sp, "_radius_cells")
HAS_CPP = getattr(sp, "_cpp_radius_cell_list", None) is not None
rng = np.random.default_rng(0)


def best_ms(f, reps=5):
    mx.eval(f())
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        mx.eval(f())
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def dense(x, r, batch=None):
    """Forces the dense search on the device (the code on main)."""
    if not HAS_CELLS:
        return radius_graph(x, r, batch)
    saved = sp._CELL_MIN_POINTS
    sp._CELL_MIN_POINTS = 1 << 62
    try:
        return radius_graph(x, r, batch)
    finally:
        sp._CELL_MIN_POINTS = saved


def numpy_cells(x, r, batch=None):
    """Forces the NumPy cell list (no mlx-cluster C++ version)."""
    saved = getattr(sp, "_cpp_radius_cell_list", None)
    sp._cpp_radius_cell_list = None
    try:
        return radius_graph(x, r, batch)
    finally:
        sp._cpp_radius_cell_list = saved


def kdtree_ms(pos, r, batch=None):
    if cKDTree is None:
        return float("nan")

    def run():
        pairs = cKDTree(pos).query_pairs(r, output_type="ndarray")
        if batch is not None:
            pairs = pairs[batch[pairs[:, 0]] == batch[pairs[:, 1]]]
        return mx.array(0)

    return best_ms(run)


print("cell list in this checkout:", "yes" if HAS_CELLS else "no (main)")
print("C++ cell list (mlx-cluster):", "yes" if HAS_CPP else "no")
print(
    f"{'input':30s} {'dense':>9s} {'NumPy':>9s} {'default':>9s} {'cKDTree':>9s}"
    "  speedup"
)

# QM9-like batch: 128 molecules of 9 to 29 atoms, cutoff 5 A
sizes = rng.integers(9, 30, 128)
batch_np = np.repeat(np.arange(128), sizes)
pos = np.concatenate([rng.normal(size=(s, 3)) * 1.5 for s in sizes])
pos = (pos + batch_np[:, None] * 100.0).astype(np.float32)
x, batch = mx.array(pos), mx.array(batch_np)
t_dense = best_ms(lambda: dense(x, 5.0, batch))
t_numpy = best_ms(lambda: numpy_cells(x, 5.0, batch))
t_new = best_ms(lambda: radius_graph(x, 5.0, batch))
print(
    f"{'QM9-like batch (%d atoms)' % pos.shape[0]:30s} {t_dense:8.1f}  "
    f"{t_numpy:8.1f}  {t_new:8.1f}  {kdtree_ms(pos, 5.0, batch_np):8.1f}  "
    f"{t_dense / t_new:6.1f}x"
)

# One system at liquid-like density, cutoff giving ~30 neighbors per atom
density = 0.1
r = (30 / (density * 4 / 3 * np.pi)) ** (1 / 3)
for n in (500, 1000, 2000, 8000, 32000):
    box = (n / density) ** (1 / 3)
    pos = rng.uniform(0, box, (n, 3)).astype(np.float32)
    x = mx.array(pos)
    t_new = best_ms(lambda: radius_graph(x, r))
    t_numpy = best_ms(lambda: numpy_cells(x, r))
    t_dense = best_ms(lambda: dense(x, r), reps=1 if n > 8000 else 5)
    label = f"{n} atoms, ~30 neighbors"
    print(
        f"{label:30s} {t_dense:8.1f}  {t_numpy:8.1f}  {t_new:8.1f}  "
        f"{kdtree_ms(pos, r):8.1f}  {t_dense / t_new:6.1f}x"
    )

# Share of radius_graph in one SchNet training step on a big system
print("\nSchNet training step (hidden 64, 3 interactions, cutoff r):")
for n in (8000, 32000):
    box = (n / density) ** (1 / 3)
    pos = mx.array(rng.uniform(0, box, (n, 3)).astype(np.float32))
    z = mx.array(rng.integers(1, 10, n))
    model = SchNet(hidden_channels=64, num_filters=64, num_interactions=3, cutoff=r)
    optimizer = optim.Adam(learning_rate=1e-4)
    target = mx.zeros((1, 1))

    def loss_fn(model):
        return ((model(z, pos) - target) ** 2).mean()

    step = nn.value_and_grad(model, loss_fn)

    def train_step():
        loss, grads = step(model)
        optimizer.update(model, grads)
        return loss, model.parameters()

    t_step = best_ms(train_step, reps=3)
    t_graph = best_ms(lambda: radius_graph(pos, r, max_num_neighbors=32))
    print(
        f"  {n} atoms: step {t_step:8.1f} ms, of which radius_graph "
        f"{t_graph:7.1f} ms ({100 * t_graph / t_step:4.1f}%)"
    )
