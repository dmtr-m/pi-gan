# PI-GAN — Physics-Informed GAN: Clustering module

A deep learning pipeline for identifying nuclear fragments (clusters of nucleons) produced in heavy-ion collision simulations. The name reflects the physics-informed design: Lorentz-covariant preprocessing, QMD potentials, and the Weizsäcker binding-energy formula are embedded directly into the model architecture and training rewards.

---

## Overview

Heavy-ion collisions produce many nucleons (protons and neutrons) that may bind into nuclear fragments — deuterons, alpha particles, heavier isotopes, etc. Identifying these fragments from raw kinematics is a combinatorially hard problem. This repo solves it with a single recursive neural model trained end-to-end using reinforcement learning.

**`FragmentsIdentifier`** receives a set of nucleons and recursively partitions them into stable nuclear fragments. At each recursion node it:

1. Estimates the stability of the current fragment via `StabilityClassifier(A, Z)`.
2. If unstable (or forced), calls `SplitPredictionModel` to binary-partition the nucleons using Slot Attention.
3. Recurses on each child until the depth limit is reached or both children are stable.

Training uses **REINFORCE** with a physics-based reward: the *fragment affinity* `a(fragment) = W(A,Z) − V(fragment)`, where `W` is the Weizsäcker binding energy and `V` is the QMD pairwise potential. A split is rewarded when the combined affinity of the children exceeds that of the parent.

---

## Repository Structure

```
pi-gan-repo/
│
└── src/clustering/                     # Main source package
    ├── physics.py                      # Weizsäcker formula, QMD potentials, Lorentz boost
    ├── module.py                       # FragmentsIdentifier — top-level recursive model
    ├── TrainModel.ipynb                # Train + Inference examples
    │
    ├── split_prediction_model/         # Binary split sub-model
    │   ├── module.py                   # SplitPredictionModel (CM centering + Slot Attention)
    │   ├── dataset.py                  # NucleonDataset — loads raw collision events
    │   └── trainer.py                  # SplitPredictionModuleTrainer, KSplitTrainer (REINFORCE)
    │
    └── stability_classifier/           # Fragment stability sub-model
        ├── module.py                   # StabilityClassifier (MLP on (A, Z))
        ├── dataset.py                  # Dataset for stability training
        └── trainer.py                  # StabilityClassifier trainer
```

---

## Nucleon Feature Layout

Every nucleon is represented as an 8-dimensional vector used throughout the codebase:

| Index | Name | Unit |
|-------|------|------|
| 0–2   | Px, Py, Pz | MeV/c |
| 3     | E          | MeV   |
| 4–6   | X, Y, Z    | fm    |
| 7     | type       | +1 = proton, −1 = neutron |

---

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+. For GPU support follow the [PyTorch](https://pytorch.org/) installation guides for your platform (CUDA or MPS).

> **Note:** `uproot` is required to read ROOT files produced by collision simulations. The raw data must be converted to Parquet format before use.

---

## Quick Start

See `src/clustering/TrainModel.ipynb` for the full training pipeline. The steps below summarise the workflow.

### 1. Load raw collision data

```python
from split_prediction_model.dataset import NucleonDataset, collate_fn
from torch.utils.data import DataLoader

dataset = NucleonDataset(
    file_path="data/xexe_urqmd_5fm.parquet",
    particle_type="SpectatorsLeft",   # "SpectatorsLeft" | "SpectatorsRight" | "Participants" | "All"
    n_events=500,
)
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_fn)
```

### 2. Train Stage 1 — single split (REINFORCE)

```python
import torch
from split_prediction_model.module import SplitPredictionModel
from split_prediction_model.trainer import SplitPredictionModuleTrainer

model = SplitPredictionModel(input_dim=8, hidden_dim=64, n_iters=3)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

trainer = SplitPredictionModuleTrainer(
    model, loader,
    optimizer=optimizer,
    scheduler=scheduler,
    device="cpu",
)
history = trainer.train(n_epochs=5)
```

### 3. Fine-tune Stage 2 — k-level split (REINFORCE)

```python
from split_prediction_model.trainer import KSplitTrainer

k_trainer = KSplitTrainer(
    model, loader,
    optimizer=optimizer,
    scheduler=scheduler,
    k=2,          # 2^k = 4 leaf fragments
    device="cpu",
)
k_history = k_trainer.train(n_epochs=5)
```

### 4. Inference

```python
from module import FragmentsIdentifier

identifier = FragmentsIdentifier(
    max_depth=5,
    input_dim=8,
    hidden_dim=64,
    n_iters=3,
)
# Load trained split model weights
identifier.split_prediction_module.load_state_dict(model.state_dict())

identifier.eval()
# nucleons: (N, 8) tensor for a single event
result = identifier(nucleons)

for i, fragment in enumerate(result.fragments):
    A = fragment.shape[0]
    Z = (fragment[:, 7] == 1).sum().item()
    print(f"Fragment {i}: A={A}, Z={Z}")
```

---

## Key Components

### `FragmentsIdentifier` ([src/clustering/module.py](src/clustering/module.py))
Top-level recursive model. At each node checks stability via `StabilityClassifier`; if unstable, calls `SplitPredictionModel` and recurses on both children. The `force_split=True` flag bypasses the stability check — useful for visualization before the classifier is trained.

Returns `FragmentResult(fragments, log_prob)` where `log_prob` is the accumulated log probability of all stochastic decisions for REINFORCE training.

### `SplitPredictionModel` ([src/clustering/split_prediction_model/module.py](src/clustering/split_prediction_model/module.py))
Predicts a binary partition of nucleons into two sub-fragments. Two steps:

1. **CM-frame centering** (`_center_cluster`): Lorentz-boosts all nucleons to the cluster centre-of-mass frame, then subtracts the spatial centroid. Computed in float64 on CPU to avoid catastrophic cancellation at high β.
2. **Slot Attention**: Two learnable slot prototypes compete for nucleons via iterative attention (default 3 iterations, GRU slot updates). Training samples assignments via `multinomial` to prevent slot collapse; inference uses `argmax`.

### `StabilityClassifier` ([src/clustering/stability_classifier/module.py](src/clustering/stability_classifier/module.py))
Small MLP operating on `(A, Z)` — mass number and proton count — that outputs a stability probability. If `p < 0.5` the fragment is split deterministically; if `p ≥ 0.5` a Bernoulli sample decides.

### `SplitPredictionModuleTrainer` / `KSplitTrainer` ([src/clustering/split_prediction_model/trainer.py](src/clustering/split_prediction_model/trainer.py))
REINFORCE trainers with EMA baselines.

- **Stage 1** (`SplitPredictionModuleTrainer`): single split, reward `Q = a(left) + a(right) − a(parent)`.
- **Stage 2** (`KSplitTrainer`): k-level BFS tree, reward `Q = Σ a(leaf_i) − a(parent)`. Baseline updated once per epoch for a smooth training curve.

---

## Physics Background

### Fragment affinity
```
a(fragment) = W(A, Z) − V(fragment)
```
Higher affinity means the fragment is more tightly bound. The reward for a split is positive when the children are collectively more bound than the parent.

### Weizsäcker formula
Semi-empirical nuclear binding energy (MeV):
```
W = 15.75·A − 17.80·A^(2/3) − 0.711·Z²/A^(1/3) − 23.70·(A/2 − Z)²/A
```

### QMD pairwise potential (`binding_energy`)
Each nucleon pair is first Lorentz-boosted to their two-body CM frame. Four potentials are summed:
- **Skyrme (two-body):** Gaussian in relative distance, α = 0.1152 fm⁻², t₁ = −84.5 MeV·fm³.
- **Yukawa:** `V₀ · exp(−|r_ij|/γ_Y) / |r_ij|`, V₀ = −85.1 MeV·fm, γ_Y = 1.0 fm.
- **Coulomb:** `e²/|r_ij|` for proton-proton pairs only.
- **Pauli:** Phase-space Gaussian for same-isospin pairs, V₀ = 98.95 MeV.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
