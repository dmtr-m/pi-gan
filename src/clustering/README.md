# Hierarchical Clustering

Binary hierarchical partitioning of a nucleon cloud into nuclear fragments using Slot Attention trained with REINFORCE.

---

## Data

Source: UrQMD simulation parquet file (`xexe_urqmd_5fm.parquet`). Only protons (PDG 2212) and neutrons (PDG 2112) are kept. Training uses the `SpectatorsLeft` subset — nucleons with `fStatus == 0` and `fPz < 0`.

Each nucleon has 8 features: `[Px, Py, Pz, E, X, Y, Z, type]`. The PDG code is normalized to `(PDG − 2112) / 50 − 1`, mapping neutron → −1 and proton → +1. Nucleons are randomly shuffled within each event before batching.

Events have variable nucleon counts (7–60 in the 500-event sample). The `collate_fn` pads shorter events with zeros to the longest event in the batch and provides a boolean mask (`True` = real nucleon).

---

## SplitPredictionModel

`SplitPredictionModel` wraps two operations applied in sequence.

### 1. CM-frame centering (`_center_cluster`)

Run under `torch.no_grad`. Lorentz-boosts all nucleons to the center-of-mass frame of the full cluster, then subtracts the spatial centroid of real nucleons from positions. The type column (index 7) is unchanged. Padding tokens are excluded from the CM velocity and centroid computations via the mask.

γ = 1/√(1−β²) is computed in float64 on CPU to avoid catastrophic cancellation when β ≈ 1, then cast back to float32.

### 2. Slot Attention

Two learnable slot prototypes (`slots_mu`, `slots_log_sigma`), both shape `(2, D)`.

**Initialization:**
- Training: `slots = slots_mu + exp(slots_log_sigma) * noise`, where noise is `(B, 2, D)` standard normal. This adds stochasticity to encourage exploration.
- Eval: `slots = slots_mu` expanded to `(B, 2, D)`.

**Refinement loop** (default 3 iterations):
1. Project slots to queries `q` via LayerNorm + linear.
2. Compute `(B, 2, N)` attention logits via `einsum('bsd,bnd->bsn', q, k)`, scaled by `D^−0.5`.
3. Apply softmax **over the slot dimension** (dim=1) — slots compete for each nucleon.
4. Normalize attention weights over nucleons: `attn / (attn.sum(dim=2) + 1e-8)`.
5. Compute weighted-mean updates: `einsum('bsn,bnd->bsd', attn_norm, v)`.
6. Update slots with GRU (reshape to `(B*2, D)`, apply GRUCell, reshape back).
7. Add MLP residual: `slots += MLP(LayerNorm(slots))`.

**Assignment:**
- Training: sample each nucleon's assignment from its per-slot attention distribution via `multinomial` (prevents slot collapse from argmax).
- Eval: `argmax` over slot dim.

**Log-probabilities:** `log(attn.gather(slot_dim, assignments) + 1e-8)`, shape `(B, N)`.

Returns `assignments (B, N)` ∈ {0, 1} and `log_probs (B, N)`.

---

## FragmentsIdentifier

`FragmentsIdentifier` is the full inference model. It recursively applies `SplitPredictionModel` until each fragment is stable or the depth limit is reached.

At each node (fragment):
1. Compute stability probability `p = sigmoid(StabilityClassifier(A, Z))`.
2. If `p < 0.5`: always split (deterministic).
3. If `p ≥ 0.5`: sample `r ~ Bernoulli(p)`. If `r = 0`: split; if `r = 1`: return fragment as leaf.
4. Call `SplitPredictionModel` on the fragment (adds batch dim for the model, squeezes result back).
5. Recurse on each child fragment.

**`force_split=True`** bypasses the `StabilityClassifier` and always splits until `max_depth`. Useful for visualization when the classifier has not yet been trained.

Returns `FragmentResult(fragments: List[Tensor], log_prob: scalar)` — the list of leaf fragment tensors and the accumulated log probability of all stochastic decisions (for REINFORCE).

---

## Reward

Reward functions are in `split_prediction_model/trainer.py`.

### Weizsäcker formula — `weizsacker_formula(A, Z)`

Semi-empirical binding energy (MeV):

```
W = 15.75·A − 17.80·A^(2/3) − 0.711·Z²/A^(1/3) − 23.70·(A/2 − Z)²/A
```

The pairing term (a₅) is not implemented.

### QMD pairwise potential — `binding_energy(nucleons, mask)`

Computes the mean pairwise interaction energy over all real-nucleon pairs in the cluster (divided by N²).

Each nucleon pair (i, j) is first Lorentz-boosted to their two-body CM frame. Four potentials are then summed:

- **Skyrme (two-body):** `t₁ · (α/π)^1.5 · exp(−α · |r_i − r_j|²)`, with α = 0.1152 fm⁻², t₁ = −84.5 MeV·fm³.
- **Yukawa:** `V₀ · exp(−|r_ij| / γ_Y) / |r_ij|`, with V₀ = −85.1 MeV·fm, γ_Y = 1.0 fm.
- **Coulomb:** `e² / |r_ij|` for proton-proton pairs only (e² = 1.4399644 MeV·fm).
- **Pauli:** `V_Pauli · (ℏc / q₀p₀)³ · exp(−|Δr|²/2q₀² − |Δp|²/2p₀²)` for same-isospin pairs, with V₀ = 98.95 MeV, q₀ = 2.16 fm, p₀ = 120 MeV/c.

### Fragment affinity — `fragments_affinity(x, mask)`

```
a(fragment) = W(A, Z) − V(fragment)
```

Higher affinity means the fragment is more tightly bound. A and Z are counted using the fragment's mask (padding and nucleons outside the fragment excluded).

---

## Training

### Stage 1 — Single split (`SplitPredictionModuleTrainer`)

Algorithm: REINFORCE with an EMA baseline.

**Reward:**

```
Q = a(left) + a(right) − a(parent)
```

Positive Q means the split produced two fragments with higher combined affinity than the parent cloud. Batch items where either fragment is empty are excluded from the loss (degenerate splits).

**Loss:**

```
L = − Σ_{b,n} advantage_b · log_prob_{b,n} · mask_{b,n}
```

where `advantage = reward − baseline`. The mask excludes padding tokens. Advantage is broadcast over the nucleon dimension as `(B, 1)`.

**Baseline:** EMA of observed batch rewards, momentum 0.99 (configurable). Updated only from valid (non-degenerate) batch items.

**Optimizer:** AdamW with a constant learning rate scheduler.

**Notebook configuration:** 500 XeXe UrQMD events, batch size 16, hidden dim 64, 3 slot-attention iterations, 5 epochs.

---

### Stage 2 — K-level split (`KSplitTrainer`)

Fine-tunes the Stage 1 model using a depth-k binary tree REINFORCE objective. The same model weights are used at every level (weight sharing / curriculum learning). Default k = 2 (4 leaf nodes); generalizes to any k.

#### K-level forward pass — `k_level_forward(model, x, mask, k)`

BFS through k depth levels. At each node:

1. Zero out nucleons not belonging to the current node: `x_node = x * node_mask.unsqueeze(-1)`.  
   This ensures CM centering and slot attention operate on the correct sub-group only. Zeroed tokens have zero key and value vectors, so they do not contribute to slot updates; their per-nucleon log-probs are irrelevant since they are multiplied out by `node_mask.float()` in step 3.
2. Call `model(x_node, node_mask)` → `assignments`, `log_probs`.
3. Accumulate path log-probs additively:
   ```
   path_log_probs = path_log_probs + log_probs * node_mask.float()
   ```
   Additive accumulation (not in-place indexed assignment) is required to keep `path_log_probs` in the autograd graph so gradients flow back to the model parameters.
4. Split the node into two child masks and continue to the next depth level.

Returns `leaf_masks` (dict of 2^k masks keyed by path tuples such as `(0, 1, 0)`), `path_log_probs (B, N)`, and `valid (B,)`.

**Valid criterion:** at least 2 non-empty leaves per batch item (equivalent to a non-degenerate root split). Requiring all 2^k leaves to be non-empty is too strict for large k — uneven splits at deeper levels routinely produce empty leaves in small events.

#### K-level reward — `compute_k_level_reward(x, mask, leaf_masks)`

```
Q = Σ a(non-empty leaf_i) − a(parent)
```

Empty leaves (A = 0) are skipped; `weizsacker_formula` is undefined for A = 0.

#### Loss and baseline

Same REINFORCE loss as Stage 1, with `path_log_probs` replacing the single-level `log_probs`:

```
L = − Σ_{b,n} advantage_b · path_log_prob_{b,n} · mask_{b,n}
```

**Baseline:** EMA updated once per epoch (not per batch). Using the epoch-mean reward for the EMA update ensures the plotted baseline curve is as smooth as the epoch-average reward curve.

---

## Visualization

`TrainModel.ipynb` includes a visualization section after Stage 2 training. `FragmentsIdentifier(force_split=True, max_depth=2)` is used to split 200 events each from SpectatorsLeft and SpectatorsRight into up to 4 fragments per event.

Plots produced:
- **Pseudorapidity histograms:** individual nucleons (pre-split) vs identified fragments.
- **A vs Z** and **N vs Z** 2D histograms (log-norm colour scale).
