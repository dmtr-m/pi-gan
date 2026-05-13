import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from typing import Dict, List, Tuple
from torch.utils.data import DataLoader

from physics import weizsacker_formula, binding_energy
from module import SplitPredictionModel

# ─── K-level forward pass ─────────────────────────────────────────────────────

def k_level_forward(
    model: SplitPredictionModel,
    x: torch.Tensor,
    mask: torch.Tensor,
    k: int,
) -> Dict:
    """Run k levels of binary splitting on a padded nucleon batch.

    Args:
        model: SplitPredictionModel instance (used at every level, weights shared).
        x:     (B, N, D) nucleon features, padded.
        mask:  (B, N)    True for real nucleons.
        k:     number of split levels; produces up to 2^k leaf nodes.

    Returns dict with:
        leaf_masks     — {path_tuple: (B,N) bool} for each of the 2^k leaves.
                         path_tuple is a sequence of 0/1 assignments, e.g. (0,1,0).
        path_log_probs — (B,N) accumulated log P(actual leaf | nucleon path).
        valid          — (B,) bool; True if at least 2 leaves are non-empty,
                         i.e. the root split was non-degenerate for that event.
    """
    B, N, _ = x.shape

    # Additive accumulation (not in-place indexed assignment) is required to
    # keep path_log_probs in the autograd graph so gradients flow back to the
    # model parameters.
    path_log_probs = torch.zeros(B, N, device=x.device, dtype=x.dtype)

    # BFS: map path-tuple -> (B,N) mask of nucleons at that node
    current_level: Dict[Tuple, torch.Tensor] = {(): mask}

    for _ in range(k):
        next_level: Dict[Tuple, torch.Tensor] = {}
        for path, node_mask in current_level.items():
            if not node_mask.any():
                # Entire batch has no nucleons at this node; propagate empty masks.
                next_level[path + (0,)] = node_mask
                next_level[path + (1,)] = node_mask
                continue

            # Zero out nucleons outside this node so CM centering and slot
            # attention operate only on the current sub-group.
            x_node = x * node_mask.unsqueeze(-1)

            assignments, log_probs = model(x_node, node_mask)  # (B,N), (B,N)

            mask_0 = (assignments == 0) & node_mask
            mask_1 = (assignments == 1) & node_mask

            # Additive update: for positions outside node_mask the float mask
            # is 0, so they receive +0 and the gradient stays clean.
            path_log_probs = path_log_probs + log_probs * node_mask.float()

            next_level[path + (0,)] = mask_0
            next_level[path + (1,)] = mask_1

        current_level = next_level

    leaf_masks = current_level  # up to 2^k entries

    # Require at least 2 non-empty leaves per batch item (root split valid).
    # Requiring ALL 2^k leaves non-empty is too strict for large k: uneven
    # splits at deeper levels routinely produce empty leaves in small events.
    leaf_nonempty = torch.stack([m.any(dim=1) for m in leaf_masks.values()])  # (2^k, B)
    valid = leaf_nonempty.sum(dim=0) >= 2

    return dict(leaf_masks=leaf_masks, path_log_probs=path_log_probs, valid=valid)


def compute_k_level_reward(
    x: torch.Tensor,
    mask: torch.Tensor,
    leaf_masks: Dict[Tuple, torch.Tensor],
    type_index: int = 7,
) -> torch.Tensor:
    """Q = Σ aff(non-empty leaf) − aff(parent).  Returns (B,) tensor.

    Empty leaves (A=0) are skipped: weizsacker_formula is undefined for A=0
    and binding_energy has no pairs to sum. This naturally handles unbalanced
    trees produced by large k on small events.
    """
    aff_parent = fragments_affinity(x, mask, type_index)
    B = x.shape[0]
    aff_leaves = x.new_zeros(B)
    for lm in leaf_masks.values():
        nonempty = lm.any(dim=1)  # (B,) — skip truly empty leaves
        if nonempty.any():
            aff_leaves[nonempty] = (
                aff_leaves[nonempty]
                + fragments_affinity(x[nonempty], lm[nonempty], type_index)
            )
    return aff_leaves - aff_parent


# ─── Reward ──────────────────────────────────────────────────────────────────

def fragments_affinity(x: torch.Tensor, mask: torch.Tensor, type_index: int = 7) -> torch.Tensor:
    """
    Args:
        x:    (B, N, d)
        mask: (B, N)

    a(fragment) = W(A, Z) − V(fragment)

    W: Weizsäcker semi-empirical binding energy  [MeV]
    V: QMD pairwise potential energy             [MeV]

    Higher affinity -> fragment is more tightly bound / coherent.
    """
    # TODO: Consider cases with A < 2.
    A = mask.sum(dim=-1).float()                              # (B,)
    Z = ((x[..., type_index] == 1) & mask).sum(dim=-1).float()  # (B,)
    w = weizsacker_formula(A, Z)
    v = binding_energy(x, mask)
    return w - v


def compute_reward(
    x: torch.Tensor,
    mask: torch.Tensor,
    mask_0: torch.Tensor,
    mask_1: torch.Tensor,
    type_index: int = 7,
) -> torch.Tensor:
    """
    Q = a(left) + a(right) - a(old)

    High Q means the parent fragment is more coherent than its children,
    indicating the split found a natural nuclear boundary.
    """
    return (
        fragments_affinity(x, mask_0, type_index)
        + fragments_affinity(x, mask_1, type_index)
        - fragments_affinity(x, mask, type_index)
    )


# ─── Stability Classifier Module ────────────────────────────────────────────────────────────

class SplitPredictionModuleTrainer:
    """
    REINFORCE training for DecayModule.

    For each nucleon cluster the module proposes a binary split.
    The reward Q = a(old) − a(left) − a(right) is used as the RL signal.
    An EMA baseline reduces gradient variance.
    """

    def __init__(
        self,
        model: SplitPredictionModel,
        dataloader: DataLoader,
        *,

        optimizer: optim.Optimizer,
        scheduler,
        device: str = "cpu",

        baseline_momentum: float = 0.99,
        type_index: int = 7,
    ) -> None:
        self.model = model.to(device)
        self.dataloader = dataloader
        self.optim = optimizer
        self.scheduler = scheduler
        self.device = device

        self.baseline = 0.0
        self.baseline_momentum = baseline_momentum

        self.type_index = type_index

    def _step(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[float, float]:
        """Single REINFORCE update on a batch of nucleon clusters."""
        self.model.train()
        self.optim.zero_grad()

        assignments, log_probs = self.model(x, mask=mask)  # (B, N), (B, N)

        mask_0 = (assignments == 0) & mask  # (B, N)
        mask_1 = (assignments == 1) & mask  # (B, N)

        # Only compute reward for events where both fragments are non-empty
        valid = mask_0.any(dim=-1) & mask_1.any(dim=-1)  # (B,)
        if not valid.any():
            return 0.0, 0.0

        reward_v = compute_reward(
            x[valid], mask[valid], mask_0[valid], mask_1[valid], self.type_index
        )  # (V,)
        reward = torch.zeros(x.shape[0], device=x.device)
        reward[valid] = reward_v

        self.baseline = (
            self.baseline_momentum * self.baseline
            + (1.0 - self.baseline_momentum) * reward_v.mean().item()
        )
        advantage = reward - self.baseline  # (B,)

        loss = (- advantage.unsqueeze(-1) * log_probs * mask.float()).sum()
        loss.backward()
        self.optim.step()

        return float(loss.item()), reward_v.mean().item()

    def train_epoch(self) -> Tuple[float, float]:
        total_loss = 0.0
        total_reward = 0.0
        n = 0
        for batch in self.dataloader:
            loss, reward = self._step(
                batch["x"].to(self.device),
                batch["mask"].to(self.device)
            )
            total_loss += loss
            total_reward += reward
            n += 1
        return total_loss / n, total_reward / n

    def train(self, n_epochs: int, verbose: bool = True, log_every: int = 1) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {"loss": [], "reward": [], "baseline": []}
        for ep in range(1, n_epochs + 1):
            avg_loss, avg_reward = self.train_epoch()
            history["loss"].append(avg_loss)
            history["reward"].append(avg_reward)
            history["baseline"].append(self.baseline)
            if verbose and ep % log_every == 0:
                print(
                    f"[DM] {ep:4d}/{n_epochs}  "
                    f"loss={avg_loss:.4f}  "
                    f"reward={avg_reward:.4f}  "
                    f"baseline={self.baseline:.4f}"
                )
        return history


# ─── K-level REINFORCE trainer ────────────────────────────────────────────────

class KSplitTrainer:
    """Fine-tunes a SplitPredictionModel using a k-level REINFORCE objective.

    The same model is applied at every level of a depth-k binary split tree.
    The reward is the total affinity gain across all 2^k leaf nodes versus the
    original cluster: Q = Σ aff(leaf_i) − aff(parent).

    Intended usage: first train with SplitPredictionModuleTrainer (k=1), then
    fine-tune with KSplitTrainer(k=2) using the same model instance.
    """

    def __init__(
        self,
        model: SplitPredictionModel,
        dataloader: DataLoader,
        *,
        optimizer: optim.Optimizer,
        scheduler,
        k: int = 2,
        device: str = "cpu",
        baseline_momentum: float = 0.99,
        type_index: int = 7,
    ) -> None:
        self.model = model.to(device)
        self.dataloader = dataloader
        self.optim = optimizer
        self.scheduler = scheduler
        self.k = k
        self.device = device
        self.baseline = 0.0
        self.baseline_momentum = baseline_momentum
        self.type_index = type_index

    def _step(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[float, "torch.Tensor | None"]:
        """Single REINFORCE update. Returns (loss, rewards_tensor | None)."""
        self.model.train()
        self.optim.zero_grad()

        result = k_level_forward(self.model, x, mask, self.k)
        valid = result["valid"]
        if not valid.any():
            return 0.0, None

        x_v = x[valid]
        mask_v = mask[valid]
        leaf_masks_v = {p: m[valid] for p, m in result["leaf_masks"].items()}
        path_log_probs_v = result["path_log_probs"][valid]

        rewards = compute_k_level_reward(x_v, mask_v, leaf_masks_v, self.type_index)

        # Baseline is updated once per epoch (in train_epoch) so that the
        # plotted baseline is a smooth epoch-level EMA rather than a noisy
        # per-batch trailing value.
        advantage = (rewards - self.baseline).detach()  # (V,)

        loss = -(advantage.unsqueeze(-1) * path_log_probs_v * mask_v.float()).sum()
        loss.backward()
        self.optim.step()

        return float(loss.item()), rewards.detach()

    def train_epoch(self) -> Tuple[float, float]:
        total_loss = 0.0
        all_rewards: List[float] = []
        n = 0
        for batch in self.dataloader:
            loss, rewards = self._step(
                batch["x"].to(self.device),
                batch["mask"].to(self.device),
            )
            total_loss += loss
            if rewards is not None:
                all_rewards.extend(rewards.cpu().tolist())
            n += 1

        # One EMA update per epoch: baseline tracks epoch-mean reward,
        # so the plotted curve is as smooth as the epoch-average reward.
        if all_rewards:
            epoch_mean = float(np.mean(all_rewards))
            self.baseline = (
                self.baseline_momentum * self.baseline
                + (1.0 - self.baseline_momentum) * epoch_mean
            )

        avg_reward = float(np.mean(all_rewards)) if all_rewards else 0.0
        return total_loss / n, avg_reward

    def train(self, n_epochs: int, verbose: bool = True, log_every: int = 1) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {"loss": [], "reward": [], "baseline": []}
        for ep in range(1, n_epochs + 1):
            avg_loss, avg_reward = self.train_epoch()
            history["loss"].append(avg_loss)
            history["reward"].append(avg_reward)
            history["baseline"].append(self.baseline)
            if verbose and ep % log_every == 0:
                print(
                    f"[KS] {ep:4d}/{n_epochs}  "
                    f"loss={avg_loss:.4f}  "
                    f"reward={avg_reward:.4f}  "
                    f"baseline={self.baseline:.4f}"
                )
        return history
