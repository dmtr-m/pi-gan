import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import List, Tuple

from stability_classifier.module import StabilityClassifier
from split_prediction_model.module import SplitPredictionModel


@dataclass
class FragmentResult:
    """Result of hierarchical fragment identification."""
    fragments: List[torch.Tensor]  # each (n_i, input_dim) -- nucleons of a stable fragment
    log_prob: torch.Tensor         # scalar log prob of all decisions, for REINFORCE


class FragmentsIdentifier(nn.Module):
    """
    Fragments identification module receives set of nucleon and
    hierarchicaly clusters it.

    During inference model receives set of nucleons, at each step
    model:
        1. Calculates stability probability p for the given fragment
        2. if p < 0.5, model splits nucleons into 2 groups and calls itself
           on both children;
           if p > 0.5, model draws r ~ Bin(p),
               if r = 1, model stops with this fragment,
               if r = 0, model splits nucleons into 2 groups and calls
                   itself on both children;

    Depth of the tree is limited by hyperparameter max_depth.

    Returns FragmentResult containing the list of stable fragment tensors and
    the total log probability of all stochastic decisions (for REINFORCE training).

    Args:
        force_split: If True, bypass the StabilityClassifier and always split
            until max_depth.  Useful for visualization when the classifier has
            not yet been trained.
    """
    def __init__(
        self,
        max_depth: int = 5,
        input_dim: int = 8,
        type_index: int = 7,       # column index of particle type (1=proton, -1=neutron)
        hidden_dim: int = 64,
        n_iters: int = 3,
        stability_layers: List[int] = [32, 32],
        force_split: bool = False,
    ) -> None:
        super().__init__()
        self.max_depth = max_depth
        self.type_index = type_index
        self.force_split = force_split
        self.classification_head = StabilityClassifier(stability_layers)
        self.split_prediction_module = SplitPredictionModel(input_dim, hidden_dim, n_iters)

    def forward(self, x: torch.Tensor, depth: int = 0) -> FragmentResult:
        """
        Args:
            x:     (N, input_dim) nucleon features for the current fragment
            depth: current recursion depth (managed internally)
        Returns:
            FragmentResult with stable leaf fragments and accumulated log prob
        """
        N = x.shape[0]
        device = x.device
        zero = torch.tensor(0.0, device=device)

        # Base cases: single nucleon or depth limit
        if N <= 1 or depth >= self.max_depth:
            return FragmentResult(fragments=[x], log_prob=zero)

        if self.force_split:
            should_split = True
            split_log_prob = zero
        else:
            # Stability probability for (A, Z) of this fragment
            A = float(N)
            Z = float((x[:, self.type_index] == 1).sum())
            az = torch.tensor([[A, Z]], dtype=x.dtype, device=device)
            p = torch.sigmoid(self.classification_head(az)).squeeze()  # scalar

            # Stop / split decision
            if p.item() < 0.5:
                # Deterministic split — no stochastic contribution to log prob
                should_split = True
                split_log_prob = zero
            else:
                r = torch.bernoulli(p)
                if r.item() == 0:
                    should_split = True
                    split_log_prob = torch.log(1.0 - p + 1e-8)
                else:
                    should_split = False
                    split_log_prob = torch.log(p + 1e-8)

        if not should_split:
            return FragmentResult(fragments=[x], log_prob=split_log_prob)

        # SplitPredictionModel expects (B, N, D) with a boolean mask.
        x_bat = x.unsqueeze(0)                                         # (1, N, D)
        node_mask = torch.ones(1, N, dtype=torch.bool, device=device)  # (1, N)
        assignments_bat, log_probs_bat = self.split_prediction_module(x_bat, mask=node_mask)
        assignments = assignments_bat.squeeze(0)     # (N,)
        assign_log_probs = log_probs_bat.squeeze(0)  # (N,)

        mask_0 = assignments == 0
        mask_1 = assignments == 1

        # Guard: degenerate split puts all nucleons in one group
        if not mask_0.any() or not mask_1.any():
            return FragmentResult(fragments=[x], log_prob=split_log_prob)

        cluster_log_prob = split_log_prob + assign_log_probs.sum()

        result_0 = self.forward(x[mask_0], depth + 1)
        result_1 = self.forward(x[mask_1], depth + 1)

        return FragmentResult(
            fragments=result_0.fragments + result_1.fragments,
            log_prob=cluster_log_prob + result_0.log_prob + result_1.log_prob,
        )
