import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import List, Tuple


class StabilityClassifier(nn.Module):
    """
    Module recieves (A, Z) parameters of the fragment and returns
    probability of its decay.
    """

    def __init__(self, layers_sizes: List[int] = [32, 32]) -> None:
        super().__init__()
        layers = []

        in_size = 2  # for (A, Z)
        for out_size in layers_sizes:
            layers.append(nn.Linear(in_size, out_size))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(out_size))
            in_size = out_size

        layers.append(nn.Linear(in_size, 1))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
