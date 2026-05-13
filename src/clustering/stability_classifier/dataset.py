import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np

from typing import List, Tuple

class NucleiDataset(Dataset):
    """
    Binary dataset for StabilityClassifier.

    Positive examples (y=1): stable nuclei from CSV.
    Negative examples (y=0): (A, Z) pairs sampled outside the stable set.
    """

    def __init__(
        self,
        csv_path: str,
        neg_ratio: float = 2.0,
        a_max: int = 30,
        seed: int = 42,
    ) -> None:
        df = pl.read_csv(csv_path)
        stable = set(zip(df["A"].to_list(), df["Z"].to_list()))

        pos = torch.tensor(df[["A", "Z"]].to_numpy(), dtype=torch.float32)

        rng = np.random.default_rng(seed)
        n_neg = int(len(pos) * neg_ratio)
        neg_list: List[List[float]] = []
        while len(neg_list) < n_neg:
            A = int(rng.integers(2, a_max + 1))
            Z = int(rng.integers(1, A + 1))
            if (A, Z) not in stable:
                neg_list.append([float(A), float(Z)])

        neg = torch.tensor(neg_list, dtype=torch.float32)
        self.x = torch.cat([pos, neg])
        self.y = torch.cat([torch.ones(len(pos), 1), torch.zeros(len(neg), 1)])

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]

