import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader, random_split

from module import StabilityClassifier
from .dataset import NucleiDataset


class StabilityClassifierTrainer:
    """Supervised training of StabilityClassifier on known stable/unstable nuclei."""

    def __init__(
        self,
        model: StabilityClassifier,
        csv_path: str,
        *,
        neg_ratio: float = 2.0,
        a_max: int = 30,
        val_fraction: float = 0.2,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.device = device

        ds = NucleiDataset(csv_path, neg_ratio, a_max)
        n_val = int(len(ds) * val_fraction)
        train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])

        self.train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_ds, batch_size=batch_size)
        self.optim = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.BCEWithLogitsLoss()

    def _epoch(self, loader: DataLoader, train: bool) -> Tuple[float, float]:
        self.model.train(train)
        total_loss = correct = n = 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss = self.criterion(logits, y)
                if train:
                    self.optim.zero_grad()
                    loss.backward()
                    self.optim.step()
                total_loss += loss.item()
                correct += ((logits > 0) == (y > 0.5)).sum().item()
                n += len(y)
        return total_loss / len(loader), correct / n

    def train(self, n_epochs: int, verbose: bool = True) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {k: [] for k in (
            "train_loss", "train_acc", "val_loss", "val_acc")}
        log_every = max(1, n_epochs // 10)
        for ep in range(1, n_epochs + 1):
            tl, ta = self._epoch(self.train_loader, True)
            vl, va = self._epoch(self.val_loader, False)
            history["train_loss"].append(tl)
            history["train_acc"].append(ta)
            history["val_loss"].append(vl)
            history["val_acc"].append(va)
            if verbose and ep % log_every == 0:
                print(
                    f"[SC] {ep:4d}/{n_epochs}  "
                    f"train {tl:.4f}/{ta:.3f}  "
                    f"val {vl:.4f}/{va:.3f}"
                )
        return history
