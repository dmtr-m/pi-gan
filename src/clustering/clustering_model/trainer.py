from __future__ import annotations

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from clustering.clustering_model.model import NucleonGATClusterer
from oc_loss import ObjectCondensationLoss


class ClusterTrainer:
    """
    Training loop for NucleonGATClusterer with Object Condensation loss.

    Each batch is expected to contain:
        x    : (B, N, 8)  float32  raw nucleon features (Px,Py,Pz,E,X,Y,Z,type)
        y    : (B, N)     int64    true cluster IDs (noise_label = noise)
        mask : (B, N)     bool     True = real nucleon
    """

    def __init__(
        self,
        model: NucleonGATClusterer,
        criterion: ObjectCondensationLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device    = torch.device(device)
        self.model     = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.history: dict[str, list[float]] = {
            "train_loss": [], "train_L_V": [], "train_L_beta": [],
            "val_loss":   [], "val_L_V":   [], "val_L_beta":   [],
        }
        print(f"Using device: {self.device}")

    def _forward(
        self, batch: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run one forward pass and return (loss, L_V, L_beta).

        pT is extracted from the raw features (indices 0,1 → Px, Py).
        """
        x    = batch["x"].to(self.device)     # (B, N, 8)
        y    = batch["y"].to(self.device)     # (B, N)
        mask = batch["mask"].to(self.device)  # (B, N)

        pT = (x[..., 0] ** 2 + x[..., 1] ** 2).clamp(min=0.0).sqrt()  # (B, N)

        beta, coords = self.model(x, mask=mask)
        return self.criterion(beta, coords, y, mask, pT)

    def train_epoch(self, dataloader) -> tuple[float, float, float]:
        self.model.train()
        total_loss, total_V, total_beta, count = 0.0, 0.0, 0.0, 0

        for batch in tqdm(dataloader, desc="Train", leave=False):
            self.optimizer.zero_grad()
            loss, lv, lb = self._forward(batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_V    += lv.item()
            total_beta += lb.item()
            count      += 1

        if self.scheduler is not None:
            self.scheduler.step()
        avg_loss = total_loss / count
        avg_V    = total_V    / count
        avg_beta = total_beta / count
        self.history["train_loss"].append(avg_loss)
        self.history["train_L_V"].append(avg_V)
        self.history["train_L_beta"].append(avg_beta)
        return avg_loss, avg_V, avg_beta

    def evaluate(self, dataloader) -> tuple[float, float, float]:
        self.model.eval()
        total_loss, total_V, total_beta, count = 0.0, 0.0, 0.0, 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Val  ", leave=False):
                loss, lv, lb = self._forward(batch)
                total_loss += loss.item()
                total_V    += lv.item()
                total_beta += lb.item()
                count      += 1

        avg_loss = total_loss / count
        avg_V    = total_V    / count
        avg_beta = total_beta / count
        self.history["val_loss"].append(avg_loss)
        self.history["val_L_V"].append(avg_V)
        self.history["val_L_beta"].append(avg_beta)
        return avg_loss, avg_V, avg_beta

    def fit(
        self,
        train_loader,
        val_loader,
        n_epochs: int,
        save_path: str | None = None,
    ) -> None:
        """
        Full training loop with optional checkpoint saving.

        Saves the model state dict to ``save_path`` whenever validation loss improves.
        """
        best_val = float("inf")

        for epoch in range(1, n_epochs + 1):
            tr_loss, tr_V, tr_b = self.train_epoch(train_loader)
            va_loss, va_V, va_b = self.evaluate(val_loader)

            improved = va_loss < best_val
            if improved:
                best_val = va_loss
                if save_path is not None:
                    torch.save(self.model.state_dict(), save_path)

            print(
                f"Epoch {epoch:>3}/{n_epochs}  "
                f"train loss={tr_loss:.4f} (L_V={tr_V:.4f} L_β={tr_b:.4f})  "
                f"val loss={va_loss:.4f} (L_V={va_V:.4f} L_β={va_b:.4f})"
                + ("  ✓" if improved else "")
            )

    def plot_history(self) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        for ax, key, title in zip(
            axes,
            ["loss", "L_V", "L_beta"],
            ["Total loss", "Clustering potential L_V", "Condensation loss L_β"],
        ):
            ax.plot(self.history[f"train_{key}"], label="Train")
            ax.plot(self.history[f"val_{key}"],   label="Val")
            ax.set_xlabel("Epoch")
            ax.set_title(title)
            ax.legend()

        plt.tight_layout()
        plt.show()