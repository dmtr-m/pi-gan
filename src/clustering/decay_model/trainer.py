import torch
import torch.nn as nn
import torch.nn.functional as F

import polars as pl
import matplotlib.pyplot as plt
from tqdm import tqdm


def compute_class_weights(dataset_path: str) -> torch.Tensor:
    """
    Compute inverse-frequency class weights [w_nucleus, w_noise] from a
    saved dataset parquet file, so both classes contribute equally to the loss.
    """
    counts = pl.read_parquet(dataset_path).select("label").to_series().value_counts()
    counts_dict = dict(zip(counts["label"].to_list(), counts["count"].to_list()))
    n_nucleus = counts_dict.get(0, 1)
    n_noise   = counts_dict.get(1, 1)
    total = n_nucleus + n_noise
    return torch.tensor([total / n_nucleus, total / n_noise], dtype=torch.float32)


def _masked_accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Fraction of correctly classified real (non-padded) nucleons."""
    preds = logits.argmax(dim=-1)          # (B, N)
    correct = (preds == y) & mask
    return correct.sum().item() / mask.sum().item()


class Trainer:
    def __init__(
            self,
            model,
            optimizer,
            scheduler,
            label_smoothing,
            class_weights: torch.Tensor | None = None,
            weizsacker_weight: float = 0.0,
            weizsacker_temp: float = 1,
            device=None
    ) -> None:
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        # ignore_index=-100 skips padding positions injected by collate_fn
        # class_weights compensates for nucleus/noise imbalance
        weight = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100, weight=weight, label_smoothing=label_smoothing)
        self.weizsacker_weight = weizsacker_weight
        self.weizsacker_loss = WeizsackerLoss(temp=weizsacker_temp).to(self.device) if weizsacker_weight > 0 else None
        self.history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
        }
        print(f"Using device: {self.device}")

    def _forward(self, batch) -> tuple[torch.Tensor, float]:
        x    = batch["x"].to(self.device)     # (B, N, 8)
        y    = batch["y"].to(self.device)     # (B, N)
        mask = batch["mask"].to(self.device)  # (B, N)

        logits = self.model(x, mask=mask)     # (B, N, 2)

        B, N, C = logits.shape
        loss = self.criterion(logits.reshape(B * N, C), y.reshape(B * N))
        if self.weizsacker_loss is not None:
            types = x[..., 7]  # (B, N) — 1=proton, -1=neutron
            loss = loss + self.weizsacker_weight * self.weizsacker_loss(logits, types, mask)
        acc  = _masked_accuracy(logits, y, mask)
        return loss, acc

    def train_epoch(self, dataloader) -> tuple[float, float]:
        self.model.train()
        total_loss, total_acc, count = 0.0, 0.0, 0

        for batch in tqdm(dataloader, desc="Train", leave=False):
            self.optimizer.zero_grad()
            loss, acc = self._forward(batch)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_acc  += acc
            count      += 1

        avg_loss, avg_acc = total_loss / count, total_acc / count
        self.history["train_loss"].append(avg_loss)
        self.history["train_acc"].append(avg_acc)
        return avg_loss, avg_acc

    def evaluate(self, dataloader) -> tuple[float, float]:
        self.model.eval()
        total_loss, total_acc, count = 0.0, 0.0, 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Val  ", leave=False):
                loss, acc = self._forward(batch)
                total_loss += loss.item()
                total_acc  += acc
                count      += 1

        avg_loss, avg_acc = total_loss / count, total_acc / count
        self.history["val_loss"].append(avg_loss)
        self.history["val_acc"].append(avg_acc)
        return avg_loss, avg_acc

    def plot_history(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(self.history["train_loss"], label="Train")
        ax1.plot(self.history["val_loss"],   label="Val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Cross-Entropy Loss")
        ax1.legend()

        ax2.plot(self.history["train_acc"], label="Train")
        ax2.plot(self.history["val_acc"],   label="Val")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Accuracy (non-padded nucleons)")
        ax2.legend()

        plt.tight_layout()
        plt.show()

    def predict_cluster(
        self,
        x: torch.Tensor,                    # (N, 8)
        mask: torch.Tensor | None = None,   # (N,)
    ) -> torch.Tensor:                      # (N,) predicted labels
        """Run inference on a single cluster and return hard label predictions."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                x.to(self.device),
                mask=mask.to(self.device) if mask is not None else None,
            )                               # (N, 2)
        return logits.argmax(dim=-1).cpu()


class WeizsackerLoss(nn.Module):
    a_1 = 15.75  # MeV
    a_2 = 17.80  # MeV
    a_3 = 0.71  # MeV
    a_4 = 23.70  # MeV

    def __init__(self, temp: float = 0.01):
        super().__init__()
        self.temp = temp

    def forward(
        self,
        logits,   # (B, N, 2)
        types,    # (B, N)  — 1=proton, -1=neutron
        mask,     # (B, N)  — 1=real nucleon, 0=padding
    ) -> torch.Tensor:
        probs = F.softmax(logits / self.temp, dim=-1)  # (B, N, 2)

        # Probability each position is assigned to nucleus (class 0), zeroed at padding
        p_nucleus = probs[..., 0] * mask.float()  # (B, N)

        # Expected mass number A and atomic number Z per event
        A = p_nucleus.sum(dim=1)                              # (B,)
        Z = (p_nucleus * (types == 1).float()).sum(dim=1)     # (B,)

        A_safe = A.clamp(min=1e-5)
        binding_energy = self._weizsacker_formula(A_safe, Z)  # (B,)  total binding energy in MeV

        # Maximise binding energy per nucleon → minimise its negative
        loss = - (binding_energy / A_safe)  # (B,)
        return loss.mean()

    def _weizsacker_formula(self, A, Z):
        return (
            self.a_1 * A
            - self.a_2 * torch.pow(A, 2 / 3)
            - self.a_3 * Z**2 / torch.pow(A, 1 / 3)
            - self.a_4 * (A / 2 - Z) ** 2 / A
        ) 

