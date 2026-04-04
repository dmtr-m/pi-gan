import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np
from torch.nn.utils.rnn import pad_sequence

from typing import Literal

class NucleonDataset(Dataset):
    def __init__(
            self,
            file_path: str,
            particle_type: Literal["Spectators", "SpectatorsLeft", "SpectatorsRight", "Participants", "All"],
            n_events: int = None,  # type: ignore
    ):
        """
        Dataset for nucleons from heavy-ion collision events.

        Args:
            file_path: Path to parquet file containing collision event data.
            particle_type: Which nucleons to include:
                - ``"Spectators"``      — all spectator nucleons (status == 0)
                - ``"SpectatorsLeft"``  — spectators with Pz < 0
                - ``"SpectatorsRight"`` — spectators with Pz > 0
                - ``"Participants"``    — participant nucleons (status > 0)
                - ``"All"``             — no status filter
            n_events: Optional limit on the number of events to load.
        """
        self.df = pl.read_parquet(file_path)
        self.event_ids = self.df["event_id"].unique().to_list()

        self.df = (
            self.df.filter(
                pl.col("fParticles.fPdg").is_in([2112, 2212])
            )
        )

        if n_events is not None:
            self.event_ids = self.event_ids[:n_events]
            # Filter dataframe to only include selected events
            self.df = self.df.filter(pl.col("event_id").is_in(self.event_ids))
        
        if particle_type == "Spectators":
            self.df = (
                self.df
                .filter(
                    pl.col("fParticles.fStatus") == 0
                )
            )
        elif particle_type == "SpectatorsLeft":
            self.df = (
                self.df
                .filter(
                    (pl.col("fParticles.fStatus") == 0) & (pl.col("fParticles.fPz") < 0)
                )
            )
        elif particle_type == "SpectatorsRight":
            self.df = (
                self.df
                .filter(
                    (pl.col("fParticles.fStatus") == 0) & (pl.col("fParticles.fPz") > 0)
                )
            )
        elif particle_type == "Participants":
            self.df = (
                self.df
                .filter(
                    pl.col("fParticles.fStatus") > 0
                )
            )

        # Normalize PDG code to be either -1 (neutron) or 1 (proton)
        self.df = (
            self.df
            .with_columns(
                ((pl.col("fParticles.fPdg") - 2112) / 50 - 1).alias("fParticles.fPdg")
            )
        )

    def __len__(self):
        return len(self.event_ids)

    def __getitem__(self, idx):
        event_id = self.event_ids[idx]
        event_data = self.df.filter(pl.col("event_id") == event_id)

        # Extract nucleon features: Px, Py, Pz, Energy, X, Y, Z and PDG code
        feature_cols = [
            "fParticles.fPx",
            "fParticles.fPy",
            "fParticles.fPz",
            "fParticles.fE",
            "fParticles.fX",
            "fParticles.fY",
            "fParticles.fZ",
            "fParticles.fPdg",
        ]
        available_cols = [c for c in feature_cols if c in event_data.columns]
        features = event_data.select(available_cols).to_numpy()

        if "cluster" in event_data.columns:
            labels = event_data["cluster"].to_numpy()
        else:
            labels = np.zeros(len(features))

        indices = np.random.permutation(len(features))

        shuffled_features = features[indices]
        shuffled_labels = labels[indices]

        return {
            "x": torch.tensor(shuffled_features, dtype=torch.float32),
            "y": torch.tensor(shuffled_labels, dtype=torch.long)
        }


def collate_fn(batch):
    """
    Collate function to pad variable-length sequences and build attention masks.

    Works for both NucleonDataset and ClusterDecayDataset items.
    nucleus_A / nucleus_Z scalars (present in ClusterDecayDataset) are passed
    through as plain lists.
    """
    xs = [item["x"] for item in batch]
    ys = [item["y"] for item in batch]

    # xs: (batch_size, max_nucleons, n_features)
    # ys: (batch_size, max_nucleons)  — padding value -100 is ignored by CrossEntropyLoss
    x_padded = pad_sequence(xs, batch_first=True, padding_value=0.0)
    y_padded = pad_sequence(ys, batch_first=True, padding_value=-100)

    # mask: True for real nucleons, False for padding
    mask = torch.zeros(x_padded.shape[:2], dtype=torch.bool)
    for i, x in enumerate(xs):
        mask[i, :len(x)] = True

    result = {"x": x_padded, "y": y_padded, "mask": mask}

    if "nucleus_A" in batch[0]:
        result["nucleus_A"] = torch.tensor([item["nucleus_A"] for item in batch], dtype=torch.int32)
        result["nucleus_Z"] = torch.tensor([item["nucleus_Z"] for item in batch], dtype=torch.int32)

    return result
