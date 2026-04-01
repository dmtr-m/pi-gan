import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np
from torch.nn.utils.rnn import pad_sequence


_FEATURE_COLS = ["Px", "Py", "Pz", "E", "X", "Y", "Z", "type"]
_GROUP_KEY = ["event_id", "cluster_id", "candidate_idx"]


class ClusterDecayDataset(Dataset):
    """
    Dataset backed by the flat Parquet file produced by `data_mining.save_dataset`.

    Each sample is one (cluster, candidate) pair identified by
    (event_id, cluster_id, candidate_idx).  Returns:
        x  —  nucleon features  (|C|, 8)  float32
        y  —  per-nucleon labels (|C|,)   long    0 = nucleus, 1 = noise
        nucleus_A, nucleus_Z  — candidate nucleus identity (int scalars)

    Nucleon order within each sample is randomly shuffled at every access to
    encourage the model to be permutation-invariant.
    Use `collate_fn` from this module to batch variable-length sequences.
    """

    def __init__(
            self,
            file_path: str,
            n_samples: int = None,  # type: ignore
    ) -> None:
        df = pl.read_parquet(file_path)
        # Partition once at init so __getitem__ is O(1)
        self.groups = df.partition_by(_GROUP_KEY, maintain_order=True)
        if n_samples is not None:
            self.groups = self.groups[:n_samples]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict:
        group = self.groups[idx]

        features = group.select(_FEATURE_COLS).to_numpy().astype(np.float32)
        labels   = group["label"].to_numpy()

        perm = np.random.permutation(len(features))

        return {
            "x":         torch.tensor(features[perm], dtype=torch.float32),
            "y":         torch.tensor(labels[perm],   dtype=torch.long),
            "nucleus_A": int(group["nucleus_A"][0]),
            "nucleus_Z": int(group["nucleus_Z"][0]),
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

