"""PyTorch Dataset and DataLoader builders indexing BODMAS via sample_id without duplicating bodmas.npz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.preprocessing import load_scaler


def _resolve_scenario_mapping(
    label_mapping_path: str | Path,
    manifest_path: str | Path,
    scenario: str | None = None,
) -> dict[str, int]:
    with open(label_mapping_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if "class_to_id" in raw and isinstance(raw["class_to_id"], dict):
        return {str(k): int(v) for k, v in raw["class_to_id"].items()}

    sc_key = scenario
    if sc_key is None:
        stem = Path(manifest_path).stem
        sc_key = stem[len("manifest_") :] if stem.startswith("manifest_") else stem

    if sc_key not in raw:
        raise KeyError(
            f"Scenario '{sc_key}' not found in {label_mapping_path}. Available: {list(raw.keys())}"
        )
    return {str(k): int(v) for k, v in raw[sc_key]["class_to_id"].items()}


class BODMASDataset(Dataset):
    """Index-backed BODMAS Dataset referencing X[sample_id] without duplicating bodmas.npz."""

    def __init__(
        self,
        manifest_path: str | Path,
        npz_path: str | Path,
        label_mapping_path: str | Path,
        scaler_path: str | Path | None = None,
        window: int | Sequence[int] | None = None,
        split: str | Sequence[str] | None = None,
        cumulative_until_window: int | None = None,
        scenario: str | None = None,
        sample_ids: Sequence[int] | None = None,
        shared_X: np.ndarray | None = None,
        return_dict: bool = True,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.npz_path = Path(npz_path)
        self.label_mapping_path = Path(label_mapping_path)
        self.return_dict = return_dict

        df = pd.read_csv(
            self.manifest_path,
            dtype={
                "sample_id": np.int64,
                "sha256": str,
                "timestamp": str,
                "family": str,
                "binary_label": np.int64,
                "window": np.int64,
                "split": str,
                "feature_version": str,
            },
            keep_default_na=False,
        )

        mask = np.ones(len(df), dtype=bool)
        if window is not None:
            if isinstance(window, (list, tuple, set)):
                mask &= df["window"].isin([int(w) for w in window]).to_numpy()
            else:
                mask &= (df["window"] == int(window)).to_numpy()

        if cumulative_until_window is not None:
            mask &= (df["window"] <= int(cumulative_until_window)).to_numpy()

        if split is not None:
            if isinstance(split, (list, tuple, set)):
                mask &= df["split"].isin(list(split)).to_numpy()
            else:
                mask &= (df["split"] == str(split)).to_numpy()

        if sample_ids is not None:
            id_set = {int(i) for i in sample_ids}
            mask &= df["sample_id"].isin(id_set).to_numpy()

        self.df = df.loc[mask].reset_index(drop=True)
        self.class_to_id = _resolve_scenario_mapping(
            self.label_mapping_path, self.manifest_path, scenario=scenario
        )

        self.sample_ids = self.df["sample_id"].to_numpy(dtype=np.int64)
        self.windows = self.df["window"].to_numpy(dtype=np.int64)
        self.binary_labels = self.df["binary_label"].to_numpy(dtype=np.int64)
        self.sha256s = self.df["sha256"].tolist()
        self.families = self.df["family"].tolist()
        self.targets = np.array(
            [self.class_to_id[fam] for fam in self.families], dtype=np.int64
        )

        if shared_X is not None:
            self._X = shared_X
        else:
            npz = np.load(self.npz_path, allow_pickle=False)
            self._X = npz["X"]

        self.scaler = load_scaler(scaler_path) if scaler_path is not None else None
        if self.scaler is not None:
            self._mean = np.asarray(self.scaler.mean_, dtype=np.float64)
            self._scale = np.asarray(self.scaler.scale_, dtype=np.float64)
        else:
            self._mean = None
            self._scale = None

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, Any] | tuple[torch.Tensor, torch.Tensor]:
        sid = int(self.sample_ids[idx])
        raw_vec = self._X[sid]
        if self._mean is not None and self._scale is not None:
            vec = ((raw_vec.astype(np.float64) - self._mean) / self._scale).astype(np.float32)
        else:
            vec = raw_vec.astype(np.float32, copy=True)

        x_tensor = torch.from_numpy(vec)
        y_tensor = torch.tensor(int(self.targets[idx]), dtype=torch.long)

        if not self.return_dict:
            return x_tensor, y_tensor

        return {
            "x": x_tensor,
            "y": y_tensor,
            "binary_label": torch.tensor(int(self.binary_labels[idx]), dtype=torch.long),
            "sample_id": sid,
            "window": int(self.windows[idx]),
            "sha256": self.sha256s[idx],
        }


def build_bodmas_dataloaders(
    manifest_path: str | Path,
    npz_path: str | Path,
    label_mapping_path: str | Path,
    scaler_path: str | Path | None = None,
    window: int | Sequence[int] | None = None,
    cumulative_until_window: int | None = None,
    scenario: str | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    batch_size: int = 128,
    num_workers: int = 0,
    shuffle_train: bool = True,
    return_dict: bool = True,
) -> dict[str, DataLoader]:
    """Create split DataLoaders sharing a single in-memory reference to bodmas.npz['X']."""
    npz = np.load(npz_path, allow_pickle=False)
    shared_X = npz["X"]

    loaders: dict[str, DataLoader] = {}
    for sp in splits:
        ds = BODMASDataset(
            manifest_path=manifest_path,
            npz_path=npz_path,
            label_mapping_path=label_mapping_path,
            scaler_path=scaler_path,
            window=window,
            split=sp,
            cumulative_until_window=cumulative_until_window,
            scenario=scenario,
            shared_X=shared_X,
            return_dict=return_dict,
        )
        loaders[sp] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(shuffle_train and sp == "train" and len(ds) > 0),
            num_workers=num_workers,
        )
    return loaders
