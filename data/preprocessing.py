"""Leakage-free StandardScaler fitting strictly on initial window (window == 0, split == 'train')."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fit_initial_train_scaler(
    X: np.ndarray,
    manifest: pd.DataFrame,
    fit_window: int = 0,
    fit_split: str = "train",
) -> StandardScaler:
    """Fit StandardScaler strictly on (window == fit_window) & (split == fit_split) in float64."""
    mask = (manifest["window"] == fit_window) & (manifest["split"] == fit_split)
    train_ids = manifest.loc[mask, "sample_id"].to_numpy(dtype=np.int64)
    if len(train_ids) == 0:
        raise ValueError(f"No samples found for window={fit_window}, split='{fit_split}'")

    X_train_init = X[train_ids].astype(np.float64)
    scaler = StandardScaler()
    scaler.fit(X_train_init)
    return scaler


def load_scaler(scaler_path: str | Path) -> StandardScaler:
    """Load a pre-fit StandardScaler from disk."""
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler in {scaler_path}, got {type(scaler)}")
    return scaler


def transform_features(scaler: StandardScaler, X_subset: np.ndarray) -> np.ndarray:
    """Transform features in float64 precision and return float32 without refitting."""
    X_64 = np.asarray(X_subset, dtype=np.float64)
    return scaler.transform(X_64).astype(np.float32)


def run_preprocessing(config_path: str | Path) -> dict[str, Path]:
    cfg = load_config(config_path)
    npz_path = Path(cfg["paths"]["npz_path"])
    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    week3_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = cfg["preprocessing"]
    fit_window = int(prep_cfg["fit_on_window"])
    fit_split = str(prep_cfg["fit_on_split"])
    tmpl = str(prep_cfg["scaler_filename_template"])

    npz = np.load(npz_path, allow_pickle=False)
    X = npz["X"]

    saved_paths: dict[str, Path] = {}
    for sc_name, sc_cfg in cfg["scenarios"].items():
        manifest_path = week3_dir / sc_cfg["manifest_filename"]
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        scaler = fit_initial_train_scaler(
            X, manifest, fit_window=fit_window, fit_split=fit_split
        )

        # Verify finite statistics
        if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
            raise ValueError(f"Non-finite scaler stats for scenario {sc_name}")

        out_path = week3_dir / tmpl.format(scenario=sc_name)
        with open(out_path, "wb") as f:
            pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)
        saved_paths[sc_name] = out_path

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit leakage-free initial-window StandardScalers.")
    parser.add_argument("--config", type=str, default="configs/dataset_bodmas.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    saved = run_preprocessing(args.config)
    for sc_name, p in saved.items():
        print(f"[preprocessing] {sc_name}: saved {p}")


if __name__ == "__main__":
    main()
