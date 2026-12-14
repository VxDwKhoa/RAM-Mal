"""RAM-Mal BODMAS data pipeline package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BODMASDataset",
    "build_bodmas_dataloaders",
    "load_scaler",
    "transform_features",
]


def __getattr__(name: str) -> Any:
    if name in ("BODMASDataset", "build_bodmas_dataloaders"):
        from data import dataset

        return getattr(dataset, name)
    if name in ("load_scaler", "transform_features"):
        from data import preprocessing

        return getattr(preprocessing, name)
    raise AttributeError(f"module 'data' has no attribute {name!r}")
