"""Comprehensive leakage-free data split, preprocessing, and dataset tests."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from data.dataset import BODMASDataset, build_bodmas_dataloaders
from data.preprocessing import load_scaler

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "dataset_bodmas.yaml"
MANDATORY_COLUMNS = [
    "sample_id",
    "sha256",
    "timestamp",
    "family",
    "binary_label",
    "window",
    "split",
    "feature_version",
]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(scope="module")
def cfg() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def raw_bodmas(cfg: dict):
    npz = np.load(cfg["paths"]["npz_path"], allow_pickle=False)
    X = npz["X"]
    y = npz["y"]
    meta = pd.read_csv(cfg["paths"]["metadata_path"], dtype=str, keep_default_na=False)
    return X, y, meta


@pytest.fixture(scope="module")
def x_hashes(raw_bodmas) -> list[str]:
    X, _, _ = raw_bodmas
    return [hashlib.sha256(X[i].tobytes()).hexdigest() for i in range(X.shape[0])]


@pytest.fixture(scope="module")
def manifests(cfg: dict) -> dict[str, pd.DataFrame]:
    repo_dir = Path(cfg["paths"]["repo_output_dir"])
    out = {}
    for sc_name, sc_cfg in cfg["scenarios"].items():
        p = repo_dir / sc_cfg["manifest_filename"]
        out[sc_name] = pd.read_csv(
            p,
            dtype={
                "sha256": str,
                "timestamp": str,
                "family": str,
                "split": str,
                "feature_version": str,
            },
            keep_default_na=False,
        )
    return out


def test_required_artifacts_exist_in_both_locations(cfg: dict) -> None:
    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    repo_dir = Path(cfg["paths"]["repo_output_dir"])

    shared_files = [
        sc["manifest_filename"] for sc in cfg["scenarios"].values()
    ] + [
        "label_mapping.json",
        "sha256_audit_report.json",
        "timeline_family_stats.csv",
        "dataset_summary.md",
    ]

    for fname in shared_files:
        w3_f = week3_dir / fname
        rp_f = repo_dir / fname
        assert w3_f.exists(), f"Missing in Week3: {w3_f}"
        assert rp_f.exists(), f"Missing in RAM-Mal: {rp_f}"
        assert w3_f.read_bytes() == rp_f.read_bytes(), f"Content mismatch between Week3 and RAM-Mal: {fname}"

    tmpl = cfg["preprocessing"]["scaler_filename_template"]
    for sc_name in cfg["scenarios"]:
        scaler_name = tmpl.format(scenario=sc_name)
        assert (week3_dir / scaler_name).exists(), f"Missing scaler in Week3: {scaler_name}"
        assert not (repo_dir / scaler_name).exists(), f"Scaler MUST NOT be in repo dir: {scaler_name}"


@pytest.mark.parametrize("scenario", ["joint_cil_dil_main", "joint_cil_dil_pilot", "pure_cil", "pure_dil"])
def test_manifest_schema_alignment_and_zero_leakage(
    scenario: str, cfg: dict, manifests: dict[str, pd.DataFrame], raw_bodmas, x_hashes: list[str]
) -> None:
    _, y, meta = raw_bodmas
    df = manifests[scenario]

    assert list(df.columns) == MANDATORY_COLUMNS
    assert len(df) > 0
    for col in MANDATORY_COLUMNS:
        assert not df[col].isna().any()
        if df[col].dtype == object:
            assert not (df[col].str.strip() == "").any()

    sids = df["sample_id"].to_numpy(dtype=np.int64)
    assert (sids >= 0).all() and (sids < len(y)).all()
    assert df["sample_id"].nunique() == len(df)
    assert df["sha256"].nunique() == len(df)
    assert df["sha256"].str.match(SHA256_RE).all()

    # Alignment with bodmas.npz and bodmas_metadata.csv
    assert (df["sha256"].to_numpy() == meta["sha"].iloc[sids].to_numpy()).all()
    assert (df["binary_label"].to_numpy(dtype=np.int64) == y[sids]).all()
    assert ((df["binary_label"] == 0) == (df["family"] == "benign")).all()
    assert not df["family"].str.lower().isin(["unknown", "generic"]).any()
    assert (df["feature_version"] == cfg["feature_version"]).all()

    # Zero x_hash overlap across splits and windows
    df_xhash = pd.Series([x_hashes[i] for i in sids], index=df.index)
    assert df_xhash.nunique() == len(df), "Duplicate feature vectors found in manifest"

    splits = ["train", "val", "test"]
    assert set(df["split"].unique()) == set(splits)
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            assert set(df.loc[df["split"] == s1, "sha256"]).isdisjoint(
                set(df.loc[df["split"] == s2, "sha256"])
            )
            assert set(df_xhash[df["split"] == s1]).isdisjoint(
                set(df_xhash[df["split"] == s2])
            )

    windows = sorted(df["window"].unique().tolist())
    assert windows == list(range(len(windows)))
    for i, w1 in enumerate(windows):
        for w2 in windows[i + 1 :]:
            assert set(df.loc[df["window"] == w1, "sha256"]).isdisjoint(
                set(df.loc[df["window"] == w2, "sha256"])
            )
            assert set(df_xhash[df["window"] == w1]).isdisjoint(
                set(df_xhash[df["window"] == w2])
            )

    # Strict chronological order across windows and within (window, family)
    ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df_ts = df.assign(_ts=ts)
    for w_prev, w_next in zip(windows[:-1], windows[1:]):
        assert df_ts.loc[df_ts["window"] == w_prev, "_ts"].max() < df_ts.loc[
            df_ts["window"] == w_next, "_ts"
        ].min()

    for (_, _), grp in df_ts.groupby(["window", "family"], sort=False):
        t_tr = grp.loc[grp["split"] == "train", "_ts"]
        t_va = grp.loc[grp["split"] == "val", "_ts"]
        t_te = grp.loc[grp["split"] == "test", "_ts"]
        assert len(t_tr) > 0 and len(t_va) > 0 and len(t_te) > 0
        assert t_tr.max() <= t_va.min()
        assert t_va.max() <= t_te.min()


def test_scenario_specific_constraints(cfg: dict, manifests: dict[str, pd.DataFrame]) -> None:
    # 1. Joint CIL-DIL Main: 10-12 windows, 20-50 families + benign, base + new families
    main_df = manifests["joint_cil_dil_main"]
    assert 10 <= main_df["window"].nunique() <= 12
    assert "benign" in set(main_df["family"])
    main_mal_fams = set(main_df.loc[main_df["binary_label"] == 1, "family"])
    assert 20 <= len(main_mal_fams) <= 50
    seen_main = set()
    for w in range(main_df["window"].nunique()):
        w_mal = set(main_df.loc[(main_df["window"] == w) & (main_df["binary_label"] == 1), "family"])
        assert "benign" in set(main_df.loc[main_df["window"] == w, "family"])
        if w > 0:
            assert len(w_mal - seen_main) >= 1, f"Main W{w} has no new families"
            assert len(w_mal & seen_main) >= 16, f"Main W{w} lost base families"
        seen_main |= w_mal

    # Verify zero pre-activation leakage for scheduled emerging families
    for w_start, fams in cfg["scenarios"]["joint_cil_dil_main"]["emerging_schedule"].items():
        for fam in fams:
            assert (main_df.loc[main_df["family"] == fam, "window"] >= int(w_start)).all()

    # 2. Joint CIL-DIL Pilot: 5 windows, 10-20 families + benign
    pilot_df = manifests["joint_cil_dil_pilot"]
    assert pilot_df["window"].nunique() == 5
    assert "benign" in set(pilot_df["family"])
    pilot_mal_fams = set(pilot_df.loc[pilot_df["binary_label"] == 1, "family"])
    assert 10 <= len(pilot_mal_fams) <= 20
    seen_pilot = set()
    for w in range(5):
        w_mal = set(pilot_df.loc[(pilot_df["window"] == w) & (pilot_df["binary_label"] == 1), "family"])
        assert "benign" in set(pilot_df.loc[pilot_df["window"] == w, "family"])
        if w > 0:
            assert len(w_mal - seen_pilot) >= 1
            assert len(w_mal & seen_pilot) >= 8
        seen_pilot |= w_mal

    # 3. Pure CIL: strictly class-disjoint across all windows, benign omitted
    pcil_df = manifests["pure_cil"]
    assert pcil_df["window"].nunique() == 10
    assert "benign" not in set(pcil_df["family"])
    assert 40 <= pcil_df["family"].nunique() <= 50
    win_classes = [
        set(pcil_df.loc[pcil_df["window"] == w, "family"].unique())
        for w in range(pcil_df["window"].nunique())
    ]
    for i in range(len(win_classes)):
        for j in range(i + 1, len(win_classes)):
            assert win_classes[i].isdisjoint(win_classes[j]), f"Pure CIL overlap between W{i} and W{j}"

    # 4. Pure DIL: exact same class set in every window + benign
    pdil_df = manifests["pure_dil"]
    assert pdil_df["window"].nunique() == 10
    assert "benign" in set(pdil_df["family"])
    w0_classes = set(pdil_df.loc[pdil_df["window"] == 0, "family"].unique())
    for w in range(1, pdil_df["window"].nunique()):
        assert set(pdil_df.loc[pdil_df["window"] == w, "family"].unique()) == w0_classes


@pytest.mark.parametrize("scenario", ["joint_cil_dil_main", "joint_cil_dil_pilot", "pure_cil", "pure_dil"])
def test_leakage_free_scaler_exact_fit_w0_train(
    scenario: str, cfg: dict, manifests: dict[str, pd.DataFrame], raw_bodmas
) -> None:
    X, _, _ = raw_bodmas
    df = manifests[scenario]
    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    scaler_path = week3_dir / cfg["preprocessing"]["scaler_filename_template"].format(scenario=scenario)
    scaler = load_scaler(scaler_path)

    w0_train_ids = df.loc[(df["window"] == 0) & (df["split"] == "train"), "sample_id"].to_numpy(dtype=np.int64)
    X_w0_tr = X[w0_train_ids].astype(np.float64)
    expected_mean = X_w0_tr.mean(axis=0)
    expected_var = X_w0_tr.var(axis=0)

    assert np.allclose(scaler.mean_, expected_mean, rtol=1e-12, atol=1e-12)
    assert np.allclose(scaler.var_, expected_var, rtol=1e-12, atol=1e-12)
    assert np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all()

    # Must differ from global manifest stats and from future windows
    all_ids = df["sample_id"].to_numpy(dtype=np.int64)
    future_ids = df.loc[df["window"] > 0, "sample_id"].to_numpy(dtype=np.int64)
    assert not np.allclose(scaler.mean_, X[all_ids].astype(np.float64).mean(axis=0), rtol=1e-4, atol=1e-4)
    assert not np.allclose(scaler.mean_, X[future_ids].astype(np.float64).mean(axis=0), rtol=1e-4, atol=1e-4)


def test_bodmas_dataset_and_dataloaders(cfg: dict, raw_bodmas) -> None:
    X, y, _ = raw_bodmas
    repo_dir = Path(cfg["paths"]["repo_output_dir"])
    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    manifest_path = repo_dir / "manifest_joint_cil_dil_pilot.csv"
    label_mapping_path = repo_dir / "label_mapping.json"
    scaler_path = week3_dir / "scaler_init_joint_cil_dil_pilot.pkl"
    npz_path = cfg["paths"]["npz_path"]

    ds_dict = BODMASDataset(
        manifest_path=manifest_path,
        npz_path=npz_path,
        label_mapping_path=label_mapping_path,
        scaler_path=scaler_path,
        window=0,
        split="train",
        shared_X=X,
        return_dict=True,
    )
    assert len(ds_dict) > 0
    item = ds_dict[0]
    assert set(item.keys()) == {"x", "y", "binary_label", "sample_id", "window", "sha256"}
    assert "task_id" not in item
    assert item["x"].shape == (2381,)
    assert item["x"].dtype == torch.float32
    assert torch.isfinite(item["x"]).all()
    assert item["y"].dtype == torch.long
    assert item["binary_label"].dtype == torch.long
    assert int(item["binary_label"]) == int(y[item["sample_id"]])

    # Cumulative historical cohort query
    ds_cum = BODMASDataset(
        manifest_path=manifest_path,
        npz_path=npz_path,
        label_mapping_path=label_mapping_path,
        scaler_path=scaler_path,
        cumulative_until_window=2,
        split="test",
        shared_X=X,
        return_dict=False,
    )
    assert set(ds_cum.windows.tolist()) == {0, 1, 2}
    x_t, y_t = ds_cum[0]
    assert x_t.shape == (2381,) and x_t.dtype == torch.float32 and torch.isfinite(x_t).all()
    assert y_t.dtype == torch.long

    loaders = build_bodmas_dataloaders(
        manifest_path=manifest_path,
        npz_path=npz_path,
        label_mapping_path=label_mapping_path,
        scaler_path=scaler_path,
        window=0,
        batch_size=64,
    )
    assert set(loaders.keys()) == {"train", "val", "test"}
    batch = next(iter(loaders["val"]))
    assert batch["x"].shape[1] == 2381
    assert torch.isfinite(batch["x"]).all()


def test_git_hygiene_and_gitignore() -> None:
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.exists()
    gi_text = gitignore_path.read_text(encoding="utf-8")
    for pattern in ["*.npz", "*.dat", "*.jsonl", "*.pkl", "*.joblib", "*.pth", "*.pt", "*.ckpt", "BODMAS/", "EMBER2024/"]:
        assert pattern in gi_text, f"Missing {pattern} in .gitignore"

    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    forbidden_exts = (".npz", ".dat", ".jsonl", ".pkl", ".joblib", ".pth", ".pt", ".ckpt", ".exe", ".dll", ".bin")
    for path in tracked:
        assert not path.lower().endswith(forbidden_exts), f"Forbidden tracked file: {path}"
        assert "EMBER2024" not in path and "BODMAS/" not in path
