"""Raw BODMAS integrity, SHA-256, feature-hash deduplication, and manifest leakage audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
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


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_feature_hashes(X: np.ndarray) -> tuple[list[str], list[dict[str, Any]]]:
    """Compute SHA-256 of raw float32 bytes for every row X[i] and find duplicate pairs."""
    seen: dict[str, int] = {}
    hashes: list[str] = []
    duplicates: list[dict[str, Any]] = []
    for idx in range(X.shape[0]):
        h = hashlib.sha256(X[idx].tobytes()).hexdigest()
        hashes.append(h)
        if h in seen:
            duplicates.append(
                {
                    "earliest_sample_id": int(seen[h]),
                    "duplicate_sample_id": int(idx),
                    "x_hash": h,
                }
            )
        else:
            seen[h] = idx
    return hashes, duplicates


def audit_raw_bodmas(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str], np.ndarray, pd.DataFrame]:
    """Verify raw bodmas.npz, bodmas_metadata.csv, and bodmas_malware_category.csv."""
    paths = cfg["paths"]
    npz_path = Path(paths["npz_path"])
    meta_path = Path(paths["metadata_path"])
    cat_path = Path(paths["category_path"])

    npz = np.load(npz_path, allow_pickle=False)
    if "X" not in npz or "y" not in npz:
        raise ValueError(f"bodmas.npz missing expected keys ['X', 'y']: {list(npz.keys())}")
    X = npz["X"]
    y = npz["y"]

    if X.shape != (134435, 2381) or X.dtype != np.float32:
        raise ValueError(f"Unexpected X shape/dtype: {X.shape}, {X.dtype}")
    if y.shape != (134435,) or y.dtype != np.int32:
        raise ValueError(f"Unexpected y shape/dtype: {y.shape}, {y.dtype}")

    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())
    if nan_count != 0 or inf_count != 0:
        raise ValueError(f"Non-finite values in X: nan={nan_count}, inf={inf_count}")

    meta = pd.read_csv(meta_path, dtype=str, keep_default_na=False)
    if list(meta.columns) != ["sha", "timestamp", "family"] or len(meta) != 134435:
        raise ValueError(f"Unexpected metadata columns/length: {list(meta.columns)}, {len(meta)}")

    cat = pd.read_csv(cat_path, dtype=str, keep_default_na=False)
    if list(cat.columns) != ["sha256", "category"] or len(cat) != 57293:
        raise ValueError(f"Unexpected category columns/length: {list(cat.columns)}, {len(cat)}")

    ts_utc = pd.to_datetime(meta["timestamp"], format="ISO8601", utc=True)
    nat_count = int(ts_utc.isna().sum())
    if nat_count != 0:
        raise ValueError(f"Unparseable timestamps in metadata: {nat_count}")

    naive_ts_count = int((~meta["timestamp"].str.endswith("+00:00")).sum())
    start_bound = pd.Timestamp(cfg["timeline"]["start_utc"])
    pre_timeline_benign = int(((y == 0) & (ts_utc < start_bound)).sum())
    pre_timeline_malware = int(((y == 1) & (ts_utc < start_bound)).sum())

    # SHA-256 format & uniqueness check
    sha_series = meta["sha"].str.strip()
    sha_valid_mask = sha_series.str.match(SHA256_RE)
    non_sha256_rows = []
    for idx in np.flatnonzero(~sha_valid_mask.to_numpy()):
        non_sha256_rows.append(
            {
                "sample_id": int(idx),
                "sha": str(meta.iloc[idx]["sha"]),
                "binary_label": int(y[idx]),
                "timestamp": ts_utc.iloc[idx].isoformat(),
                "family": str(meta.iloc[idx]["family"]),
            }
        )

    # Category overlap check
    malware_shas = set(meta.loc[y == 1, "sha"].str.strip())
    benign_shas = set(meta.loc[y == 0, "sha"].str.strip())
    cat_shas = set(cat["sha256"].str.strip())
    cat_overlap_malware = len(malware_shas & cat_shas)
    cat_overlap_benign = len(benign_shas & cat_shas)
    if cat_overlap_malware != 57293 or cat_overlap_benign != 0:
        raise ValueError(
            f"Category overlap mismatch: malware={cat_overlap_malware}, benign={cat_overlap_benign}"
        )

    # Ambiguous families
    mal_fam_raw = meta.loc[y == 1, "family"].str.strip()
    ambig_mask = (y == 1) & meta["family"].str.strip().str.lower().isin(
        [f.lower() for f in cfg["timeline"]["excluded_families"]]
    )
    ambig_breakdown = (
        meta.loc[ambig_mask, "family"].value_counts().to_dict()
    )

    # Exact feature-vector byte duplicates
    x_hashes, raw_x_dups = compute_feature_hashes(X)
    enriched_dups = []
    for d in raw_x_dups:
        e_id = d["earliest_sample_id"]
        d_id = d["duplicate_sample_id"]
        enriched_dups.append(
            {
                "earliest_sample_id": e_id,
                "duplicate_sample_id": d_id,
                "earliest_sha": str(meta.iloc[e_id]["sha"]),
                "duplicate_sha": str(meta.iloc[d_id]["sha"]),
                "earliest_timestamp": ts_utc.iloc[e_id].isoformat(),
                "duplicate_timestamp": ts_utc.iloc[d_id].isoformat(),
                "earliest_family": str(meta.iloc[e_id]["family"]) or "benign",
                "duplicate_family": str(meta.iloc[d_id]["family"]) or "benign",
                "binary_label": int(y[e_id]),
                "x_hash": d["x_hash"],
            }
        )

    unique_y, counts_y = np.unique(y, return_counts=True)
    y_counts = {int(k): int(v) for k, v in zip(unique_y, counts_y)}

    raw_report = {
        "npz": {
            "path": str(npz_path),
            "X_shape": list(X.shape),
            "X_dtype": str(X.dtype),
            "X_nan_count": nan_count,
            "X_inf_count": inf_count,
            "X_min": float(X.min()),
            "X_max": float(X.max()),
            "y_shape": list(y.shape),
            "y_dtype": str(y.dtype),
            "y_counts": y_counts,
        },
        "metadata": {
            "path": str(meta_path),
            "num_rows": int(len(meta)),
            "unique_sha_count": int(sha_series.nunique()),
            "naive_timestamp_count": naive_ts_count,
            "nat_count": nat_count,
            "pre_2019_08_benign_count": pre_timeline_benign,
            "pre_2019_08_malware_count": pre_timeline_malware,
            "raw_unique_malware_families": int(mal_fam_raw.nunique()),
            "case_folded_unique_malware_families": int(mal_fam_raw.str.lower().nunique()),
            "ambiguous_family_rows_total": int(ambig_mask.sum()),
            "ambiguous_family_breakdown": {str(k): int(v) for k, v in ambig_breakdown.items()},
            "non_sha256_count": len(non_sha256_rows),
            "non_sha256_rows": non_sha256_rows,
        },
        "malware_category": {
            "path": str(cat_path),
            "num_rows": int(len(cat)),
            "unique_sha256_count": int(cat["sha256"].nunique()),
            "overlap_with_malware": cat_overlap_malware,
            "overlap_with_benign": cat_overlap_benign,
        },
        "exact_feature_duplicates": {
            "duplicate_pair_count": len(enriched_dups),
            "pairs": enriched_dups,
        },
    }
    return raw_report, x_hashes, y, meta


def audit_single_manifest(
    manifest_path: Path,
    x_hashes: list[str],
    y: np.ndarray,
    meta: pd.DataFrame,
    feature_version: str,
) -> dict[str, Any]:
    """Audit one generated manifest for schema, ID validity, zero overlap, and chronological order."""
    df = pd.read_csv(manifest_path, dtype={"sha256": str, "timestamp": str, "family": str, "split": str, "feature_version": str}, keep_default_na=False)
    if list(df.columns) != MANDATORY_COLUMNS:
        raise ValueError(f"{manifest_path}: expected columns {MANDATORY_COLUMNS}, got {list(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{manifest_path}: manifest is empty")

    # Null / empty checks
    for col in MANDATORY_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"{manifest_path}: NaN detected in column {col}")
        if df[col].dtype == object and (df[col].str.strip() == "").any():
            raise ValueError(f"{manifest_path}: empty string detected in column {col}")

    sample_ids = df["sample_id"].to_numpy(dtype=np.int64)
    if (sample_ids < 0).any() or (sample_ids >= len(y)).any():
        raise ValueError(f"{manifest_path}: sample_id out of valid range [0, {len(y) - 1}]")
    if df["sample_id"].nunique() != len(df):
        raise ValueError(f"{manifest_path}: duplicate sample_id values detected")

    # Alignment with raw metadata & npz
    if not (df["sha256"].to_numpy() == meta["sha"].iloc[sample_ids].to_numpy()).all():
        raise ValueError(f"{manifest_path}: sha256 mismatch against bodmas_metadata.csv")
    if not (df["binary_label"].to_numpy(dtype=np.int64) == y[sample_ids]).all():
        raise ValueError(f"{manifest_path}: binary_label mismatch against bodmas.npz['y']")
    if not df["sha256"].str.match(SHA256_RE).all():
        raise ValueError(f"{manifest_path}: non-64-hex sha256 present in manifest")
    if not (df["feature_version"] == feature_version).all():
        raise ValueError(f"{manifest_path}: unexpected feature_version values")

    # Zero SHA-256 duplicates / cross-split / cross-window overlap
    if df["sha256"].nunique() != len(df):
        raise ValueError(f"{manifest_path}: duplicate sha256 values detected")

    # Zero x_hash duplicates / cross-split / cross-window overlap
    df_xhash = pd.Series([x_hashes[i] for i in sample_ids], index=df.index)
    if df_xhash.nunique() != len(df):
        raise ValueError(f"{manifest_path}: duplicate feature-vector hashes (x_hash) detected")

    # Explicit cross-split & cross-window overlap counts
    splits = ["train", "val", "test"]
    if not set(df["split"].unique()).issubset(set(splits)):
        raise ValueError(f"{manifest_path}: unexpected split values {set(df['split'].unique())}")

    sha_by_split = {s: set(df.loc[df["split"] == s, "sha256"]) for s in splits}
    xhash_by_split = {s: set(df_xhash[df["split"] == s]) for s in splits}
    cross_split_sha_overlap = (
        len(sha_by_split["train"] & sha_by_split["val"])
        + len(sha_by_split["train"] & sha_by_split["test"])
        + len(sha_by_split["val"] & sha_by_split["test"])
    )
    cross_split_xhash_overlap = (
        len(xhash_by_split["train"] & xhash_by_split["val"])
        + len(xhash_by_split["train"] & xhash_by_split["test"])
        + len(xhash_by_split["val"] & xhash_by_split["test"])
    )
    if cross_split_sha_overlap != 0 or cross_split_xhash_overlap != 0:
        raise ValueError(
            f"{manifest_path}: cross-split overlap sha={cross_split_sha_overlap}, xhash={cross_split_xhash_overlap}"
        )

    windows = sorted(df["window"].unique().tolist())
    seen_win_shas: set[str] = set()
    seen_win_xhash: set[str] = set()
    cross_window_sha_overlap = 0
    cross_window_xhash_overlap = 0
    for w in windows:
        w_mask = df["window"] == w
        w_shas = set(df.loc[w_mask, "sha256"])
        w_xh = set(df_xhash[w_mask])
        cross_window_sha_overlap += len(seen_win_shas & w_shas)
        cross_window_xhash_overlap += len(seen_win_xhash & w_xh)
        seen_win_shas |= w_shas
        seen_win_xhash |= w_xh
    if cross_window_sha_overlap != 0 or cross_window_xhash_overlap != 0:
        raise ValueError(
            f"{manifest_path}: cross-window overlap sha={cross_window_sha_overlap}, xhash={cross_window_xhash_overlap}"
        )

    # Chronological monotonicity across windows
    ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df_ts = df.assign(_ts=ts)
    for w_prev, w_next in zip(windows[:-1], windows[1:]):
        max_prev = df_ts.loc[df_ts["window"] == w_prev, "_ts"].max()
        min_next = df_ts.loc[df_ts["window"] == w_next, "_ts"].min()
        if not (max_prev < min_next):
            raise ValueError(
                f"{manifest_path}: window {w_prev} max_ts ({max_prev}) >= window {w_next} min_ts ({min_next})"
            )

    # Within-(window, family) chronological split order: max(train) <= min(val) <= max(val) <= min(test)
    within_group_violations = 0
    for (_, _), grp in df_ts.groupby(["window", "family"], sort=False):
        t_tr = grp.loc[grp["split"] == "train", "_ts"]
        t_va = grp.loc[grp["split"] == "val", "_ts"]
        t_te = grp.loc[grp["split"] == "test", "_ts"]
        if len(t_tr) == 0 or len(t_va) == 0 or len(t_te) == 0:
            raise ValueError(f"{manifest_path}: empty split inside group")
        if t_tr.max() > t_va.min() or t_va.max() > t_te.min():
            within_group_violations += 1
    if within_group_violations != 0:
        raise ValueError(f"{manifest_path}: {within_group_violations} within-(window, family) chronological violations")

    return {
        "manifest": manifest_path.name,
        "num_rows": int(len(df)),
        "num_windows": len(windows),
        "num_classes": int(df["family"].nunique()),
        "unique_sample_ids": int(df["sample_id"].nunique()),
        "unique_sha256": int(df["sha256"].nunique()),
        "unique_x_hashes": int(df_xhash.nunique()),
        "cross_split_sha256_overlap": cross_split_sha_overlap,
        "cross_split_xhash_overlap": cross_split_xhash_overlap,
        "cross_window_sha256_overlap": cross_window_sha_overlap,
        "cross_window_xhash_overlap": cross_window_xhash_overlap,
        "chronological_window_monotonic": True,
        "within_group_split_monotonic": True,
        "split_counts": {s: int((df["split"] == s).sum()) for s in splits},
    }


def run_audit(config_path: str | Path, audit_manifests: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    raw_report, x_hashes, y, meta = audit_raw_bodmas(cfg)

    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    repo_dir = Path(cfg["paths"]["repo_output_dir"])
    week3_dir.mkdir(parents=True, exist_ok=True)
    repo_dir.mkdir(parents=True, exist_ok=True)

    manifest_results: dict[str, Any] = {}
    scenario_cfgs = cfg["scenarios"]
    all_exist = all(
        (week3_dir / sc["manifest_filename"]).exists() and (repo_dir / sc["manifest_filename"]).exists()
        for sc in scenario_cfgs.values()
    )

    if audit_manifests and not all_exist:
        missing = [
            sc["manifest_filename"]
            for sc in scenario_cfgs.values()
            if not ((week3_dir / sc["manifest_filename"]).exists() and (repo_dir / sc["manifest_filename"]).exists())
        ]
        raise FileNotFoundError(f"Missing manifests for post-manifest audit: {missing}")

    if all_exist:
        for sc_name, sc_cfg in scenario_cfgs.items():
            fname = sc_cfg["manifest_filename"]
            w3_path = week3_dir / fname
            rp_path = repo_dir / fname
            w3_res = audit_single_manifest(w3_path, x_hashes, y, meta, cfg["feature_version"])
            rp_res = audit_single_manifest(rp_path, x_hashes, y, meta, cfg["feature_version"])
            if w3_res != rp_res:
                raise ValueError(f"Week3 vs RAM-Mal manifest mismatch for {fname}")
            manifest_results[sc_name] = w3_res

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": cfg["dataset_name"],
        "feature_version": cfg["feature_version"],
        "raw_audit": raw_report,
        "manifest_audit_executed": bool(manifest_results),
        "manifest_audits": manifest_results,
    }

    for out_dir in (week3_dir, repo_dir):
        out_path = out_dir / "sha256_audit_report.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw BODMAS integrity and manifest SHA-256 non-leakage.")
    parser.add_argument("--config", type=str, default="configs/dataset_bodmas.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--audit-manifests",
        action="store_true",
        help="Require all 4 generated manifests to exist and audit them for zero leakage.",
    )
    args = parser.parse_args()
    report = run_audit(args.config, audit_manifests=args.audit_manifests)
    raw = report["raw_audit"]
    print(
        f"[audit_sha] Raw X={raw['npz']['X_shape']} {raw['npz']['X_dtype']}, "
        f"non_sha256={raw['metadata']['non_sha256_count']}, "
        f"exact_x_dup_pairs={raw['exact_feature_duplicates']['duplicate_pair_count']}, "
        f"manifests_audited={report['manifest_audit_executed']}"
    )


if __name__ == "__main__":
    main()
