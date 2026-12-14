"""Deterministic, leakage-free BODMAS manifest generator for Week 3 scenarios."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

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


def detect_exact_feature_duplicates(X: np.ndarray) -> set[int]:
    """Return set of duplicate sample_ids (keeping earliest appearance per TESSERACT rule)."""
    seen: dict[str, int] = {}
    dup_ids: set[int] = set()
    for idx in range(X.shape[0]):
        h = hashlib.sha256(X[idx].tobytes()).hexdigest()
        if h in seen:
            dup_ids.add(idx)
        else:
            seen[h] = idx
    return dup_ids


def load_and_filter_bodmas(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load BODMAS raw files and apply deterministic, documented exclusions."""
    paths = cfg["paths"]
    npz = np.load(paths["npz_path"], allow_pickle=False)
    X = npz["X"]
    y = npz["y"]
    meta = pd.read_csv(paths["metadata_path"], dtype=str, keep_default_na=False)

    if len(meta) != len(y) or len(X) != len(y):
        raise ValueError("Row count mismatch between bodmas.npz and bodmas_metadata.csv")

    df = meta.copy()
    df["sample_id"] = np.arange(len(df), dtype=np.int64)
    df["sha256"] = df["sha"].str.strip()
    df["binary_label"] = y.astype(np.int64)
    df["ts_utc"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df["family_clean"] = df["family"].str.strip().str.lower()

    dup_x_ids = detect_exact_feature_duplicates(X)

    start_utc = pd.Timestamp(cfg["timeline"]["start_utc"])
    end_utc = pd.Timestamp(cfg["timeline"]["end_utc"])
    excluded_fams = {f.lower() for f in cfg["timeline"]["excluded_families"]}

    pre_timeline_mask = df["ts_utc"] < start_utc
    post_timeline_mask = df["ts_utc"] > end_utc
    non_sha256_mask = ~df["sha256"].str.match(SHA256_RE)
    ambig_family_mask = (df["binary_label"] == 1) & df["family_clean"].isin(excluded_fams)
    dup_x_mask = df["sample_id"].isin(dup_x_ids)

    keep_mask = (
        (~pre_timeline_mask)
        & (~post_timeline_mask)
        & (~non_sha256_mask)
        & (~ambig_family_mask)
        & (~dup_x_mask)
    )

    # Count how many dup_x rows remained after timeline/sha/family filtering
    dup_x_after_other_filters = int(
        (dup_x_mask & (~pre_timeline_mask) & (~post_timeline_mask) & (~non_sha256_mask) & (~ambig_family_mask)).sum()
    )

    filtered = df.loc[keep_mask].copy()
    filtered["family"] = np.where(
        filtered["binary_label"] == 0,
        "benign",
        filtered["family_clean"],
    )
    filtered["year_month"] = filtered["ts_utc"].dt.strftime("%Y-%m")
    filtered["timestamp_iso"] = filtered["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    exclusion_stats = {
        "raw_total": int(len(df)),
        "raw_benign": int((df["binary_label"] == 0).sum()),
        "raw_malware": int((df["binary_label"] == 1).sum()),
        "excluded_pre_timeline_benign": int(pre_timeline_mask.sum()),
        "excluded_post_timeline": int(post_timeline_mask.sum()),
        "excluded_non_sha256_virusshare": int(non_sha256_mask.sum()),
        "excluded_ambiguous_families": int(ambig_family_mask.sum()),
        "excluded_exact_x_duplicates_raw": int(dup_x_mask.sum()),
        "excluded_exact_x_duplicates_post_filter": dup_x_after_other_filters,
        "clean_pool_total": int(len(filtered)),
        "clean_pool_benign": int((filtered["binary_label"] == 0).sum()),
        "clean_pool_malware": int((filtered["binary_label"] == 1).sum()),
    }
    return filtered, exclusion_stats


def assign_chronological_splits(
    df_scenario: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    feature_version: str,
) -> pd.DataFrame:
    """Sort each (window, family) by (ts_utc, sample_id) and assign deterministic train/val/test."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    df_sorted = df_scenario.sort_values(
        by=["window", "family", "ts_utc", "sample_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).copy()

    splits = np.empty(len(df_sorted), dtype=object)
    start_pos = 0
    for (_, _), grp in df_sorted.groupby(["window", "family"], sort=False):
        n = len(grp)
        if n < 3:
            raise ValueError(
                f"Group has only {n} samples (< 3), cannot form non-empty train/val/test splits."
            )
        train_end = min(n - 2, max(1, int(round(n * train_ratio))))
        val_end = min(n - 1, max(train_end + 1, int(round(n * (train_ratio + val_ratio)))))
        splits[start_pos : start_pos + train_end] = "train"
        splits[start_pos + train_end : start_pos + val_end] = "val"
        splits[start_pos + val_end : start_pos + n] = "test"
        start_pos += n

    df_sorted["split"] = splits
    df_sorted["feature_version"] = feature_version

    out = pd.DataFrame(
        {
            "sample_id": df_sorted["sample_id"].astype(np.int64),
            "sha256": df_sorted["sha256"].astype(str),
            "timestamp": df_sorted["timestamp_iso"].astype(str),
            "family": df_sorted["family"].astype(str),
            "binary_label": df_sorted["binary_label"].astype(np.int64),
            "window": df_sorted["window"].astype(np.int64),
            "split": df_sorted["split"].astype(str),
            "feature_version": df_sorted["feature_version"].astype(str),
        }
    )
    out = out.sort_values(by=["window", "sample_id"], kind="mergesort").reset_index(drop=True)
    return out[MANDATORY_COLUMNS]


def build_joint_cil_dil_manifest(
    pool: pd.DataFrame,
    sc_cfg: dict[str, Any],
    grid_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    feature_version: str,
) -> pd.DataFrame:
    """Build Joint CIL-DIL manifest (Main or Pilot) with base + scheduled emerging families + benign."""
    month_map = grid_cfg["month_to_window"]
    df = pool.copy()
    df["window"] = df["year_month"].map(month_map).astype(np.int64)

    min_support = int(sc_cfg["min_cell_support"])
    base_families = [f.lower() for f in sc_cfg["base_families"]]
    emerging_schedule: dict[int, list[str]] = {
        int(k): [f.lower() for f in v] for k, v in sc_cfg["emerging_schedule"].items()
    }

    activation_window: dict[str, int] = {f: 0 for f in base_families}
    for w_start, fams in emerging_schedule.items():
        for f in fams:
            if f in activation_window:
                raise ValueError(f"Duplicate family '{f}' in Joint CIL-DIL config")
            activation_window[f] = w_start

    selected_parts = []
    if sc_cfg.get("include_benign", True):
        selected_parts.append(df[df["family"] == "benign"])

    mal_df = df[df["family"].isin(activation_window.keys())].copy()
    for fam, t0 in activation_window.items():
        fam_df = mal_df[(mal_df["family"] == fam) & (mal_df["window"] >= t0)]
        counts_by_w = fam_df.groupby("window").size()
        if counts_by_w.get(t0, 0) < min_support:
            raise ValueError(
                f"Emerging/base family '{fam}' has < {min_support} samples in activation window {t0}: "
                f"{counts_by_w.get(t0, 0)}"
            )
        valid_windows = counts_by_w[counts_by_w >= min_support].index
        if t0 == 0 and len(valid_windows) != grid_cfg["num_windows"]:
            raise ValueError(
                f"Base family '{fam}' missing support >= {min_support} in some windows: {counts_by_w.to_dict()}"
            )
        selected_parts.append(fam_df[fam_df["window"].isin(valid_windows)])

    combined = pd.concat(selected_parts, ignore_index=True)
    return assign_chronological_splits(
        combined,
        split_cfg["train_ratio"],
        split_cfg["val_ratio"],
        split_cfg["test_ratio"],
        feature_version,
    )


def build_pure_cil_manifest(
    pool: pd.DataFrame,
    sc_cfg: dict[str, Any],
    grid_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    feature_version: str,
) -> pd.DataFrame:
    """Build strictly class-disjoint Pure CIL manifest via optimal bipartite family-to-window assignment."""
    month_map = grid_cfg["month_to_window"]
    num_windows = int(grid_cfg["num_windows"])
    fams_per_win = int(sc_cfg["families_per_window"])
    min_support = int(sc_cfg["min_cell_support"])

    df = pool[pool["binary_label"] == 1].copy()
    df["window"] = df["year_month"].map(month_map).astype(np.int64)

    piv = df.pivot_table(
        index="family", columns="window", values="sample_id", aggfunc="count", fill_value=0
    )
    # Deterministic alphabetical row ordering
    piv = piv.sort_index()
    eligible_fams = piv.index[piv.max(axis=1) >= min_support].tolist()

    total_slots = num_windows * fams_per_win
    cost = np.full((len(eligible_fams), total_slots), 1e9, dtype=np.float64)
    for r, fam in enumerate(eligible_fams):
        for w in range(num_windows):
            cnt = int(piv.loc[fam, w]) if w in piv.columns else 0
            if cnt >= min_support:
                for slot in range(fams_per_win):
                    cost[r, w * fams_per_win + slot] = -float(cnt)

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned_pairs: list[tuple[str, int]] = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] >= 1e8:
            raise ValueError("Failed to find feasible disjoint assignment for Pure CIL.")
        assigned_pairs.append((eligible_fams[r], int(c // fams_per_win)))

    if len(assigned_pairs) != total_slots:
        raise ValueError(f"Expected {total_slots} Pure CIL families, got {len(assigned_pairs)}")

    selected_parts = [
        df[(df["family"] == fam) & (df["window"] == w)] for fam, w in assigned_pairs
    ]
    combined = pd.concat(selected_parts, ignore_index=True)
    return assign_chronological_splits(
        combined,
        split_cfg["train_ratio"],
        split_cfg["val_ratio"],
        split_cfg["test_ratio"],
        feature_version,
    )


def build_pure_dil_manifest(
    pool: pd.DataFrame,
    sc_cfg: dict[str, Any],
    grid_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    feature_version: str,
) -> pd.DataFrame:
    """Build Pure DIL manifest with fixed class set across all windows."""
    month_map = grid_cfg["month_to_window"]
    num_windows = int(grid_cfg["num_windows"])
    min_support = int(sc_cfg["min_cell_support"])
    fixed_fams = [f.lower() for f in sc_cfg["fixed_families"]]

    df = pool.copy()
    df["window"] = df["year_month"].map(month_map).astype(np.int64)

    allowed = set(fixed_fams)
    if sc_cfg.get("include_benign", True):
        allowed.add("benign")

    sub = df[df["family"].isin(allowed)].copy()
    counts = sub.groupby(["family", "window"]).size()
    for fam in sorted(allowed):
        for w in range(num_windows):
            c = int(counts.get((fam, w), 0))
            if c < min_support:
                raise ValueError(
                    f"Pure DIL class '{fam}' has only {c} (< {min_support}) samples in window {w}"
                )

    return assign_chronological_splits(
        sub,
        split_cfg["train_ratio"],
        split_cfg["val_ratio"],
        split_cfg["test_ratio"],
        feature_version,
    )


def build_label_mapping_entry(manifest: pd.DataFrame) -> dict[str, Any]:
    """Create deterministic label mapping ordered by (first_window, family), with 0='benign' if present."""
    has_benign = bool((manifest["family"] == "benign").any())
    mal = manifest[manifest["family"] != "benign"]
    first_win = mal.groupby("family")["window"].min().to_dict()
    ordered_mal = sorted(first_win.keys(), key=lambda f: (int(first_win[f]), f))

    class_to_id: dict[str, int] = {}
    first_window_map: dict[str, int] = {}
    if has_benign:
        class_to_id["benign"] = 0
        first_window_map["benign"] = int(manifest.loc[manifest["family"] == "benign", "window"].min())
        offset = 1
    else:
        offset = 0

    for idx, fam in enumerate(ordered_mal):
        class_to_id[fam] = offset + idx
        first_window_map[fam] = int(first_win[fam])

    id_to_class = {str(v): k for k, v in class_to_id.items()}
    return {
        "has_benign": has_benign,
        "num_classes": len(class_to_id),
        "class_to_id": class_to_id,
        "id_to_class": id_to_class,
        "first_window": first_window_map,
    }


def compute_timeline_stats(
    scenario_name: str,
    manifest: pd.DataFrame,
    window_labels: dict[Any, str],
) -> list[dict[str, Any]]:
    """Compute per-window family/sample stats for timeline_family_stats.csv."""
    rows: list[dict[str, Any]] = []
    seen_malware_fams: set[str] = set()
    for w in sorted(manifest["window"].unique().tolist()):
        w_df = manifest[manifest["window"] == w]
        w_mal_fams = set(w_df.loc[w_df["binary_label"] == 1, "family"].unique())
        new_fams = w_mal_fams - seen_malware_fams
        old_fams = w_mal_fams & seen_malware_fams
        seen_malware_fams |= w_mal_fams

        w_label = window_labels.get(w, window_labels.get(str(w), f"W{w}"))
        rows.append(
            {
                "scenario": scenario_name,
                "window": int(w),
                "window_months": str(w_label),
                "total_samples": int(len(w_df)),
                "benign_samples": int((w_df["binary_label"] == 0).sum()),
                "malware_samples": int((w_df["binary_label"] == 1).sum()),
                "new_families": int(len(new_fams)),
                "old_families": int(len(old_fams)),
                "total_families": int(len(w_mal_fams)),
                "train_count": int((w_df["split"] == "train").sum()),
                "val_count": int((w_df["split"] == "val").sum()),
                "test_count": int((w_df["split"] == "test").sum()),
            }
        )
    return rows


def render_dataset_summary(
    cfg: dict[str, Any],
    exclusion_stats: dict[str, int],
    manifests: dict[str, pd.DataFrame],
    label_mappings: dict[str, dict[str, Any]],
    stats_df: pd.DataFrame,
) -> str:
    """Render human-readable dataset_summary.md."""
    lines = [
        "# BODMAS Week 3 Dataset & Split Summary",
        "",
        f"- **Dataset**: `{cfg['dataset_name']}`",
        f"- **Feature Version**: `{cfg['feature_version']}` (`dim = {cfg['feature_dim']}`)",
        f"- **Timeline Scope**: `{cfg['timeline']['start_utc']}` .. `{cfg['timeline']['end_utc']}`",
        f"- **Random Seed**: `{cfg['seed']}` (fully deterministic chronological + `sample_id` ordering)",
        f"- **Within-Window Split**: `{cfg['split_policy']['train_ratio']:.0%} train` / `{cfg['split_policy']['val_ratio']:.0%} val` / `{cfg['split_policy']['test_ratio']:.0%} test` per `(window, family)` sorted by `(timestamp_utc, sample_id)`",
        f"- **Preprocessing**: `{cfg['preprocessing']['scaler']}` fit strictly on `window == {cfg['preprocessing']['fit_on_window']}` & `split == '{cfg['preprocessing']['fit_on_split']}'` in `{cfg['preprocessing']['dtype']}`",
        "",
        "## 1. Raw Corpus & Exclusion Audit",
        "",
        f"| Metric | Count |",
        f"|---|---|",
        f"| Raw `bodmas.npz` / metadata rows | {exclusion_stats['raw_total']:,} ({exclusion_stats['raw_benign']:,} benign, {exclusion_stats['raw_malware']:,} malware) |",
        f"| Excluded pre-`2019-08-01` benign (`2007-01..2019-07`) | {exclusion_stats['excluded_pre_timeline_benign']:,} |",
        f"| Excluded non-64-hex `VirusShare_<MD5>` benign | {exclusion_stats['excluded_non_sha256_virusshare']:,} |",
        f"| Excluded ambiguous malware (`Unknown`, `unknown`, `generic`) | {exclusion_stats['excluded_ambiguous_families']:,} |",
        f"| Excluded exact `X[i]` duplicates (raw / post-filter) | {exclusion_stats['excluded_exact_x_duplicates_raw']:,} / {exclusion_stats['excluded_exact_x_duplicates_post_filter']:,} |",
        f"| Clean eligible BODMAS pool (`2019-08..2020-09`) | {exclusion_stats['clean_pool_total']:,} ({exclusion_stats['clean_pool_benign']:,} benign, {exclusion_stats['clean_pool_malware']:,} malware) |",
        "",
        "## 2. Scenario Overview",
        "",
        "| Scenario | Manifest | Windows | Malware Families | Benign Included | Total Rows | Train / Val / Test |",
        "|---|---|---:|---:|---|---:|---|",
    ]

    for sc_name, df in manifests.items():
        fname = cfg["scenarios"][sc_name]["manifest_filename"]
        lm = label_mappings[sc_name]
        n_mal_fams = lm["num_classes"] - (1 if lm["has_benign"] else 0)
        n_tr = int((df["split"] == "train").sum())
        n_va = int((df["split"] == "val").sum())
        n_te = int((df["split"] == "test").sum())
        lines.append(
            f"| `{sc_name}` | `{fname}` | {df['window'].nunique()} | {n_mal_fams} | "
            f"{'Yes (`0: benign`)' if lm['has_benign'] else 'No (malware-only)'} | {len(df):,} | "
            f"{n_tr:,} / {n_va:,} / {n_te:,} |"
        )

    lines.extend(["", "## 3. Per-Window Statistics", ""])
    for sc_name in manifests.keys():
        sub = stats_df[stats_df["scenario"] == sc_name]
        lines.append(f"### `{sc_name}`")
        lines.append("")
        lines.append(
            "| Window | Months | Total | Benign | Malware | New Fam | Old Fam | Active Fam | Train | Val | Test |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['window']} | {r['window_months']} | {r['total_samples']:,} | {r['benign_samples']:,} | "
                f"{r['malware_samples']:,} | {r['new_families']} | {r['old_families']} | {r['total_families']} | "
                f"{r['train_count']:,} | {r['val_count']:,} | {r['test_count']:,} |"
            )
        lines.append("")

    return "\n".join(lines)


def generate_all_manifests(config_path: str | Path) -> dict[str, pd.DataFrame]:
    cfg = load_config(config_path)
    pool, exclusion_stats = load_and_filter_bodmas(cfg)

    week3_dir = Path(cfg["paths"]["week3_output_dir"])
    repo_dir = Path(cfg["paths"]["repo_output_dir"])
    week3_dir.mkdir(parents=True, exist_ok=True)
    repo_dir.mkdir(parents=True, exist_ok=True)

    grids = cfg["window_grids"]
    split_cfg = cfg["split_policy"]
    fver = cfg["feature_version"]

    manifests: dict[str, pd.DataFrame] = {}
    label_mappings: dict[str, dict[str, Any]] = {}
    all_stats_rows: list[dict[str, Any]] = []

    for sc_name, sc_cfg in cfg["scenarios"].items():
        grid_cfg = grids[sc_cfg["grid"]]
        if sc_name in ("joint_cil_dil_main", "joint_cil_dil_pilot"):
            df_m = build_joint_cil_dil_manifest(pool, sc_cfg, grid_cfg, split_cfg, fver)
        elif sc_name == "pure_cil":
            df_m = build_pure_cil_manifest(pool, sc_cfg, grid_cfg, split_cfg, fver)
        elif sc_name == "pure_dil":
            df_m = build_pure_dil_manifest(pool, sc_cfg, grid_cfg, split_cfg, fver)
        else:
            raise ValueError(f"Unknown scenario: {sc_name}")

        manifests[sc_name] = df_m
        label_mappings[sc_name] = build_label_mapping_entry(df_m)
        all_stats_rows.extend(compute_timeline_stats(sc_name, df_m, grid_cfg["window_labels"]))

    stats_df = pd.DataFrame(all_stats_rows)
    summary_md = render_dataset_summary(cfg, exclusion_stats, manifests, label_mappings, stats_df)

    # Save all deliverables to BOTH Week3/ and RAM-Mal/
    for out_dir in (week3_dir, repo_dir):
        for sc_name, df_m in manifests.items():
            fname = cfg["scenarios"][sc_name]["manifest_filename"]
            df_m.to_csv(out_dir / fname, index=False)

        with open(out_dir / "label_mapping.json", "w", encoding="utf-8") as f:
            json.dump(label_mappings, f, indent=2)

        stats_df.to_csv(out_dir / "timeline_family_stats.csv", index=False)

        with open(out_dir / "dataset_summary.md", "w", encoding="utf-8") as f:
            f.write(summary_md)

    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leakage-free BODMAS manifests for all 4 scenarios.")
    parser.add_argument("--config", type=str, default="configs/dataset_bodmas.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    manifests = generate_all_manifests(args.config)
    for sc_name, df_m in manifests.items():
        print(
            f"[bodmas_manifest] {sc_name}: rows={len(df_m)}, "
            f"windows={df_m['window'].nunique()}, classes={df_m['family'].nunique()}"
        )


if __name__ == "__main__":
    main()
