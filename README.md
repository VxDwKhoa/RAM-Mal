# RAM-Mal

**Resource-Aware Continual Malware Classification under Joint Class- and Domain-Incremental Drift**

This repository contains the reproducible Week 3 BODMAS data pipeline, leakage-free preprocessing, temporal manifests, and verification suite for **RAM-Mal**, following `Huong_dan_nghien_cuu_RAM-Mal_16_tuan.pdf` (Sections 3.1–3.2, 9.2, Week 3, 15.1).

## Repository Layout

```text
RAM-Mal/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   └── dataset_bodmas.yaml          # Single source of truth for BODMAS split & preprocessing
├── data/
│   ├── __init__.py
│   ├── audit_sha.py                 # Raw integrity, SHA-256 format, exact X[i] dedup & manifest audit
│   ├── bodmas_manifest.py           # Deterministic chronological manifests & summary reports
│   ├── preprocessing.py             # Leakage-free float64 StandardScaler fit on (W0, train) only
│   └── dataset.py                   # PyTorch Dataset & DataLoader builders indexed by sample_id
├── tests/
│   ├── __init__.py
│   └── test_data_split.py           # Automated pytest leakage & invariant suite
├── manifest_joint_cil_dil_main.csv  # 10 windows, 40 families + benign
├── manifest_joint_cil_dil_pilot.csv # 5 windows, 18 families + benign
├── manifest_pure_cil.csv            # 10 windows, 50 strictly class-disjoint families
├── manifest_pure_dil.csv            # 10 windows, 18 persistent families + benign
├── label_mapping.json               # Deterministic class-ID mappings per scenario
├── sha256_audit_report.json         # Raw & post-manifest SHA-256 + feature-hash audit report
├── timeline_family_stats.csv        # Per-scenario, per-window sample & family counts
└── dataset_summary.md               # Policy documentation, exclusion counts, and stats
```

> **Storage Separation:** Raw `bodmas.npz` (`D:\SOICT\RAM-Mal\BODMAS\`) is never duplicated or committed. Fitted scaler artifacts (`scaler_init_<scenario>.pkl`) are written strictly to `D:\SOICT\RAM-Mal\Week3\` and excluded from Git via `.gitignore`. No malware binaries are stored or distributed.

## Week 3 BODMAS Split & Leakage-Free Policy

1. **Timeline Alignment (`2019-08-01` .. `2020-09-30` UTC):**
   - Excludes `10,731` pre-`2019-08-01` benign samples (`2007-01..2019-07`, where zero malware exists).
   - Excludes `7` benign entries whose `sha` is `VirusShare_<32-hex-MD5>` rather than 64-hex SHA-256.
   - Excludes `8` ambiguous malware labels (`Unknown`: 5, `unknown`: 2, `generic`: 1).
   - Deduplicates exact `X[i]` feature-vector byte collisions keeping earliest `sample_id` (TESSERACT rule).
2. **Chronological Windows & Within-Window Splits:**
   - **10-window grid (`W0..W9`):** `W0: 2019-08..09`, `W1: 2019-10..11`, `W2: 2019-12`, `W3: 2020-01`, `W4: 2020-02`, `W5: 2020-03`, `W6: 2020-04`, `W7: 2020-05`, `W8: 2020-06..07`, `W9: 2020-08..09`.
   - **5-window Pilot grid (`P0..P4`):** `P0: 2019-08..10`, `P1: 2019-11..2020-01`, `P2: 2020-02..04`, `P3: 2020-05..07`, `P4: 2020-08..09`.
   - Within each `(window, family)` group, samples are sorted by `(timestamp_utc, sample_id)` and split `70% train / 15% val / 15% test` (preventing midnight-tie collapse while keeping timestamps monotonically non-decreasing).
3. **Leakage-Free Preprocessing:**
   - `StandardScaler` is fit in `np.float64` strictly on `(window == 0) & (split == 'train')` for each scenario (preventing `float32` accumulation drift and handling zero-variance columns safely).

## Reproduction Commands

```powershell
# 1. Raw BODMAS integrity & SHA-256 / feature-hash audit
python -m data.audit_sha --config configs/dataset_bodmas.yaml

# 2. Generate all 4 manifests, label_mapping.json, timeline_family_stats.csv, dataset_summary.md
python -m data.bodmas_manifest --config configs/dataset_bodmas.yaml

# 3. Fit leakage-free initial-window StandardScalers (saved to Week3/ only)
python -m data.preprocessing --config configs/dataset_bodmas.yaml

# 4. Run post-manifest SHA-256 & feature-hash leakage audit
python -m data.audit_sha --config configs/dataset_bodmas.yaml --audit-manifests

# 5. Execute unit test suite
python -m pytest -v tests/test_data_split.py
```
