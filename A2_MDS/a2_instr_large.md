# IRE-A2: End-to-End Pipeline Instructions for Large Datasets

This document provides complete instructions for downloading, preprocessing, re-ranking, and generating official Codabench competition submissions for the large datasets (**MIND-large** and **EB-NeRD-large**).

---

## 1. Environment & Prerequisites

### Working Directory
All commands must be executed from the `IRE-A1` project root:
```bash
cd /home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1
```

### Python Environment
Activate the project conda environment and set `PYTHONPATH`:
```bash
conda activate .env
export PYTHONPATH=.
```

### Hardware & Resource Recommendations
- **RAM**: $\ge 16\text{ GB}$ recommended (streaming parquet readers are used to prevent out-of-memory errors).
- **Disk Space**: $\ge 30\text{ GB}$ free disk space for raw archives, uncompressed TSVs, and parquet outputs.
- **GPU**: NVIDIA CUDA GPU (e.g., RTX 3050 6GB or higher) for vectorized user embedding pooling and candidate scoring.

---

## 2. Step-by-Step Large Dataset Pipeline

### Step 1: Download Large Datasets

#### Option A: Automated CLI Download (Recommended)
```bash
# Downloads both MIND-large testset and EB-NeRD large testset
make download_large
# Or explicitly:
python pipeline/download.py --include-large-test
```

#### Option B: Manual / Fallback Download
If network firewalls block automated scripts, download archives manually into `data/raw/`:

1. **MIND-Large Testset**:
   ```bash
   mkdir -p data/raw/mind/large_test
   wget https://mind201910.blob.core.windows.net/mind/MINDlarge_test.zip -O data/raw/mind/MINDlarge_test.zip
   unzip -q data/raw/mind/MINDlarge_test.zip -d data/raw/mind/large_test/
   # If nested inside a subfolder, hoist files:
   [ -d data/raw/mind/large_test/MINDlarge_test ] && mv data/raw/mind/large_test/MINDlarge_test/* data/raw/mind/large_test/
   ```

2. **EB-NeRD Large Testset**:
   ```bash
   mkdir -p data/raw/ebnerd/testset
   wget https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_testset.zip -O data/raw/ebnerd/ebnerd_testset.zip
   unzip -q data/raw/ebnerd/ebnerd_testset.zip -d data/raw/ebnerd/testset/
   # If nested inside a subfolder, hoist files:
   nested=$(find data/raw/ebnerd/testset -name "behaviors.parquet" | head -n 1)
   [ -n "$nested" ] && [ "$(dirname "$nested")" != "data/raw/ebnerd/testset" ] && mv "$(dirname "$nested")"/* data/raw/ebnerd/testset/
   ```

3. **EB-NeRD Multilingual BERT Embeddings**:
   ```bash
   mkdir -p data/raw/ebnerd/embeddings
   wget https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/artifacts/google_bert_base_multilingual_cased.zip -O data/raw/ebnerd/google_bert_base_multilingual_cased.zip
   unzip -q data/raw/ebnerd/google_bert_base_multilingual_cased.zip -d data/raw/ebnerd/embeddings/
   ```

---

### Step 2: Convert Large Test Datasets to Streaming Parquet

MIND-large testset ships as a massive TSV file (`behaviors.tsv`, ~2.37M rows). Convert it to chunked Parquet using PyArrow/Polars:

```bash
make large_data
# Alternatively:
python pipeline/convert_large_test.py
```
**Artifacts Generated:**
- `data/raw/mind/large_test/behaviors.parquet` (compressed streaming parquet)

---

### Step 3: Train Stage 2 GBDT Re-Ranker Models

In recommendation competition workflows (and standard RecSys practice), the GBDT re-ranker is trained on the representative development/small dataset (where true click feedback labels are available), capturing feature interaction weights, popularity priors, and decay coefficients:

```bash
# Train MIND re-ranker (if not already trained)
python -m reranker.train --dataset mind

# Train EB-NeRD re-ranker (if not already trained)
python -m reranker.train --dataset ebnerd
```
**Models Produced:**
- `data/models/mind_reranker.lgb`
- `data/models/ebnerd_reranker.lgb`

*(Optional Full-Scale Training Note: If full MIND-large train split is available locally, update `paths.train_behaviors` in `config/mind.yaml` to point to the large train parquet and run `python -m reranker.train --dataset mind`).*

---

### Step 4: Generate Codabench Submission Packages

Run the submission generation scripts with the `--reranker` flag. This uses `TwoStagePipeline` to perform vectorized candidate feature extraction, score each candidate with LightGBM, sort predictions, and pack into submission ZIPs:
Run the submission generation scripts with the `--reranker` flag. This uses `TwoStagePipeline.rank_impressions_batch()` to perform vectorized candidate feature extraction, score each candidate with LightGBM, compute 1-based ranks via `rank_predictions_by_score()`, and pack into compliant ZIP archives:

#### 1. Generate MIND Large Predictions
#### 1. Generate MIND Large Predictions (CodaLab / Codabench)
```bash
python -m submission.format_mind --reranker --batch_size 10000
```
- **Input**: `data/raw/mind/large_test/behaviors.parquet` (or `.tsv`)
- **Output File**: `outputs/predictions/predictions_mind_emb_reranked.zip`
- **Internal Content**: `predictions.txt` (Root-level, no subfolders)
- **Format**: `impression_id [rank1,rank2,...]`
- **Internal Content**: `prediction.txt` (**Singular**, required by MIND CodaLab)
- **Format**: `ImpressionID [Rank-of-News1,Rank-of-News2,...,Rank-of-NewsN]`
- **Example**: `24481 [4,1,3,2]`

#### 2. Generate EB-NeRD Large Predictions
#### 2. Generate EB-NeRD Large Predictions (RecSys 2024 / Codabench)
```bash
python -m submission.format_ebnerd --reranker --batch_size 10000
```
- **Input**: `data/raw/ebnerd/testset/behaviors.parquet`
- **Output File**: `outputs/predictions/predictions_ebnerd_emb_reranked.zip`
- **Internal Content**: `predictions.txt` (Root-level, no subfolders)
- **Internal Content**: `predictions.txt` (**Plural**, required by EB-NeRD Codabench)
- **Format**: `impression_id [rank1,rank2,...]`
- **Example**: `139350 [3,2,4,1]`

#### One-Command Submission Target:
```bash
make submit_reranked
```

---

## 3. Verification & Sanity Checks of Submissions

Codabench strictly rejects submissions with structural errors, duplicate ranks, or 0-indexed ranks. Always verify packages prior to upload:
Codabench / CodaLab strictly reject submissions with structural errors, duplicate ranks, 0-indexed ranks, or extra folders. Always verify packages prior to upload:

### Check 1: ZIP Archive Structure
Verify that `predictions.txt` is at the archive root (not inside a nested directory):
Verify that the archive contains ONLY the required prediction file at root (no folders, no `__MACOSX`):
```bash
# MIND: must contain strictly 'prediction.txt' (singular)
unzip -l outputs/predictions/predictions_mind_emb_reranked.zip

# EB-NeRD: must contain strictly 'predictions.txt' (plural)
unzip -l outputs/predictions/predictions_ebnerd_emb_reranked.zip
```
*Expected output: Exactly one entry named `predictions.txt`.*

### Check 2: Row Formatting & Rank Permutation
Inspect the first 5 lines of the unzipped predictions:
```bash
unzip -p outputs/predictions/predictions_mind_emb_reranked.zip predictions.txt | head -n 5
# MIND:
unzip -p outputs/predictions/predictions_mind_emb_reranked.zip prediction.txt | head -n 5

# EB-NeRD:
unzip -p outputs/predictions/predictions_ebnerd_emb_reranked.zip predictions.txt | head -n 5
```
*Format guidelines:*
- Must look like: `1001 [2,1,3,4]`
- Ranks must be a 1-based permutation of `1..K` (1 is highest score, $K$ is lowest).
- No spaces after commas inside brackets (`[1,2,3]`, not `[1, 2, 3]`).
- Must look like: `139350 [3,2,4,1]` or `24481 [4,1,3,2]`
- Continuous integers starting from 1 to $n$ (1 is highest ranking score, $n$ is lowest).
- Row order matches the original test set files exactly (do NOT shuffle).
- No spaces inside brackets (`[1,2,3]`, not `[1, 2, 3]`).

### Check 3: Automated Sanity Test
Run the automated submission test:
Run the automated submission test suite:
```bash
python -m pytest tests/test_submission.py -v
```

---

## 4. Codabench Leaderboard Submission Steps

1. Log in to [Codabench](https://www.codabench.org/).
2. Navigate to the competition page:
   - **MIND News Recommendation Competition**
   - **EB-NeRD RecSys Challenge**
3. Go to the **My Submissions** tab.
4. Upload the respective ZIP files:
   - Upload `outputs/predictions/predictions_mind_emb_reranked.zip` for MIND.
   - Upload `outputs/predictions/predictions_ebnerd_emb_reranked.zip` for EB-NeRD.
5. Monitor evaluation status until it marks `Finished`.
6. Record official leaderboard scores (AUC, MRR, nDCG@5, nDCG@10) and save screenshots for your final report.

---

## 5. Large-Scale Performance & Troubleshooting

| Potential Issue | Root Cause | Solution |
| :--- | :--- | :--- |
| **Out of Memory (OOM) on MIND Large** | Ingesting all 2.37M rows into RAM simultaneously | Use `pipeline/convert_large_test.py` to stream via Polars `iter_slices(batch_size=10000)`. |
| **Submission Timeout on Codabench** | Extra non-prediction files or slow formatting | The `format_mind.py` and `format_ebnerd.py` scripts pre-index embeddings and execute in $<15\text{ minutes}$ locally. |
| **Corrupted Download Archive** | Interrupted download of multi-gigabyte ZIP | Delete the `.zip.tmp` or corrupted `.zip` and re-run with `python pipeline/download.py --include-large-test`. |
| **Missing Article IDs in Test Split** | Cold articles published after train split | `TwoStagePipeline` automatically handles unknown articles by falling back to `global_mean` and default zero popularity. |

