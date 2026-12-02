# IRE-A2: End-to-End Pipeline Instructions for Small Datasets

This document provides complete, reproducible step-by-step instructions for running the entire two-stage news recommendation pipeline on the small development datasets (**MIND-small** and **EB-NeRD-small**).

---

## 1. Environment & Prerequisites

### Working Directory
All commands must be run from the `IRE-A1` project root:
```bash
cd /home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1
```

### Python Virtual Environment
Use the dedicated project environment (`/home/viswajm/miniconda3/envs/.env`):
```bash
# Activate conda environment or use absolute path
conda activate .env
# Ensure PYTHONPATH includes project root and src/
export PYTHONPATH=.
```

### Verification of Core Packages
```bash
python -c "import torch, lightgbm, polars, pyarrow, faiss, ebrec; print('PyTorch CUDA:', torch.cuda.is_available())"
```
*Expected: `PyTorch CUDA: True` (NVIDIA RTX GPU detected).*

---

## 2. One-Command Master Execution

To run all pipeline stages automatically in sequence:
```bash
make all_a2
```
*Executes: Feature building $\to$ GBDT training $\to$ Offline re-ranked evaluation $\to$ Ablation study $\to$ Serving benchmark $\to$ Pytest test suite.*

Alternatively, follow the individual modular steps detailed below.

---

## 3. Step-by-Step Modular Pipeline

### Step 1: Data Download & Preprocessing
Downloads raw development archives and builds the parquet feature stores.

```bash
# 1. Download raw archives (idempotent, checks hashes)
make download
# Alternatively: python pipeline/download.py

# 2. Parse raw TSV/Parquet and build processed splits
make data
# Alternatively:
# python pipeline/parse_mind.py
# python pipeline/parse_ebnerd.py
# python pipeline/split.py
```
**Artifacts Generated:**
- `data/processed/mind/{train,val}_behaviors.parquet`, `articles.parquet`
- `data/processed/ebnerd/{train,val}_behaviors.parquet`, `articles.parquet`
- `data/processed/{mind,ebnerd}/user_warmth.parquet`, `slices.parquet`

---

### Step 2: Stage 1 Retrieval Indices & Baseline Scoring

#### Lexical Retrieval (BM25)
```bash
# Indexing
python -m retrieval.bm25_indexer --dataset mind
python -m retrieval.bm25_indexer --dataset ebnerd

# Evaluation (Mode B candidate scoring)
python -m retrieval.bm25_retriever --dataset mind --mode eval
python -m retrieval.bm25_retriever --dataset ebnerd --mode eval
```

#### Dense Semantic Retrieval (FAISS)
```bash
# Indexing
python -m retrieval.embedding_indexer --dataset mind
python -m retrieval.embedding_indexer --dataset ebnerd

# Evaluation
python -m retrieval.embedding_retriever --dataset mind --mode eval
python -m retrieval.embedding_retriever --dataset ebnerd --mode eval
```
**Artifacts Generated:**
- `data/index/mind_bm25/`, `data/index/ebnerd_bm25/`
- `data/index/mind_faiss/` (`embeddings.npy`, `article_ids.npy`, `index.faiss`)
- `data/index/ebnerd_faiss/` (`embeddings.npy`, `article_ids.npy`, `index.faiss`)

---

### Step 3: Vectorized Feature Matrix Generation (Optional Offline Save)
The GBDT training pipeline builds features in memory automatically. To inspect or pre-cache feature matrices:

```bash
# MIND splits
python -m features.build --dataset mind --split train --save
python -m features.build --dataset mind --split val --save

# EB-NeRD splits
python -m features.build --dataset ebnerd --split train --save
python -m features.build --dataset ebnerd --split val --save
```
*Vectorization note: Utilizes PyTorch CUDA tensor gather for user history decay pooling and broadcasting NumPy arrays for candidate popularity, category matching, and freshness.*

---

### Step 4: Train Stage 2 GBDT Re-Ranker (LightGBM LambdaRank)

Trains LightGBM models with early stopping on validation nDCG@10:

```bash
# Train MIND re-ranker
python -m reranker.train --dataset mind

# Train EB-NeRD re-ranker
python -m reranker.train --dataset ebnerd
```

**Artifacts Generated:**
- `data/models/mind_reranker.lgb`
- `data/models/ebnerd_reranker.lgb`

**Expected Output & Before/After Improvements:**
- **MIND-Small**:
  - AUC: $0.5899 \to 0.5945$ (+0.8%)
  - MRR: $0.2753 \to 0.2814$ (+2.2%)
  - nDCG@5: $0.2949 \to 0.3024$ (+2.5%)
  - nDCG@10: $0.3557 \to 0.3590$ (+0.9%)
- **EB-NeRD-Small**:
  - AUC: $0.5126 \to 0.6785$ (+32.3%)
  - MRR: $0.3285 \to 0.4441$ (+35.2%)
  - nDCG@5: $0.3608 \to 0.5072$ (+40.6%)
  - nDCG@10: $0.4434 \to 0.5569$ (+25.6%)

---

### Step 5: Serving & Scale Analysis (Latency, Memory, QPS)

Simulates 1,000 sequential single-user requests to measure production serving characteristics:

```bash
# Benchmark MIND serving
python -m evaluation.serving --dataset mind

# Benchmark EB-NeRD serving
python -m evaluation.serving --dataset ebnerd
```

**Expected Results:**
- **MIND**: Memory ~1,730 MB | Latency: $p_{50}=14.0\text{ ms}, p_{95}=31.0\text{ ms}, p_{99}=38.9\text{ ms}$ | Throughput: ~58 QPS/core | Cost: \$0.00024 / 1k queries
- **EB-NeRD**: Memory ~1,687 MB | Latency: $p_{50}=7.8\text{ ms}, p_{95}=11.7\text{ ms}, p_{99}=15.4\text{ ms}$ | Throughput: ~117 QPS/core | Cost: \$0.00012 / 1k queries

---

### Step 6: Offline Evaluation Harness & 95% Confidence Intervals

Runs full evaluation on validation impressions with slice breakdowns (Cold/Warm users, Head/Tail items), beyond-accuracy metrics (ILD, Novelty, Coverage), and 1,000 bootstrap resamples:

```bash
# Evaluate MIND re-ranked pipeline
python -m evaluation.harness --dataset mind --retriever emb --reranker

# Evaluate EB-NeRD re-ranked pipeline
python -m evaluation.harness --dataset ebnerd --retriever emb --reranker
```

**Artifacts Generated:**
- `outputs/evaluation/mind_emb_reranked_eval.json`
- `outputs/evaluation/ebnerd_emb_reranked_eval.json`

**Key Verified Metrics:**
- **MIND**: AUC = 0.5951 [0.5889, 0.6007], MRR = 0.2843 [0.2784, 0.2905], nDCG@5 = 0.3066 [0.2996, 0.3140], nDCG@10 = 0.3618 [0.3557, 0.3685]
- **EB-NeRD**: AUC = 0.6734 [0.6678, 0.6794], MRR = 0.4360 [0.4299, 0.4425], nDCG@5 = 0.5013 [0.4945, 0.5081], nDCG@10 = 0.5498 [0.5443, 0.5556]

---

### Step 7: Ablation Studies & Paired Bootstrap Significance

Isolates the principled category personalization feature (F10) and measures susceptibility to serving-unavailable/anti-gaming features (AG1, removing popularity and freshness):

```bash
# Run MIND ablation
python -m reranker.ablation --dataset mind

# Run EB-NeRD ablation
python -m reranker.ablation --dataset ebnerd
```

**Artifacts Generated:**
- `outputs/evaluation/mind_ablation_results.json`
- `outputs/evaluation/ebnerd_ablation_results.json`

**Key Findings:**
- **MIND Category Personalization (F10)**: Category matching provides a statistically significant improvement across all ranking metrics ($\Delta\text{AUC} = +0.0018$ [95% CI: +0.0004, +0.0031], $\Delta\text{MRR} = +0.0042$ [95% CI: +0.0031, +0.0052], both strictly excluding zero).
- **EB-NeRD Anti-Gaming (AG1)**: EB-NeRD recommendation is overwhelmingly driven by freshness and macro popularity ($\Delta\text{AUC} = +0.1333$ [95% CI: +0.1318, +0.1346] drop when removed).

---

### Step 8: Unit & Integration Test Suite

Runs the complete 39-test test suite verifying data leakage prevention, feature normalization, re-ranker stability, and Codabench format compliance:

```bash
python -m pytest tests/ -v
```
*Expected: 39 passed in ~7 seconds.*

---

## 4. Troubleshooting & Performance Tips

1. **LightGBM Compilation**: If `device="gpu"` throws an OpenCL/CUDA error on your machine, ensure `lgbm_device: cpu` is configured in `config/mind.yaml` and `config/ebnerd.yaml`. Feature construction and Stage 1 retrieval remain 100% GPU-accelerated on PyTorch CUDA.
2. **GPU Memory Out of Memory (OOM)**: Pytorch tensor operations in `features/click_history.py` and `retrieval/embedding_retriever.py` chunk processing in blocks of 2048 impressions. If using a GPU with $<4\text{ GB}$ VRAM, reduce `gpu_batch_size: 1024` in `config/{dataset}.yaml`.
3. **Reproducibility**: All random seeds are fixed (`seed=42`) across Polars sampling, PyTorch tensor ops, and LightGBM model training.

