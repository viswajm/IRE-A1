# A2 Project Context Summary

## Project Overview

**Course:** Information Retrieval and Extraction (IRE), 5th Semester, IIIT Hyderabad
**Assignment:** A2 — Learning from Click-Logs
**Repository:** `IRE-A1/` (A2 is built on top of A1)
**Datasets:** MIND (Microsoft News) + EB-NeRD (Ekstra Bladet News Recommendation)
**Deadline:** ~5 days from 2026-09-15

## What A1 Does (Existing)

A1 implemented a **lexical + semantic news recommendation retrieval pipeline**:
- **BM25 retrieval** (bm25s library) — builds inverted index over article titles+abstracts
- **Embedding retrieval** (FAISS) — pre-computed article embeddings, user vectors via exponential-decay weighted mean of clicked article embeddings
- **Evaluation harness** — AUC, MRR, nDCG@5, nDCG@10, beyond-accuracy metrics (ILD, novelty, coverage), sliced by user warmth (cold/warm) and item popularity (head/tail), with bootstrap 95% CIs
- **Codabench submission** — generates zip packages for both MIND and EB-NeRD leaderboards

## What A2 Adds (Planned)

A2 extends A1 with a **two-stage retrieve-then-rank pipeline**:

### Stage 1: Candidate Generation (A1 Reuse)
- Use existing retrievers (`EmbeddingRetriever` / `BM25Retriever` / hybrid) to generate top-K=200 candidates

### Stage 2: Re-Ranking (New)
- **Feature engineering** (`features/` module):
  - Click count, recency-weighted user embedding (from A1)
  - Session click count, position bias
  - Article popularity, freshness, category match
  - Multi-head attention user encoder (4-head, 2-layer transformer, PyTorch)
- **LightGBM LambdaRank re-ranker** (`reranker/` module):
  - 9 hand-crafted features per candidate
  - LambdaRank objective (directly optimizes nDCG)
  - Paired bootstrap CI for statistical significance

### Baseline Reproduction
- Reproduce NRMSDocVec (from vendored ebrec library) on both datasets

### Ablation Study
- Compare GBDT with attention-based user vectors vs. GBDT with mean-pooled user vectors
- Paired bootstrap 95% CI to demonstrate statistical significance

### Serving Analysis
- Index memory footprint
- p99 retrieval latency
- Cost/QPS at target SLA (p99 < 100ms)
- 10× scaling argument

## Key Files & Directories

### A1 (Existing, DO NOT MODIFY except where plan specifies)
| Path | Purpose |
|------|---------|
| `config/mind.yaml`, `config/ebnerd.yaml` | Dataset configurations |
| `pipeline/*.py` | Data download, parsing, splitting |
| `retrieval/bm25_retriever.py` | BM25 candidate gen + impression scoring |
| `retrieval/embedding_retriever.py` | FAISS candidate gen + cosine impression scoring |
| `evaluation/harness.py` | Full evaluation pipeline |
| `evaluation/bootstrap.py` | Bootstrap CIs |
| `evaluation/slicing.py` | User warmth + item popularity slicing |
| `submission/format_mind.py`, `format_ebnerd.py` | Codabench zip generation |
| `src/ebrec/` | Vendored ebnerd-benchmark (NEVER modify) |
| `tests/` | Pytest test suite |
| `Makefile` | Pipeline orchestration |

### A2 (New, to be created)
| Path | Purpose |
|------|---------|
| `features/__init__.py` | Package init |
| `features/click_history.py` | Click count + recency-weighted embedding |
| `features/session.py` | Session click count + position |
| `features/article.py` | Popularity + freshness + category match |
| `features/attention.py` | Multi-head attention user encoder (PyTorch) |
| `features/build.py` | Feature matrix orchestrator |
| `reranker/__init__.py` | Package init |
| `reranker/model.py` | LightGBM LambdaRank wrapper |
| `reranker/train.py` | Training script (CLI) |
| `reranker/pipeline.py` | TwoStagePipeline class |
| `reranker/ablation.py` | Ablation study + paired bootstrap CI |
| `reranker/baseline_nrms.py` | NRMSDocVec baseline reproduction |
| `evaluation/serving.py` | Memory + latency + cost analysis |
| `tests/test_features.py` | Feature engineering tests |
| `tests/test_reranker.py` | Re-ranker tests |

## Data Schema

### Standardized Behaviors DataFrame (both datasets)
```
impression_id    Int64     — unique impression ID
user_id          Utf8      — user identifier
impression_time  Datetime  — when impression was shown
article_id_fixed List[Int32] — user's click history (temporally safe snapshot)
article_ids_inview List[Int32] — candidates shown to user
article_ids_clicked List[Int32] — which candidates were clicked
labels           List[Int8]  — binary 0/1 per candidate
```

### Feature Matrix (A2)
```
retriever_score         float32  — Stage 1 score
click_count             int32    — history length
user_emb_cosine         float32  — cosine(mean-pool user vec, candidate emb)
attention_user_cosine   float32  — cosine(attention user vec, candidate emb) [ABLATION TARGET]
popularity              float32  — normalized article click count
freshness_hours         float32  — hours since publish
category_match          int8     — 1 if category matches user's top-3
session_click_count     int32    — prior clicks in session
position                int32    — position in inview list
```

## Constraints & Invariants

1. **No future leakage:** `article_id_fixed` is the per-impression history snapshot (already safe); global aggregates (popularity) use train data only
2. **A1 regression:** All existing tests must pass; existing Makefile targets unchanged
3. **Vendor code:** `src/ebrec/` is NEVER modified
4. **No large files in Git:** `.gitignore` covers `*.lgb`, `*.pt`, `data/models/`, `data/`, `__pycache__/`
5. **Both datasets:** Everything runs on MIND and EB-NeRD
6. **EB-NeRD extras:** Has `session_id`, `read_time`, `published_time`; MIND has none (graceful degradation)
7. **Embedding dims:** MIND=384 (MiniLM), EB-NeRD=768 (BERT)

## Dependencies

### Existing (A1)
- Python 3.10+, polars, numpy, bm25s, faiss-cpu, scikit-learn, PyArrow, PyYAML, tqdm, pytest

### New (A2)
- lightgbm>=4.0.0
- psutil
- torch (for attention encoder)

## Conversation ID
`47b7e4c2-0686-455b-b679-c419f2240c38`

## Transcript Location
`/home/viswajm/.gemini/antigravity-ide/brain/47b7e4c2-0686-455b-b679-c419f2240c38/.system_generated/logs/transcript.jsonl`
