# ClickRank

**ClickRank** is a two-stage retrieve-then-rank news recommendation system built and benchmarked on **EB-NeRD** (Danish news) and **MIND** (English news). It pairs fast Stage 1 lexical, dense semantic, and hybrid candidate retrieval with a Stage 2 **LightGBM LambdaRank** re-ranker over behavioral, session, and article freshness/popularity features.

For detailed benchmark numbers, slice analyses, feature ablations, and serving/scaling analysis, see [REPORT.md](REPORT.md).

---

## Architecture

### Stage 1: Candidate Retrieval & Scoring (`retrieval/`)
- **Lexical (BM25):** Evaluates candidate article titles against queries built from recent user click history using `bm25s` (`retrieval/bm25_indexer.py`, `retrieval/bm25_retriever.py`).
- **Dense Semantic (FAISS):** Scores candidates via cosine similarity against an exponential recency-decayed user embedding ($\lambda = 0.5$) over pre-trained article vectors (`all-MiniLM-L6-v2` for MIND; `google_bert_base_multilingual_cased` for EB-NeRD) (`retrieval/embedding_indexer.py`, `retrieval/embedding_retriever.py`).
- **Hybrid:** Min-max normalized convex fusion of lexical BM25 and dense embedding scores (`retrieval/hybrid_retriever.py`).

### Stage 2: Behavioral Feature Engineering & GBDT Re-Ranking (`features/`, `reranker/`)
Each candidate article in an impression is represented by behavioral, session, and temporal signals (`features/build.py`):
- `retriever_score` — Stage 1 candidate score
- `click_count` — Historical click count in the user profile (`features/click_history.py`)
- `user_emb_cosine` — Cosine similarity between decayed user vector and candidate embedding (`features/click_history.py`)
- `popularity` — Normalized historical click count computed strictly from training splits (`features/article.py`)
- `freshness_hours` — Hours elapsed between article publication and impression timestamp (`features/article.py`)
- `category_match` — Whether candidate category matches the user's top-3 historical categories (`features/article.py`)
- `session_click_count` — Prior clicks in the current browsing session (`features/session.py`)
- *(Optional)* NRMS attention-based user scoring (`features/attention.py`, `reranker/baseline_nrms.py`)

A listwise **LightGBM LambdaRank** model (`reranker/model.py`, `reranker/train.py`, `reranker/pipeline.py`) optimizes $\text{nDCG}@5$ / $\text{nDCG}@10$ per impression group with strict temporal anti-leakage safeguards verified by unit tests (`tests/test_leakage.py`).

### Evaluation & Serving Profiler (`evaluation/`)
- **Offline Harness (`evaluation/harness.py`):** Accuracy (AUC, MRR, nDCG@5, nDCG@10), beyond-accuracy metrics (Intra-List Diversity, Novelty, Catalog Coverage), user/item slicing (`evaluation/slicing.py`), and paired bootstrap 95% confidence intervals (`evaluation/bootstrap.py`).
- **Serving Profiler (`evaluation/serving.py`):** Measures memory footprint, mean/p50/p95/p99 query latency, and single-core QPS.

---

## Headline Results

Evaluated on 10,000 validation impressions with 1,000 paired bootstrap resamples:

| Dataset | Metric | Stage 1 Baseline | Two-Stage GBDT | Relative Gain |
|:---|:---|:---:|:---:|:---:|
| **EB-NeRD** | AUC | 0.5116 | **0.6822** | +33.3% |
| | MRR | 0.3291 | **0.4468** | +35.8% |
| | nDCG@5 | 0.3611 | **0.5112** | +41.6% |
| | nDCG@10 | 0.4423 | **0.5589** | +26.4% |
| **MIND** | AUC | 0.5906 | **0.5984** | +1.3% |
| | MRR | 0.2767 | **0.2846** | +2.9% |
| | nDCG@5 | 0.2964 | **0.3054** | +3.0% |
| | nDCG@10 | 0.3569 | **0.3624** | +1.5% |

- **Latency & Footprint:** `0.68 ms` mean latency, `1.42 ms` p99 latency, `~1,470 QPS` per CPU core, and `~95 MB` pipeline overhead.

---

## Repository Structure

```text
clickrank/
├── config/          # Dataset and pipeline YAML configs (ebnerd.yaml, mind.yaml)
├── pipeline/        # Dataset download, parsing, splitting, and feature store utilities
├── retrieval/       # Stage 1 BM25, dense FAISS, and hybrid retrievers
├── features/        # Click-history, session, article, and attention feature builders
├── reranker/        # LightGBM LambdaRank training, inference pipeline, ablations, NRMS baseline
├── evaluation/      # Offline metrics, slicing, bootstrap CIs, and serving profiler
├── submission/      # CodaBench prediction formatters for MIND and EB-NeRD
├── notebooks/       # BM25 and embedding ablation scripts
├── tests/           # Unit, integration, and anti-leakage tests
├── src/ebrec/       # Core evaluation metrics, dataloaders, and baseline neural models
├── examples/        # Reference scripts and exploratory notebooks from ebnerd-benchmark
├── codabench/       # Local CodaBench worker setup
├── Makefile         # End-to-end pipeline targets
└── REPORT.md        # Full empirical evaluation, ablation, and scaling report
```

---

## Setup & Usage

### Installation

Python 3.10–3.12 is recommended.

```bash
pip install -e .
pip install -r requirements.txt
```

Or via `Makefile`:

```bash
make env
```

### Running the Pipeline

1. **Download and prepare datasets:**
   ```bash
   make download
   make data
   ```

2. **Build Stage 1 indices and evaluate retrieval:**
   ```bash
   make bm25
   make embeddings
   make eval
   ```

3. **Build behavioral features, train LightGBM re-ranker, and evaluate Stage 2:**
   ```bash
   make features
   make reranker
   make eval_reranked
   ```

   Or run directly via Python CLI:
   ```bash
   python3 -m reranker.train --dataset ebnerd --retriever emb
   python3 -m evaluation.harness --dataset ebnerd --retriever emb --reranker
   ```

4. **Ablations, NRMS baseline, and serving benchmarks:**
   ```bash
   make ablation
   make baseline
   make serving
   ```

5. **Run tests:**
   ```bash
   pytest tests/ -v
   ```

---

## Acknowledgments

Core recommendation utilities, evaluation metrics, and baseline neural architectures under `src/ebrec/` are adapted from the [ebnerd-benchmark](https://github.com/ebanalyse/ebnerd-benchmark) repository (Ekstra Bladet / RecSys Challenge 2024). Benchmarks use the **EB-NeRD** and **MIND** datasets.
