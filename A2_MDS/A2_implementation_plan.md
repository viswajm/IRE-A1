# A2 Implementation Plan — Learning from Click-Logs

## A. Executive Summary

**Goal:** Extend the IRE-A1 lexical & semantic retrieval pipeline with a two-stage retrieve-then-rank system using behavioural signals from click-logs, and evaluate it rigorously on both MIND and EB-NeRD datasets.

**Approach:** 
1. **Stage 1 (A1 reuse):** Use existing `EmbeddingRetriever` (default) / `BM25Retriever` / hybrid to compute per-candidate retriever scores over the impression's `article_ids_inview` candidates
2. **Stage 2 (A2 new):** Train a LightGBM LambdaRank re-ranker over engineered behavioural features, including a cosine similarity feature from a multi-head attention user encoder
3. **Baseline:** Reproduce NRMSDocVec on both datasets
4. **Ablation:** Compare GBDT with attention-based user vector vs. GBDT with mean-pooled user vector (paired bootstrap 95% CI)
5. **Serving analysis:** Measure memory, p99 latency, cost/QPS; reason about 10× scaling

**Key principle:** All existing A1 code, interfaces, and tests are preserved unchanged. A2 adds new modules (`features/`, `reranker/`) and extends `evaluation/harness.py` and `Makefile` with additive changes only.

---

## B. Requirements Traceability Matrix

| A2 Req | Design Decision | Component | Files | Implementation Task | Test |
|--------|----------------|-----------|-------|---------------------|------|
| F1 | Click-history features: click count + recency-weighted embedding | `features/` | `features/click_history.py` | Engineer click count, exponential-decay user embedding | `tests/test_features.py::test_click_history_*` |
| F2 | Session features: session click count + position bias | `features/` | `features/session.py` | Session click count, position in impression list | `tests/test_features.py::test_session_*` |
| F3 | Article features: popularity + freshness + category match | `features/` | `features/article.py` | Popularity, hours-since-publish, category overlap | `tests/test_features.py::test_article_*` |
| F4/AG2 | Trust `article_id_fixed` as temporal snapshot; global aggs from train only | `features/` | `features/build.py`, `tests/test_leakage.py` | Boundary assertion test | `tests/test_leakage.py::test_no_future_click_leakage_*` |
| F5 | Configurable Stage 1: embedding (default) / bm25 / hybrid, K=200 | `reranker/` | `reranker/pipeline.py` | Candidate generation wrapper | `tests/test_reranker.py::test_candidate_generation` |
| F6 | LightGBM LambdaRank re-ranker | `reranker/` | `reranker/train.py`, `reranker/model.py` | GBDT training with feature matrix | `tests/test_reranker.py::test_reranker_train_*` |
| F7 | Score and re-rank candidates | `reranker/` | `reranker/pipeline.py` | Inference: score + argsort | `tests/test_reranker.py::test_rerank_*` |
| F8 | Before (Stage 1 only) vs. after (Stage 1+2) metrics | `evaluation/` | `evaluation/harness.py` | Run harness on both outputs | Existing + extended harness tests |
| F9 | Reproduce NRMSDocVec baseline | `reranker/` | `reranker/baseline_nrms.py` | Train NRMSDocVec, report metrics | Manual verification |
| F10 | Ablation: attention user vec vs. mean-pooled user vec | `reranker/` | `reranker/ablation.py` | Train GBDT ±attention feature | `tests/test_reranker.py::test_ablation_*` |
| F11 | Paired bootstrap 95% CI | `evaluation/` | `evaluation/bootstrap.py` | `compute_paired_bootstrap_ci()` | `tests/test_metrics.py::test_paired_bootstrap_*` |
| F12-F15 | Serving analysis | `evaluation/` | `evaluation/serving.py` | Memory, p99, cost/QPS, scaling | Manual + script output |
| F16-F18 | Extended evaluation (all metrics + slices + CIs) | `evaluation/` | `evaluation/harness.py` | Already in A1, re-run on re-ranked output | Existing tests |
| F19 | Codabench submission | `submission/` | `submission/format_*.py` | Update to use re-ranker pipeline | `tests/test_submission.py` |
| AG1 | Metrics with/without serving-unavailable features | `reranker/` | `reranker/ablation.py` | Train GBDT without popularity/freshness features | Included in ablation |
| D1-D8 | Deliverables | Root | `README.md`, `.gitignore` | Update README, ensure .gitignore covers models | Manual |

---

## C. Proposed Architecture

### Data Flow

```
                    ┌─────────────────────────────┐
                    │   Existing A1 Pipeline       │
                    │  (download → parse → split)  │
                    └──────────┬──────────────────┘
                               │
                    ┌──────────▼──────────────────┐
                    │   A1 Retrievers              │
                    │  BM25Retriever               │
                    │  EmbeddingRetriever           │
                    └──────────┬──────────────────┘
                               │ top-K candidates
                    ┌──────────▼──────────────────┐
                    │ NEW: features/build.py        │
                    │  - Click-history features     │
                    │  - Session features           │
                    │  - Article features            │
                    │  - Attention user encoder      │
                    └──────────┬──────────────────┘
                               │ feature matrix
                    ┌──────────▼──────────────────┐
                    │ NEW: reranker/train.py        │
                    │  - LightGBM LambdaRank       │
                    │  - Ablation modes             │
                    └──────────┬──────────────────┘
                               │ trained model
                    ┌──────────▼──────────────────┐
                    │ NEW: reranker/pipeline.py     │
                    │  - Stage 1 + Stage 2          │
                    │  - Re-ranked predictions      │
                    └──────────┬──────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
    ┌─────────────┐  ┌──────────────┐  ┌──────────────┐
    │ eval harness │  │ submission   │  │ serving      │
    │ (extended)   │  │ formatters   │  │ analysis     │
    └─────────────┘  └──────────────┘  └──────────────┘
```

### Component Dependencies

```
features/click_history.py  ← retrieval/embedding_retriever.py (user vectors)
features/session.py        ← pipeline/ (behaviors data)
features/article.py        ← pipeline/ (articles + slices data)
features/attention.py      ← src/ebrec/utils/_decay.py (decay weights)
features/build.py          ← features/*.py (orchestrator)
reranker/model.py          ← lightgbm
reranker/train.py          ← features/build.py, reranker/model.py
reranker/pipeline.py       ← retrieval/*.py, features/build.py, reranker/model.py
reranker/ablation.py       ← reranker/train.py, evaluation/bootstrap.py
reranker/baseline_nrms.py  ← src/ebrec/models/newsrec/nrms_docvec.py
evaluation/harness.py      ← reranker/pipeline.py (extended)
evaluation/bootstrap.py    ← (extended with paired bootstrap)
evaluation/serving.py      ← (new)
```

---

## D. Repository Changes

```
IRE-A1/
├── config/
│   ├── mind.yaml                         [MODIFY] — add reranker section
│   └── ebnerd.yaml                       [MODIFY] — add reranker section
├── features/                             [NEW DIRECTORY]
│   ├── __init__.py                       [NEW]
│   ├── click_history.py                  [NEW] — click-history feature engineering
│   ├── session.py                        [NEW] — session feature engineering
│   ├── article.py                        [NEW] — article feature engineering
│   ├── attention.py                      [NEW] — multi-head attention user encoder (PyTorch)
│   └── build.py                          [NEW] — feature matrix builder/orchestrator
├── reranker/                             [NEW DIRECTORY]
│   ├── __init__.py                       [NEW]
│   ├── model.py                          [NEW] — LightGBM wrapper
│   ├── train.py                          [NEW] — training script
│   ├── pipeline.py                       [NEW] — two-stage pipeline
│   ├── ablation.py                       [NEW] — ablation study runner
│   └── baseline_nrms.py                  [NEW] — NRMSDocVec baseline reproduction
├── evaluation/
│   ├── harness.py                        [MODIFY] — add --reranker flag, accept pipeline
│   ├── bootstrap.py                      [MODIFY] — add compute_paired_bootstrap_ci()
│   ├── serving.py                        [NEW] — memory, latency, cost analysis
│   └── slicing.py                        [UNCHANGED]
├── pipeline/                             [UNCHANGED]
├── retrieval/                            [UNCHANGED]
├── submission/
│   ├── format_mind.py                    [MODIFY] — add --reranker support
│   └── format_ebnerd.py                  [MODIFY] — add --reranker support
├── src/ebrec/                            [UNCHANGED — vendor code, do not modify]
├── tests/
│   ├── test_leakage.py                   [MODIFY] — add A2 leakage tests
│   ├── test_metrics.py                   [MODIFY] — add paired bootstrap test
│   ├── test_features.py                  [NEW] — feature engineering tests
│   ├── test_reranker.py                  [NEW] — re-ranker unit/integration tests
│   ├── test_retrieval.py                 [UNCHANGED]
│   ├── test_smoke.py                     [MODIFY] — add A2 imports smoke test
│   └── test_submission.py                [UNCHANGED]
├── Makefile                              [MODIFY] — add A2 targets
├── requirements.txt                      [MODIFY] — add lightgbm
├── .gitignore                            [MODIFY] — add model artifacts
├── README.md                             [MODIFY] — add A2 pipeline docs
└── pyproject.toml                        [UNCHANGED]
```

---

## E. Detailed File-by-File Plan

---

### NEW: `features/__init__.py`
Empty init. Makes `features` a package.

---

### NEW: `features/click_history.py`

**Purpose:** Engineer click-history features from the `article_id_fixed` column.

**Public API:**
```python
def compute_click_history_features(
    behaviors_df: pl.DataFrame,
    articles_df: pl.DataFrame,
    embeddings: np.ndarray,              # (N_articles, D) article embeddings
    article_id_to_idx: dict[int, int],   # article_id → embedding index
    lambda_decay: float = 0.5,
) -> pl.DataFrame:
    """Returns DataFrame with columns: impression_id, click_count, user_emb_mean (D-dim)"""
```

**Features produced:**
1. `click_count` — length of `article_id_fixed` list
2. `user_emb_cosine` — cosine similarity between recency-weighted user embedding and each candidate embedding (computed per-impression during feature matrix build)

**Dependencies:** numpy, polars, `ebrec.utils._decay.exponential_decay_weights`

---

### NEW: `features/session.py`

**Purpose:** Engineer session-level features.

**Public API:**
```python
def compute_session_features(
    behaviors_df: pl.DataFrame,
) -> pl.DataFrame:
    """Returns DataFrame with columns: impression_id, session_click_count"""
```

**Features produced:**
1. `session_click_count` — number of prior clicks in same session (EB-NeRD: from `session_id`; MIND: heuristic — same user within 30min window)

**Note (Amendment — position removed):** The original `position` feature (ordinal position in `article_ids_inview`) has been removed. Position encodes presentation bias (users click top-ranked items more), so including it causes the GBDT to overfit to the original display order rather than learning true relevance. At inference time, the original position is meaningless since we are producing a new ranking.

---

### NEW: `features/article.py`

**Purpose:** Engineer article-level features.

**Public API:**
```python
def compute_article_features(
    articles_df: pl.DataFrame,
    train_behaviors_df: pl.DataFrame,
    impression_time: datetime,
) -> pl.DataFrame:
    """Returns DataFrame with columns: article_id, popularity, freshness_hours, category"""
```

**Features produced:**
1. `popularity` — article's train click count / total train clicks (from `slices.parquet`). **Note (Amendment):** Popularity is intentionally computed from the *full* training split, not as an expanding per-impression cumulative window. This is standard practice in news recommendation (NRMS, NAML, NPA all use global train-split popularity). The train/val boundary is the enforced leakage boundary, consistent with A1's `split.py::compute_item_slices()`.
2. `freshness_hours` — (impression_time - published_time).total_hours(). If `published_time` unavailable (MIND-small), use 0.0
3. `category` — string category for category-match computation

---

### NEW: `features/attention.py`

**Purpose:** Multi-head self-attention user encoder. Processes user click history embeddings through a transformer to produce a richer user representation.

**Public API:**
```python
class AttentionUserEncoder(nn.Module):
    """4-head, 2-layer transformer over history embeddings."""
    def __init__(self, embed_dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1)
    def forward(self, history_embs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor
        # history_embs: (B, max_hist, D)
        # mask: (B, max_hist) boolean
        # returns: (B, D) user vectors

def train_attention_encoder(
    config_path: str,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> Path:
    """Train attention encoder on click data (binary CE loss). Save model checkpoint."""

def encode_users_with_attention(
    config_path: str,
    model_path: Path,
    split: str = "train",
) -> Path:
    """Encode all users in split using trained attention model.
    
    Saves user vectors to data/processed/{dataset}/{split}_attention_vecs.npy
    as a dense float32 array of shape (N_impressions, D).
    Returns the path to the saved .npy file.
    
    Amendment: This MUST be run offline (via `make attention`) before
    `build_feature_matrix()` is called. The feature builder loads the
    precomputed vectors via np.load() rather than running PyTorch inline.
    """
```

**Architecture:**
- Input: (B, max_hist_len, D) history embeddings (D=384 MIND, 768 EB-NeRD)
- 2× TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=D*2, dropout=0.1)
- Additive attention pooling → (B, D) user vector
- Training: score = dot(user_vec, candidate_emb), BCE loss on click labels
- Output: L2-normalized user vector

**Training data:** Training behaviors. For each impression, sample 1 positive (clicked) + 4 negatives (non-clicked inview).

---

### NEW: `features/build.py`

**Purpose:** Orchestrate feature computation. Build the feature matrix for GBDT training.

**Public API:**
```python
def build_feature_matrix(
    config_path: str,
    split: str,                    # "train" or "val"
    retriever_type: str = "emb",   # "bm25", "emb", "hybrid"
    use_attention: bool = True,    # Whether to include attention user vec features
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (features, labels, group_sizes) for LGBMRanker.
    
    features: (N_candidates, F) float32
    labels: (N_candidates,) int — 0/1 click labels
    group_sizes: (N_impressions,) int — number of candidates per impression
    
    Amendment — Candidate source: Candidates for each impression are the
    articles in `article_ids_inview` (the set shown to the user), NOT an
    arbitrary top-K retrieval from the full corpus. Stage 1's retriever_score
    is computed per-candidate via score_inview() and used as a feature column.
    This ensures compatibility with the standard MIND/EB-NeRD evaluation
    protocol and Codabench submission format.
    
    Amendment — Attention vectors: When use_attention=True, precomputed
    attention vectors are loaded from {split}_attention_vecs.npy (produced
    by `make attention`). PyTorch is NOT invoked during feature building.
    
    Amendment — Group alignment: Before returning, asserts:
        assert sum(group_sizes) == len(labels) == len(features)
    """
```

**Feature columns (per candidate):**

| # | Feature | Type | Source |
|---|---------|------|--------|
| 0 | `retriever_score` | float | Stage 1 retriever score (via `score_inview()`) |
| 1 | `click_count` | int | Click history length |
| 2 | `user_emb_cosine` | float | cosine(mean-pooled user emb, candidate emb) |
| 3 | `attention_user_cosine` | float | cosine(attention user vec, candidate emb) — **ablation target** |
| 4 | `popularity` | float | Article train click count normalized |
| 5 | `freshness_hours` | float | Hours since publish |
| 6 | `category_match` | binary | 1 if candidate category ∈ user's top-3 clicked categories |
| 7 | `session_click_count` | int | Prior clicks in session |

**Amendment — `position` removed:** The original feature #8 (`position` in inview list) has been removed because it encodes presentation bias that would cause the GBDT to reproduce the original display ranking rather than learn true relevance.

**Ablation mode:** When `use_attention=False`, feature #3 is omitted and replaced with `user_emb_cosine` only (which uses A1's mean-pooled exponential-decay user vector).

---

### NEW: `reranker/__init__.py`
Empty init.

---

### NEW: `reranker/model.py`

**Purpose:** LightGBM LambdaRank wrapper.

**Public API:**
```python
class ReRanker:
    def __init__(self, model_path: Optional[Path] = None)
    def train(self, X_train, y_train, groups_train, X_val, y_val, groups_val, **lgbm_params) -> None
    def predict(self, X: np.ndarray) -> np.ndarray  # returns scores
    def save(self, path: Path) -> None
    def load(self, path: Path) -> None
    def feature_importance(self) -> dict[str, float]
```

**LightGBM hyperparameters (defaults):**
```python
{
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5, 10],
    "num_leaves": 63,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "verbose": -1,
}
```

---

### NEW: `reranker/train.py`

**Purpose:** End-to-end training script. CLI entry point.

**CLI:**
```bash
python -m reranker.train --dataset mind --retriever emb --use_attention
python -m reranker.train --dataset ebnerd --retriever emb --use_attention
```

**Steps:**
1. Build feature matrix for train split
2. Build feature matrix for val split  
3. Train LGBMRanker with early stopping on val nDCG@10
4. Save model to `data/models/{dataset}_reranker.lgb`
5. Print feature importance
6. Report val metrics

---

### NEW: `reranker/pipeline.py`

**Purpose:** Unified two-stage pipeline for inference.

**Public API:**
```python
class TwoStagePipeline:
    def __init__(self, config_path: str, retriever_type: str = "emb", use_attention: bool = True)
    def score_impression(self, history, inview_ids, impression_time, user_id, ...) -> dict[int, float]
    def score_batch(self, behaviors_df: pl.DataFrame) -> list[dict[int, float]]
```

**Amendment — Candidate scope:** `score_impression()` scores exactly the `inview_ids` provided (the impression's `article_ids_inview`). It does NOT perform top-K retrieval from the full corpus. Stage 1's retriever computes per-candidate scores via `score_inview()`, which become a feature for the GBDT re-ranker.

This class is the primary interface that `evaluation/harness.py` and `submission/format_*.py` will use.

---

### NEW: `reranker/ablation.py`

**Purpose:** Run the ablation study and compute paired bootstrap CIs.

**CLI:**
```bash
python -m reranker.ablation --dataset mind
python -m reranker.ablation --dataset ebnerd
```

**Steps:**
1. Train GBDT with attention features → get val predictions A
2. Train GBDT without attention features (mean-pooled only) → get val predictions B
3. Compute per-impression metric deltas (A - B) for AUC, MRR, nDCG@5, nDCG@10
4. Run paired bootstrap 95% CI on deltas
5. Report: mean improvement ± CI. Flag if CI includes zero
6. Also train GBDT without popularity/freshness (AG1: serving-unavailable features)

---

### NEW: `reranker/baseline_nrms.py`

**Purpose:** Reproduce NRMSDocVec baseline on both datasets.

**Approach:** Adapt `examples/quick_start/nrms_ebnerd.py` and the existing `src/ebrec/models/newsrec/nrms_docvec.py` to:
1. Train NRMSDocVec on train split
2. Score val impressions
3. Report AUC, MRR, nDCG@5, nDCG@10
4. Save predictions for comparison

---

### NEW: `evaluation/serving.py`

**Purpose:** Measure serving characteristics.

**Public API:**
```python
def measure_serving_characteristics(config_path: str, retriever_type: str = "emb") -> dict:
    """Returns {index_memory_mb, feature_store_memory_mb, p99_latency_ms, mean_latency_ms, qps_estimate}"""
```

**Implementation:**
1. Load index + feature store → measure RSS with `psutil` or `tracemalloc`
2. Time 1000 single-user requests → compute p50, p95, p99 latency
3. Estimate cost/QPS: (p99_latency × target_SLA_buffer) → max parallel requests → $/1000 queries

---

### MODIFY: `evaluation/harness.py`

**Changes:** Add `--reranker` flag.

```python
# Add to argparse:
parser.add_argument("--reranker", action="store_true", help="Use two-stage re-ranker pipeline")
parser.add_argument("--reranker_model", type=str, default=None, help="Path to trained LightGBM model")

# In evaluate_retriever_pipeline():
if args.reranker:
    from reranker.pipeline import TwoStagePipeline
    pipeline = TwoStagePipeline(config_path, retriever_type=retriever_type)
    # Use pipeline.score_impression() instead of retriever.score_inview()
```

**A1 compatibility:** The existing codepath (without `--reranker`) remains completely unchanged.

---

### MODIFY: `evaluation/bootstrap.py`

**Addition:** New function `compute_paired_bootstrap_ci()`.

```python
def compute_paired_bootstrap_ci(
    labels: list[np.ndarray],
    predictions_a: list[np.ndarray],  # improved model
    predictions_b: list[np.ndarray],  # baseline model
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap: resample impression-level metric deltas (A - B).
    Returns CI for each metric's improvement.
    If CI excludes zero → statistically significant improvement.
    """
```

**No changes to existing `compute_bootstrap_ci()`.**

---

### MODIFY: `config/mind.yaml` and `config/ebnerd.yaml`

**Addition:** New `reranker` section appended at end:

```yaml
reranker:
  retriever: emb          # bm25, emb, hybrid
  top_k: 200
  use_attention: true
  attention_heads: 4
  attention_layers: 2
  attention_epochs: 5
  attention_lr: 0.001
  lgbm_n_estimators: 300
  lgbm_learning_rate: 0.05
  lgbm_num_leaves: 63
  model_dir: data/models
```

**Existing sections remain untouched.**

---

### MODIFY: `Makefile`

**New targets (appended):**

```makefile
features:
	$(PYTHON) -m features.build --dataset mind --split train
	$(PYTHON) -m features.build --dataset mind --split val
	$(PYTHON) -m features.build --dataset ebnerd --split train
	$(PYTHON) -m features.build --dataset ebnerd --split val

attention:
	$(PYTHON) -m features.attention --dataset mind --mode train
	$(PYTHON) -m features.attention --dataset ebnerd --mode train

reranker:
	$(PYTHON) -m reranker.train --dataset mind
	$(PYTHON) -m reranker.train --dataset ebnerd

eval_reranked:
	$(PYTHON) -m evaluation.harness --dataset mind --retriever emb --reranker
	$(PYTHON) -m evaluation.harness --dataset ebnerd --retriever emb --reranker

ablation:
	$(PYTHON) -m reranker.ablation --dataset mind
	$(PYTHON) -m reranker.ablation --dataset ebnerd

baseline:
	$(PYTHON) -m reranker.baseline_nrms --dataset mind
	$(PYTHON) -m reranker.baseline_nrms --dataset ebnerd

serving:
	$(PYTHON) -m evaluation.serving --dataset mind
	$(PYTHON) -m evaluation.serving --dataset ebnerd

submit_reranked: large_data
	$(PYTHON) -m submission.format_mind --reranker
	$(PYTHON) -m submission.format_ebnerd --reranker

all_a2: attention features reranker eval_reranked ablation serving test
```

**Existing targets remain untouched.**

---

### MODIFY: `requirements.txt`

**Additions:**
```
lightgbm>=4.0.0
psutil
```

---

### MODIFY: `.gitignore`

**Additions:**
```
# A2 model artifacts
*.lgb
data/models/
```

---

## F. Data Model / Schema

### Feature Matrix Schema

For each impression, candidates are the articles in `article_ids_inview` (the set shown to the user):

| Column | Type | Description | Range |
|--------|------|-------------|-------|
| `impression_id` | int64 | Impression identifier | — |
| `candidate_article_id` | int32 | Candidate article ID | — |
| `label` | int8 | 1 if clicked, 0 otherwise | {0, 1} |
| `retriever_score` | float32 | Stage 1 retriever score (via `score_inview()`) | [0, ∞) for BM25, [-1, 1] for cosine |
| `click_count` | int32 | User's total history length | [0, ∞) |
| `user_emb_cosine` | float32 | cosine(mean-pool user vec, candidate emb) | [-1, 1] |
| `attention_user_cosine` | float32 | cosine(attention user vec, candidate emb) | [-1, 1] |
| `popularity` | float32 | Normalized article popularity | [0, 1] |
| `freshness_hours` | float32 | Hours since article publish | [0, ∞) |
| `category_match` | int8 | Category in user's top-3 | {0, 1} |
| `session_click_count` | int32 | Prior clicks in session | [0, ∞) |

**Serialization:** Parquet files in `data/processed/{dataset}/train_features.parquet` and `val_features.parquet`.

**Invariants:**
- Candidates per impression = `len(article_ids_inview)` (variable per impression, NOT a fixed K)
- Labels are 0/1 only
- No NaN in any feature (use 0.0 for unavailable features like freshness in MIND)
- Feature matrix is sorted by impression_id for LGBMRanker group alignment
- `sum(group_sizes) == len(labels) == len(features)` (enforced by runtime assert)

### Precomputed Attention Vectors

Saved by `encode_users_with_attention()` to `data/processed/{dataset}/{split}_attention_vecs.npy`.
Shape: `(N_impressions, D)` float32. Must be generated offline via `make attention` before `make features`.

### Attention Model Checkpoint

Saved as PyTorch state_dict to `data/models/{dataset}_attention.pt`.

### LightGBM Model

Saved via `model.save_model()` to `data/models/{dataset}_reranker.lgb`.

---

## G. Algorithm Design

### G1. Multi-Head Attention User Encoder

**Algorithm:** Transformer-based user history encoding
- **Input:** (B, max_hist, D) padded history embeddings + (B, max_hist) boolean mask
- **Steps:**
  1. Apply positional encoding (learnable)
  2. Pass through 2× TransformerEncoderLayer (4 heads, D-dim, 2D FFN)
  3. Apply additive attention pooling: α_i = softmax(v^T tanh(W h_i)), user_vec = Σ α_i h_i
  4. L2-normalize output
- **Training:** Binary CE on dot(user_vec, candidate_emb) vs. click label
- **Complexity:** O(max_hist² × D) per user — manageable for max_hist=30
- **Edge cases:** Empty history → global mean fallback (same as A1)

### G2. LightGBM LambdaRank Re-Ranking

**Algorithm:** Gradient-boosted decision trees with LambdaRank loss
- **Input:** Feature matrix (N_candidates × F), labels, group sizes (candidates per impression)
- **Training:** LambdaRank optimizes nDCG directly via gradient approximation
- **Inference:** predict(X) → scores → argsort within each impression group
- **Complexity:** O(N × F × log(N) × n_trees) training, O(F × n_trees) per candidate inference
- **Edge cases:** Impressions with 0 clicked candidates → LambdaRank handles this (all-zero group)

### G3. Hybrid Candidate Generation

**Algorithm:** Union of BM25 top-K/2 and embedding top-K/2, de-duplicated
- **Steps:**
  1. BM25 retrieves top-K/2 candidates with scores
  2. Embedding retrieves top-K/2 candidates with scores
  3. Union with de-duplication (prefer higher-scoring source for duplicates)
  4. If union < K, pad with additional candidates from the retriever with more remaining
- **Complexity:** 2× single-retriever cost
- **Edge cases:** Complete overlap → effectively K/2 unique candidates (acceptable)

### G4. Paired Bootstrap CI

**Algorithm:** Non-parametric paired bootstrap for testing improvement significance
- **Input:** Per-impression metrics from model A and model B
- **Steps:**
  1. Compute per-impression deltas: δ_i = metric_A_i - metric_B_i
  2. Resample N=1000 bootstrap samples of δ (with replacement)
  3. For each bootstrap sample, compute mean delta
  4. Report 2.5th and 97.5th percentiles as 95% CI
  5. If CI excludes 0 → significant improvement
- **Complexity:** O(N_impressions × N_bootstrap)
- **Correctness:** Paired design controls for per-impression variance

---

## H. Error Handling Matrix

| Failure/Input | Detection | Behaviour | Error | State After |
|---|---|---|---|---|
| Empty user history | `len(article_id_fixed) == 0` | Use global mean embedding, click_count=0 | None (graceful) | Valid feature vector |
| Article not in embedding index | `article_id_to_idx.get() is None` | Score as 0.0, use zero embedding | None (graceful) | Valid but degraded |
| No clicked articles in impression | `sum(labels) == 0` | Skip for AUC computation, include for nDCG | None | Valid |
| All candidates clicked | `sum(labels) == len(labels)` | Skip for AUC, include for nDCG | None | Valid |
| `published_time` missing (MIND) | Column check | Set `freshness_hours = 0.0` | None | Valid feature |
| `session_id` missing (MIND) | Column check | Heuristic: same user within 30min window | None | Valid feature |
| LightGBM training diverges | Early stopping on val nDCG | Stop training, use best iteration | Warning logged | Best model saved |
| Attention training loss NaN | `torch.isnan(loss)` check | Reduce learning rate, restart | RuntimeError if persistent | Training halted |
| Feature matrix too large for RAM | Monitor with `psutil` | Process in chunks | MemoryError caught | Partial output |
| Missing Stage 1 index | File not found check | Raise clear error with fix instructions | FileNotFoundError | No state change |

---

## I. Testing Strategy

### Unit Tests (`tests/test_features.py`)

| Test | What it verifies |
|------|-----------------|
| `test_click_count_feature` | click_count = len(article_id_fixed) |
| `test_user_emb_cosine_range` | cosine values in [-1, 1] |
| `test_popularity_normalization` | popularity ∈ [0, 1] |
| `test_freshness_non_negative` | freshness_hours ≥ 0 |
| `test_category_match_binary` | category_match ∈ {0, 1} |
| `test_feature_matrix_no_nans` | No NaN in output |
| `test_feature_matrix_group_sizes` | sum(groups) == N_candidates |
| `test_feature_matrix_group_alignment` | sum(group_sizes) == len(labels) == len(features) |
| `test_empty_history_features` | Graceful handling of empty history |
| `test_attention_encoder_output_shape` | Output shape (B, D) |
| `test_attention_encoder_normalization` | Output L2 norm ≈ 1.0 |

### Unit Tests (`tests/test_reranker.py`)

| Test | What it verifies |
|------|-----------------|
| `test_reranker_train_and_predict` | Model trains without error and produces scores |
| `test_reranker_output_per_candidate` | One score per candidate |
| `test_reranker_deterministic` | Same input → same output |
| `test_pipeline_end_to_end_tiny` | TwoStagePipeline runs on 5 synthetic impressions |
| `test_inview_candidate_scoring` | Pipeline scores exactly `article_ids_inview`, not arbitrary corpus articles |
| `test_ablation_with_without_attention` | Both configs train and produce metrics |

### Regression Tests (existing, UNCHANGED)

| Test | Purpose |
|------|---------|
| `test_leakage.py::test_mind_temporal_boundary` | A1 temporal split integrity |
| `test_leakage.py::test_ebnerd_temporal_boundary` | A1 temporal split integrity |
| `test_metrics.py::test_perfect_ranking_metrics` | Metric computation correctness |
| `test_retrieval.py::test_bm25_retriever_sanity` | BM25 retriever works |
| `test_retrieval.py::test_embedding_retriever_norm_guard` | Embedding retriever works |
| `test_submission.py::*` | Submission format correctness |

### New Leakage Tests (`tests/test_leakage.py` additions)

| Test | Purpose |
|------|---------|
| `test_feature_popularity_from_train_only` | Popularity feature computed from train clicks only |
| `test_no_val_articles_in_train_features` | No val-only article IDs leak into training features |

### New Bootstrap Test (`tests/test_metrics.py` addition)

| Test | Purpose |
|------|---------|
| `test_paired_bootstrap_ci_significant` | Paired CI correctly identifies significant improvement |
| `test_paired_bootstrap_ci_not_significant` | Paired CI correctly identifies non-significant change |

### Edge Case Tests

| Test | What it covers |
|------|---------------|
| User with 1 click in history | Attention encoder handles single-item sequence |
| Article not in catalog | Feature builder returns 0.0 for missing features |
| Impression with 1 candidate | Re-ranker handles trivial ranking |
| Impression with all clicks = 0 | GBDT handles all-negative groups |

### Hidden-Test Defence

Likely evaluator tests:
1. **Temporal leakage:** Check that no test-set timestamps appear in training features
2. **Submission format:** Exact format match (`impression_id [rank1,rank2,...]`)
3. **Reproducibility:** `make all_a2` runs end-to-end without manual intervention
4. **Metric correctness:** AUC/MRR/nDCG computed correctly on known data
5. **CI computation:** Bootstrap CI computed at impression level, not candidate level

---

## J. Implementation Order

### Phase 0 — Baseline A1 Verification (0.5 hours)
- **Files:** None modified
- **Work:** Run `make test` to verify all A1 tests pass. Run `make eval` on one dataset to verify eval harness works.
- **Preconditions:** A1 data already processed
- **Validation:** `pytest tests/ -v` all green
- **Exit criteria:** A1 fully working

### Phase 1 — Feature Engineering Foundation (3 hours)
- **Files:** `features/__init__.py`, `features/click_history.py`, `features/session.py`, `features/article.py`, `features/build.py`, `tests/test_features.py`
- **Work:** Implement all feature engineering functions except attention. Build feature matrix for small dataset.
- **Preconditions:** Phase 0
- **Validation:** `pytest tests/test_features.py -v`
- **Exit criteria:** Feature matrix built for MIND-small train/val

### Phase 2 — Attention User Encoder (4 hours)
- **Files:** `features/attention.py`, `tests/test_features.py` (additions)
- **Work:** Implement, train, and validate attention encoder on MIND-small
- **Preconditions:** Phase 1 (needs embeddings loaded)
- **Validation:** Attention model trains, loss decreases, user vectors are normalized
- **Exit criteria:** Trained attention model, user vectors extracted

### Phase 3 — GBDT Re-Ranker (3 hours)
- **Files:** `reranker/__init__.py`, `reranker/model.py`, `reranker/train.py`, `reranker/pipeline.py`, `tests/test_reranker.py`
- **Work:** LightGBM wrapper, training script, two-stage pipeline
- **Preconditions:** Phase 2 (needs feature matrix with attention features)
- **Validation:** `pytest tests/test_reranker.py -v`, GBDT trains on MIND-small
- **Exit criteria:** Re-ranker trained, pipeline produces re-ranked scores

### Phase 4 — Evaluation Integration (2 hours)
- **Files:** `evaluation/harness.py` (modify), `evaluation/bootstrap.py` (modify), `evaluation/serving.py` (new), `config/*.yaml` (modify)
- **Work:** Add `--reranker` flag, paired bootstrap CI, serving analysis
- **Preconditions:** Phase 3
- **Validation:** `make eval_reranked` runs on MIND-small, paired CI computed
- **Exit criteria:** Before/after metrics reported with CIs

### Phase 5 — NRMSDocVec Baseline Reproduction (3 hours)
- **Files:** `reranker/baseline_nrms.py`
- **Work:** Adapt NRMSDocVec training from `examples/`, reproduce on both datasets
- **Preconditions:** Phase 0 (independent of Phases 1-4)
- **Validation:** NRMSDocVec metrics reported for both datasets
- **Exit criteria:** Baseline AUC/MRR/nDCG numbers documented

### Phase 6 — Ablation Study (2 hours)
- **Files:** `reranker/ablation.py`
- **Work:** Run ablation (with/without attention), compute paired bootstrap CIs, report serving-unavailable feature analysis
- **Preconditions:** Phase 4
- **Validation:** CI for improvement excludes zero (or document if it doesn't)
- **Exit criteria:** Ablation results with statistical significance reported

### Phase 7 — Full-Scale Training & Submission (4 hours)
- **Files:** `submission/format_mind.py` (modify), `submission/format_ebnerd.py` (modify), `Makefile` (modify)
- **Work:** Train on large data, generate Codabench predictions, submit to both leaderboards
- **Preconditions:** Phases 4-6
- **Validation:** Submission zips accepted by Codabench
- **Exit criteria:** Predictions submitted, screenshots taken

### Phase 8 — Documentation & Polish (3 hours)
- **Files:** `README.md`, `requirements.txt`, `.gitignore`, tests finalization
- **Work:** Update README with one-command reproduce, full test suite, design note
- **Preconditions:** All phases
- **Validation:** `make all_a2` runs end-to-end
- **Exit criteria:** Everything reproducible

### Phase Final — Full Regression + A2 Validation (1 hour)
- **Files:** None
- **Work:** Run all tests, verify A1 functionality preserved, verify all A2 requirements
- **Validation:** `make test` all green
- **Exit criteria:** Verification checklist complete

---

## K. Verification Checklist

### Functional Correctness
- [ ] F1: Click-history features implemented and tested
- [ ] F2: Session features implemented and tested
- [ ] F3: Article features implemented and tested
- [ ] F4: Behavioural-window boundary enforced and tested
- [ ] F5: Two-stage pipeline with configurable Stage 1 (emb/bm25/hybrid)
- [ ] F6: LightGBM LambdaRank re-ranker trained
- [ ] F7: Candidates re-ranked by re-ranker scores
- [ ] F8: Before/after metrics reported
- [ ] F9: NRMSDocVec baseline reproduced on both datasets
- [ ] F10: Ablation study completed (attention vs. mean-pool)
- [ ] F11: Paired bootstrap 95% CI computed, excludes zero
- [ ] F12: Index memory measured
- [ ] F13: p99 latency measured
- [ ] F14: Cost/QPS estimated
- [ ] F15: 10× scaling argument documented
- [ ] F16: All metrics reported for full pipeline
- [ ] F17: Cold/warm + head/tail slices reported
- [ ] F18: Bootstrap CIs for all metrics
- [ ] F19: Both Codabench submissions made + screenshots
- [ ] F20: Design note PDF written

### A1 Regression
- [ ] All existing tests pass (`make test`)
- [ ] Existing Makefile targets unchanged
- [ ] Existing evaluation harness works without --reranker flag
- [ ] Existing submission formatters work without --reranker flag
- [ ] `src/ebrec/` completely untouched

### Anti-Gaming
- [ ] AG1: Metrics reported with/without serving-unavailable features
- [ ] AG2: Leakage test included and passes

### Deliverables
- [ ] D1: Code is reproducible (`make all_a2`)
- [ ] D2: README has one-command reproduce
- [ ] D3: No large files in Git
- [ ] D4: Design note PDF submitted
- [ ] D5: Leaderboard screenshots included
- [ ] D6: AI usage log provided
- [ ] D7: Meaningful commit messages
- [ ] D8: Both MIND and EB-NeRD datasets handled

---

## Confirmed Facts

1. A1's `article_id_fixed` is the per-impression history snapshot — temporally safe
2. A1's `split.py` computes aggregates from train data only
3. EB-NeRD has `session_id`, `read_time`, `published_time`; MIND has none of these
4. EB-NeRD embeddings are 768-dim BERT; MIND embeddings are 384-dim MiniLM
5. A1's `MetricEvaluator` operates on List[np.ndarray] per impression
6. A1's submission format: `impression_id [rank1,rank2,...]`

## Assumptions

1. **NRMSDocVec is an acceptable "official baseline"** — the spec says "e.g., NRMS from the ebnerd-benchmark repo." NRMSDocVec is from the same repo and is a variant of NRMS.
2. **MIND-small is sufficient for development** — the spec says small sets are for development; large sets for submission.
3. **Session heuristic for MIND** (same user within 30min window) is reasonable since MIND lacks session_id.
4. **Global popularity from training data is not "future leakage"** — standard practice in recommendation; the boundary is train vs. test, not within-train temporal ordering.
5. **Free-tier GPU (Colab/Kaggle)** is sufficient for attention encoder training on small datasets.

## Open Decisions

> [!IMPORTANT]
> **None remaining.** All critical design decisions have been resolved through the design interrogation. If any questions arise during implementation, they will be flagged before proceeding.
