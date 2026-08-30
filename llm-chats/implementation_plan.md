# IRE Assignment 1: Lexical & Semantic Retrieval — Implementation Plan
**CS4.406 | Due: August 27, 2026**

---

## 0. Executive Summary

Build a **fully reproducible**, **temporally-honest** retrieval pipeline over two news datasets (MIND-small & EB-NeRD demo/small). The deliverable is: a one-command pipeline (`make data`), a BM25 retriever, an embedding-based ANN retriever, an offline evaluation harness (AUC, MRR, nDCG@5/10, beyond-accuracy, head/tail slices, bootstrap CIs), Codabench prediction files, and a ≤4-page design note. Grading is on **pipeline correctness, system design, ablation rigour, scale analysis, and design-note clarity** — not leaderboard rank.

All new files are added directly into the `ebnerd-benchmark/` repository root, co-existing with the starter code which is never modified.

---

## Phase 1: Finalized Design Decision Matrix

> All decisions have been confirmed. The table below records the confirmed choice and rationale.

---

### Decision 1 — Temporal Split Strategy ✅ CONFIRMED

**Confirmed Choice: Option A — Global time boundary, re-derived from raw timestamps.**

| Option | Description | Leakage Risk | Complexity |
|---|---|---|---|
| **A. Global time boundary** ✅ | Sort all impressions by timestamp; compute split boundaries ourselves from raw data | None — deterministic | Low |
| B. Per-user last-K interactions | Last K clicks per user = test; prior clicks = train | Risk of leakage | Medium |
| C. Session-boundary split | Full sessions assigned to train/test based on session timestamp | None | Medium |

**Rationale:** Option A is the gold standard for news retrieval. Rather than using the packaged train/dev directories as-is, we re-derive splits by:
- Sorting all impressions chronologically across the full raw dataset
- Setting split boundaries: last 10% of timestamps → test; preceding 10% → val; remainder → train
- This is strictly more rigorous than trusting pre-packaged splits and gives us full control over boundary assertions

**For MIND:** Merge `MINDsmall_train/behaviors.tsv` + `MINDsmall_dev/behaviors.tsv` → sort by timestamp → apply 80/10/10 boundary.
**For EB-NeRD:** Load all splits' `behaviors.parquet` → sort → apply 80/10/10 boundary.

---

### Decision 2 — BM25 Implementation ✅ CONFIRMED

**Confirmed Choice: `bm25s` with last-5 clicked titles as query.**

| Option | Speed | JVM Required | Notes |
|---|---|---|---|
| `rank_bm25` | Slow | No | O(vocab) per query |
| `pyserini` | Fast | **Yes** | Not suitable for Colab |
| **`bm25s`** ✅ | ~100× rank_bm25 | No | Vectorised sparse arrays |

**Query construction:** Concatenation of titles from the **last 5 clicked articles** in history.
**Hyperparameters:** k1=1.5, b=0.75 (standard BM25 defaults; k1 swept in ablation).

---

### Decision 3 — Embedding Source & ANN Index ✅ CONFIRMED

**Confirmed Choice: Pre-trained provided embeddings (EB-NeRD) + all-MiniLM-L6-v2 (MIND); FAISS IndexFlatIP (exact).**

| Dataset | Embedding Source | Dimension | Rationale |
|---|---|---|---|
| **EB-NeRD** ✅ | Pre-trained `google_bert_base_multilingual_cased` from dataset artifact | 768-dim | Domain-adapted Danish; zero compute cost |
| **MIND** ✅ | `sentence-transformers/all-MiniLM-L6-v2`, computed fresh | 384-dim | No pre-trained MIND embeddings provided; fast on Colab GPU |

**ANN Index:** FAISS `IndexFlatIP` (exact inner product / cosine after L2-normalization) for both datasets.

| Index | Exact? | Scale | Memory (120K × 768-dim) |
|---|---|---|---|
| **IndexFlatIP** ✅ | Yes | ~1M | ~360MB — manageable on Colab |
| IndexIVFFlat | No | ~10M | Less memory, but approximate |

**Rationale for exact index:** At EB-NeRD demo scale (~5K articles) and MIND scale (~160K articles), brute-force exact search is both feasible and eliminates the approximation error, making evaluation cleaner for the design note comparison.

---

### Decision 4 — User Representation ✅ CONFIRMED

**Confirmed Choice: Recency-weighted mean via exponential decay.**

- `exponential_decay_weights(n, lambda_factor=0.5, ascending=True)` from `ebrec.utils._decay` — direct import, no new code needed
- Most recent click → weight=1.0; weights decay geometrically for older clicks
- Cold-start fallback (0 history): use global mean embedding of all train articles

---

### Decision 5 — Beyond-Accuracy Metrics ✅ CONFIRMED

**Confirmed Choice: All three metrics, ILD via cosine distance.**

| Metric | Implementation | Source |
|---|---|---|
| ILD (Intra-list Diversity) | Average pairwise cosine distance | `ebrec.evaluation.IntralistDiversity` |
| Novelty | Mean `-log2(popularity)` per recommendation list | `ebrec.evaluation.Novelty` |
| Coverage | Fraction of catalog covered | `ebrec.evaluation.Coverage` |

Popularity = fraction of train users who clicked the article.

---

### Decision 6 — Slicing Strategy ✅ CONFIRMED

**Confirmed Choice: Head vs. Tail article slices only (no cold/warm user slices).**

| Slice | Definition |
|---|---|
| **Head articles** ✅ | Top-20% most-clicked articles in train set (by `article_ids_clicked` frequency) |
| **Tail articles** ✅ | Bottom-20% least-clicked articles in train set |

Slice labels computed exclusively from the **training split** to avoid leakage.

---

## Phase 2: Pipeline Architecture & Data Flow

### 2.1 Repository Structure

> New files are added **inside** `ebnerd-benchmark/` alongside the existing starter code. The starter code (`src/ebrec/`) is never modified — only imported.

```
ebnerd-benchmark/                        ← REPO ROOT (existing starter code + new additions)
│
├── codabench/                           ← [KEEP] existing
│   ├── codabench_docker.sh
│   └── README.md
├── examples/                            ← [KEEP] existing reference examples
│   ├── baseline/ebnerd_feat_baselines.py
│   ├── beyond_accuracy/make_beyond_accuracy.ipynb
│   ├── datasets/ebnerd_overview.ipynb
│   └── quick_start/nrms_ebnerd.py
├── src/                                 ← [KEEP UNCHANGED] starter ebrec package
│   ├── __init__.py
│   └── ebrec/
│       ├── evaluation/                  ← KEEP: MetricEvaluator, AucScore, MrrScore,
│       │   ...                             NdcgScore, IntralistDiversity, Novelty, Coverage
│       ├── models/                      ← SKIP (out of scope for Part I)
│       └── utils/                       ← KEEP: _behaviors, _articles, _decay, _nlp,
│           ...                              _python, _constants, _articles_behaviors
├── test/                                ← [KEEP] existing test suite
│   ├── bombing/
│   ├── data/ebnerd/                     ← sample parquet files for unit tests
│   ├── dataloader/
│   └── evaluation/test_beyond_accuracy.py
│
│  ─── NEW FILES ADDED BELOW ───────────────────────────────────────────────────
│
├── Makefile                             ← [NEW] make env|download|data|bm25|embeddings|eval|submit|all
├── README.md                            ← [EXTEND] add one-command reproduce instructions
├── requirements.txt                     ← [NEW] pinned dependencies (bm25s, faiss-cpu, etc.)
├── .gitignore                           ← [EXTEND] add data/ outputs/ *.zip *.npy
│
├── config/                              ← [NEW]
│   ├── mind.yaml
│   └── ebnerd.yaml
│
├── pipeline/                            ← [NEW] data pipeline modules
│   ├── __init__.py
│   ├── download.py
│   ├── parse_mind.py
│   ├── parse_ebnerd.py
│   ├── split.py
│   └── feature_store.py
│
├── retrieval/                           ← [NEW] retrieval modules
│   ├── __init__.py
│   ├── bm25_indexer.py
│   ├── bm25_retriever.py
│   ├── embedding_indexer.py
│   └── embedding_retriever.py
│
├── evaluation/                          ← [NEW] extends test/evaluation/
│   ├── __init__.py
│   ├── slicing.py
│   ├── bootstrap.py
│   └── harness.py
│
├── submission/                          ← [NEW]
│   ├── format_mind.py
│   └── format_ebnerd.py
│
├── tests/                               ← [NEW] assignment-specific test suite
│   ├── test_leakage.py
│   ├── test_metrics.py
│   └── test_retrieval.py
│
├── notebooks/                           ← [NEW]
│   ├── 01_data_exploration.ipynb
│   ├── 02_bm25_ablation.ipynb
│   └── 03_embedding_ablation.ipynb
│
├── data/                                ← [NEW] NOT in git
│   ├── raw/
│   │   ├── mind/{train,dev}/            ← news.tsv, behaviors.tsv
│   │   └── ebnerd/{demo,small}/         ← articles.parquet, history.parquet, behaviors.parquet
│   ├── processed/
│   │   ├── mind/{train,val,test}/       ← behaviors.parquet (with labels), articles.parquet
│   │   └── ebnerd/{demo}/{train,val,test}/
│   └── index/
│       ├── mind_bm25/
│       ├── ebnerd_bm25/
│       ├── mind_faiss/                  ← index.bin, article_ids.npy
│       └── ebnerd_faiss/
│
└── outputs/                             ← [NEW] NOT in git
    ├── predictions/
    │   ├── mind_bm25.zip
    │   ├── mind_emb.zip
    │   ├── ebnerd_bm25.zip
    │   └── ebnerd_emb.zip
    └── evaluation/
        ├── mind_bm25_eval.json
        ├── mind_emb_eval.json
        ├── ebnerd_bm25_eval.json
        └── ebnerd_emb_eval.json
```

---

### 2.2 Unified Schema

All parsed data is normalized into Parquet tables using `ebrec.utils._constants` column names throughout.

**`articles`** table:
```
article_id (str | int),  title (str),  abstract (str, nullable),  body (str, nullable),
category (str),  subcategory (str, nullable),  entities (list[str], nullable),
published_time (datetime),  split (str: train/val/test)
```

**`behaviors`** table (impressions):
```
impression_id (str),  user_id (str),  impression_time (datetime),
article_id_fixed (list[article_id]),   ← click history BEFORE this impression
article_ids_inview (list[article_id]), ← candidate articles shown in impression
article_ids_clicked (list[article_id]),← which were clicked
labels (list[i8]),                     ← 1=clicked, 0=not clicked
split (str: train/val/test)
```

**`slices`** table (computed from train split only):
```
article_id (str | int),  train_click_count (int),
head_tail_label (str: head/tail/mid)   ← head=top-20%, tail=bottom-20%
```

---

### 2.3 Data Ingestion & Temporal Split Flow

```
Raw Files
  ├── MIND: MINDsmall_train/ + MINDsmall_dev/ (news.tsv, behaviors.tsv)
  └── EB-NeRD: ebnerd_demo/ (articles.parquet, history.parquet, behaviors.parquet)
         ↓
    parse_mind.py / parse_ebnerd.py
         ↓
    Unified behaviors DataFrame (all splits merged, with impression_time)
         ↓
    split.py — RE-DERIVE SPLITS FROM RAW TIMESTAMPS:
    ├── Sort all impressions by impression_time ascending
    ├── Compute quantile boundaries: Q_80 and Q_90
    ├── train = impressions where impression_time ≤ Q_80
    ├── val   = impressions where Q_80 < impression_time ≤ Q_90
    └── test  = impressions where impression_time > Q_90
         ↓
    ASSERTION: max(train.impression_time) < min(val.impression_time)
    ASSERTION: max(val.impression_time)   < min(test.impression_time)
    ASSERTION: no article in any history list has been published after its impression_time
         ↓
    split.py — HEAD/TAIL SLICE LABELS:
    ├── Count article_ids_clicked frequency across TRAIN ONLY
    ├── head_threshold = 80th percentile of click counts
    ├── tail_threshold = 20th percentile of click counts
    └── Save slices.parquet
         ↓
    feature_store.py — write partitioned Parquet shards
         ↓
    [Feature Store Ready]
```

---

### 2.4 BM25 Retrieval Pipeline

```
Feature Store (train-split articles only)
         ↓
    bm25_indexer.py
    ├── corpus = articles["title"] + " " + articles["abstract"].fill_null("")
    ├── tokenize: bm25s.tokenize(corpus, stopwords="en")
    │             (stopwords="none" for EB-NeRD Danish corpus)
    ├── index = bm25s.BM25(k1=1.5, b=0.75)
    ├── index.index(corpus_tokens)
    └── index.save("data/index/{dataset}_bm25/")
         ↓
    bm25_retriever.py (per impression in val/test)
    ├── history_ids = row["article_id_fixed"][-5:]  ← last 5 clicks
    ├── query = " ".join([title_lookup[aid] for aid in history_ids if aid in title_lookup])
    ├── scores, ids = index.retrieve(bm25s.tokenize([query]), k=200)
    └── Return {article_id: bm25_score} for inview articles
         ↓
    Recall@K computation (K ∈ {50, 100, 200}) → outputs/evaluation/
```

---

### 2.5 Semantic Embedding Retrieval Pipeline

```
Feature Store (train-split articles only)
         ↓
    embedding_indexer.py
    ├── EB-NeRD: load_article_id_embeddings(articles_df, path_to_bert_parquet)
    │             ← ebrec.utils._articles.load_article_id_embeddings (direct import)
    ├── MIND:    generate_embeddings_with_transformers(model, tokenizer, text_list, batch_size=64)
    │             ← ebrec.utils._nlp.generate_embeddings_with_transformers (direct import)
    │             model = "sentence-transformers/all-MiniLM-L6-v2"
    ├── L2-normalize embeddings
    ├── index = faiss.IndexFlatIP(d)           ← EXACT inner product (cosine after normalization)
    ├── index.add(emb_matrix.astype("float32"))
    └── faiss.write_index(index, "data/index/{dataset}_faiss/index.bin")
         ↓
    embedding_retriever.py (per impression in val/test)
    ├── history_ids = row["article_id_fixed"]  ← all history (up to 30)
    ├── weights = exponential_decay_weights(n=len(history_ids), lambda_factor=0.5, ascending=True)
    │             ← ebrec.utils._decay.exponential_decay_weights (direct import)
    │             ascending=True → most recent click gets weight=1.0
    ├── user_vec = np.average(history_embs, axis=0, weights=weights)
    ├── user_vec /= np.linalg.norm(user_vec)   ← re-normalize
    ├── [cold-start fallback: user_vec = global mean of all train embeddings]
    ├── scores, indices = index.search(user_vec[np.newaxis].astype("float32"), k=200)
    └── Return {article_id: score} for inview articles
         ↓
    Recall@K computation → outputs/evaluation/
```

---

### 2.6 Offline Evaluation Harness

```
Ranked scores per impression + labels
         ↓
    harness.py — for each (dataset, retriever) pair:
    │
    ├── ACCURACY METRICS (via ebrec.evaluation.MetricEvaluator — direct import):
    │   y_true = [row["labels"].to_numpy() for each impression]
    │   y_pred = [score for each inview article]
    │   MetricEvaluator(y_true, y_pred,
    │       [AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)]
    │   ).evaluate()
    │
    ├── BEYOND-ACCURACY METRICS (via ebrec.evaluation — direct imports):
    │   R = [[top-10 article IDs per impression]]
    │   lookup_dict = {aid: {"vector": emb, "popularity": p_i}}
    │   ILD = IntralistDiversity()(R, lookup_dict, "vector", cosine_distances)
    │   NOV = Novelty()(R, lookup_dict, "popularity")
    │   COV = Coverage()(R, catalog_article_ids)
    │
    ├── HEAD/TAIL SLICE (slicing.py):
    │   head_impressions = filter impressions whose inview set intersects head_articles
    │   tail_impressions = filter impressions whose inview set intersects tail_articles
    │   Run MetricEvaluator on each slice separately
    │
    ├── BOOTSTRAP CI (bootstrap.py):
    │   1000 resamples of impressions → 95% CI per metric
    │
    └── OUTPUT: write_json_file → outputs/evaluation/{dataset}_{retriever}_eval.json
```

---

### 2.7 Codabench Submission Format

**Both datasets** use the same format via `ebrec.utils._python.write_submission_file`:
```
ImpressionID [rank1, rank2, ...]   ← rank of each inview article by score descending
```

`rank_predictions_by_score(scores_for_inview)` converts raw scores → ranks in one call.
Output files are automatically zipped: `outputs/predictions/{dataset}_{retriever}.zip`.

---

## Phase 3: Step-by-Step Implementation & Verification Roadmap

### Milestone 1 — Environment & Repository Scaffolding
**Deliverable:** All new dirs/configs created; dependencies installable in one command.

- [ ] Create all new directories: `pipeline/`, `retrieval/`, `evaluation/`, `submission/`, `tests/`, `notebooks/`, `config/`, `data/`, `outputs/`
- [ ] Create `requirements.txt`:
  ```
  bm25s>=0.2.0
  faiss-cpu>=1.7.4
  sentence-transformers>=2.6.0
  polars==0.20.8          # must match ebrec pin
  numpy>=1.24.0,<1.26.1   # must match ebrec pin
  scikit-learn==1.4.0     # must match ebrec pin
  pyarrow>=14.0
  pyyaml==6.0.1
  tqdm
  pytest
  ```
- [ ] Create `Makefile` with targets: `env`, `download`, `data`, `bm25`, `embeddings`, `eval`, `submit`, `all`
- [ ] Extend `.gitignore`: add `data/ outputs/ *.zip *.npy *.pt __pycache__/ *.egg-info`
- [ ] Create `config/mind.yaml` and `config/ebnerd.yaml`

**Smoke test:**
```python
from ebrec.evaluation import MetricEvaluator, AucScore, MrrScore, NdcgScore
from ebrec.evaluation import IntralistDiversity, Novelty, Coverage
from ebrec.utils._decay import exponential_decay_weights
from ebrec.utils._python import write_submission_file, rank_predictions_by_score
import bm25s, faiss
print("All imports OK")
```

---

### Milestone 2 — Data Download & Parsing
**Deliverable:** Raw data → unified Parquet feature store (all splits merged).

- [ ] `pipeline/download.py` — idempotent wget; skip if `.zip` exists
- [ ] `pipeline/parse_mind.py`:
  - Read `news.tsv`: `pl.read_csv(..., separator="\t", has_header=False, new_columns=[...])`
  - Read `behaviors.tsv` from both train + dev dirs; concat into one DataFrame
  - Parse impression string `"N1234-0 N5678-1"` → `article_ids_inview`, `article_ids_clicked`
  - Parse history string → `article_id_fixed` list (reversed = most recent first, max 30)
  - Call `create_binary_labels_column(df)` from ebrec
- [ ] `pipeline/parse_ebnerd.py`:
  - Load `behaviors.parquet` from all split dirs; concat
  - Load `history.parquet`; join via `ebnerd_from_path` pattern
  - Load `articles.parquet`
- [ ] `pipeline/feature_store.py` — typed read/write wrappers

**Verification:**
```python
df = pl.read_parquet("data/processed/mind/all_behaviors.parquet")
assert "labels" in df.columns
assert df["labels"].dtype == pl.List(pl.Int8)
assert "impression_time" in df.columns
print(f"Total MIND impressions: {len(df)}")  # expect ~230K+ (train+dev combined)
```

---

### Milestone 3 — Temporal Split Re-derivation & Leakage Assertions
**Deliverable:** 80/10/10 temporal split applied; ALL leakage tests green before any retrieval code runs.

- [ ] `pipeline/split.py`:
  ```python
  def derive_temporal_splits(df, train_frac=0.8, val_frac=0.1):
      df = df.sort("impression_time")
      n = len(df)
      q80 = df["impression_time"][int(n * 0.8)]
      q90 = df["impression_time"][int(n * 0.9)]
      return (
          df.with_columns(
              pl.when(pl.col("impression_time") <= q80).then(pl.lit("train"))
               .when(pl.col("impression_time") <= q90).then(pl.lit("val"))
               .otherwise(pl.lit("test"))
               .alias("split")
          )
      )
  ```
  - Compute head/tail slice labels from train-split click counts only
  - Save `data/processed/{dataset}/slices.parquet`

- [ ] **`tests/test_leakage.py`** — ALL MUST PASS BEFORE MILESTONE 4:
  ```python
  def test_train_val_boundary_mind():
      train = get_split(dataset="mind", split="train")
      val   = get_split(dataset="mind", split="val")
      assert train["impression_time"].max() < val["impression_time"].min()

  def test_val_test_boundary_mind():
      val  = get_split(dataset="mind", split="val")
      test = get_split(dataset="mind", split="test")
      assert val["impression_time"].max() < test["impression_time"].min()

  def test_train_val_boundary_ebnerd():
      train = get_split(dataset="ebnerd", split="train")
      val   = get_split(dataset="ebnerd", split="val")
      assert train["impression_time"].max() < val["impression_time"].min()

  def test_no_future_articles_in_bm25_index():
      # BM25 index doc IDs must be a subset of train-split article IDs
      index_ids = load_bm25_article_ids("data/index/mind_bm25/article_ids.npy")
      train_ids = get_train_article_ids("mind")
      assert set(index_ids).issubset(set(train_ids))

  def test_head_tail_labels_from_train_only():
      slices = pl.read_parquet("data/processed/mind/slices.parquet")
      assert "head_tail_label" in slices.columns
      # Spot check: all articles in slices exist in train-split articles
      train_ids = set(get_train_article_ids("mind"))
      assert set(slices["article_id"].to_list()).issubset(train_ids)
  ```

**Run:** `pytest tests/test_leakage.py -v` — all green.

---

### Milestone 4 — BM25 Indexer & Retriever
**Deliverable:** BM25 index persisted; Recall@{50,100,200} computed on val set.

- [ ] `retrieval/bm25_indexer.py`:
  - Index only **train-split** articles
  - Save `article_ids.npy` alongside index (order = BM25 doc indices)
  - EB-NeRD: use `stopwords="none"` to avoid stripping Danish tokens
- [ ] `retrieval/bm25_retriever.py`:
  - Build title lookup dict from train articles: `{article_id: title}`
  - Per impression: construct query from last-5 history article titles
  - Edge cases: empty history → skip or fallback to empty query (returns uniform score)
  - Missing abstract → title-only; log warning; no NaN propagation

**Verification:**
```python
results = json.load(open("outputs/evaluation/mind_bm25_recall.json"))
assert results["recall@200"] > results["recall@100"] > results["recall@50"] > 0.0
```

---

### Milestone 5 — Embedding Indexer & Retriever
**Deliverable:** FAISS IndexFlatIP index persisted; Recall@{50,100,200} computed on val set.

- [ ] `retrieval/embedding_indexer.py`:
  - **EB-NeRD:** `load_article_id_embeddings(df, path)` → extract 768-dim BERT column
  - **MIND:** `generate_embeddings_with_transformers(model, tokenizer, text_list, batch_size=64)` → 384-dim
  - L2-normalize all embeddings
  - `faiss.IndexFlatIP(d)` → `index.add(emb_matrix)` → `faiss.write_index(...)`
  - Save `article_ids.npy` (same ordering as added to index)
- [ ] `retrieval/embedding_retriever.py`:
  - `exponential_decay_weights(n, lambda_factor=0.5, ascending=True)` from ebrec
  - Cold-start: `user_vec = np.mean(train_emb_matrix, axis=0)`, re-normalized

**Verification:**
```python
assert emb_results["recall@50"] > 0.0
# Neither BM25 nor Embedding must be universally better — difference is the ablation
print(f"BM25 Recall@100:  {bm25_results['recall@100']:.4f}")
print(f"Emb  Recall@100:  {emb_results['recall@100']:.4f}")
```

---

### Milestone 6 — Offline Evaluation Harness
**Deliverable:** Full metric JSON reports for all (dataset, retriever) combinations.

- [ ] `evaluation/slicing.py` — head/tail impression filters
- [ ] `evaluation/bootstrap.py` — 1000-resample 95% CI
- [ ] `evaluation/harness.py` — orchestrates MetricEvaluator + beyond-accuracy + slices + bootstrap

**Verification:**
```python
report = json.load(open("outputs/evaluation/mind_bm25_eval.json"))
for m in ["auc", "mrr", "ndcg@5", "ndcg@10"]:
    assert 0.0 <= report["metrics"][m] <= 1.0
# CI sanity: point estimate must be inside CI
auc = report["metrics"]["auc"]
lo, hi = report["bootstrap_ci"]["auc"]
assert lo < auc < hi
# Beyond-accuracy values present
assert report["beyond_accuracy"]["coverage_frac"] > 0.0
# Head/tail slices present and non-trivial
assert report["head_slice"]["auc"] != report["tail_slice"]["auc"]
```

---

### Milestone 7 — Codabench Submission Files
**Deliverable:** Zipped prediction files accepted by both leaderboards.

- [ ] `submission/format_mind.py` and `submission/format_ebnerd.py`:
  - Use `rank_predictions_by_score` + `write_submission_file` from `ebrec.utils._python`
  - Output: `outputs/predictions/{dataset}_{retriever}.zip`
- [ ] Upload to both Codabench competitions; capture leaderboard screenshots

**Verification:** Codabench status = "Accepted" (no format error).

---

### Milestone 8 — Design Note
**Deliverable:** ≤4-page PDF.

| Section | Content | Key Experiment |
|---|---|---|
| System overview | Pipeline diagram; module-starter integration map | — |
| Lexical vs. Semantic | Recall@K + nDCG@5/10 comparison table | Both datasets |
| Head/tail slice analysis | Metric gap between head and tail articles | Expected: BM25 favours head (popular = frequent in corpus); Embedding more equitable on tail |
| Beyond-accuracy | ILD / Novelty / Coverage values for each retriever | Diversity vs. relevance trade-off |
| Scale failure at 10× | BM25: 10× index memory; FAISS: exact → must switch to IVFFlat; encoding: 10× GPU hours | Quantitative estimates |
| Ablation | k1 sweep {1.2, 1.5, 2.0}; query last-1 vs last-5 | From `notebooks/02_bm25_ablation.ipynb` |
| Leaderboard screenshots | Both Codabench competitions | From Milestone 7 |
| AI usage log | All prompts and AI-generated code sections marked | As required by Q7.4 |

---

## Leakage Prevention & Anti-Gaming Assertions

| Assertion | Test Function | Invariant Checked |
|---|---|---|
| Train/val boundary | `test_train_val_boundary_{dataset}` | `max(train.time) < min(val.time)` |
| Val/test boundary | `test_val_test_boundary_{dataset}` | `max(val.time) < min(test.time)` |
| BM25 index purity | `test_no_future_articles_in_bm25_index` | Index doc IDs ⊆ train article IDs |
| FAISS index purity | `test_no_future_articles_in_faiss_index` | Same check for FAISS |
| Slice label integrity | `test_head_tail_labels_from_train_only` | Slice labels only reference train articles |
| Serving-time features | `test_no_future_features` | Popularity scores computed from train only |

---

## Edge Cases & Failure Modes

Organized by design decision. Each row includes the triggering condition, the observable symptom, and the concrete mitigation/test assertion needed.

---

### D1 — Temporal Split (80/10/10 Re-derivation)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Timestamp burst at boundary** — many impressions share the exact timestamp at the 80th/90th percentile | `max(train.time) == min(val.time)` → boundary assertion fails | Use strictly-less-than boundary: `time < q80` → train, `time < q90` → val. Assert `<` not `<=` between splits |
| **MIND train/dev timestamp overlap** — dev impressions start before some train impressions | After merge, sorting produces interleaved train/dev rows; split boundary is wrong | Assert `min(dev.impression_time) > max(train.impression_time)` before merge. If violated, log warning; still use timestamp sort — do not rely on source-dir membership |
| **Degenerate quantile** — all impressions have the same timestamp (e.g., synthetic test data) | q80 == q90 == all timestamps; all impressions fall in "train"; val and test are empty | Guard: assert `len(val) > 100 and len(test) > 100` after split; raise `ValueError` with diagnostic |
| **MIND behaviors.tsv inconsistent column count** — some rows have extra or missing tab-separated fields | `pl.read_csv` raises shape error or silently truncates rows | Use `infer_schema_length=0`, validate column count per row; log malformed rows; skip with warning |
| **impression_time parse failure** — MIND uses `"Mon Nov 09 2019 09:00:04 GMT+0000 (UTC)"` format | `datetime.strptime` fails; column becomes null → sort is wrong | Standardize using `pl.Expr.str.to_datetime(format=..., strict=False)`; assert null count == 0 after parse |
| **Duplicate impression IDs across train + dev** | Concat produces duplicate `impression_id` values → eval double-counts impressions | After merge, assert `df["impression_id"].is_unique().all()` |

---

### D2 — BM25 (`bm25s`, last-5 clicked titles, k1=1.5, b=0.75)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Empty click history (0 clicks or all padding zeros)** | Query string is empty after filtering; `bm25s.tokenize([""])` may error or return empty tokens | Detect: `len(query_tokens[0]) == 0`; fallback to uniform 0.0 score for all inview articles; do NOT call `index.retrieve` on empty query |
| **All last-5 history article IDs missing from title lookup** | Query is empty even though history exists (articles deleted/filtered from train) | Same as above — empty query fallback; log article IDs that had no title match |
| **History IDs are MIND zero-padding** — MIND pads short histories with `0` | `title_lookup.get(0)` returns None; zeros silently dropped | Filter `article_id != 0` before building query; assert no zeros in train `article_id` column |
| **All 5 history articles are identical** (user refreshed repeatedly) | BM25 query is repeated text; high TF artificially boosts specific terms | No mitigation needed — BM25 scores are still valid; note in design note as a diversity observation |
| **Article title is `None` / `null`** | Corpus entry is `None`; bm25s tokenizes it as empty; BM25 doc has 0 tokens → IDF inflation | Fill: `title.fill_null("").strip()`; assert `corpus.null_count() == 0` before indexing |
| **article_ids.npy ordering mismatch with bm25s internal doc order** | Retrieved doc indices from bm25s don't map to the correct article IDs | Build `article_ids` list in the **exact** order articles are passed to `index.index()`; verify with `assert index_article_ids[retrieved_idx] == expected_article_id` on a known query |
| **Danish compound words tokenized incorrectly** (EB-NeRD) | Low BM25 recall on EB-NeRD because compound words are split or removed as "stopwords" | Use `stopwords="none"` for EB-NeRD corpus and queries; test: assert `len(bm25s.tokenize(["Ekstra Bladet"], stopwords="none")[0]) >= 2` |
| **k=200 exceeds corpus size** for EB-NeRD demo (very small split) | `bm25s.retrieve(k=200)` on a 500-article corpus silently truncates or errors | Set `k = min(200, len(corpus))`; assert retrieved count == min(k, corpus_size) |
| **BM25 index save path does not exist** | `index.save("data/index/...")` raises `FileNotFoundError` | Create parent directory before save: `Path(save_path).mkdir(parents=True, exist_ok=True)` |

---

### D3a — EB-NeRD Pre-trained BERT Embeddings (768-dim)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Embedding parquet not downloaded** | `load_article_id_embeddings` raises `FileNotFoundError` | Check file exists before loading; raise `RuntimeError("Run make download first")` |
| **Embedding parquet column name mismatch** — actual column may differ from expected `"google_bert_base_multilingual_cased"` | KeyError when accessing embedding column | Read parquet schema first; assert expected column exists; if not, print available columns and abort cleanly |
| **Articles in behaviors with no embedding row** (left-join produces nulls) | `np.vstack` fails on list containing None; or embedding lookup returns None | After join, assert null count in embedding column == 0; if > 0, log missing article IDs and fill with global mean |
| **NaN or Inf values in pre-trained embeddings** | L2-norm becomes NaN; FAISS index corrupted silently | Assert `np.isfinite(emb_matrix).all()` before `index.add()`; replace NaN rows with global mean |
| **Partial embedding file download** (corrupted parquet) | `pl.read_parquet` raises arrow error or returns truncated data | Verify row count after load: assert `len(emb_df) > 0`; ideally verify against expected article count |

---

### D3b — MIND Embeddings via `all-MiniLM-L6-v2` (384-dim, computed)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **HuggingFace model download fails** (no internet / rate limit on Colab) | `AutoModel.from_pretrained()` raises `OSError` | Pre-download model in `make download`; cache to `data/raw/models/all-MiniLM-L6-v2/` with `local_files_only=True` on retry |
| **GPU OOM during batch encoding** (batch_size=64 may be too large) | CUDA out-of-memory error mid-encoding; partial embeddings saved | Wrap encoding in try/except; halve `batch_size` on OOM; log final batch_size used |
| **Title + abstract exceeds model max token length (256 for MiniLM)** | Tokenizer silently truncates; long articles lose tail content | Pass `truncation=True, max_length=256` to tokenizer (already in `generate_embeddings_with_transformers`); acceptable for news titles+abstracts |
| **Both title and abstract are null** (edge case in MIND) | Empty string `""` is encoded; model produces a valid but meaningless embedding | Fill: `(title.fill_null("") + " " + abstract.fill_null("")).strip()`; if empty after fill, log article_id; embedding is still valid (model encodes empty input) |
| **Dimension mismatch** — accidentally mix EB-NeRD 768-dim with MIND 384-dim in one FAISS index | FAISS `index.add()` raises shape error | Maintain strictly separate FAISS indexes per dataset; assert `emb_matrix.shape[1] == expected_dim` before `index.add()` |

---

### D3c — FAISS `IndexFlatIP` (Exact Search)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Zero-norm embedding vector** (all-zero article embedding) | `emb / np.linalg.norm(emb) → NaN` after L2-normalization | Before normalization, detect zero-norm rows: `norms = np.linalg.norm(emb_matrix, axis=1)`; replace zero-norm rows with global mean vector; assert `(norms > 0).all()` |
| **article_ids.npy and index internal ordering mismatch** | Retrieved FAISS indices map to wrong article IDs | Critical: build `article_ids` list in the **same order** as rows are added to index; verify: `faiss_article_ids[index.search(emb_matrix[[0]], 1)[1][0][0]] == original_article_id` |
| **`index.search(query, k)` where k > n_articles** | FAISS raises `assert failed: nx >= k` | Set `k = min(k, index.ntotal)` before every search |
| **Memory pressure: 120K × 768-dim float32** | ~360MB RAM; may cause OOM in constrained Colab environments | Use `faiss-cpu`; if OOM, fall back to batched brute-force numpy search; document in scale analysis |
| **FAISS index file corrupted / partially written** | `faiss.read_index()` raises C++ exception | Wrap read in try/except; if fails, delete index file and re-run `make embeddings` |
| **All cosine scores equal** (pathological case: all embeddings are identical) | Ranking is arbitrary; AUC ≈ 0.5 | No mitigation — this is a valid (if degenerate) retrieval result; flag in test if ALL scores in an impression are identical AND impression has multiple inview articles |

---

### D4 — Recency-Weighted Mean User Representation

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **`exponential_decay_weights(n=0)` called on empty history** | Returns empty list `[]`; `np.average` with empty arrays raises error | Detect `len(valid_ids) == 0` before calling `exponential_decay_weights`; use global mean fallback immediately |
| **All history articles absent from embedding lookup** (e.g., articles from before train boundary) | `valid_ids = []` after filtering; user_vec undefined | Same cold-start fallback as above; log user_id and history_ids for debugging |
| **Global mean embedding is near-zero vector** (embeddings cancel out in high-dim space) | After L2-normalization, result is numerically unstable | Precompute global mean once; assert `np.linalg.norm(global_mean) > 1e-6`; if near-zero, use first article's embedding as fallback |
| **Weights not summing correctly** when history_ids are partially in lookup | `np.average` uses mismatched weights and vecs arrays | Always filter both `valid_ids` and `weights` together: `weights = weights[-len(valid_ids):]` (last N weights, most recent) |

---

### D5 — Beyond-Accuracy Metrics (ILD, Novelty, Coverage)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Recommendation list has ≤ 1 item** for ILD computation | `intralist_diversity` returns `np.nan` (by design in ebrec code) | Filter out NaN values before computing mean ILD; report count of NaN impressions |
| **Article not in embedding lookup for ILD** (article in inview but not in train embeddings) | `lookup_dict[id]` raises `KeyError` in `IntralistDiversity.__call__` | ebrec handles this via `get_keys_in_dict` which silently drops unknown IDs; pre-check: assert all inview article IDs for val/test have embeddings in lookup |
| **Popularity score = 0** for an article never clicked in train | `novelty = -log2(0)` → `inf` | Smooth: `popularity = max(click_count / total_users, 1e-6)`; assert no inf in novelty scores |
| **Catalog size is 0** for Coverage | `coverage_fraction` divides by 0 | Guard: assert `len(catalog_ids) > 0` before calling `Coverage()`; catalog = all train-split article IDs |
| **All recommendations are the same article** (degenerate retriever) | ILD ≈ 0, Coverage ≈ 1/|catalog| | Valid degenerate result; no mitigation — captured in metrics for design note analysis |

---

### D6 — Head/Tail Article Slicing

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Click count distribution is extremely skewed** — 20th and 80th percentile are the same value | Head and tail thresholds coincide; mid zone is empty or head/tail zones are identical | Log threshold values; if `head_threshold == tail_threshold`, widen to 10th/90th percentile |
| **Impression has all inview articles in "mid" zone** (neither head nor tail) | Impression excluded from both head and tail slices; reduced effective sample size | Log exclusion rate; assert head + tail slices together cover ≥ 30% of all val impressions |
| **Tail slice too small for meaningful CI** (few tail articles in val impressions) | Bootstrap CI is very wide (>0.3); results are unreliable | Report slice size alongside metrics; flag if `len(tail_impressions) < 100` |
| **Slice labels computed with val/test articles included by accident** | Head articles include frequently inview (but not clicked) test articles; inflated popularity | `click_counts` must be derived from `article_ids_clicked` (not `article_ids_inview`) in **train split only**; assert in `test_head_tail_labels_from_train_only` |

---

### D7 — Evaluation Metrics (MetricEvaluator, Bootstrap CI)

| Edge Case | Symptom | Mitigation & Test |
|---|---|---|
| **Impression with all-zero labels** (no clicked article) | `roc_auc_score` raises `ValueError: Only one class present`; `mrr_score` → `np.sum(y_true) == 0` → division by zero | Filter impressions: keep only those with `1 <= sum(labels) < len(labels)` for AUC/MRR/nDCG; log exclusion count |
| **Impression with all-one labels** (all candidates clicked) | Same `ValueError` for AUC | Same filter as above |
| **Single-item impression** (`len(inview) == 1`) | nDCG@5/10 > 1 is impossible but DCG/nDCG is ill-defined for single item; MRR is trivially 1.0 or 0.0 | Log single-item impression count; these are valid inputs for the metrics (ebrec handles them); exclude from nDCG if `k > len(inview)` |
| **Bootstrap resample produces all-zero or all-one label split** | Same AUC ValueError inside bootstrap loop | Wrap per-resample metric computation in try/except; skip bad resamples; count skips |
| **MIND impression IDs are strings** but `write_submission_file` expects integers | TypeError in zip/write loop | Cast `impression_id` column to `pl.Int64` after parsing MIND behaviors; assert `df["impression_id"].dtype == pl.Int64` |
| **Mismatched impression count between retriever output and val behaviors** | Some impressions have no retriever score; score is `0.0` by default; distorts metrics | After scoring, assert `len(scored_impressions) == len(val_behaviors)` |
| **Polars API version mismatch** — `polars==0.20.8` uses `with_row_count` not `with_row_index` | `AttributeError` if newer Polars accidentally installed | Pin `polars==0.20.8` in requirements.txt; add import-time version check: `assert pl.__version__ == "0.20.8"` |

---

## Confirmed Decisions Summary

| Decision | Choice |
|---|---|
| Temporal split | Re-derive from raw timestamps; global time boundary (80/10/10) |
| BM25 library | `bm25s` |
| BM25 query | Last-5 clicked article titles |
| BM25 hyperparams | k1=1.5, b=0.75 |
| EB-NeRD embeddings | Pre-trained `google_bert_base_multilingual_cased` (768-dim) |
| MIND embeddings | `all-MiniLM-L6-v2` computed fresh (384-dim) |
| ANN index | FAISS `IndexFlatIP` (exact, both datasets) |
| User representation | Recency-weighted mean (exponential decay, λ=0.5) |
| ILD distance | Cosine distance |
| Beyond-accuracy | ILD + Novelty + Coverage (all three) |
| Slices | Head vs. tail articles only |
| Directory layout | New files added into `ebnerd-benchmark/` root |

---

## References & Key Links

| Resource | URL |
|---|---|
| EB-NeRD Dataset | https://recsys.eb.dk/dataset/ |
| EB-NeRD Starter Code | https://github.com/jppol-ai/ebnerd-benchmark |
| MIND Dataset (HuggingFace) | https://huggingface.co/datasets/yjw1029/MIND |
| MIND Codabench | https://www.codabench.org/competitions/13967/ |
| RecSys 2024 Codabench | https://www.codabench.org/competitions/2469/ |
| bm25s | https://github.com/xhluca/bm25s |
| FAISS | https://github.com/facebookresearch/faiss |
| sentence-transformers | https://www.sbert.net/ |
