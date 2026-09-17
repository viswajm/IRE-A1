# A2 Requirements Extraction & A1 Audit

## A2 Requirements Checklist

### Functional Requirements

| ID | Requirement | Source |
|----|------------|--------|
| F1 | Engineer click-history features: user's recent clicked articles (titles, categories, embeddings), click count, recency-weighted history (exponential decay) | Q1 |
| F2 | Engineer session features: within-session click patterns, dwell time (if available), position bias | Q1 |
| F3 | Engineer article features: popularity, freshness (time since publish), category match with user history | Q1 |
| F4 | Enforce behavioural-window boundary: no future clicks leak into features at training or serving time | Q1 |
| F5 | Implement two-stage retrieve-then-rank pipeline using A1's candidate generator for top-K (K ∼ 100–200) | Q2 |
| F6 | Train a re-ranker over behavioural features (Option A: GBDT or Option B: small neural ranker) | Q2 |
| F7 | Score and re-rank the candidates | Q2 |
| F8 | Report AUC, MRR, nDCG@5, nDCG@10 before and after re-ranking | Q2 |
| F9 | Reproduce official/starter baseline (e.g., NRMS from ebnerd-benchmark or MIND baseline) on **both** datasets | Q3 |
| F10 | Improve with one principled change + ablation isolating the improvement | Q3 |
| F11 | Statistical significance: paired bootstrap 95% CI that excludes zero for claimed gains | Q3 |
| F12 | Measure index memory footprint (ANN index + feature store) | Q4 |
| F13 | Measure p99 retrieval latency (candidate generation + re-ranking) for single user request | Q4 |
| F14 | Back-of-envelope cost/QPS at target SLA (p99 < 100ms) | Q4 |
| F15 | Scaling argument: how system scales to 10× load, what breaks first | Q4 |
| F16 | Report all metrics (AUC, MRR, nDCG@5, nDCG@10, diversity, novelty, coverage) for full two-stage pipeline | Q5 |
| F17 | Include at least two slices: cold-start vs. warm, head vs. tail | Q5 |
| F18 | Bootstrap 95% CI for all reported metrics | Q5 |
| F19 | Submit final predictions to **both** Codabench leaderboards + include screenshots | Q5 |
| F20 | Write 6-page design note PDF | Q6 |

### Anti-Gaming / Integrity Requirements

| ID | Requirement | Source |
|----|------------|--------|
| AG1 | Report metrics with and without features unavailable at serving time | Q9 |
| AG2 | Enforce behaviour-window boundary — no future-click leakage. Include a test asserting this | Q9 |

### Deliverables

| ID | Requirement | Source |
|----|------------|--------|
| D1 | Code: reproducible pipeline, model code, evaluation harness, prediction files | Q7 |
| D2 | README.md with one-command reproduce | Q7 |
| D3 | No large files in Git — use .gitignore | Q7/Q8 |
| D4 | Report (Moodle): PDF design note | Q7 |
| D5 | Leaderboard screenshots from both competitions | Q7 |
| D6 | AI usage log: all prompts, chat history exports | Q7 |
| D7 | Commit frequently with meaningful messages | Q8 |
| D8 | Both datasets: MIND and EB-NeRD | Throughout |

---

## A1 Architecture Summary

### Repository Structure
```
IRE-A1/
├── config/             # YAML configs for mind & ebnerd datasets
├── pipeline/           # Data download, parsing, feature store, splitting
│   ├── download.py         # Downloads MIND + EB-NeRD datasets
│   ├── parse_mind.py       # TSV → Parquet (articles + behaviors)
│   ├── parse_ebnerd.py     # Parquet → standardized schema
│   ├── split.py            # Temporal boundary, user warmth, item slices
│   ├── feature_store.py    # FeatureStore class for save/load
│   └── convert_large_test.py  # MIND large test TSV→Parquet
├── retrieval/          # Candidate generation (BM25 + Embeddings)
│   ├── bm25_indexer.py     # Build BM25 index
│   ├── bm25_retriever.py   # BM25Retriever class (Mode A + Mode B)
│   ├── embedding_indexer.py  # Build FAISS index
│   └── embedding_retriever.py  # EmbeddingRetriever class (Mode A + Mode B)
├── evaluation/         # Eval harness, bootstrap, slicing
│   ├── harness.py          # Full eval pipeline (accuracy + beyond-accuracy + slices + CIs)
│   ├── bootstrap.py        # Bootstrap CI computation
│   └── slicing.py          # DatasetSlicer (cold/warm users, head/tail articles)
├── submission/         # Codabench submission formatting
│   ├── format_mind.py      # MIND predictions → zip
│   └── format_ebnerd.py    # EB-NeRD predictions → zip
├── src/ebrec/          # Upstream ebnerd-benchmark library (vendor)
│   ├── evaluation/         # MetricEvaluator, AUC/MRR/nDCG, beyond-accuracy metrics
│   ├── models/             # NRMS, LSTUR, NPA, NAML, NRMSDocVec, Fastformer
│   └── utils/              # Polars utils, behaviors, articles, decay, constants
├── tests/              # Pytest test suite
├── notebooks/          # Ablation scripts (BM25, embedding)
├── examples/           # Quick start, reproducibility, baseline scripts
├── codabench/          # Docker/env for local Codabench evaluation
├── Makefile            # `make data`, `make bm25`, `make embeddings`, `make eval`, etc.
├── pyproject.toml      # ebrec package config
└── requirements.txt    # Runtime deps (bm25s, faiss-cpu, transformers, etc.)
```

### Standardized Data Schema

**Articles DataFrame** (both datasets):
- `article_id` (Int32), `title` (Utf8), `abstract` (Utf8), `category` (Utf8), optionally `subcategory`, `published_time`

**Behaviors DataFrame** (both datasets):
- `impression_id` (Int64), `user_id` (Utf8), `impression_time` (Datetime)
- `article_id_fixed` (List[Int32]) — user click history
- `article_ids_inview` (List[Int32]) — impression candidate set
- `article_ids_clicked` (List[Int32]) — clicked subset
- `labels` (List[Int8]) — binary 0/1 per inview article
- `split` (Utf8) — "train" or "val"

### Key A1 Components

1. **BM25Retriever**: Mode A (top-K candidate gen) + Mode B (in-place impression scoring)
2. **EmbeddingRetriever**: FAISS-based, recency-weighted user vectors, Mode A + Mode B, GPU-accelerated batch scoring
3. **Evaluation Harness**: Scores impressions → AUC/MRR/nDCG + beyond-accuracy (ILD, novelty, coverage) + slices + bootstrap CIs
4. **Submission Formatters**: Generate Codabench zip packages for both datasets
5. **DatasetSlicer**: cold/warm users + head/tail articles from train data

---

## A1 → A2 Compatibility Map

| A2 Requirement | Existing A1 Component | Action | Compatibility Risk | Proposed Approach |
|---|---|---|---|---|
| **F1: Click-history features** | `split.py` computes user_warmth; `embedding_retriever.py` builds user vectors with exponential decay; history stored in `article_id_fixed` | **Extend** | Low — A1 already has exponential decay and history. Need to engineer additional features (click count, category embedding aggregates) | Add `features/` module with click-history feature engineering functions |
| **F2: Session features** | No session concept in A1 | **New** | Low — additive | New session feature module. EB-NeRD has `session_id`, MIND does not (will need heuristic sessions) |
| **F3: Article features** | `split.py` has click counts (popularity); `parse_ebnerd.py` preserves `published_time`. A1 articles have `category` | **Extend** | Low — most raw data available | Add freshness, popularity normalization, category-match features |
| **F4: Behavioural-window boundary** | `split.py` already enforces temporal boundary; `test_leakage.py` tests it | **Extend** | Medium — A2 requires per-impression boundary (no future clicks from same user within training), not just train/val split | Must enforce at impression level: features for impression at time T use only clicks before T |
| **F5: Two-stage retrieve-then-rank** | BM25Retriever + EmbeddingRetriever have Mode A (candidate gen) | **Reuse directly** | Low — A1 candidate gen is exactly what A2 needs | Use existing `retrieve_candidates()` as Stage 1 |
| **F6: Re-ranker training** | No re-ranker in A1 | **New** | Low — additive | New `reranker/` module with GBDT (LightGBM) or MLP re-ranker |
| **F7: Score and re-rank** | A1 only has Stage 1 scoring | **New** | Low — builds on Stage 1 output | Re-ranker takes candidates + features → re-scored ranking |
| **F8: Before/after metrics** | `evaluation/harness.py` already computes all metrics | **Extend** | Low | Run harness on Stage 1 output vs. Stage 1+2 output |
| **F9: Reproduce baseline** | `src/ebrec/models/newsrec/nrms.py` and `examples/` have NRMS implementations | **Reuse/Extend** | Medium — NRMS training infra exists but may need adaptation for A2's two-stage pipeline | Reproduce NRMS or NRMSDocVec as baseline, then compare against GBDT re-ranker |
| **F10: Principled improvement + ablation** | `notebooks/` already have ablation patterns | **New** | Low | Ablation study comparing baseline vs. improved re-ranker |
| **F11: Paired bootstrap CI** | `evaluation/bootstrap.py` has bootstrap CI but not **paired** bootstrap | **Extend** | Medium — need paired (delta) bootstrap, not independent | Extend `bootstrap.py` with `compute_paired_bootstrap_ci()` |
| **F12: Index memory** | FAISS index + BM25 index saved to disk | **New** | Low | Measure in-memory footprint of loaded indices + feature store |
| **F13: p99 latency** | A1 measures total evaluation time but not p99 per-request | **New** | Low | Add per-request timing instrumentation |
| **F14-F15: Cost/QPS/Scaling** | Not in A1 | **New** | Low — analysis task | Back-of-envelope calculations in design note |
| **F16: Extended evaluation** | `evaluation/harness.py` already reports all metrics | **Reuse** | Low | Run existing harness on re-ranked output |
| **F17: Slices** | `evaluation/slicing.py` already has cold/warm + head/tail | **Reuse directly** | None | Already implemented in A1 |
| **F18: Bootstrap CIs** | `evaluation/bootstrap.py` already implements this | **Reuse directly** | None | Already implemented in A1 |
| **F19: Codabench submission** | `submission/format_*.py` generate zip packages | **Extend** | Low — need to use re-ranker scores instead of retriever scores | Update formatters to accept re-ranker pipeline |
| **F20: Design note** | Not code | **New** | None | Write PDF |
| **AG1: Serving-unavailable features** | Not in A1 | **New** | Low | Report metrics with/without features like `total_pageviews` |
| **AG2: Leakage test** | `tests/test_leakage.py` tests train/val boundary | **Extend** | Medium | Add per-impression leakage test for behavioural features |

---

## Key Observations from A1 Audit

### Things to Preserve
1. **Standardized schema** — both datasets use identical column names (`article_id_fixed`, `article_ids_inview`, etc.)
2. **Mode A/Mode B pattern** — retrievers have both candidate gen and in-place scoring
3. **FeatureStore** abstraction — clean save/load for processed data
4. **Evaluation harness** — already comprehensive, just needs re-ranker integration
5. **All existing tests** — must remain passing
6. **Makefile conventions** — `make` targets for each pipeline stage

### Things to Note
1. **EB-NeRD has `session_id`** in raw data (from `ebnerd_from_path`); MIND does not
2. **EB-NeRD has `published_time`** for freshness; MIND may have it in news.tsv but A1 doesn't parse it
3. **EB-NeRD has `read_time`** (dwell time); MIND does not
4. **A1's `ebrec` package** is essentially a vendored copy of the upstream ebnerd-benchmark — should not be modified
5. **A1 already uses Polars** throughout — A2 should maintain this
6. **A1 already computes beyond-accuracy metrics** — ILD, novelty, coverage
7. **NRMS/NRMSDocVec models** are TensorFlow-based; GBDT re-ranker would use LightGBM
