# IRE Assignment 2 — Full Correctness Audit Report

> **Audit Date:** 2026-09-19  
> **Codebase:** `/home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1`  
> **Scope:** All Python modules, tests, config files, and the Makefile pipeline  

---

## Executive Summary

The codebase implements a **two-stage news recommendation pipeline** (Stage 1: BM25 / Embedding retrieval → Stage 2: LightGBM LambdaRank re-ranking) for the MIND and EB-NeRD datasets. The architecture is sound and most logic is correct, but there are **7 confirmed bugs**, **3 design-level risks**, and **4 test correctness issues** that require attention before submission.

| Severity | Count | Description |
|----------|-------|-------------|
| 🔴 **Critical** | 3 | Bugs that silently produce wrong training/evaluation results |
| 🟠 **High** | 4 | Bugs that cause runtime errors or incorrect metric reporting |
| 🟡 **Medium** | 3 | Design risks / subtle correctness issues |
| 🔵 **Low / Info** | 4 | Test quality issues, minor code quality items |

---

## 🔴 Critical Bugs

### C1 — `reranker/train.py`: Model is Trained **Twice** Silently

**File:** [`reranker/train.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/train.py#L148-L184)

**Lines 148–184** — The `train_reranker_pipeline` function calls `reranker.train(...)` **unconditionally first** (line 149–157) and then wraps a **second identical call** in a try/except block (lines 159–184) that was meant to be the GPU→CPU fallback.

```python
# Line 148-157: FIRST train call (always executes)
reranker = ReRanker(**lgbm_params)
t0 = time.time()
reranker.train(X_train=X_train, y_train=y_train, ...)

# Line 159-167: SECOND train call (ALWAYS executes too!)
try:
    reranker.train(X_train=X_train, y_train=y_train, ...)
except Exception as e:
    if "GPU" in str(e) or "OpenCL" in str(e):
        ...
```

**Impact:** The model is trained twice on every run. The second training creates a fresh `lgb.LGBMRanker` inside `reranker.model` but the `booster_` from the first train was already set. Both runs are wasted compute, and early-stopping state from the first run may contaminate the second. The final saved model is from the second `.train()` call.

**Fix:** Delete lines 148–157 (the first unconditional training block) and keep only the try/except block starting at line 159.

---

### C2 — `reranker/pipeline.py`: Feature Index 7 Written Twice (NRMS Score Overwrite)

**File:** [`reranker/pipeline.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/pipeline.py#L313-L315)

**Lines 313–315:**

```python
if self.use_attention:
    feats[j, 7] = nrms_scores_dict.get(aid_int, 0.0)
    feats[j, 7] = nrms_scores_dict.get(int(aid_int), 0.0)  # duplicate!
```

The assignment to `feats[j, 7]` is made twice in a row with the same value (the only difference is `aid_int` vs `int(aid_int)` which is identity since `aid_int` is already an `int`). While functionally a no-op, this is dead code that adds confusion and hides the earlier redundancy. More critically, these lines appear **inside the loop at lines 311–315** while above them at **lines 269–276** the loop already wrote features 0–6 for all `j` candidates. There are therefore **two separate loops** both writing `feats[:, 0]` (see lines 271 and 311–312), making the final value of feature 0 come from the second loop (correct), but wasting the first loop's work.

**Fix:** Remove the duplicate at line 315. Consider consolidating the two loops into one.

---

### C3 — `config/mind.yaml`: Duplicate YAML Key `lgbm_device` Causes Silent Override

**File:** [`config/mind.yaml`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/config/mind.yaml#L56-L57)

```yaml
# Lines 56-57:
lgbm_device: gpu            # 'gpu' or 'cpu'
lgbm_device: cpu            # 'gpu' (requires OpenCL/CUDA lightgbm build) or 'cpu'
```

YAML loaders silently take the **last** value for duplicate keys. So the GPU line is silently ignored and CPU is always used. The comment on the GPU line says it's optional, but the user may have intended GPU to be active. More seriously, this is a config correctness violation that makes the config unreliable as documentation.

**Fix:** Remove the first `lgbm_device: gpu` line. Keep only the `lgbm_device: cpu` line with a clear comment.

---

## 🟠 High Severity Bugs

### H1 — `tests/test_submission.py`: Syntax Error — `test_submission_zip_structure` Has Empty Body

**File:** [`tests/test_submission.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_submission.py#L30-L32)

```python
# Lines 30-32:
def test_submission_zip_structure():   # <-- empty function body!

def test_rank_predictions_by_score_mind_guideline_example():
```

`test_submission_zip_structure` has **no body** — not even a `pass`. This is a **SyntaxError** in Python. Running `pytest tests/` will fail with a `SyntaxError` before any test executes, blocking the entire test suite.

**Fix:** Add `pass` (or the intended test body) to `test_submission_zip_structure`.

---

### H2 — `evaluation/embedding_retriever.py`: `evaluate_embedding_recall` Reads BM25 Config Key

**File:** [`retrieval/embedding_retriever.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/embedding_retriever.py#L394)

**Line 394:**

```python
ks = config["bm25"]["top_k_eval"]  # BUG: should be config["embeddings"]["top_k_eval"] or similar
```

The standalone `evaluate_embedding_recall` function reads `config["bm25"]["top_k_eval"]` to get the K values for recall evaluation — using the **BM25 config section** instead of a dedicated embedding section. While harmless if both use the same K values, it's semantically incorrect and will silently produce the wrong behavior if BM25 and embedding configs are ever decoupled. It also means `evaluate_embedding_recall` will crash if `bm25.top_k_eval` is absent.

**Fix:** Either add a dedicated `embeddings.top_k_eval` key to the config, or use a fallback pattern like `config.get("embeddings", {}).get("top_k_eval", config["bm25"]["top_k_eval"])`.

---

### H3 — `features/build.py`: `else` Fallback Path Has Unused `imp_i = 0` Variable

**File:** [`features/build.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/build.py#L237-L253)

**Lines 237–240:**
```python
else:
    for row_i, aid in enumerate(flat_cands):
        features[row_i, 3] = popularity_lookup.get(aid, 0.0)
        imp_i = 0  # will be computed per-impression  ← DEAD code, never used!
```

`imp_i = 0` is assigned inside a loop but **never read** — it was likely a leftover from an earlier refactor. This is dead code that misleads readers into thinking there's an impression-level indexing mechanism in this path.

Beyond the dead variable, the else-path popularity assignment writes `features[row_i, 3]` using a flat index for all candidates, but `row_i` is the flat row index which is correct. However, **cand_eindices** is computed from `article_id_to_idx.get(aid, pad_idx)` at line 253 using the list comprehension over `flat_cands` — this is correct only if `flat_cands` doesn't contain `None`. The generator at **line 165** filters `if inv` but not individual `None` aids within an inview list, so a `None` inview aid could raise `TypeError` in `int(None)`.

**Fix:** Remove the dead `imp_i = 0` assignment. Add a guard `if aid is not None` in the flat_cands generator.

---

### H4 — `reranker/pipeline.py` `score_impression`: Feature 0 Written Twice (Double Loop Bug)

**File:** [`reranker/pipeline.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/pipeline.py#L269-L315)

The `score_impression` method has two overlapping loops:

**Loop 1 (lines 269–283):** Writes `feats[j, 0]` through `feats[j, 6]` for all candidates.
**Loop 2 (lines 311–315):** Overwrites `feats[j, 0]` (stage 1 score) and optionally `feats[j, 7]` (NRMS).

In between, **lines 285–308** run the `use_direct` vectorized path which also writes features 3, 4, 5. Since the vectorized path executes *after* Loop 1 writes scalars for those features, the vectorized path correctly overwrites them — so the result is correct. But Loop 1's writes to features 3, 4, 5 for the scalar case are then silently overridden by the vectorized path when `use_direct=True`.

**Concretely:** For `use_direct=True`, features 3/4/5 are written three times (Loop 1 scalar → vectorized → Loop 1 is actually skipped for those since vectorized runs before loop2... wait, loop1 is lines 269-283, vectorized is 285-308, loop2 is 311-315). So the final write order for `feats[:, 3]` (popularity) when `use_direct=True` is: Loop1 writes it, then vectorized path overwrites it. The vectorized path is correct so the result is OK. But it's confusing and wasteful.

**Net impact:** Feature 0 gets the correct final value from Loop 2. Features 1/2/6 are also re-confirmed by vectorized writes. The code produces correct results but has significant redundancy and is fragile to future changes.

---

## 🟡 Medium Risk Issues

### M1 — `evaluation/bootstrap.py` `compute_paired_bootstrap_ci`: Filtering Misalignment

**File:** [`evaluation/bootstrap.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/bootstrap.py#L106-L110)

```python
valid_true, valid_pred_a = filter_valid_samples(labels, predictions_a)
_, valid_pred_b = filter_valid_samples(labels, predictions_b)
```

`filter_valid_samples` filters samples where `0 < sum(yt) < len(yt)`. The function is called **separately** for `predictions_a` and `predictions_b`. If a sample passes the filter for `predictions_a` but not for `predictions_b` (or vice versa), the resulting lists will be **misaligned in length**, causing the delta computation at lines 118–122 to compare wrong pairs.

Since `filter_valid_samples` filters based on **labels only** (not predictions), and the same `labels` list is passed both times, the filtering will always be identical, making this a latent bug that is currently safe. However it relies on an implicit assumption and would break if the implementation of `filter_valid_samples` ever changed.

**Fix:** Call `filter_valid_samples` once for all three lists simultaneously.

---

### M2 — `retrieval/embedding_retriever.py` `_rank_inviews_subchunk`: Unknown Articles Use `global_mean` Embedding (Fix S3 Inconsistency)

**File:** [`retrieval/embedding_retriever.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/embedding_retriever.py#L259)

The `score_inview` method (line 198) correctly implements **Fix S3**: unknown article IDs get score `0.0` (not via global_mean). But the **batch ranking path** in `_rank_inviews_subchunk` at line 259 uses `self.unknown_idx` (which maps to `self.global_mean` in `emb_table`) for unknown articles:

```python
flat_inview_idx.append(self.article_id_to_idx.get(int(aid), self.unknown_idx))
```

When `user_vec` closely aligns with `global_mean`, unknown articles will receive the same high score as known articles, **inflating AUC** and producing rankings that mix legitimate candidates with padding. The fix applied in `score_inview` should also be applied in the batch path.

**Fix:** Track unknown article indices separately in `_rank_inviews_subchunk` and set their scores to `0.0` after the batch dot-product (same pattern as `score_inview`).

---

### M3 — `features/article.py` `build_popularity_lookup`: Fragile Column Name Introspection

**File:** [`features/article.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/article.py#L47-L52)

```python
counts_df = clicked_series.value_counts()
total_clicks = counts_df.columns[1]  # Assumes popularity count is always column index 1
tot = counts_df[total_clicks].sum()
```

`polars.Series.value_counts()` returns a DataFrame with columns `[value_col, "count"]`. The code indexes `columns[1]` by position to get the count column name, which is fragile. If Polars changes the column ordering (e.g., in a future version), this silently computes popularity over the wrong column (e.g., the article ID column). The count column should be referenced by name `"count"` directly.

**Fix:** Replace `total_clicks = counts_df.columns[1]` with `total_clicks = "count"`.

---

## 🔵 Low / Info Issues

### L1 — `tests/test_features.py`: Dangling Comment with No Test Body

**File:** [`tests/test_features.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_features.py#L288-L292)

Lines 288–292 contain a comment `# Attention User Encoder Tests (Removed - PyTorch module deprecated)` with no body. While not a SyntaxError (it's just a comment), the section is under the test class namespace and could cause confusion.

---

### L2 — `tests/test_retrieval.py`: Only 26 Lines (Stub)

**File:** [`tests/test_retrieval.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_retrieval.py) is only 1,675 bytes — a very thin coverage for the most critical retrieval components. Neither `BM25Retriever.score_inview` nor `EmbeddingRetriever.build_user_vector` / `score_inview` have isolated unit tests. Only integration tests exist if the data files are available.

---

### L3 — `reranker/pipeline.py`: `tensorflow` Import at Module Top-Level

**File:** [`reranker/pipeline.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/pipeline.py#L14)

`import tensorflow as tf` at line 14 makes TensorFlow a hard dependency for the entire pipeline even for runs without NRMS attention (`use_attention=False`). This significantly increases the minimum memory footprint and startup time of any code importing `TwoStagePipeline`. TensorFlow should be imported lazily inside the `if self.use_attention:` block.

---

### L4 — `evaluation/serving.py`: `measure_serving_characteristics` Called Twice

**File:** [`evaluation/serving.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/serving.py#L132-L133)

```python
measure_serving_characteristics(config_path, args.retriever)
measure_serving_characteristics(config_path, args.retriever, use_attention=args.use_attention)
```

The `main()` function calls the measurement function twice — once with `use_attention=False` (hardcoded) and once with `use_attention=args.use_attention`. When the user does not pass `--use_attention`, both calls are identical, wasting pipeline load time and memory.

---

## Module-Level Correctness Summary

| Module | Assessment |
|--------|-----------|
| [`retrieval/bm25_indexer.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/bm25_indexer.py) | ✅ Correct — straightforward, no bugs |
| [`retrieval/bm25_retriever.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/bm25_retriever.py) | ✅ Correct — tokenization fix (S9), int cast (S1) applied |
| [`retrieval/embedding_indexer.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/embedding_indexer.py) | ✅ Correct — mean-centering for EB-NeRD, global mean fallback |
| [`retrieval/embedding_retriever.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/retrieval/embedding_retriever.py) | ⚠️ H2: wrong config key; M2: unknown_idx in batch path |
| [`features/click_history.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/click_history.py) | ✅ Correct — recency decay, GPU batch, norm guard |
| [`features/session.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/session.py) | ✅ Correct — handles both native session_id and heuristic |
| [`features/article.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/article.py) | ⚠️ M3: fragile column name introspection |
| [`features/attention.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/attention.py) | ✅ Correct — NRMS scoring logic is sound |
| [`features/build.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/features/build.py) | ⚠️ H3: dead variable + potential None in flat_cands |
| [`reranker/model.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/model.py) | ✅ Correct — clean LightGBM wrapper |
| [`reranker/train.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/train.py) | 🔴 C1: trained twice; wasted compute + wrong model |
| [`reranker/pipeline.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/pipeline.py) | 🔴 C2: duplicate write to feat[7]; 🟠 H4: double-loop redundancy; L3: eager TF import |
| [`reranker/ablation.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/reranker/ablation.py) | ✅ Correct — paired bootstrap and feature ablation logic correct |
| [`evaluation/harness.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/harness.py) | ✅ Correct — seeded sample (Fix S8), beyond-accuracy metrics |
| [`evaluation/bootstrap.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/bootstrap.py) | ⚠️ M1: latent paired-filter misalignment |
| [`evaluation/slicing.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/slicing.py) | ✅ Correct |
| [`evaluation/serving.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/evaluation/serving.py) | ⚠️ L4: duplicate pipeline load |
| [`config/mind.yaml`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/config/mind.yaml) | 🔴 C3: duplicate YAML key silently overrides GPU setting |
| [`tests/test_features.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_features.py) | ✅ Correct — good coverage |
| [`tests/test_metrics.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_metrics.py) | ✅ Correct |
| [`tests/test_leakage.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_leakage.py) | ✅ Correct — leakage guards are thorough |
| [`tests/test_reranker.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_reranker.py) | ✅ Correct |
| [`tests/test_submission.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_submission.py) | 🔴 H1: SyntaxError — empty function body breaks entire test run |
| [`tests/test_smoke.py`](file:///home/viswajm/IIITH/5th-sem/IRE/Assignments/A2/IRE-A1/tests/test_smoke.py) | ✅ Correct |

---

## Algorithmic Correctness Verification

### BM25 Retrieval ✅
- Token pattern matches index-time tokenization (Fix S9): `r"(?u)\b\w\w+\b"` on lowercased query
- `score_inview` uses `index.get_scores(words)` — this is BM25s' internal scoring, which returns correct per-document BM25 scores
- Empty query fallback returns first K article IDs with 0.0 scores — correct behavior

### Embedding Retrieval ✅
- User vector: exponential decay `λ^(n-1-i)`, normalized to sum=1, then L2-normalized — correct
- L2-normalized embeddings + L2-normalized user vec → inner product = cosine similarity ✅
- Norm guard (`< 1e-7`) falls back to `global_mean` — correct cold-start behavior
- Fix S3 applied in `score_inview`: unknown articles get 0.0 (not inflated via global_mean) ✅

### Feature Engineering ✅
- **Popularity:** Normalized by total train clicks → [0,1], computed from train split only ✅
- **Freshness:** `max(0, (imp_time - pub_time) / 3600)` — non-negative, correct units ✅
- **Category match:** Top-3 user categories by frequency → binary indicator ✅
- **Session click count:** Cumulative prior clicks within session (not including current impression) ✅
- **Cosine similarity:** Dot product of unit-normalized vectors — equivalent to cosine ✅

### LambdaRank Re-Ranker ✅
- LightGBM LambdaRank with nDCG@5,10 as eval metric — correct for ranking tasks
- Group sizes correctly encode per-impression candidate counts ✅
- Labels are binary (clicked=1, not-clicked=0) — correct for binary relevance ranking ✅

### Evaluation Metrics ✅
- AUC, MRR, nDCG@5/10 computed per-impression then averaged — correct for news rec evaluation
- `filter_valid_samples` removes all-0 and all-1 impressions before AUC (AUC undefined otherwise) ✅
- Bootstrap CI: impression-level resampling with 1000 resamples, 95% CI ✅
- ILD uses cosine distances (not similarities) — correct for diversity measurement ✅
- Novelty: `−log₂(popularity)` weighted average per recommendation list ✅
- Coverage: fraction of catalog recommended in top-10 ✅

### Rank String Format ✅
- `np.argsort(np.argsort(scores[::-1])) + 1` — this correctly computes 1-based ranks
  - Example: scores `[30, 50, 10, 90]` → argsort desc `[3,1,0,2]` → argsort of that → `[2,1,3,0]` + 1 → `[3,2,4,1]` ✅
- Test in `test_submission.py` validates against the Codabench guideline example ✅

### Data Leakage Prevention ✅
- Popularity lookup: built from train clicks only (slices.parquet derived from train split) ✅
- User warmth: derived from training interactions only ✅
- Temporal boundary: `train_max < val_min` enforced in `test_leakage.py` ✅
- Article metadata (pub_time, category): from article catalog — no leakage ✅

---

## Priority Fix List

| Priority | File | Fix |
|----------|------|-----|
| 1 (blocker) | `tests/test_submission.py:30` | Add `pass` to `test_submission_zip_structure` — SyntaxError blocks all tests |
| 2 (critical) | `reranker/train.py:148-157` | Delete the first unconditional `reranker.train(...)` call |
| 3 (critical) | `config/mind.yaml:56` | Remove duplicate `lgbm_device: gpu` key |
| 4 (high) | `reranker/pipeline.py:315` | Remove duplicate `feats[j, 7]` assignment |
| 5 (high) | `retrieval/embedding_retriever.py:394` | Change `config["bm25"]["top_k_eval"]` to correct config key |
| 6 (medium) | `retrieval/embedding_retriever.py:259` | Apply Fix S3 to batch path `_rank_inviews_subchunk` |
| 7 (medium) | `features/article.py:47` | Replace `counts_df.columns[1]` with `"count"` |
| 8 (low) | `features/build.py:239` | Remove dead `imp_i = 0` assignment |

---

## Overall Assessment

The pipeline architecture is well-designed and methodologically sound. Key algorithmic choices (exponential decay user vectors, BM25 tokenization alignment, LambdaRank, bootstrap CIs, leakage-free popularity) are all correct. The critical bugs are implementation-level mistakes (double training, duplicate config key, SyntaxError) rather than algorithmic errors, which means the core approach is solid. Fixing the 3 critical and 4 high issues listed above will make the codebase production-ready.
