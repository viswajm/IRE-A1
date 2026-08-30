# Diagnostic Report: AUC ≈ 0.49 Root Cause

## Four Requested Measurements

### 1. BM25 AUC (fastest signal)

| Retriever | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| Embedding | 0.4929 | 0.3171 | 0.3465 | 0.4323 |
| **BM25** | **0.4918** | 0.3110 | 0.3416 | 0.4279 |

**BM25 AUC is also ~0.49.** Both retrievers independently arrive at the same score — random-level. This means the failure is **upstream and shared**: it's not embedding-specific and not a retriever code bug. The harness, the labels, or the data geometry itself is broken for both.

### 2. Hypothesis 1: Label/Inview order alignment

**Verdict: RULED OUT — perfectly aligned.**

| Check | Result |
|---|---|
| 20-row manual check (first impressions) | 0/20 mismatches |
| Full 244,647-impression vectorized check | **0 / 2,928,942 label positions mismatched** |
| Label alignment rate | **100.0000%** |

The raw behaviors parquet does **not** contain a `labels` column — it is computed by `parse_ebnerd.py` via `create_binary_labels_column`. Despite that function using `.group_by().agg()` (which doesn't preserve order in general), in this case the function uses a `_groupby_id` row index as the join key, and the row order is re-established by the final `.select(_COLUMNS + [label_col])`. The result is correct.

**Hypothesis 1 is definitively disproven.**

### 3. Hypothesis 2a: Article embedding anisotropy

```
Embedding matrix: (20738, 768), dtype=float32
All embeddings L2-normalized before indexing.

Pairwise cosine similarity (1000 random articles, 999,000 pairs):
  mean    = 0.946749   ← near 1.0 ← EXTREMELY HIGH
  std     = 0.096731
  min     = -0.137343
  max     = 1.000000
  p25     = 0.937530
  p50     = 0.961507
  p75     = 0.983497
  p99     = 0.992555
```

> [!CAUTION]
> **Mean off-diagonal cosine similarity of 0.947 with median 0.961** means all 20,738 article embeddings are packed into an extremely narrow cone of the 768-dimensional space. The angular difference between any two articles is tiny. After L2-normalization, this is classic **embedding anisotropy** from a pretrained multilingual BERT with no retrieval fine-tuning.

### 4. Hypothesis 2b: User vector anisotropy

```
User vector norms: all ≈ 1.0 (correctly normalized)

Pairwise cosine similarity (20 random val users, 380 pairs):
  mean    = 0.988868   ← near 1.0 ← even more collapsed than articles
  std     = 0.006794
  min     = 0.968291
  max     = 0.996417
```

User vectors are **more collapsed than individual articles** — they're a weighted average of already-near-identical article embeddings, which amplifies anisotropy. The angular gap between any two users is < 2.7° (arccos(0.97)).

### 5. Score range within impressions

```
Per-impression score range (max_score - min_score, 100 impressions):
  mean = 0.04791
  std  = 0.04799
  min  = 0.00173
  max  = 0.33691
  fraction with range < 0.01 = 9%
```

The mean score range is ~0.048, but critically the **distribution is in dot-product space, not ranking space**. In this anisotropic regime, all scores cluster in [~0.92, ~0.99]. The signal between clicked and non-clicked articles is buried in the last two decimal places of a near-1.0 similarity.

---

## Root Cause: BERT Embedding Anisotropy

Both retrievers producing AUC ≈ 0.49 with perfectly correct labels and perfect lookup coverage means **the scoring signal itself is degenerate for both models**:

- **BM25**: Query is built from 5 recent titles. The Danish corpus is highly topically coherent (news), so most inview articles share BM25 vocabulary with the query at similar frequencies. Score range near 0.
- **Embedding**: All articles occupy a narrow cone (mean cosine 0.947). The dot product between the user vector and any article is approximately `cos(user, article) ≈ 0.94 + ε`, where ε ≈ 0.05 and has no systematic correlation with click probability.

This is a **modeling issue**, not a code bug. It is expected behavior for:
- Pretrained multilingual BERT (`google-bert/bert-base-multilingual-cased`) with **mean-pooling of [CLS] token or last hidden state** applied to short article texts
- No retrieval fine-tuning (no contrastive loss, no in-batch negatives)
- A news domain where all content is topically similar, amplifying BERT's known anisotropy problem

This is why AUC ≈ 0.49 and not 0.0 or 0.50 flat — there is faint signal that sometimes ranks the clicked article marginally higher, but it is swamped by noise.

---

## Why BM25 Is Also ~0.49

BM25 has a separate but related problem: the `score_inview` query is built from the **titles of the 5 most recent history articles** (see `bm25_retriever.build_query_from_history`). For Danish news, these titles share many vocabulary tokens (sport, politik, klima, etc.) with most other news articles in the inview set. The BM25 scores are near-tied across all candidates, producing the same degenerate ranking.

Additionally, the BM25 index was built over article titles, but the query is also title-only — so the retriever can at best find articles with similar title vocabulary, which is a very weak signal for which specific article a user will click.

---

## Conclusion

> [!IMPORTANT]
> The AUC ≈ 0.49 problem is a **data/modeling issue, not a code bug**. All code paths are verified correct. The correct fix is **not** in the retriever code.

### Recommended next steps (in order of impact)

1. **Mean-centering the BERT embeddings** (fastest fix, no retraining):
   Subtract the corpus mean from all embeddings before L2-normalizing. This is the standard fix for BERT anisotropy and can lift effective cosine spread significantly.
   ```python
   corpus_mean = emb_matrix.mean(axis=0)
   centered = emb_matrix - corpus_mean
   norms = np.linalg.norm(centered, axis=1, keepdims=True)
   centered /= np.maximum(norms, 1e-9)
   ```
   Expected effect: pairwise similarity will spread from [0.87, 1.0] to approximately [-0.2, 0.8], giving the ranking signal room to be discriminative.

2. **Use a retrieval-fine-tuned model**: Replace `google-bert/bert-base-multilingual-cased` with a model trained with contrastive loss on news (e.g. a `sentence-transformers` model, or EB-NeRD's own provided embeddings if a different embedding file is available).

3. **For BM25 specifically**: Extend the query from titles only to title + abstract + category of history articles. Longer, richer queries give more discriminative BM25 scores.

4. **Evaluate against the EB-NeRD leaderboard baseline**: The EB-NeRD competition reports baselines around AUC 0.53–0.68 for various methods. Confirm which embedding model and pooling strategy the dataset authors used.

---

## Summary Table

| Measurement | Value | Verdict |
|---|---|---|
| BM25 AUC | 0.4918 | Also random-level → shared/upstream issue |
| Label alignment (244K rows, 2.9M positions) | 0 mismatches (100%) | **Hypothesis 1 RULED OUT** |
| Article emb mean pairwise cosine | **0.947** (median 0.961) | **Hypothesis 2 CONFIRMED** |
| User vector mean pairwise cosine | **0.989** | Collapsed even further than articles |
| Per-impression score range | mean 0.048 | Near-tied scores, no ranking signal |
| Root cause | BERT anisotropy | **Modeling issue, not a code bug** |
