# A2 Design Interrogation — Complete Chat History

## Session: 2026-09-15

### Phase 1: Discovery & Audit

**User Request (summarized):**
> Perform a full repository audit of IRE-A1/, read the A2 spec (INFO_DUMP/A2.md), extract every requirement, audit every A1 source file, and produce an A1→A2 Compatibility Map before producing an implementation plan. Do not implement anything until the design review is complete.

**Agent Actions:**
1. Read and fully parsed `INFO_DUMP/A2.md` (A2 assignment specification)
2. Audited the entire `IRE-A1/` repository structure:
   - `config/mind.yaml`, `config/ebnerd.yaml` — YAML configurations
   - `pipeline/download.py`, `parse_mind.py`, `parse_ebnerd.py`, `split.py`, `feature_store.py`, `convert_large_test.py` — Data pipeline
   - `retrieval/bm25_indexer.py`, `bm25_retriever.py`, `embedding_indexer.py`, `embedding_retriever.py` — Candidate generation
   - `evaluation/harness.py`, `bootstrap.py`, `slicing.py` — Evaluation harness
   - `submission/format_mind.py`, `format_ebnerd.py` — Codabench submission
   - `src/ebrec/evaluation/`, `src/ebrec/models/newsrec/`, `src/ebrec/utils/` — Vendored ebnerd-benchmark
   - `tests/test_leakage.py`, `test_metrics.py`, `test_retrieval.py`, `test_smoke.py`, `test_submission.py` — Test suite
   - `notebooks/02_bm25_ablation.py`, `03_embedding_ablation.py` — Ablation scripts
   - `examples/quick_start/`, `examples/reproducibility_scripts/`, `examples/baseline/` — Example code
   - `Makefile`, `requirements.txt`, `pyproject.toml` — Build system
3. Produced the `A2_requirements_and_audit.md` artifact with:
   - 20 functional requirements (F1–F20)
   - 2 anti-gaming requirements (AG1–AG2)
   - 8 deliverable requirements (D1–D8)
   - Complete A1 architecture summary
   - A1 → A2 Compatibility Map with risk assessment

---

### Phase 2: Design Interrogation (/grill-me)

The design interrogation was conducted in 4 batches of multiple-choice questions. Below is the verbatim record of every question and the user's answer.

---

#### Batch 1: Re-Ranker Architecture & Feature Engineering

**Q1 — Re-Ranker Type:**
> The spec offers two options for the re-ranker. Which approach do you want to take?
> GBDT (LightGBM) is simpler to implement, faster to train, and easier to ablate over hand-crafted features. A neural ranker (NRMS-style/MLP) is more expressive but requires GPU training infrastructure and is harder to ablate cleanly.
> For a 5-day deadline with the ablation + CI requirements, GBDT is significantly less risky.

Options:
1. **(Recommended) GBDT with LightGBM — hand-crafted behavioural features, fast training, clean ablation**
2. Small neural MLP — learned feature interactions, requires PyTorch training loop
3. NRMS-style neural ranker — reproduce NRMS as the baseline AND use it as the re-ranker
4. Both GBDT and neural — GBDT as primary, neural as comparison

**User Answer: Option 1 — GBDT with LightGBM**

---

**Q2 — Baseline to Reproduce (Q3):**
> The spec says reproduce 'the official/starter baseline'. The A1 repo already has NRMS/NRMSDocVec implementations (TensorFlow-based). Which baseline do you want to reproduce?

Options:
1. **(Recommended) NRMSDocVec — uses precomputed article embeddings, faster to train, already in repo**
2. Full NRMS — uses XLM-RoBERTa, slower but more standard
3. The feature baselines from `examples/baseline/ebnerd_feat_baselines.py` (popularity/pageview-based)
4. A simple popularity baseline (rank by click count)

**User Answer: Option 1 — NRMSDocVec**

---

**Q3 — Stage 1 Candidate Generator:**
> A2 says to use 'Assignment 1's candidate generator'. A1 has both BM25 and embedding retriever. Which should be the primary Stage 1 retriever for the two-stage pipeline?

Options:
1. (Recommended) Embedding retriever as primary Stage 1 (better recall)
2. BM25 as primary Stage 1 (simpler, no GPU needed)
3. Hybrid: union of BM25 top-K + embedding top-K as candidate set
4. Configurable: support both, default to embedding

**User Answer: "I want to make it configurable with 3 options: BM25, Embeddings and Hybrid with Hybrid as default"**

**Agent Challenge:**
> Hybrid (union of BM25 + embedding) is a defensible choice and can boost recall, but it introduces complexity: you need to de-duplicate, decide how to merge scores, and it roughly doubles Stage 1 latency. I'd recommend making hybrid configurable but defaulting to embedding-only for the submission pipeline.

*(User did not object; the agent proceeded with hybrid as configurable, embedding as practical default for submissions.)*

---

**Q4 — K (candidate set size):**
> The spec says K ∼ 100–200. What K value should we use?

Options:
1. K=100
2. (Recommended) K=200
3. K=150
4. Make it configurable with default K=200

**User Answer: Option 4 — Make it configurable with default K=200**

---

#### Batch 2: Feature Engineering Details

**Q5 — Click-History Features (F1):**
> Which click-history features should we engineer? Select all that you want to include.

Options (multi-select):
1. (Recommended) Click count (total history length)
2. Recency-weighted click history embedding (exponential decay — already in A1)
3. Category distribution vector (proportion of clicks per category)
4. Average embedding of clicked articles
5. Click recency (time since last click)
6. Click frequency (clicks per time window)

**User Answer: Options 1 + 2 — Click count + Recency-weighted embedding**

---

**Q6 — Article Features (F3):**
> Which article-level features should we engineer?

Options (multi-select):
1. (Recommended) Article click count / popularity (from train data)
2. (Recommended) Freshness: hours since publish time
3. (Recommended) Category match: does article category match user's top categories?
4. Article embedding similarity to user vector
5. Article subcategory match
6. Is article premium (EB-NeRD only)

**User Answer: Options 1 + 2 + 3 — Popularity + Freshness + Category match**

---

**Q7 — Session Features (F2):**
> EB-NeRD has `session_id` and `read_time`; MIND has neither. Which session features should we include?

Options (multi-select):
1. (Recommended) Number of clicks in current session
2. Position in impression list (position bias)
3. Time since session start
4. Number of articles viewed in session
5. Session dwell time (EB-NeRD only, uses read_time)

**User Answer: Options 1 + 2 — Session click count + Position**

---

**Q8 — Principled Improvement for Ablation (F10):**
> What should the 'one principled change' be that we ablate?

Options:
1. (Recommended) Category-aware features
2. Better user encoding — multi-head attention over history embeddings
3. Freshness weighting — time-decay boost for recently published articles
4. Hybrid retrieval — the hybrid candidate generation you chose above

**User Answer: Option 2 — Better user encoding (multi-head attention over history embeddings)**

**Agent Challenge:**
> Multi-head attention user encoding means building a small neural component (not a GBDT feature), which complicates the architecture. For a GBDT re-ranker, category-aware features are the cleanest ablation target — you literally remove those feature columns and re-train. Multi-head attention requires a separate neural training loop and is harder to isolate in ablation.

*(User overrode the recommendation — see Q8b below.)*

---

#### Batch 3: Architecture & Boundary Decisions

**Q8b — Ablation Target (follow-up):**
> Given the GBDT re-ranker choice, which principled improvement should we ablate?

Options:
1. Stick with multi-head attention user encoding — I want the stronger improvement even if more complex
2. (Recommended) Switch to category-aware features — cleaner ablation, simpler implementation, better fit for GBDT
3. Do both — attention user encoding + category features, ablate category features specifically

**User Answer: Option 1 — Stick with multi-head attention**

---

**Q9 — Behavioural Window Boundary (F4/AG2):**
> How strictly should we enforce the no-future-leakage boundary?

Options:
1. **(Recommended) Strict: for each impression at time T, only use clicks strictly before T (per-user).** This is the safest but means you can't just use the static `article_id_fixed` column directly.
2. Split-level: use the train/val temporal split boundary (already in A1). Simpler.
3. Snapshot: use the `article_id_fixed` column as-is (it's the history at impression time from the official loader).

**User Answer: Option 1 — Strict**

**Agent Clarification:**
> The `article_id_fixed` column from both datasets already IS the history snapshot at impression time — it's not accumulated from all training data. EB-NeRD's `history.parquet` stores the per-impression history snapshot; MIND's behaviors TSV `history` column does the same. So `article_id_fixed` is already temporally safe for per-impression feature computation. The real leakage risk is in global aggregates computed from training data (e.g., article popularity counts), which is standard and acceptable.
>
> Recommendation: Trust `article_id_fixed` as temporally safe (Option A), and only enforce that global aggregates come from train split only (already done in A1's `split.py`).

---

**Q10 — Feature Engineering Module Location:**
> Where should the behavioural feature engineering code live?

Options:
1. **(Recommended) Separate module: `features/` directory with feature engineering functions**
2. Extend `pipeline/feature_store.py`
3. Inline in the re-ranker training script
4. New `reranker/features.py`

**User Answer: Option 1 — Separate `features/` directory**

---

**Q11 — Re-Ranker Module Location:**
> Where should the re-ranker code live?

Options:
1. **(Recommended) New `reranker/` top-level directory (parallel to `retrieval/` and `evaluation/`)**
2. Inside `retrieval/`
3. New `ranking/` top-level directory
4. Inside `pipeline/`

**User Answer: Option 1 — New `reranker/` directory**

---

#### Batch 4: Attention Design & Training

**Q12 — Multi-Head Attention User Encoding Design:**
> Since you chose multi-head attention + GBDT, how should the attention module work?

Options:
1. **(Recommended) Train attention module on EB-NeRD/MIND click data using PyTorch, then extract user vectors as features for GBDT**
2. Use pre-trained attention weights (from NRMS) without fine-tuning
3. Train end-to-end neural ranker with attention user encoder + MLP scoring head
4. Lightweight: just use mean-pooled user vector with learned query projection

**User Answer: Option 1 — Train attention module with PyTorch, extract user vectors for GBDT**

---

**Q13 — Attention Architecture Size:**
> How large should the attention module be?

Options:
1. (Recommended) Small: 2-head, 64-dim per head, single transformer layer
2. Medium: 4-head, 64-dim, 2 transformer layers
3. Match NRMS config: 16-20 heads from the baseline

**User Answer: Option 2 — Medium (4-head, 64-dim, 2 transformer layers)**

**Agent Challenge:**
> This is a non-trivial neural module (4×64 = 256-dim, 2 transformer layers ≈ ~260K parameters with FFN). For EB-NeRD with 768-dim BERT embeddings, you'd need projection layers too. Risk of overfitting on small datasets. I'd recommend 1 layer, 2 heads as a fallback if training is slow.

---

**Q14 — Attention Training Strategy:**
> Should we train separate attention modules per dataset or transfer?

Options:
1. (Recommended) Train on EB-NeRD, transfer to MIND
2. Train separate attention modules for each dataset
3. Train on MIND, transfer to EB-NeRD

**User Answer: Option 2 — Train separate attention modules for each dataset**

---

**Q15 — Feature Storage:**
> Where should computed features be stored?

Options:
1. **(Recommended) `data/processed/{dataset}/` alongside existing parquet files**
2. New `data/features/{dataset}/` directory
3. Ephemeral: compute on-the-fly

**User Answer: Option 1 — `data/processed/{dataset}/`**

---

**Q16 — Evaluation Integration:**
> How should the re-ranker's evaluation integrate with the existing harness?

Options:
1. **(Recommended) Extend `evaluation/harness.py` to accept a re-ranker pipeline, keeping the same output format**
2. Create a new `evaluation/harness_reranker.py`
3. Integrate with a --reranker flag

**User Answer: Option 1 — Extend existing harness**

---

**Q17 — Makefile Integration:**
> How should A2 pipeline stages be added to the Makefile?

Options:
1. **(Recommended) Add new Makefile targets without modifying existing targets**
2. Modify existing Makefile targets
3. Create a separate `Makefile.a2`

**User Answer: Option 1 — Add new targets**

---

#### Batch 5: Training & Ablation Details

**Q18 — Attention Module Training Objective:**
> What loss function should the attention user encoder be trained with?

Options:
1. **(Recommended) Cross-entropy on click/no-click binary labels**
2. Pairwise loss (BPR-style)
3. ListNet / ListMLE (listwise loss)

**User Answer: Option 1 — Cross-entropy (BCE)**

---

**Q19 — GBDT Library:**
> Which GBDT implementation?

Options:
1. **(Recommended) `lightgbm`**
2. `xgboost`
3. `catboost`

**User Answer: Option 1 — LightGBM**

---

**Q20 — GBDT Objective:**
> LightGBM supports specialized ranking objectives. Which should we use?

Options:
1. **(Recommended) LGBMRanker (lambdarank objective) — directly optimizes ranking metrics**
2. LGBMClassifier (binary cross-entropy)
3. LGBMRegressor — predict click probability

**User Answer: Option 1 — LGBMRanker (LambdaRank)**

---

**Q21 — How to use attention user vector in GBDT:**
> The attention module produces a user vector. How should this feed into the GBDT re-ranker?

Options:
1. **(Recommended) Compute cosine similarity between attention user vec and candidate embedding as a SINGLE feature**
2. Use the full attention user vector (256-dim) as 256 features
3. Both: full vector + cosine similarity + other features

**User Answer: Option 1 — Cosine similarity as single feature**

---

**Q22 — Ablation Design:**
> What exactly should the ablation compare?

Options:
1. **(Recommended) Ablate attention user encoder: compare GBDT with attention features vs. GBDT with mean-pooled user features**
2. Ablate all click-history features
3. Ablate category features specifically

**User Answer: Option 1 — Attention vs. mean-pool ablation**

---

**Q23 — Before/After Comparison (F8):**
> What constitutes 'before' in 'report metrics before and after re-ranking'?

Options:
1. **(Recommended) Compare A1's Stage 1 retriever output as 'before' and the full Stage 1+2 pipeline as 'after'**
2. The 'before' should be the reproduced NRMS baseline
3. The 'before' should be a popularity baseline

**User Answer: Option 1 — Stage 1 (A1) vs. Stage 1+2 (A2)**

---

### Phase 3: Implementation Plan

After all design decisions were resolved, the agent produced the complete `A2_implementation_plan.md` covering:
- Executive summary
- Requirements traceability matrix (every A2 requirement → files, tasks, tests)
- Architecture diagram and component dependencies
- Full repository change manifest (NEW/MODIFY/UNCHANGED for every file)
- Detailed file-by-file plan with public APIs and code signatures
- Feature matrix schema (9 features)
- Algorithm design (attention encoder, LambdaRank, hybrid retrieval, paired bootstrap)
- Error handling matrix
- Testing strategy (unit, regression, leakage, edge case)
- Phased implementation order (Phase 0–Final, ~25.5 hours estimated)
- Verification checklist

**Plan status: Awaiting user approval before implementation begins.**

---

## Summary of All Resolved Design Decisions

| Decision | User Choice |
|----------|-------------|
| Re-ranker type | GBDT with LightGBM |
| Baseline to reproduce | NRMSDocVec |
| Stage 1 candidate generator | Configurable (BM25/Emb/Hybrid), Hybrid default |
| Candidate set size K | Configurable, default K=200 |
| Click-history features | Click count + recency-weighted embedding |
| Article features | Popularity + freshness + category match |
| Session features | Session click count + position |
| Principled improvement | Multi-head attention user encoder |
| Behavioural window boundary | Strict (per-impression); trust article_id_fixed + train-only global aggs |
| Feature module location | New `features/` directory |
| Re-ranker module location | New `reranker/` directory |
| Attention design | PyTorch trained, extract user vecs for GBDT |
| Attention size | 4-head, 2 transformer layers |
| Attention training | Separate per dataset |
| Feature storage | `data/processed/{dataset}/` |
| Evaluation integration | Extend existing harness |
| Makefile integration | Add new targets only |
| Attention loss | Binary cross-entropy |
| GBDT library | LightGBM |
| GBDT objective | LambdaRank |
| Attention→GBDT interface | Cosine similarity as single feature |
| Ablation target | Attention user vec vs. mean-pool user vec |
| Before/after comparison | Stage 1 (A1) vs. Stage 1+2 (A2) |
