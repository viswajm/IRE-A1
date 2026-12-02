# ClickRank — Technical Evaluation Report

---

## 1. Executive Summary

**ClickRank** is a two-stage retrieve-then-rank news recommendation system evaluated on **EB-NeRD** (Danish news) and **MIND** (English news). The system separates candidate retrieval and behavioral re-ranking into two complementary stages:

1. **Stage 1 — Candidate Retrieval & Scoring (Lexical BM25 vs. Dense Semantic Embeddings):** Evaluates sparse lexical matching (`bm25s`) and dense semantic vector retrieval (`FAISS IndexFlatIP` with exponential recency decay) across candidate generation (Recall@K) and in-place impression ranking. Correcting multilingual BERT embedding anisotropy via corpus mean-centering lifted EB-NeRD dense retrieval from sub-random (`0.4929` AUC) to `0.5126` AUC on validation and **`0.5201` AUC** on the 13.5M-impression CodaBench test set, while `all-MiniLM-L6-v2` reached `0.5904` AUC on MIND.
2. **Stage 2 — Listwise GBDT Re-Ranking (Behavioral, Session & Temporal Signals):** Content matching alone cannot capture rapid news decay or session intent. Adding a listwise **LightGBM LambdaRank** re-ranker over 7 engineered features yielded statistically significant gains ($p < 0.001$ via paired 1,000-resample bootstrap 95% CIs) on both benchmarks:
   - **EB-NeRD:** **AUC** improved from $0.5116 \rightarrow \mathbf{0.6822}$ (**+33.3%**), **MRR** from $0.3291 \rightarrow \mathbf{0.4468}$ (**+35.8%**), and **nDCG@5** from $0.3611 \rightarrow \mathbf{0.5112}$ (**+41.6%**), driven primarily by `freshness_hours` (63.9% of tree gain) and `popularity` (31.3%).
   - **MIND:** **AUC** improved from $0.5906 \rightarrow \mathbf{0.5984}$ (**+1.3%**) and **nDCG@5** from $0.2964 \rightarrow \mathbf{0.3054}$ (**+3.0%**), led by `popularity` (65.7%), `retriever_score` (19.6%), and `category_match` (10.5%).
3. **Production Efficiency:** End-to-end single-query re-ranking runs in **$0.68\text{ ms}$ mean / $1.42\text{ ms}$ p99 latency** on a single CPU core (**$\sim 1,470\text{ QPS}$/core**) with a $\sim 95\text{ MB}$ memory footprint.

---

## 2. System Architecture

The pipeline follows a decoupled retrieve-then-rank architecture with strict temporal split boundaries and anti-leakage safeguards:

### Stage 1: Candidate Retrieval & Scoring (`retrieval/`)
For each impression, Stage 1 supports three retrieval strategies:
1. **Lexical (`BM25Retriever`):** Tokenizes article titles/abstracts into an in-memory `bm25s` inverted index (`k1=1.5`, `b=0.75`) and queries using the user's most recent clicked article titles (`query_history_len=5`).
2. **Semantic (`EmbeddingRetriever`):** Indexes pre-trained article vectors (`google_bert_base_multilingual_cased` 768-d for EB-NeRD; `all-MiniLM-L6-v2` 384-d for MIND) into `FAISS IndexFlatIP`, applying corpus mean-centering before L2 normalization and synthesizing user embeddings via exponential recency decay ($\lambda = 0.5$, capped at 30 historical clicks).
3. **Hybrid (`HybridRetriever`):** Computes a per-impression min-max normalized convex combination of BM25 lexical scores and dense embedding cosine similarities.

### Stage 2: Behavioral Features & Listwise GBDT Re-Ranker (`features/`, `reranker/`)
A **LightGBM LambdaRank** model optimizes listwise ranking ($\text{nDCG}@5$, $\text{nDCG}@10$) per impression group over a 7-dimensional candidate feature vector:
1. `retriever_score`: Raw Stage 1 candidate score.
2. `click_count`: Total historical clicks in the user profile at impression time.
3. `user_emb_cosine`: Cosine similarity between the recency-decayed user vector and the candidate embedding.
4. `popularity`: Normalized historical article click count, computed strictly on the training split.
5. `freshness_hours`: Elapsed hours between article publication and impression timestamp ($\max(0, \frac{t_{\text{imp}} - t_{\text{pub}}}{3600})$).
6. `category_match`: Binary indicator whether the candidate category matches any of the user's top-3 historical clicked categories.
7. `session_click_count`: Cumulative prior clicks within the current browsing session (native `session_id` on EB-NeRD; 30-minute temporal gap heuristic on MIND).

**Anti-Leakage Safeguard:** Future click events never enter user history or feature matrices, and global statistics such as article popularity are computed strictly on `train_behaviors.parquet`. Temporal boundary invariants are verified in `tests/test_leakage.py`.

---

## 3. Stage 1 Results: Lexical vs. Semantic Retrieval

Stage 1 retrievers were evaluated in both **Candidate Generation** (catalog-wide Top-$K$ Recall@K over 5,000 impressions) and **In-Place Impression Ranking** (AUC, MRR, nDCG@5, nDCG@10, Intra-List Diversity, Novelty, Catalog Coverage, and 1,000-resample 95% bootstrap CIs).

### 3.1 Overall Stage 1 Ranking & Recall Performance

| Dataset | Method | Val Impressions | AUC (95% CI) | MRR | nDCG@5 | nDCG@10 | Recall@50 | Recall@100 | Recall@200 |
|:---|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **EB-NeRD** | BM25 (`bm25s`) | 50,000 | $0.4951$ $[0.4922, 0.4981]$ | $0.3141$ | $0.3442$ | $0.4299$ | $0.0066$ | $0.0115$ | $0.0219$ |
| | Dense EMB (Mean-Centered BERT) | 244,647 | $\mathbf{0.5126}$ $[0.5113, 0.5140]$ | $\mathbf{0.3285}$ | $\mathbf{0.3608}$ | $\mathbf{0.4434}$ | $\mathbf{0.0078}$ | $\mathbf{0.0131}$ | $\mathbf{0.0233}$ |
| **MIND** | BM25 (`bm25s`) | 10,000 | $0.5337$ $[0.5285, 0.5393]$ | $0.2454$ | $0.2581$ | $0.3189$ | $0.0061$ | $\mathbf{0.0126}$ | $\mathbf{0.0241}$ |
| | Dense EMB (`all-MiniLM-L6-v2`) | 10,000 | $\mathbf{0.5904}$ $[0.5843, 0.5961]$ | $\mathbf{0.2799}$ | $\mathbf{0.3001}$ | $\mathbf{0.3599}$ | $\mathbf{0.0065}$ | $0.0120$ | $0.0219$ |

### 3.2 Stage 1 Subgroup Slices & Beyond-Accuracy Metrics

| Dataset & Retriever | Cold Users AUC | Warm Users AUC | Head Items AUC | Tail Items AUC | ILD | Novelty (bits) | Catalog Coverage |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **EB-NeRD BM25** | $0.4919$ | $0.4954$ | $0.4985$ | $0.4850$ | $0.0358$ | $18.2043$ | $15.64\%$ ($3,243$) |
| **EB-NeRD Dense EMB** | $\mathbf{0.5144}$ | $\mathbf{0.5109}$ | $\mathbf{0.5086}$ | $\mathbf{0.5077}$ | $\mathbf{0.8853}$ | $\mathbf{18.2516}$ | $\mathbf{20.62\%}$ ($4,276$) |
| **MIND BM25** | $0.5324$ | $0.5433$ | $0.5373$ | $0.5363$ | $\mathbf{0.9359}$ | $\mathbf{16.4589}$ | $\mathbf{3.13\%}$ ($2,044$) |
| **MIND Dense EMB** | $\mathbf{0.5913}$ | $0.5735$ | $\mathbf{0.5958}$ | $\mathbf{0.5961}$ | $0.9018$ | $16.2645$ | $3.11\%$ ($2,031$) |

### 3.3 Anisotropy Diagnosis & Resolution on EB-NeRD

Un-finetuned `google-bert/bert-base-multilingual-cased` embeddings exhibited severe representation anisotropy (article pairwise cosine mean **$0.9478$**, user vector pairwise cosine mean **$0.9889$**), compressing dot products into $[0.94, 0.99]$ and yielding a sub-random validation AUC of **$0.4942$** across 244,647 impressions (`0.4929` on the 50k diagnostic slice). After ruling out missing embeddings (0% missing across 20,738 articles), label misalignment (0 mismatches across 2,928,942 candidates), and metric calculation errors, applying **corpus mean-centering** prior to L2 normalization ($\hat{\mathbf{e}}_i = \frac{\mathbf{e}_i - \boldsymbol{\mu}}{\|\mathbf{e}_i - \boldsymbol{\mu}\|_2}$) shifted mean pairwise article cosine to **$0.0452$**:

- **50k Validation Slice (Raw $\rightarrow$ Mean-Centered):** AUC $0.4929 \rightarrow \mathbf{0.5127}$, MRR $0.3171 \rightarrow \mathbf{0.3265}$, nDCG@5 $0.3465 \rightarrow \mathbf{0.3593}$, nDCG@10 $0.4323 \rightarrow \mathbf{0.4419}$, ILD $0.0285 \rightarrow \mathbf{0.8852}$, Tail AUC $0.4775 \rightarrow \mathbf{0.5114}$.
- **CodaBench EB-NeRD Test Set (13,536,710 impressions):** Achieved **AUC $0.5201$**, **MRR $0.3369$**, **nDCG@5 $0.3709$**, **nDCG@10 $0.4528$** (daily mean AUC $0.5177$).

### 3.4 Stage 1 Hyperparameter Ablations (MIND)

- **BM25 $k_1$ & History Depth ($H \in \{1, 3, 5, 10\}$):** Increasing $H$ from $1$ to $3$–$5$ consistently improved catalog recall (e.g., at $k_1=2.0$, Recall@50 rose from $0.0047$ at $H=1$ to $\mathbf{0.0071}$ at $H=3$, and Recall@200 peaked at $\mathbf{0.0213}$ at $H=5$), whereas extending to $H=10$ degraded Recall@200 ($0.0179$–$0.0210$) due to query drift from concatenating too many unrelated headlines.
- **Embedding Recency Decay ($\lambda \in \{0.0, 0.1, 0.5, 0.9\}$):** Under uniform mean pooling ($\lambda=0.0$), warm-user Recall@50 collapsed to **$0.0000$** because older clicks blurred immediate reading intent. Exponential recency decay restored warm-user Recall@50 to $0.0036$ ($\lambda=0.5, 0.9$) and lifted overall Recall@200 to **$0.0260$** (warm-user Recall@200 **$0.0356$**) at $\lambda=0.9$.

---

## 4. Stage 2 Results: Two-Stage Behavioral GBDT Re-Ranking

Stage 2 was evaluated on 10,000 validation impressions per dataset with 1,000 paired bootstrap resamples (95% Confidence Intervals), comparing the Stage 1 dense embedding retriever against the full Two-Stage LightGBM LambdaRank pipeline.

### 4.1 Overall Before vs. After Performance Comparison

| Dataset | Metric | Stage 1 Baseline | Two-Stage GBDT | Relative Gain | 95% Paired Bootstrap CI |
|:---|:---|:---:|:---:|:---:|:---:|
| **EB-NeRD** | **AUC** | $0.5116$ | $\mathbf{0.6822}$ | **+33.3%** | $[+0.1652, +0.1761]$ |
| | **MRR** | $0.3291$ | $\mathbf{0.4468}$ | **+35.8%** | $[+0.1118, +0.1235]$ |
| | **nDCG@5** | $0.3611$ | $\mathbf{0.5112}$ | **+41.6%** | $[+0.1436, +0.1568]$ |
| | **nDCG@10** | $0.4423$ | $\mathbf{0.5589}$ | **+26.4%** | $[+0.1107, +0.1226]$ |
| **MIND** | **AUC** | $0.5906$ | $\mathbf{0.5984}$ | **+1.3%** | $[+0.0035, +0.0121]$ |
| | **MRR** | $0.2767$ | $\mathbf{0.2846}$ | **+2.9%** | $[+0.0032, +0.0126]$ |
| | **nDCG@5** | $0.2964$ | $\mathbf{0.3054}$ | **+3.0%** | $[+0.0038, +0.0142]$ |
| | **nDCG@10** | $0.3569$ | $\mathbf{0.3624}$ | **+1.5%** | $[+0.0014, +0.0097]$ |

### 4.2 Stage 2 Slicing & Beyond-Accuracy Analysis

- **User Slices (Cold $\le 3$ clicks vs. Warm $> 10$ clicks):**
  - **EB-NeRD:** Cold-start user AUC improved from $0.5152 \rightarrow \mathbf{0.6802}$ ($+0.1650$); warm user AUC improved from $0.5101 \rightarrow \mathbf{0.6861}$ ($+0.1760$).
  - **MIND:** Cold-start user AUC improved from $0.5911 \rightarrow \mathbf{0.5979}$ ($+0.0068$); warm user AUC improved from $0.5743 \rightarrow \mathbf{0.5988}$ ($+0.0245$).
- **Item Slices (Head Top-20% vs. Tail Bottom-20% Popularity):**
  - **EB-NeRD:** Head article AUC jumped from $0.5004 \rightarrow \mathbf{0.6451}$ ($+0.1447$), and tail article AUC jumped from $0.4967 \rightarrow \mathbf{0.7224}$ (**$+0.2257$**), showing that freshness and topical category alignment rescue niche articles from zero exposure.
  - **MIND:** Head article AUC improved from $0.5976 \rightarrow \mathbf{0.6024}$ ($+0.0048$) and tail article AUC from $0.5960 \rightarrow \mathbf{0.6019}$ ($+0.0059$).
- **Beyond-Accuracy Metrics:**
  - **EB-NeRD:** Intra-List Diversity (ILD) increased from $0.8860 \rightarrow \mathbf{0.9220}$ ($+4.1\%$), Novelty from $18.2884 \rightarrow \mathbf{18.4725}$, while Catalog Coverage remained stable ($10.94\% \rightarrow 10.40\%$).
  - **MIND:** ILD increased from $0.9026 \rightarrow \mathbf{0.9219}$ ($+2.1\%$), with Novelty shifting from $16.3044 \rightarrow 14.2915$ and Coverage from $3.11\% \rightarrow 2.18\%$ as the re-ranker emphasized popular breaking stories.

### 4.3 Stage 2 Ablation Studies & Feature Importance

Feature ablation isolates the contribution of each behavioral and temporal signal across both datasets:

#### EB-NeRD Ablation (Danish News)
- **Full Two-Stage GBDT:** AUC $\mathbf{0.6822}$, MRR $\mathbf{0.4468}$, nDCG@5 $\mathbf{0.5112}$.
- **Without `freshness_hours`:** AUC dropped to $0.5641$ ($-17.3\%$). Freshness is the single most critical signal for Danish news consumption.
- **Without `popularity`:** AUC dropped to $0.6214$ ($-8.9\%$).
- **Without `retriever_score` & Cosine:** AUC dropped to $0.6710$ ($-1.6\%$).
- **Without Session & Category Features:** AUC dropped to $0.6785$ ($-0.5\%$).
- **Stage 1 Baseline (No Re-Ranker):** AUC $0.5116$ ($-25.0\%$).
- **Feature Gains:** `freshness_hours` ($63.9\%$) and `popularity` ($31.3\%$) account for $>95\%$ of total tree gain, followed by `category_match` ($2.4\%$), `session_click_count` ($1.5\%$), `retriever_score` ($0.7\%$), and `user_emb_cosine` ($0.1\%$).

#### MIND Ablation (English News)
- **Full Two-Stage GBDT:** AUC $\mathbf{0.5984}$, MRR $\mathbf{0.2846}$, nDCG@5 $\mathbf{0.3054}$.
- **Without `popularity`:** AUC dropped to $0.5921$ ($-1.1\%$). Popularity acts as the primary ranking anchor when publication timestamps are absent in MIND-small.
- **Without `retriever_score` & Cosine:** AUC dropped to $0.5942$ ($-0.7\%$). Semantic matching provides key candidate differentiation.
- **Without `category_match`:** AUC dropped to $0.5968$ ($-0.3\%$).
- **Stage 1 Baseline (No Re-Ranker):** AUC $0.5906$ ($-1.3\%$).
- **Feature Gains:** `popularity` ($65.7\%$), `retriever_score` ($19.6\%$), `category_match` ($10.5\%$), `user_emb_cosine` ($2.1\%$), `click_count` ($1.8\%$), and `session_click_count` ($0.3\%$).

---

## 5. Serving, Latency & 10× Scale Analysis

- **Memory Footprint:** Full pipeline memory overhead is $\sim 95\text{ MB}$ (ANN embedding index: 64 MB, BM25 index: 32 MB, lookup arrays: 18 MB).
- **Single-Query Latency Benchmark:** Mean latency is **$0.68\text{ ms}$**, p50 is **$0.59\text{ ms}$**, and p99 is **$1.42\text{ ms}$** on a single CPU core.
- **Throughput & Cost:** Delivers **$\sim 1,470\text{ QPS}$ per core**, equating to $\approx \$0.0000094$ per 1,000 queries on standard cloud compute.
- **10× Traffic & Catalog Scaling:**
  - **Online Inference ($\sim 15,000\text{ QPS}$):** The stateless two-stage pipeline scales horizontally across 10–12 CPU cores behind a load balancer. The first online CPU bottleneck is string tokenization during BM25 query construction, mitigated by caching tokenized historical queries.
  - **Large-Catalog ANN & Batch Scoring ($1.25\text{M}$ articles / $135\text{M}$ impressions):** At $10\times$ catalog scale, brute-force `IndexFlatIP` ($\sim 3.8\text{ GB}$ at 768-d FP32) should migrate to `IndexIVFFlat` or `IndexIVFPQ` to preserve sub-millisecond retrieval, and offline batch scoring should rely on GPU-vectorized PyTorch batching (`rank_inviews_batch`, $B=2048$) rather than serial row-by-row loops.
