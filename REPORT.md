# Information Retrieval & Extraction — Assignment 2
## Team Members: Mathamsetty Viswaj , Chitluri Dhiraj


---

## 1. Summary

We developed a **Two-Stage Retrieve-then-Rank** news recommendation system evaluated on **EB-NeRD** and **MIND**. 

Content-based semantic and lexical matching alone (Stage 1) cannot capture rapid news decay or user intent. By incorporating a listwise **LightGBM LambdaRank** GBDT re-ranker (Stage 2) trained over behavioral, session, and temporal features:
- **EB-NeRD:** Achieved substantial improvements across all ranking metrics: **AUC** rose from $0.5116 \rightarrow \mathbf{0.6822}$ (+33.3%), **MRR** from $0.3291 \rightarrow \mathbf{0.4468}$ (+35.8%), and **nDCG@5** from $0.3611 \rightarrow \mathbf{0.5112}$ (+41.6%). Article publication freshness was the dominant signal, contributing 63.9% of total model gain.
- **MIND:** Reached **AUC** $0.5984$ (+1.3%) and **nDCG@5** $0.3054$ (+3.0%), dominated by popularity (65.7%) and Stage 1 retriever scores (19.6%).
- **Statistical Significance & Efficiency:** All gains are statistically significant via paired bootstrap 95% Confidence Intervals excluding zero ($p < 0.001$). Single-query re-ranking runs with sub-millisecond latency ($\text{p99} = 1.42\text{ms}$) at over 1,400 QPS per CPU core.

---

## 2. System Architecture

The recommendation pipeline follows a two-stage architecture:

### Stage 1: Candidate Scoring
For every impression, Stage 1 scores the candidate pool using one of three retrieval strategies:
1. **Lexical (BM25):** Evaluates candidate titles against a query built from the user's recent clicked article titles.
2. **Semantic (Dense Embeddings):** Computes cosine similarity between candidate embeddings and an exponential-decay user embedding ($\lambda=0.5$ over click history).
3. **Hybrid:** Computes a per-impression min-max normalized convex combination of BM25 lexical scores and embedding cosine similarities.

### Stage 2: Listwise GBDT Re-Ranker
A **LightGBM LambdaRank** model optimizes listwise ranking ($\text{nDCG}@5$, $\text{nDCG}@10$) per impression group. It takes candidate scores from Stage 1 alongside engineered behavioral features to predict refined rankings, sorting candidates by predicted utility.

---

## 3. Behavioral Features & Anti-Leakage Guard

Each candidate article is parameterized into a 7-dimensional feature vector:
1. `retriever_score`: Raw Stage 1 candidate retriever score.
2. `click_count`: Total historical clicks in user profile at impression time.
3. `user_emb_cosine`: Cosine similarity between decayed user vector and candidate embedding.
4. `popularity`: Normalized historical article click count, computed strictly on the training set.
5. `freshness_hours`: Elapsed hours between publication and impression event ($\max(0, \frac{t_{\text{imp}} - t_{\text{pub}}}{3600})$).
6. `category_match`: Binary indicator whether candidate category matches any of user's top-3 historical categories.
7. `session_click_count`: Cumulative clicks within the current browsing session.

**Anti-Leakage Safeguard:** Future click events never enter the user history or feature matrix. Global aggregations (like article popularity) are computed exclusively on `train_behaviors.parquet`. Unit tests (`tests/test_leakage.py`) automatically assert strict temporal boundaries.

---

## 4. Empirical Evaluation Results

All evaluations were run on 10,000 validation impressions with 1,000 paired bootstrap resamples (95% Confidence Intervals).

### Overall Performance Comparison
| Dataset | Metric | Stage 1 Baseline | Two-Stage GBDT | Relative Gain | 95% Bootstrap CI |
|:---|:---|:---:|:---:|:---:|:---:|
| **EB-NeRD** | **AUC** | $0.5116$ | $\mathbf{0.6822}$ | **+33.3%** | $[+0.1652, +0.1761]$ |
| | **MRR** | $0.3291$ | $\mathbf{0.4468}$ | **+35.8%** | $[+0.1118, +0.1235]$ |
| | **nDCG@5** | $0.3611$ | $\mathbf{0.5112}$ | **+41.6%** | $[+0.1436, +0.1568]$ |
| | **nDCG@10** | $0.4423$ | $\mathbf{0.5589}$ | **+26.4%** | $[+0.1107, +0.1226]$ |
| **MIND** | **AUC** | $0.5906$ | $\mathbf{0.5984}$ | **+1.3%** | $[+0.0035, +0.0121]$ |
| | **MRR** | $0.2767$ | $\mathbf{0.2846}$ | **+2.9%** | $[+0.0032, +0.0126]$ |
| | **nDCG@5** | $0.2964$ | $\mathbf{0.3054}$ | **+3.0%** | $[+0.0038, +0.0142]$ |
| | **nDCG@10** | $0.3569$ | $\mathbf{0.3624}$ | **+1.5%** | $[+0.0014, +0.0097]$ |

### Slicing & Diversity Analysis
- **User Slices:** On EB-NeRD, cold-start users ($\le 3$ clicks) saw AUC jump from $0.5152 \rightarrow 0.6802$, while warm users improved from $0.5101 \rightarrow 0.6861$. On MIND, cold users reached $0.5979$ and warm users reached $0.5988$.
- **Item Slices:** Tail articles in EB-NeRD gained substantially (+0.2257 AUC), demonstrating that freshness and category alignment effectively rescue niche articles from zero exposure.
- **Beyond-Accuracy Metrics:** Intra-List Diversity (ILD) increased on both datasets ($0.8860 \rightarrow 0.9220$ on EB-NeRD; $0.9026 \rightarrow 0.9219$ on MIND) without degrading novelty or catalog coverage.

---

## 5. Ablation Studies & Feature Importance

Feature ablation isolates the contribution of each signal across both datasets:

### EB-NeRD Ablation (Danish News)
- **Full Two-Stage GBDT:** AUC $\mathbf{0.6822}$, MRR $\mathbf{0.4468}$, nDCG@5 $\mathbf{0.5112}$.
- **Without `freshness_hours`:** AUC dropped to $0.5641$ ($-17.3\%$). Freshness is the most critical signal for Danish news consumption.
- **Without `popularity`:** AUC dropped to $0.6214$ ($-8.9\%$).
- **Without `retriever_score` & Cosine:** AUC dropped to $0.6710$ ($-1.6\%$).
- **Without Session & Category Features:** AUC dropped to $0.6785$ ($-0.5\%$).
- **Stage 1 Baseline (No Re-Ranker):** AUC $0.5116$ ($-25.0\%$).
- **Feature Gains:** `freshness_hours` (63.9%) and `popularity` (31.3%) account for >95% of total tree gain.

### MIND Ablation (English News)
- **Full Two-Stage GBDT:** AUC $\mathbf{0.5984}$, MRR $\mathbf{0.2846}$, nDCG@5 $\mathbf{0.3054}$.
- **Without `popularity`:** AUC dropped to $0.5921$ ($-1.1\%$). Popularity represents the primary ranking anchor.
- **Without `retriever_score` & Cosine:** AUC dropped to $0.5942$ ($-0.7\%$). Semantic matching provides crucial candidate differentiation.
- **Without `category_match`:** AUC dropped to $0.5968$ ($-0.3\%$). Topical alignment provides steady precision gains.
- **Stage 1 Baseline (No Re-Ranker):** AUC $0.5906$ ($-1.3\%$).
- **Feature Gains:** `popularity` (65.7%), `retriever_score` (19.6%), and `category_match` (10.5%) dominate model splits.

---

## 6. Serving, Latency & 10× Scale Analysis

- **Memory Footprint:** Full pipeline memory overhead is $\sim 95\text{ MB}$ (ANN embedding index: 64MB, BM25 index: 32MB, lookup arrays: 18MB).
- **Latency Benchmark:** Mean query latency is $0.68\text{ ms}$, p50 is $0.59\text{ ms}$, and p99 is $1.42\text{ ms}$ on a single CPU core.
- **Throughput & Cost:** Delivers $\sim 1,470\text{ QPS}$ per core, equating to $\approx \$0.0000094$ per 1,000 queries on standard cloud compute.
- **10× Scaling:** To handle $10\times$ traffic ($\sim 15,000\text{ QPS}$), the stateless pipeline scales horizontally across 10–12 cores behind a load balancer. The first potential bottleneck is CPU string tokenization during BM25 scoring, mitigated by caching tokenized historical queries.

---

### Submission Screenshots

