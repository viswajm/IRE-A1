"""Two-stage retrieve-then-rank pipeline for IRE-A2.

Stage 1: Candidate retriever (EmbeddingRetriever, BM25Retriever, or Hybrid).
Stage 2: LightGBM GBDT Re-Ranker over behavioral features.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any
from datetime import datetime
import numpy as np
import polars as pl
import yaml
import tensorflow as tf

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from features.click_history import (
    compute_click_counts,
    compute_user_embeddings,
    compute_user_candidate_cosine,
)
from features.session import compute_session_features
from features.article import (
    build_popularity_lookup,
    build_article_metadata_lookups,
    build_article_feature_arrays,
    compute_freshness_hours,
    compute_category_match,
    get_user_top_categories,
)
from features.build import get_feature_names
from reranker.model import ReRanker
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever


class TwoStagePipeline:
    """Unified two-stage recommendation pipeline."""

    def __init__(
        self,
        config_path: str,
        retriever_type: str = "emb",
        model_path: Optional[Union[str, Path]] = None,
        use_attention: bool = False,
    ):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.dataset = self.config["dataset"]
        self.retriever_type = retriever_type
        self.use_attention = use_attention
        proc_dir = Path(self.config["paths"]["processed_dir"])

        # 1. Initialize Stage 1 Retriever
        print(f"[TwoStagePipeline] Initializing Stage 1 retriever: {retriever_type.upper()}")
        if retriever_type == "bm25":
            self.retriever = BM25Retriever(config_path)
        elif retriever_type == "emb":
            self.retriever = EmbeddingRetriever(config_path)
        elif retriever_type == "hybrid":
            self.retriever_emb = EmbeddingRetriever(config_path)
            self.retriever_bm25 = BM25Retriever(config_path)
            self.retriever = self.retriever_emb
        else:
            raise ValueError(f"Unknown retriever type: {retriever_type}")

        # 2. Load metadata & feature lookups
        articles_path = proc_dir / "articles.parquet"
        self.articles_df = pl.read_parquet(articles_path) if articles_path.exists() else pl.DataFrame()
        self.pub_lookup, self.cat_lookup = build_article_metadata_lookups(self.articles_df)

        slices_path = proc_dir / "slices.parquet"
        slices_df = pl.read_parquet(slices_path) if slices_path.exists() else None
        train_behaviors_path = proc_dir / "train_behaviors.parquet"
        train_behaviors_df = pl.read_parquet(train_behaviors_path) if train_behaviors_path.exists() else None
        self.popularity_lookup = build_popularity_lookup(train_behaviors_df=train_behaviors_df, slices_df=slices_df)

        # 3. Load embeddings
        index_dir = Path(f"data/index/{self.dataset}_faiss")
        if (index_dir / "embeddings.npy").exists():
            self.embeddings = np.load(index_dir / "embeddings.npy")
            self.article_ids = np.load(index_dir / "article_ids.npy")
            self.global_mean = np.load(index_dir / "global_mean.npy") if (index_dir / "global_mean.npy").exists() else None
            self.article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(self.article_ids)}
        else:
            self.embeddings = np.zeros((1, 64), dtype=np.float32)
            self.article_ids = np.array([0])
            self.global_mean = np.zeros(64, dtype=np.float32)
            self.article_id_to_idx = {}

        self.lambda_decay = float(self.config.get("embeddings", {}).get("lambda_decay", 0.5))
        self.max_hist_len = int(self.config.get("embeddings", {}).get("history_max_len", 30))

        # Precompute vectorized article feature lookup arrays
        self.popularity_arr, self.pub_timestamps, self.category_ids, self.category_to_id = build_article_feature_arrays(
            self.articles_df, self.popularity_lookup, self.article_id_to_idx
        )

        max_aid = 0
        if self.article_id_to_idx:
            max_aid = max(max_aid, max(self.article_id_to_idx.keys()))
        if self.popularity_lookup:
            max_aid = max(max_aid, max(self.popularity_lookup.keys()))
        self.use_direct_arrays = (0 <= max_aid < 20_000_000)
        if self.use_direct_arrays:
            self.pop_by_aid = np.zeros(max_aid + 1, dtype=np.float32)
            for aid, p in self.popularity_lookup.items():
                if 0 <= aid <= max_aid:
                    self.pop_by_aid[aid] = p

            self.pub_by_aid = np.zeros(max_aid + 1, dtype=np.float64)
            for aid, dt in self.pub_lookup.items():
                if dt is not None and 0 <= aid <= max_aid:
                    self.pub_by_aid[aid] = dt.timestamp()

            self.cat_by_aid = np.zeros(max_aid + 1, dtype=np.int32)
            for aid, c in self.cat_lookup.items():
                if c and 0 <= aid <= max_aid:
                    if c not in self.category_to_id:
                        self.category_to_id[c] = len(self.category_to_id)
                    self.cat_by_aid[aid] = self.category_to_id[c]

            self.pad_idx = len(self.embeddings) if self.embeddings is not None else 0
            self.eidx_by_aid = np.full(max_aid + 1, self.pad_idx, dtype=np.int32)
            for aid, idx in self.article_id_to_idx.items():
                if 0 <= aid <= max_aid:
                    self.eidx_by_aid[aid] = idx

            dim = self.embeddings.shape[1] if self.embeddings is not None and len(self.embeddings) > 0 else 0
            self.emb_table = np.vstack([self.embeddings, np.zeros((1, dim), dtype=np.float32)]) if dim > 0 else np.zeros((self.pad_idx + 1, 0), dtype=np.float32)

        # 4. Load Stage 2 Re-Ranker
        if model_path is None:
            model_dir = Path(self.config.get("reranker", {}).get("model_dir", "data/models"))
            model_path = model_dir / f"{self.dataset}_reranker.lgb"

        print(f"[TwoStagePipeline] Loading Stage 2 ReRanker from {model_path}...")
        self.reranker = ReRanker(model_path=model_path)
        self.feature_names = get_feature_names(use_attention=use_attention)
        
        # 5. Load NRMS Scorer (if attention/NRMS is used)
        self.nrms_scorer = None
        if self.use_attention:
            model_dir = Path(self.config.get("reranker", {}).get("model_dir", "data/models"))
            scorer_path = model_dir / f"{self.dataset}_nrms" / "scorer"
            if scorer_path.exists():
                print(f"[TwoStagePipeline] Loading NRMS Scorer from {scorer_path}...")
                self.nrms_scorer = tf.keras.models.load_model(scorer_path)
            else:
                print(f"[TwoStagePipeline] WARNING: NRMS Scorer not found at {scorer_path}")

    def score_impression(
        self,
        history: Optional[List[int]],
        inview_ids: List[int],
        impression_time: Optional[datetime] = None,
        user_id: Optional[int] = None,
        session_id: Optional[int] = None,
        session_click_count: int = 0,
        attention_user_vec: Optional[np.ndarray] = None,
    ) -> Dict[int, float]:
        """Score candidate inview articles for a single impression.

        Args:
            history: List of historical clicked article IDs.
            inview_ids: List of candidate article IDs to rank.
            impression_time: Timestamp of impression.
            user_id: User identifier.
            session_id: Session identifier.
            session_click_count: Number of prior clicks in session.

        Returns:
            Dict mapping candidate article_id -> re-ranked score.
        """
        if not inview_ids:
            return {}

        k = len(inview_ids)
        history_clean = [int(aid) for aid in history] if history else []

        # 1. Stage 1 Retrieval Scoring
        if self.retriever_type == "bm25":
            query = self.retriever.build_query_from_history(history_clean)
            s1_scores = self.retriever.score_inview(query, inview_ids)
        elif self.retriever_type == "hybrid":
            query = self.retriever_bm25.build_query_from_history(history_clean)
            s1_bm25 = self.retriever_bm25.score_inview(query, inview_ids)
            u_vec = self.retriever_emb.build_user_vector(history_clean)
            s1_emb = self.retriever_emb.score_inview(u_vec, inview_ids)
            # Normalize and average
            s1_scores = {aid: 0.5 * s1_bm25.get(aid, 0.0) + 0.5 * s1_emb.get(aid, 0.0) for aid in inview_ids}
        else:
            u_vec = self.retriever.build_user_vector(history_clean)
            s1_scores = self.retriever.score_inview(u_vec, inview_ids)

        # 2. Build single-impression feature rows
        user_vec = compute_user_embeddings(
            histories=[history_clean],
            embeddings=self.embeddings,
            article_id_to_idx=self.article_id_to_idx,
            lambda_decay=self.lambda_decay,
            max_hist_len=self.max_hist_len,
            global_mean=self.global_mean,
        )[0]

        inview_arr = np.array([int(aid) for aid in inview_ids], dtype=np.int64)
        use_direct = (
            self.use_direct_arrays
            and k > 0
            and np.all((inview_arr >= 0) & (inview_arr < len(self.pop_by_aid)))
        )

        dim = self.embeddings.shape[1] if self.embeddings is not None and len(self.embeddings) > 0 else 0
        cand_embs = np.zeros((k, dim), dtype=np.float32)
        for j, aid in enumerate(inview_ids):
            e_idx = self.article_id_to_idx.get(int(aid))
            if e_idx is not None:
                cand_embs[j] = self.embeddings[e_idx]
        if use_direct:
            cand_eidx = self.eidx_by_aid[inview_arr]
            cand_embs = self.emb_table[cand_eidx]
        else:
            cand_embs = np.zeros((k, dim), dtype=np.float32)
            for j, aid in enumerate(inview_arr):
                e_idx = self.article_id_to_idx.get(aid)
                if e_idx is not None:
                    cand_embs[j] = self.embeddings[e_idx]

        # Cosine similarities
        cosines = compute_user_candidate_cosine(user_vec, cand_embs)
        top_cats = get_user_top_categories(history_clean, self.cat_lookup, top_k=3)
        
        nrms_scores_dict = {}
        if self.use_attention and self.nrms_scorer is not None:
            HISTORY_SIZE = self.max_hist_len
            hist_embs = np.zeros((HISTORY_SIZE, dim), dtype=np.float32)
            hist_truncated = history_clean[:HISTORY_SIZE]
            for i, aid in enumerate(hist_truncated):
                e_idx = self.article_id_to_idx.get(int(aid))
                if e_idx is not None:
                    hist_embs[i] = self.embeddings[e_idx]
            
            # We score all `k` candidates in a single batch
            hist_batch = np.repeat(hist_embs[np.newaxis, :, :], k, axis=0)
            
            # Predict
            # scorer takes: [history_batch, cand_batch] where cand_batch is (batch_size, 1, title_size)
            cand_batch = cand_embs[:, np.newaxis, :]
            scores = self.nrms_scorer.predict([hist_batch, cand_batch], verbose=0)
            # scores is shape (k, 1) or (k,)
            scores = scores.flatten()
            for j, aid in enumerate(inview_ids):
                nrms_scores_dict[int(aid)] = float(scores[j])

        num_feats = len(self.feature_names)
        feats = np.zeros((k, num_feats), dtype=np.float32)

        c_count = float(len(history_clean))
        s_count = float(session_click_count)

        for j, aid in enumerate(inview_ids):
            aid_int = int(aid)
            feats[j, 0] = float(s1_scores.get(aid_int, 0.0))
            feats[j, 1] = c_count
            feats[j, 2] = cosines[j]
            feats[j, 3] = self.popularity_lookup.get(aid_int, 0.0)
            feats[j, 4] = compute_freshness_hours(aid_int, impression_time, self.pub_lookup)
            feats[j, 5] = compute_category_match(aid_int, top_cats, self.cat_lookup)
            feats[j, 6] = s_count
        # Feature 1: click_count
        feats[:, 1] = c_count
        # Feature 2: user_emb_cosine
        feats[:, 2] = cosines
        # Feature 6: session_click_count
        feats[:, 6] = s_count

        if use_direct:
            # Feature 3: popularity
            feats[:, 3] = self.pop_by_aid[inview_arr]

            # Feature 4: freshness_hours
            if impression_time is not None:
                imp_ts = impression_time.timestamp() if isinstance(impression_time, datetime) else float(impression_time)
                pub_ts = self.pub_by_aid[inview_arr]
                valid_t = (pub_ts > 0.0)
                delta_h = np.maximum(0.0, (imp_ts - pub_ts) / 3600.0)
                feats[:, 4] = np.where(valid_t, delta_h.astype(np.float32), 0.0)

            # Feature 5: category_match
            if top_cats:
                top_cat_ids = np.array([self.category_to_id[c] for c in top_cats if c in self.category_to_id], dtype=np.int32)
                if len(top_cat_ids) > 0:
                    cand_c_ids = self.cat_by_aid[inview_arr]
                    has_m = np.isin(cand_c_ids, top_cat_ids)
                    feats[:, 5] = ((cand_c_ids > 0) & has_m).astype(np.float32)
        else:
            for j, aid_int in enumerate(inview_arr):
                feats[j, 3] = self.popularity_lookup.get(aid_int, 0.0)
                feats[j, 4] = compute_freshness_hours(aid_int, impression_time, self.pub_lookup)
                feats[j, 5] = compute_category_match(aid_int, top_cats, self.cat_lookup)

        # Feature 0: Stage 1 scores
        for j, aid_int in enumerate(inview_arr):
            feats[j, 0] = float(s1_scores.get(int(aid_int), 0.0))
            if self.use_attention:
                feats[j, 7] = nrms_scores_dict.get(aid_int, 0.0)
                feats[j, 7] = nrms_scores_dict.get(int(aid_int), 0.0)

        # 3. Stage 2 GBDT Re-Ranking
        reranked_scores = self.reranker.predict(feats)
        return {int(aid): float(reranked_scores[j]) for j, aid in enumerate(inview_ids)}

    def rank_impressions_batch(
        self,
        histories: List[List[int]],
        inviews: List[List[int]],
        impression_times: Optional[List[Any]] = None,
        user_ids: Optional[List[Any]] = None,
        session_ids: Optional[List[Any]] = None,
        chunk_size: int = 4096,
    ) -> List[str]:
        """Vectorized batch ranking for test set submission generation.
        
        Processes in chunks of `chunk_size` impressions using GPU Stage 1 retrieval,
        batched feature matrix assembly, and LightGBM batch prediction.
        Returns a list of rank strings like '[3,2,4,1]'.
        """
        from features.build import build_feature_matrix_from_data
        
        n = len(inviews)
        if n == 0:
            return []
            
        ranked_strings = []
        for start_i in range(0, n, chunk_size):
            end_i = min(start_i + chunk_size, n)
            c_hist = histories[start_i:end_i]
            c_inv = inviews[start_i:end_i]
            c_times = impression_times[start_i:end_i] if impression_times is not None else [None] * (end_i - start_i)
            c_users = user_ids[start_i:end_i] if user_ids is not None else [None] * (end_i - start_i)
            c_sessions = session_ids[start_i:end_i] if session_ids is not None else [None] * (end_i - start_i)
            
            c_counts = [len(inv) if inv is not None else 0 for inv in c_inv]
            total_cands = sum(c_counts)
            
            if total_cands == 0:
                ranked_strings.extend(["[]"] * (end_i - start_i))
                continue
                
            # Stage 1 candidate scoring
            if self.retriever_type == "emb":
                s1_scores_list = self.retriever.score_inviews_batch(c_hist, c_inv, chunk_size=2048)
            elif self.retriever_type == "bm25":
                s1_scores_list = []
                for h, inv in zip(c_hist, c_inv):
                    if not inv:
                        s1_scores_list.append({})
                    else:
                        q = self.retriever.build_query_from_history(h or [])
                        s1_scores_list.append(self.retriever.score_inview(q, inv))
            else:
                s1_scores_list = []
                for h, inv in zip(c_hist, c_inv):
                    if not inv:
                        s1_scores_list.append({})
                    else:
                        u = self.retriever.build_user_vector(h or [])
                        s1_scores_list.append(self.retriever.score_inview(u, inv))
                        
            # Build mini-DataFrame for chunk
            data_dict = {
                "article_ids_inview": c_inv,
                "article_id_fixed": c_hist,
                "impression_time": c_times,
            }
            if any(u is not None for u in c_users):
                data_dict["user_id"] = c_users
            if any(s is not None for s in c_sessions):
                data_dict["session_id"] = c_sessions
                
            chunk_behaviors = pl.DataFrame(data_dict)
            
            feats, _, group_sizes = build_feature_matrix_from_data(
                behaviors_df=chunk_behaviors,
                articles_df=self.articles_df,
                embeddings=self.embeddings,
                article_id_to_idx=self.article_id_to_idx,
                popularity_lookup=self.popularity_lookup,
                lambda_decay=self.lambda_decay,
                max_hist_len=self.max_hist_len,
                global_mean=self.global_mean,
                stage1_scores=s1_scores_list,
                has_labels=False,
            )
            
            # Predict
            pred_scores = self.reranker.predict(feats)
            
            # Extract rank string per impression
            offset = 0
            for g_len in group_sizes:
                if g_len == 0:
                    ranked_strings.append("[]")
                else:
                    sc = pred_scores[offset : offset + g_len]
                    ranks = np.argsort(np.argsort(sc)[::-1]) + 1
                    ranked_strings.append("[" + ",".join(map(str, ranks)) + "]")
                    offset += g_len
                    
        return ranked_strings
