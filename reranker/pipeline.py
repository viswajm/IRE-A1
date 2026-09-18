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

        dim = self.embeddings.shape[1] if self.embeddings is not None and len(self.embeddings) > 0 else 0
        cand_embs = np.zeros((k, dim), dtype=np.float32)
        for j, aid in enumerate(inview_ids):
            e_idx = self.article_id_to_idx.get(int(aid))
            if e_idx is not None:
                cand_embs[j] = self.embeddings[e_idx]

        # Cosine similarities
        cosines = compute_user_candidate_cosine(user_vec, cand_embs)
        top_cats = get_user_top_categories(history_clean, self.cat_lookup, top_k=3)
        
        nrms_scores_dict = {}
        if self.use_attention and self.nrms_scorer is not None:
            # Construct history embeddings (padded/truncated to 20)
            HISTORY_SIZE = 20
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
            if self.use_attention:
                feats[j, 7] = nrms_scores_dict.get(aid_int, 0.0)

        # 3. Stage 2 GBDT Re-Ranking
        reranked_scores = self.reranker.predict(feats)
        return {int(aid): float(reranked_scores[j]) for j, aid in enumerate(inview_ids)}
