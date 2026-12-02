"""Feature matrix builder and orchestrator for ClickRank.

Builds the complete feature matrix (X, y, group_sizes) for LightGBM LambdaRank:
Columns:
  0: retriever_score (Stage 1 candidate score via score_inview)
  1: click_count (history length)
  2: user_emb_cosine (exponential decay user vector cosine similarity)
  3: popularity (train-split normalized popularity)
  4: freshness_hours (hours since publication)
  5: category_match (1 if category matches user's top-3 historical categories)
  6: session_click_count (prior clicks in session)
  [Optional 7: attention_user_cosine when use_attention=True]
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import polars as pl
import yaml
from tqdm import tqdm

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from datetime import datetime
from features.click_history import (
    compute_click_counts,
    compute_user_embeddings,
)
from features.session import compute_session_features
from features.article import (
    build_popularity_lookup,
    build_article_metadata_lookups,
    compute_freshness_hours,
    compute_category_match,
    get_user_top_categories,
)
from retrieval.bm25_retriever import BM25Retriever, combine_hybrid_scores
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever


def get_feature_names(use_attention: bool = False) -> List[str]:
    """Return ordered list of feature column names."""
    names = [
        "retriever_score",
        "click_count",
        "user_emb_cosine",
        "popularity",
        "freshness_hours",
        "category_match",
        "session_click_count",
    ]
    if use_attention:
        names.append("nrms_score")
    return names


def build_feature_matrix_from_data(
    behaviors_df: pl.DataFrame,
    articles_df: pl.DataFrame,
    embeddings: np.ndarray,
    article_id_to_idx: Dict[int, int],
    popularity_lookup: Dict[int, float],
    lambda_decay: float = 0.5,
    max_hist_len: int = 30,
    global_mean: Optional[np.ndarray] = None,
    stage1_scores: Optional[List[Dict[int, float]]] = None,
    nrms_scores: Optional[np.ndarray] = None,
    has_labels: bool = True,
    stage1_is_user_cosine: bool = False,
    inview_col: str = "article_ids_inview",
    clicked_col: str = "article_ids_clicked",
    history_col: str = "article_id_fixed",
    time_col: str = "impression_time",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble feature matrix from in-memory DataFrames and arrays.
    
    Args:
        behaviors_df: Behaviors DataFrame for target split.
        articles_df: Articles metadata DataFrame.
        embeddings: (N_articles, D) normalized article embeddings.
        article_id_to_idx: Dict mapping article_id -> embedding index.
        popularity_lookup: Dict mapping article_id -> popularity float.
        lambda_decay: Exponential decay rate for user embedding.
        max_hist_len: Max items from history to pool.
        global_mean: Fallback user embedding.
        stage1_scores: Optional list of per-impression {candidate_id: score} dicts.
        nrms_scores: Optional (N_impressions,) array of score lists from NRMS.
        has_labels: Whether clicked_col exists for label extraction.
        stage1_is_user_cosine: If True, reuse stage1_scores for user_emb_cosine (skips redundant CPU recalculation).
        inview_col: Name of inview candidates list column.
        clicked_col: Name of clicked articles list column.
        history_col: Name of historical clicked articles list column.
        time_col: Name of impression timestamp column.
        
    Returns:
        Tuple of (features, labels, group_sizes):
          - features: (N_candidates, F) float32 array
          - labels: (N_candidates,) int32 array (zeros if has_labels is False)
          - group_sizes: (N_impressions,) int32 array
    """
    n_impressions = len(behaviors_df)
    if n_impressions == 0:
        n_feats = len(get_feature_names(use_attention=(nrms_scores is not None)))
        return np.zeros((0, n_feats), dtype=np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    # 1. Precompute per-impression features
    click_counts = compute_click_counts(behaviors_df, history_col=history_col)
    session_counts = compute_session_features(behaviors_df)
    
    # Extract histories list
    histories_list = behaviors_df[history_col].to_list() if history_col in behaviors_df.columns else [[]] * n_impressions
    
    # Compute mean-decay user vectors only if needed
    dim = embeddings.shape[1] if embeddings is not None and len(embeddings) > 0 else 0
    if not stage1_is_user_cosine and dim > 0 and embeddings is not None:
        user_vecs = compute_user_embeddings(
            histories=histories_list,
            embeddings=embeddings,
            article_id_to_idx=article_id_to_idx,
            lambda_decay=lambda_decay,
            max_hist_len=max_hist_len,
            global_mean=global_mean,
        )
    else:
        user_vecs = None
    
    # 2. Precompute article lookups
    pub_lookup, cat_lookup = build_article_metadata_lookups(articles_df)
    
    # Precompute user top categories per impression
    user_top_cats_list = [
        get_user_top_categories(hist, cat_lookup, top_k=3)
        for hist in histories_list
    ]
    
    # Extract inview, clicked, and timestamp columns
    inview_list = behaviors_df[inview_col].to_list()
    clicked_list = behaviors_df[clicked_col].to_list() if (has_labels and clicked_col in behaviors_df.columns) else [[]] * n_impressions
    time_list = behaviors_df[time_col].to_list() if time_col in behaviors_df.columns else [None] * n_impressions
    
    use_attention = (nrms_scores is not None and len(nrms_scores) == n_impressions)
    num_features = 8 if use_attention else 7
    
    # Measure total candidates to preallocate arrays
    group_sizes = np.array([len(inv) if inv is not None else 0 for inv in inview_list], dtype=np.int32)
    total_candidates = int(group_sizes.sum())
    
    features = np.zeros((total_candidates, num_features), dtype=np.float32)
    labels = np.zeros(total_candidates, dtype=np.int32)
    
    cand_offset = 0
    if total_candidates == 0:
        return features, labels, group_sizes

    # 3. Vectorized impression-level features
    features[:, 1] = np.repeat(click_counts.astype(np.float32), group_sizes)
    features[:, 6] = np.repeat(session_counts.astype(np.float32), group_sizes)

    # 4. Flatten all candidate IDs across all impressions
    flat_cands = np.fromiter((int(aid) for inv in inview_list if inv for aid in inv if aid is not None), dtype=np.int64, count=total_candidates)

    dim = embeddings.shape[1] if embeddings is not None and len(embeddings) > 0 else 0
    pad_idx = len(embeddings) if embeddings is not None else 0

    max_aid = 0
    if len(flat_cands) > 0:
        max_aid = max(max_aid, int(np.max(flat_cands)))
    if article_id_to_idx:
        max_aid = max(max_aid, max(article_id_to_idx))
    if popularity_lookup:
        max_aid = max(max_aid, max(popularity_lookup))

    use_direct_arrays = (0 <= max_aid < 20_000_000)

    if use_direct_arrays:
        # Pre-indexed popularity
        pop_by_aid = np.zeros(max_aid + 1, dtype=np.float32)
        for aid, p in popularity_lookup.items():
            if 0 <= aid <= max_aid:
                pop_by_aid[aid] = p
        features[:, 3] = pop_by_aid[flat_cands]

        # Pre-indexed publication timestamps
        pub_by_aid = np.zeros(max_aid + 1, dtype=np.float64)
        for aid, dt in pub_lookup.items():
            if dt is not None and 0 <= aid <= max_aid:
                pub_by_aid[aid] = dt.timestamp()

        imp_timestamps = np.zeros(n_impressions, dtype=np.float64)
        for i, t in enumerate(time_list):
            if t is not None:
                if isinstance(t, datetime):
                    imp_timestamps[i] = t.timestamp()
                elif hasattr(t, "timestamp"):
                    imp_timestamps[i] = t.timestamp()

        cand_imp_times = np.repeat(imp_timestamps, group_sizes)
        cand_pub_times = pub_by_aid[flat_cands]
        has_valid_time = (cand_imp_times > 0.0) & (cand_pub_times > 0.0)
        delta_hours = np.maximum(0.0, (cand_imp_times - cand_pub_times) / 3600.0)
        features[:, 4] = np.where(has_valid_time, delta_hours.astype(np.float32), 0.0)

        # Pre-indexed category IDs
        category_to_id = {"": 0}
        cat_by_aid = np.zeros(max_aid + 1, dtype=np.int32)
        for aid, c in cat_lookup.items():
            if c and 0 <= aid <= max_aid:
                if c not in category_to_id:
                    category_to_id[c] = len(category_to_id)
                cat_by_aid[aid] = category_to_id[c]

        top_cat_mat = np.zeros((n_impressions, 3), dtype=np.int32)
        for i, top_cats in enumerate(user_top_cats_list):
            if top_cats:
                c_ids = [category_to_id[c] for c in top_cats if c in category_to_id]
                top_cat_mat[i, :len(c_ids[:3])] = c_ids[:3]

        cand_top_cats = np.repeat(top_cat_mat, group_sizes, axis=0)
        cand_cat_ids = cat_by_aid[flat_cands]
        has_match = np.any(cand_cat_ids[:, None] == cand_top_cats, axis=1)
        features[:, 5] = ((cand_cat_ids > 0) & has_match).astype(np.float32)

        # Pre-indexed embedding index
        eidx_by_aid = np.full(max_aid + 1, pad_idx, dtype=np.int32)
        for aid, idx in article_id_to_idx.items():
            if 0 <= aid <= max_aid:
                eidx_by_aid[aid] = idx
        cand_eindices = eidx_by_aid[flat_cands]

    else:
        # Fallback for sparse non-consecutive IDs
        for row_i, aid in enumerate(flat_cands):
            features[row_i, 3] = popularity_lookup.get(aid, 0.0)
        cand_offset = 0
        for imp_idx in range(n_impressions):
            inview = inview_list[imp_idx]
            if not inview:
                continue
            k = len(inview)
            imp_time = time_list[imp_idx]
            top_cats = user_top_cats_list[imp_idx]
            for j, aid in enumerate(inview):
                aid_int = int(aid)
                features[cand_offset + j, 4] = compute_freshness_hours(aid_int, imp_time, pub_lookup)
                features[cand_offset + j, 5] = compute_category_match(aid_int, top_cats, cat_lookup)
            cand_offset += k
        cand_eindices = np.array([article_id_to_idx.get(aid, pad_idx) for aid in flat_cands], dtype=np.int32)

    # 5. User embedding cosine similarity (Feature 2) & Stage 1 score (Feature 0)
    if stage1_is_user_cosine and stage1_scores is not None:
        cand_offset = 0
        for imp_idx, inview in enumerate(inview_list):
            k = len(inview) if inview else 0
            if k == 0:
                continue
            imp_s1_dict = stage1_scores[imp_idx] if imp_idx < len(stage1_scores) else None
            if imp_s1_dict is not None:
                for j, aid in enumerate(inview):
                    val = float(imp_s1_dict.get(int(aid), 0.0))
                    features[cand_offset + j, 0] = val
                    features[cand_offset + j, 2] = val
            cand_offset += k
    else:
        # Compute Feature 2 from user vectors & candidate embeddings
        if user_vecs is not None and dim > 0 and embeddings is not None:
            emb_table = np.vstack([embeddings, np.zeros((1, dim), dtype=np.float32)])
            chunk_size = 512
            cand_offset = 0
            for start_i in range(0, n_impressions, chunk_size):
                end_i = min(start_i + chunk_size, n_impressions)
                c_groups = group_sizes[start_i:end_i]
                c_cand_count = int(c_groups.sum())
                if c_cand_count == 0:
                    continue

                c_cand_eidx = cand_eindices[cand_offset : cand_offset + c_cand_count]
                c_cand_embs = emb_table[c_cand_eidx]

                c_u_vecs = user_vecs[start_i:end_i]
                c_u_rep = np.repeat(c_u_vecs, c_groups, axis=0)

                c_cosines = np.sum(c_cand_embs * c_u_rep, axis=1)
                c_cosines = np.clip(c_cosines, -1.0, 1.0).astype(np.float32)

                features[cand_offset : cand_offset + c_cand_count, 2] = c_cosines
                cand_offset += c_cand_count

        # 6. Stage 1 retriever score (Feature 0)
        if stage1_scores is None:
            features[:, 0] = features[:, 2]
        else:
            cand_offset = 0
            for imp_idx, inview in enumerate(inview_list):
                k = len(inview) if inview else 0
                if k == 0:
                    continue
                imp_s1_dict = stage1_scores[imp_idx] if imp_idx < len(stage1_scores) else None
                if imp_s1_dict is not None:
                    for j, aid in enumerate(inview):
                        features[cand_offset + j, 0] = float(imp_s1_dict.get(int(aid), 0.0))
                else:
                    features[cand_offset : cand_offset + k, 0] = features[cand_offset : cand_offset + k, 2]
                cand_offset += k

    # 7. Labels
    if has_labels and clicked_list:
        cand_offset = 0
        for imp_idx, (inview, clicked) in enumerate(zip(inview_list, clicked_list)):
            k = len(inview) if inview else 0
            if k == 0:
                continue
            if clicked:
                c_set = set(int(c) for c in clicked if c is not None)
                for j, aid in enumerate(inview):
                    if int(aid) in c_set:
                        labels[cand_offset + j] = 1
            cand_offset += k

    # 8. NRMS attention score (Feature 7, optional)
    if use_attention and nrms_scores is not None:
        cand_offset = 0
        for imp_idx, inview in enumerate(inview_list):
            k = len(inview) if inview else 0
            if k > 0 and imp_idx < len(nrms_scores):
                imp_nrms = nrms_scores[imp_idx]
                if imp_nrms is not None:
                    features[cand_offset : cand_offset + k, 7] = np.asarray(imp_nrms[:k], dtype=np.float32)
            cand_offset += k

    assert len(labels) == total_candidates == len(features), (
        f"Alignment mismatch: total={total_candidates}, labels={len(labels)}, features={len(features)}"
    )
    assert sum(group_sizes) == len(labels), f"Group sizes sum {sum(group_sizes)} != {len(labels)}"
    
    return features, labels, group_sizes


def build_feature_matrix(
    config_path: str,
    split: str = "train",
    use_attention: bool = False,
    retriever_type: str = "emb",
    max_impressions: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load dataset files according to config and construct feature matrix.
    
    Args:
        config_path: Path to dataset YAML configuration file.
        split: 'train' or 'val' (or 'test').
        use_attention: Whether to load and include attention user vectors.
        retriever_type: 'emb', 'bm25', or 'hybrid'.
        max_impressions: Optional limit for testing/debugging.
        
    Returns:
        Tuple of (features, labels, group_sizes).
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    
    # 1. Load behaviors
    behaviors_path = proc_dir / f"{split}_behaviors.parquet"
    if not behaviors_path.exists():
        raise FileNotFoundError(f"Behaviors file not found at {behaviors_path}")
        
    print(f"[{dataset.upper()}] Loading behaviors for split '{split}' from {behaviors_path}...")
    behaviors_df = pl.read_parquet(behaviors_path)
    if max_impressions is not None and len(behaviors_df) > max_impressions:
        behaviors_df = behaviors_df.head(max_impressions)
        
    # 2. Load articles
    articles_path = proc_dir / "articles.parquet"
    if not articles_path.exists():
        raise FileNotFoundError(f"Articles file not found at {articles_path}")
    articles_df = pl.read_parquet(articles_path)
    
    # 3. Load popularity from slices.parquet or train_behaviors
    slices_path = proc_dir / "slices.parquet"
    slices_df = pl.read_parquet(slices_path) if slices_path.exists() else None
    
    # If slices_df does not exist, compute from train_behaviors
    train_behaviors_path = proc_dir / "train_behaviors.parquet"
    train_behaviors_df = pl.read_parquet(train_behaviors_path) if train_behaviors_path.exists() else None
    popularity_lookup = build_popularity_lookup(train_behaviors_df=train_behaviors_df, slices_df=slices_df)
    
    # 4. Load embeddings
    index_dir = Path(f"data/index/{dataset}_faiss")
    embeddings_file = index_dir / "embeddings.npy"
    article_ids_file = index_dir / "article_ids.npy"
    global_mean_file = index_dir / "global_mean.npy"
    
    if embeddings_file.exists() and article_ids_file.exists():
        embeddings = np.load(embeddings_file)
        article_ids = np.load(article_ids_file)
        global_mean = np.load(global_mean_file) if global_mean_file.exists() else None
        article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(article_ids)}
    else:
        print(f"Warning: Embeddings not found at {index_dir}. Using mock zero embeddings.")
        embeddings = np.zeros((1, 64), dtype=np.float32)
        article_id_to_idx = {}
        global_mean = np.zeros(64, dtype=np.float32)
        
    # 5. Load NRMS scores if requested
    nrms_scores_array = None
    if use_attention:
        att_path = proc_dir / f"{split}_nrms_scores.npy"
        if att_path.exists():
            print(f"Loading NRMS scores from {att_path}...")
            nrms_scores_array = np.load(att_path, allow_pickle=True)
            if max_impressions is not None and len(nrms_scores_array) > max_impressions:
                nrms_scores_array = nrms_scores_array[:max_impressions]
        else:
            raise FileNotFoundError(f"NRMS scores not found at {att_path}. Cannot build attention features.")

    lambda_decay = float(config.get("embeddings", {}).get("lambda_decay", 0.5))
    max_hist_len = int(config.get("embeddings", {}).get("history_max_len", 30))
    
    has_labels = "article_ids_clicked" in behaviors_df.columns
    
    # 6. Compute Stage 1 Scores
    stage1_scores_list = None
    if retriever_type in ["bm25", "emb", "hybrid"]:
        print(f"[{dataset.upper()}] Computing Stage 1 scores using {retriever_type} retriever...")
        inview_list = behaviors_df["article_ids_inview"].to_list()
        history_list = behaviors_df["article_id_fixed"].to_list() if "article_id_fixed" in behaviors_df.columns else [[]] * len(behaviors_df)

        if retriever_type == "emb":
            print(f"[{dataset.upper()}] GPU batch scoring Stage 1 candidates...")
            retriever_emb = EmbeddingRetriever(config_path)
            stage1_scores_list = retriever_emb.score_inviews_batch(history_list, inview_list, chunk_size=2048)
        elif retriever_type == "hybrid":
            print(f"[{dataset.upper()}] Vectorized hybrid batch scoring Stage 1 candidates...")
            retriever_hyb = HybridRetriever(config_path)
            stage1_scores_list = retriever_hyb.score_inviews_batch(history_list, inview_list, chunk_size=2048)
        else:
            retriever_bm25 = BM25Retriever(config_path)
            stage1_scores_list = []
            for inview, history in tqdm(zip(inview_list, history_list), total=len(inview_list), desc="Stage 1 Scores"):
                if not inview:
                    stage1_scores_list.append({})
                    continue
                history_clean = [int(aid) for aid in history if aid is not None]
                inview_clean = [int(aid) for aid in inview if aid is not None]
                query = retriever_bm25.build_query_from_history(history_clean)
                scores = retriever_bm25.score_inview(query, inview_clean)
                stage1_scores_list.append(scores)

    start_time = time.time()
    features, labels, group_sizes = build_feature_matrix_from_data(
        behaviors_df=behaviors_df,
        articles_df=articles_df,
        embeddings=embeddings,
        article_id_to_idx=article_id_to_idx,
        popularity_lookup=popularity_lookup,
        lambda_decay=lambda_decay,
        max_hist_len=max_hist_len,
        global_mean=global_mean,
        stage1_scores=stage1_scores_list,
        nrms_scores=nrms_scores_array,
        has_labels=has_labels,
        stage1_is_user_cosine=(retriever_type == "emb"),
    )
    elapsed = time.time() - start_time
    print(f"Built feature matrix: X={features.shape}, y={labels.shape}, groups={len(group_sizes)} in {elapsed:.2f}s")
    
    return features, labels, group_sizes


def main():
    parser = argparse.ArgumentParser(description="Build feature matrix for ClickRank GBDT re-ranker.")
    parser.add_argument("--dataset", type=str, required=True, choices=["mind", "ebnerd"], help="Dataset name")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("--use_attention", action="store_true", help="Include attention user vector features")
    parser.add_argument("--save", action="store_true", help="Save features and labels to disk")
    parser.add_argument("--max_impressions", type=int, default=None, help="Limit number of impressions")
    args = parser.parse_args()

    config_path = args.config or f"config/{args.dataset}.yaml"
    features, labels, group_sizes = build_feature_matrix(
        config_path=config_path,
        split=args.split,
        use_attention=args.use_attention,
        max_impressions=args.max_impressions,
    )
    
    if args.save:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        out_dir = Path(cfg["paths"]["processed_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{args.split}_att" if args.use_attention else f"{args.split}"
        np.save(out_dir / f"{prefix}_features.npy", features)
        np.save(out_dir / f"{prefix}_labels.npy", labels)
        np.save(out_dir / f"{prefix}_groups.npy", group_sizes)
        print(f"Saved matrices to {out_dir} with prefix '{prefix}'")


if __name__ == "__main__":
    main()
