"""Feature matrix builder and orchestrator for IRE-A2.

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
from typing import Dict, List, Optional, Tuple, Any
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
        names.append("attention_user_cosine")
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
    attention_user_vecs: Optional[np.ndarray] = None,
    has_labels: bool = True,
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
        attention_user_vecs: Optional (N_impressions, D) attention user vectors.
        has_labels: Whether clicked_col exists for label extraction.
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
        n_feats = len(get_feature_names(use_attention=(attention_user_vecs is not None)))
        return np.zeros((0, n_feats), dtype=np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    # 1. Precompute per-impression features
    click_counts = compute_click_counts(behaviors_df, history_col=history_col)
    session_counts = compute_session_features(behaviors_df)
    
    # Extract histories list
    histories_list = behaviors_df[history_col].to_list() if history_col in behaviors_df.columns else [[]] * n_impressions
    
    # Compute mean-decay user vectors
    user_vecs = compute_user_embeddings(
        histories=histories_list,
        embeddings=embeddings,
        article_id_to_idx=article_id_to_idx,
        lambda_decay=lambda_decay,
        max_hist_len=max_hist_len,
        global_mean=global_mean,
    )
    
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
    
    use_attention = (attention_user_vecs is not None and len(attention_user_vecs) == n_impressions)
    num_features = 8 if use_attention else 7
    
    # Measure total candidates to preallocate arrays
    group_sizes = np.array([len(inv) if inv is not None else 0 for inv in inview_list], dtype=np.int32)
    total_candidates = int(group_sizes.sum())
    
    features = np.zeros((total_candidates, num_features), dtype=np.float32)
    labels = np.zeros(total_candidates, dtype=np.int32)
    
    cand_offset = 0
    dim = embeddings.shape[1] if embeddings is not None and len(embeddings) > 0 else 0
    
    for imp_idx in range(n_impressions):
        inview = inview_list[imp_idx]
        if not inview:
            continue
            
        k = len(inview)
        clicked_set = set(int(c) for c in clicked_list[imp_idx]) if clicked_list[imp_idx] else set()
        user_vec = user_vecs[imp_idx]
        att_vec = attention_user_vecs[imp_idx] if use_attention else None
        imp_time = time_list[imp_idx]
        top_cats = user_top_cats_list[imp_idx]
        
        c_count = float(click_counts[imp_idx])
        s_count = float(session_counts[imp_idx])
        
        # Gather candidate embeddings
        cand_embs = np.zeros((k, dim), dtype=np.float32)
        for j, aid in enumerate(inview):
            aid_int = int(aid)
            e_idx = article_id_to_idx.get(aid_int)
            if e_idx is not None:
                cand_embs[j] = embeddings[e_idx]
                
        # Cosine similarities
        cosines = compute_user_candidate_cosine(user_vec, cand_embs)
        att_cosines = compute_user_candidate_cosine(att_vec, cand_embs) if use_attention else None
        
        # Stage 1 scores
        imp_s1_dict = stage1_scores[imp_idx] if (stage1_scores is not None and imp_idx < len(stage1_scores)) else None
        
        for j, aid in enumerate(inview):
            aid_int = int(aid)
            row_idx = cand_offset + j
            
            # Label
            if has_labels and aid_int in clicked_set:
                labels[row_idx] = 1
                
            # Feature 0: retriever_score
            if imp_s1_dict is not None:
                features[row_idx, 0] = float(imp_s1_dict.get(aid_int, 0.0))
            else:
                features[row_idx, 0] = cosines[j]
                
            # Feature 1: click_count
            features[row_idx, 1] = c_count
            
            # Feature 2: user_emb_cosine
            features[row_idx, 2] = cosines[j]
            
            # Feature 3: popularity
            features[row_idx, 3] = popularity_lookup.get(aid_int, 0.0)
            
            # Feature 4: freshness_hours
            features[row_idx, 4] = compute_freshness_hours(aid_int, imp_time, pub_lookup)
            
            # Feature 5: category_match
            features[row_idx, 5] = compute_category_match(aid_int, top_cats, cat_lookup)
            
            # Feature 6: session_click_count
            features[row_idx, 6] = s_count
            
            # Feature 7: attention_user_cosine (optional)
            if use_attention:
                features[row_idx, 7] = att_cosines[j]
                
        cand_offset += k
        
    assert cand_offset == total_candidates == len(labels) == len(features), (
        f"Alignment mismatch: cand_offset={cand_offset}, total={total_candidates}, "
        f"labels={len(labels)}, features={len(features)}"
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
        
    # 5. Load attention user vectors if requested
    attention_vecs = None
    if use_attention:
        att_path = proc_dir / f"{split}_attention_vecs.npy"
        if att_path.exists():
            print(f"Loading attention user vectors from {att_path}...")
            attention_vecs = np.load(att_path)
            if max_impressions is not None and len(attention_vecs) > max_impressions:
                attention_vecs = attention_vecs[:max_impressions]
        else:
            print(f"Warning: Attention vectors not found at {att_path}. Skipping attention feature.")

    lambda_decay = float(config.get("embeddings", {}).get("lambda_decay", 0.5))
    max_hist_len = int(config.get("embeddings", {}).get("history_max_len", 30))
    
    has_labels = "article_ids_clicked" in behaviors_df.columns
    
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
        attention_user_vecs=attention_vecs,
        has_labels=has_labels,
    )
    elapsed = time.time() - start_time
    print(f"Built feature matrix: X={features.shape}, y={labels.shape}, groups={len(group_sizes)} in {elapsed:.2f}s")
    
    return features, labels, group_sizes


def main():
    parser = argparse.ArgumentParser(description="Build feature matrix for IRE-A2 GBDT re-ranker.")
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
