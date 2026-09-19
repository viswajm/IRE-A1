"""Click-history feature engineering for IRE-A2.

Engineers features from user historical clicked articles (article_id_fixed):
1. click_count: Total number of clicked articles in historical snapshot.
2. user_emb_cosine: Cosine similarity between recency-weighted user embedding
   (exponential decay) and candidate article embeddings.
"""

from typing import Dict, List, Optional, Sequence
import numpy as np
import polars as pl
import torch


def compute_click_counts(behaviors_df: pl.DataFrame, history_col: str = "article_id_fixed") -> np.ndarray:
    """Compute history length (click count) for each impression.
    
    Args:
        behaviors_df: DataFrame containing the history column.
        history_col: Name of column containing list of clicked article IDs.
        
    Returns:
        1D int32 array of click counts of shape (N_impressions,).
    """
    if history_col not in behaviors_df.columns:
        return np.zeros(len(behaviors_df), dtype=np.int32)
    
    # Extract list lengths with Polars
    hist_series = behaviors_df[history_col]
    counts = hist_series.list.len().fill_null(0).to_numpy().astype(np.int32)
    return counts


def compute_user_embeddings(
    histories: Sequence[Optional[Sequence[int]]],
    embeddings: np.ndarray,
    article_id_to_idx: Dict[int, int],
    lambda_decay: float = 0.5,
    max_hist_len: int = 30,
    global_mean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute recency-weighted exponential decay user embeddings for a list of histories.
    
    Args:
        histories: Sequence of article ID lists for each impression.
        embeddings: (N_articles, D) float32 matrix of article embeddings.
        article_id_to_idx: Mapping from article_id -> row index in embeddings.
        lambda_decay: Decay factor for exponential weighting.
        max_hist_len: Maximum history length to consider (most recent).
        global_mean: Optional (D,) fallback embedding for empty/unknown histories.
        
    Returns:
        (N_impressions, D) float32 array of L2-normalized user embeddings.
    """
    num_impressions = len(histories)
    dim = embeddings.shape[1] if embeddings is not None and len(embeddings) > 0 else 0
    
    if dim == 0:
        return np.zeros((num_impressions, 0), dtype=np.float32)
        
    if global_mean is None:
        if embeddings is not None and len(embeddings) > 0:
            global_mean = np.mean(embeddings, axis=0, dtype=np.float32)
            norm = np.linalg.norm(global_mean)
            if norm > 1e-7:
                global_mean = global_mean / norm
        else:
            global_mean = np.zeros(dim, dtype=np.float32)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_articles = len(embeddings)
    pad_idx = num_articles
    
    embeddings_t = torch.from_numpy(embeddings).to(device, dtype=torch.float32)
    global_mean_t = torch.from_numpy(global_mean).to(device, dtype=torch.float32)
    zero_vec = torch.zeros((1, dim), device=device, dtype=torch.float32)
    
    emb_table = torch.cat([embeddings_t, zero_vec], dim=0)

    user_vecs = np.zeros((num_impressions, dim), dtype=np.float32)
    chunk_size = 2048
    
    for start_idx in range(0, num_impressions, chunk_size):
        end_idx = min(start_idx + chunk_size, num_impressions)
        chunk = histories[start_idx:end_idx]
        batch_size = len(chunk)
        
        hist_idx_mat = np.full((batch_size, max_hist_len), pad_idx, dtype=np.int64)
        weights_mat = np.zeros((batch_size, max_hist_len), dtype=np.float32)
        
        for i, hist in enumerate(chunk):
            if not hist:
                continue
                
            valid_indices = []
            for aid in hist:
                if aid is not None:
                    idx = article_id_to_idx.get(int(aid))
                    if idx is not None:
                        valid_indices.append(idx)
                        
            if not valid_indices:
                continue
                
            if max_hist_len is not None and len(valid_indices) > max_hist_len:
                valid_indices = valid_indices[-max_hist_len:]
                
            n = len(valid_indices)
            hist_idx_mat[i, :n] = valid_indices
            
            w = np.array([lambda_decay ** (n - 1 - j) for j in range(n)], dtype=np.float32)
            w_sum = w.sum()
            if w_sum > 0:
                w /= w_sum
            weights_mat[i, :n] = w

        with torch.no_grad():
            hist_idx_t = torch.from_numpy(hist_idx_mat).to(device, dtype=torch.long)
            weights_t = torch.from_numpy(weights_mat).to(device, dtype=torch.float32)
            
            gathered = emb_table[hist_idx_t]  # (B, max_hist, D)
            chunk_vecs = torch.sum(gathered * weights_t.unsqueeze(-1), dim=1)  # (B, D)
            
            norms = torch.norm(chunk_vecs, p=2, dim=1, keepdim=True)
            mask_zero = (norms < 1e-7).squeeze(dim=-1) | ~torch.isfinite(norms).squeeze(dim=-1)
            
            chunk_vecs = chunk_vecs / torch.clamp(norms, min=1e-7)
            chunk_vecs[mask_zero] = global_mean_t
            
            user_vecs[start_idx:end_idx] = chunk_vecs.cpu().numpy()
            
    return user_vecs


def compute_user_candidate_cosine(
    user_vec: np.ndarray,
    candidate_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between a single user vector and multiple candidate embeddings.
    
    Assumes candidate embeddings and user_vec are already L2 normalized.
    
    Args:
        user_vec: (D,) float32 vector.
        candidate_embeddings: (K, D) float32 matrix of candidate embeddings.
        
    Returns:
        (K,) float32 array of cosine similarities in range [-1.0, 1.0].
    """
    if candidate_embeddings is None or len(candidate_embeddings) == 0:
        return np.zeros(0, dtype=np.float32)
    if user_vec is None or len(user_vec) == 0:
        return np.zeros(len(candidate_embeddings), dtype=np.float32)
        
    # Dot product since vectors are unit-normalized
    sims = np.dot(candidate_embeddings, user_vec).astype(np.float32)
    return np.clip(sims, -1.0, 1.0)
