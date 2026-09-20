"""Vectorized Hybrid Retriever — BM25 + Embedding score fusion.

Architecture
------------
Stage 1a (CPU):  BM25Retriever.score_inviews_batch()
    • One bm25s.get_scores() call per impression (unavoidable — BM25 is
      per-query).  Inview article-id → doc-index lookups are numpy
      vectorized (no inner Python loop over aids).

Stage 1b (GPU):  EmbeddingRetriever.score_inviews_batch()
    • All user vectors and inview dot-products are computed in a single
      GPU kernel dispatch via existing _score_inviews_subchunk() path
      (torch.repeat_interleave + batched dot-product).

Fusion (CPU numpy):
    fused_score = alpha * bm25_score + (1 - alpha) * emb_score
    Ranking via np.argsort (no Python loop over articles).

Public Interface
----------------
rank_inviews_batch(histories, inviews, max_hist_len, chunk_size, alpha)
    → List[str]          rank strings like "[3,1,2]"

score_inviews_batch(histories, inviews, max_hist_len, chunk_size, alpha)
    → List[Dict[int, float]]   fused scores (for reranker stage-1 input)
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from retrieval.bm25_retriever import BM25Retriever, combine_hybrid_scores
from retrieval.embedding_retriever import EmbeddingRetriever


class HybridRetriever:
    """Vectorized BM25 + Embedding hybrid retriever.

    Args:
        config_path: Path to dataset YAML config (mind.yaml / ebnerd.yaml).
        alpha:       Weight of BM25 in the final fused score.
                     ``fused = alpha * bm25 + (1 - alpha) * emb``
                     Default 0.5 (equal weight).
        device:      PyTorch device string for the embedding retriever
                     (e.g. ``"cuda"``, ``"cpu"``).  None = auto-detect.
    """

    def __init__(
        self,
        config_path: str,
        alpha: float = 0.5,
        device: Optional[str] = None,
    ):
        self.alpha = float(alpha)
        print(f"[HybridRetriever] Initializing BM25 + Embedding retrievers (alpha={self.alpha})")
        self.bm25 = BM25Retriever(config_path)
        self.emb = EmbeddingRetriever(config_path, device=device)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fuse_and_rank(
        bm25_scores_list: List[Dict[int, float]],
        emb_scores_list: List[Dict[int, float]],
        inviews: List[List[int]],
        alpha: float,
    ) -> List[str]:
        """Fuse two score-dict lists and return rank strings.

        Fusion and ranking are fully numpy-vectorized:
          - All inview article IDs are flattened into a single 1-D array.
          - BM25 and embedding score values are gathered from dicts into
            numpy arrays (one contiguous allocation per batch).
          - Fused scores are computed element-wise.
          - Ranks are derived via np.argsort (no Python loop over articles).
        """
        # --- flatten all inviews into one contiguous score array ----------
        row_splits = [0]
        flat_bm25: List[float] = []
        flat_emb: List[float] = []

        for bm25_d, emb_d, inv in zip(bm25_scores_list, emb_scores_list, inviews):
            for aid in inv:
                flat_bm25.append(bm25_d.get(int(aid), 0.0))
                flat_emb.append(emb_d.get(int(aid), 0.0))
            row_splits.append(len(flat_bm25))

        if not flat_bm25:
            return ["[]"] * len(inviews)

        bm25_arr = np.array(flat_bm25, dtype=np.float32)
        emb_arr  = np.array(flat_emb,  dtype=np.float32)

        # --- per-impression min-max normalized ranking via np.argsort ---
        ranked_strings: List[str] = []
        for i, inv in enumerate(inviews):
            s, e = row_splits[i], row_splits[i + 1]
            if s == e:
                ranked_strings.append("[]")
            else:
                b_slice = bm25_arr[s:e]
                e_slice = emb_arr[s:e]
                
                b_min, b_max = float(b_slice.min()), float(b_slice.max())
                b_rng = b_max - b_min
                b_norm = (b_slice - b_min) / b_rng if b_rng > 1e-7 else np.zeros_like(b_slice)
                
                e_min, e_max = float(e_slice.min()), float(e_slice.max())
                e_rng = e_max - e_min
                e_norm = (e_slice - e_min) / e_rng if e_rng > 1e-7 else np.full_like(e_slice, 0.5)
                
                sc = alpha * b_norm + (1.0 - alpha) * e_norm
                # argsort descending → rank positions (1-indexed)
                ranks = np.argsort(np.argsort(-sc)) + 1
                ranked_strings.append("[" + ",".join(map(str, ranks.tolist())) + "]")

        return ranked_strings

    @staticmethod
    def _fuse_to_dicts(
        bm25_scores_list: List[Dict[int, float]],
        emb_scores_list: List[Dict[int, float]],
        inviews: List[List[int]],
        alpha: float,
    ) -> List[Dict[int, float]]:
        """Fuse two score-dict lists and return fused score dicts.

        Same vectorized approach as _fuse_and_rank but returns
        ``List[Dict[int, float]]`` for use as reranker stage-1 input.
        """
        row_splits = [0]
        flat_bm25: List[float] = []
        flat_emb: List[float] = []
        flat_aids: List[int] = []

        for bm25_d, emb_d, inv in zip(bm25_scores_list, emb_scores_list, inviews):
            for aid in inv:
                aid_int = int(aid)
                flat_bm25.append(bm25_d.get(aid_int, 0.0))
                flat_emb.append(emb_d.get(aid_int, 0.0))
                flat_aids.append(aid_int)
            row_splits.append(len(flat_bm25))

        if not flat_bm25:
            return [{}] * len(inviews)

        bm25_arr = np.array(flat_bm25, dtype=np.float32)
        emb_arr  = np.array(flat_emb,  dtype=np.float32)

        results: List[Dict[int, float]] = []
        for i, inv in enumerate(inviews):
            s, e = row_splits[i], row_splits[i + 1]
            if s == e or not inv:
                results.append({})
            else:
                b_slice = bm25_arr[s:e]
                e_slice = emb_arr[s:e]
                
                b_min, b_max = float(b_slice.min()), float(b_slice.max())
                b_rng = b_max - b_min
                b_norm = (b_slice - b_min) / b_rng if b_rng > 1e-7 else np.zeros_like(b_slice)
                
                e_min, e_max = float(e_slice.min()), float(e_slice.max())
                e_rng = e_max - e_min
                e_norm = (e_slice - e_min) / e_rng if e_rng > 1e-7 else np.full_like(e_slice, 0.5)
                
                sc = alpha * b_norm + (1.0 - alpha) * e_norm
                results.append({
                    flat_aids[j]: float(sc[j - s])
                    for j in range(s, e)
                })
        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rank_inviews_batch(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30,
        chunk_size: int = 2048,
        alpha: Optional[float] = None,
    ) -> List[str]:
        """Vectorized hybrid ranking for a batch of impressions.

        1. GPU batch: embedding scores via EmbeddingRetriever.score_inviews_batch()
        2. CPU batch: BM25 scores via BM25Retriever.score_inviews_batch()
        3. Numpy fusion + argsort ranking (no Python loop over articles)

        Args:
            histories:    Per-impression click-history article ID lists.
            inviews:      Per-impression inview article ID lists.
            max_hist_len: Maximum history length for user vector construction.
            chunk_size:   GPU sub-chunk size for EmbeddingRetriever.
            alpha:        BM25 weight (overrides instance default if given).

        Returns:
            List of rank strings, e.g. ``["[3,1,2]", "[1,2]", ...]``.
        """
        a = alpha if alpha is not None else self.alpha

        # Stage 1b — GPU batch (embedding scores)
        emb_scores_list = self.emb.score_inviews_batch(
            histories, inviews,
            max_hist_len=max_hist_len,
            chunk_size=chunk_size,
        )
        # Stage 1a — CPU batch (BM25 scores, numpy-vectorized per-impression)
        bm25_scores_list = self.bm25.score_inviews_batch(histories, inviews)

        # Fusion + ranking (fully numpy-vectorized)
        return self._fuse_and_rank(bm25_scores_list, emb_scores_list, inviews, a)

    def score_inviews_batch(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30,
        chunk_size: int = 2048,
        alpha: Optional[float] = None,
    ) -> List[Dict[int, float]]:
        """Vectorized hybrid scoring for reranker stage-1 input.

        Same as rank_inviews_batch but returns fused score dicts
        instead of rank strings.

        Returns:
            List of ``{article_id: fused_score}`` dicts, one per impression.
        """
        a = alpha if alpha is not None else self.alpha

        emb_scores_list = self.emb.score_inviews_batch(
            histories, inviews,
            max_hist_len=max_hist_len,
            chunk_size=chunk_size,
        )
        bm25_scores_list = self.bm25.score_inviews_batch(histories, inviews)

        return self._fuse_to_dicts(bm25_scores_list, emb_scores_list, inviews, a)

    # ------------------------------------------------------------------
    # Single-impression helpers (used by harness / pipeline for cold path)
    # ------------------------------------------------------------------

    def build_query_from_history(self, history_ids: Optional[List[int]], max_items: int = 5) -> str:
        """Delegate to BM25 query builder."""
        return self.bm25.build_query_from_history(history_ids, max_items=max_items)

    def score_inview(
        self,
        history: Optional[List[int]],
        inview_ids: List[int],
    ) -> Dict[int, float]:
        """Single-impression hybrid scoring (used in reranker pipeline cold path).

        Returns fused score dict for one impression.
        """
        if not inview_ids:
            return {}
        query = self.bm25.build_query_from_history(history)
        bm25_s = self.bm25.score_inview(query, inview_ids)
        u_vec = self.emb.build_user_vector(history)
        emb_s = self.emb.score_inview(u_vec, inview_ids)
        return combine_hybrid_scores(bm25_s, emb_s, inview_ids, alpha=self.alpha)

