import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import polars as pl
import yaml
import faiss
import torch

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.utils._decay import exponential_decay_weights
from ebrec.utils._python import rank_predictions_by_score

class EmbeddingRetriever:
    def __init__(self, config_path: str, device: Optional[str] = None):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.dataset = self.config["dataset"]
        self.index_dir = Path(f"data/index/{self.dataset}_faiss")
        self.lambda_decay = float(self.config["embeddings"]["lambda_decay"])

        # Auto-detect GPU if available, else CPU
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        device_desc = f"{self.device}"
        if self.device.type == "cuda":
            device_desc += f" ({torch.cuda.get_device_name(self.device)})"
        print(f"[EmbeddingRetriever] Initializing on device: {device_desc}")

        print(f"Loading embeddings from {self.index_dir}...")
        self.article_ids = np.load(self.index_dir / "article_ids.npy")
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.global_mean = np.load(self.index_dir / "global_mean.npy")

        # Load FAISS index if present for CPU fallback
        index_file = self.index_dir / "index.bin"
        if index_file.exists():
            self.index = faiss.read_index(str(index_file))
        else:
            self.index = None

        # Fast lookup mapping from article_id -> embedding index
        self.article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(self.article_ids)}

        # Load PyTorch tensors on target device (GPU/CPU)
        self.embeddings_tensor = torch.from_numpy(self.embeddings).to(self.device, dtype=torch.float32)
        self.global_mean_tensor = torch.from_numpy(self.global_mean).to(self.device, dtype=torch.float32)

        # Pre-build unified embedding table:
        # Indices 0 .. N-1: article embeddings
        # Index N: global_mean vector (for unknown/missing articles)
        # Index N+1: zero vector (for padding in batched histories)
        self.num_articles = len(self.embeddings)
        self.unknown_idx = self.num_articles
        self.pad_idx = self.num_articles + 1

        zero_vec = torch.zeros((1, self.embeddings_tensor.shape[1]), device=self.device, dtype=torch.float32)
        self.emb_table = torch.cat(
            [self.embeddings_tensor, self.global_mean_tensor.unsqueeze(0), zero_vec],
            dim=0
        )

        # --- Phase 1 instrumentation accumulators ---
        # Inview lookup hit rate (score_inview)
        self.inview_hits: int = 0        # articles found in article_id_to_idx
        self.inview_total: int = 0       # total inview article lookups
        # Norm-guard fallback rate (build_user_vector)
        self.norm_guard_fallbacks: int = 0
        self.total_user_vecs_built: int = 0

    def build_user_vector(self, history_ids: Optional[List[int]], max_hist_len: Optional[int] = 30) -> np.ndarray:
        """Construct recency-weighted user embedding with epsilon and finite norm guards."""
        self.total_user_vecs_built += 1

        if not history_ids:
            self.norm_guard_fallbacks += 1
            return self.global_mean.copy()

        valid_indices = []
        for aid in history_ids:
            if aid is None:
                continue
            # Fix S1: explicit int cast guards against numpy scalar types from Polars
            idx = self.article_id_to_idx.get(int(aid))
            if idx is not None:
                valid_indices.append(idx)

        if not valid_indices:
            self.norm_guard_fallbacks += 1
            return self.global_mean.copy()

        # Recency truncation: keep most recent max_hist_len items for consistency with batch path
        if max_hist_len is not None and len(valid_indices) > max_hist_len:
            valid_indices = valid_indices[-max_hist_len:]

        n = len(valid_indices)
        weights_arr = np.array([self.lambda_decay ** (n - 1 - i) for i in range(n)], dtype=np.float32)
        weights_arr = weights_arr / weights_arr.sum()

        with torch.no_grad():
            indices_t = torch.tensor(valid_indices, device=self.device, dtype=torch.long)
            weights_t = torch.from_numpy(weights_arr).to(self.device, dtype=torch.float32).unsqueeze(-1)

            vecs = self.embeddings_tensor[indices_t]  # (n, D)
            user_vec_t = torch.sum(vecs * weights_t, dim=0)  # (D,)

            norm = torch.norm(user_vec_t, p=2)
            if norm < 1e-7 or not torch.isfinite(norm):
                self.norm_guard_fallbacks += 1
                return self.global_mean.copy()

            user_vec_t = user_vec_t / norm
            return user_vec_t.cpu().numpy()

    def _build_user_vectors_subchunk(
        self,
        histories: List[Optional[List[int]]],
        max_hist_len: int = 30
    ) -> torch.Tensor:
        """Helper to process a small chunk on GPU without exceeding VRAM."""
        batch_size = len(histories)
        hist_idx_mat = np.full((batch_size, max_hist_len), self.pad_idx, dtype=np.int64)
        weights_mat = np.zeros((batch_size, max_hist_len), dtype=np.float32)

        for i, hist in enumerate(histories):
            if not hist:
                continue
            valid = [self.article_id_to_idx[int(aid)] for aid in hist if aid is not None and int(aid) in self.article_id_to_idx]
            # Recency truncation: keep most recent max_hist_len items if history exceeds allocated width
            if len(valid) > max_hist_len:
                valid = valid[-max_hist_len:]
            n = len(valid)
            if n == 0:
                continue
            hist_idx_mat[i, :n] = valid
            w = np.array([self.lambda_decay ** (n - 1 - j) for j in range(n)], dtype=np.float32)
            w = w / w.sum()
            weights_mat[i, :n] = w

        with torch.no_grad():
            hist_idx_t = torch.from_numpy(hist_idx_mat).to(self.device, dtype=torch.long)
            weights_t = torch.from_numpy(weights_mat).to(self.device, dtype=torch.float32)

            gathered = self.emb_table[hist_idx_t]  # (B, max_hist, D)
            user_vecs = torch.sum(gathered * weights_t.unsqueeze(-1), dim=1)  # (B, D)

            norms = torch.norm(user_vecs, p=2, dim=1, keepdim=True)
            mask_zero = (norms < 1e-7).squeeze(dim=-1)
            user_vecs = user_vecs / torch.clamp(norms, min=1e-7)
            user_vecs[mask_zero] = self.global_mean_tensor

            return user_vecs

    def build_user_vectors_batch(
        self,
        histories: List[Optional[List[int]]],
        max_hist_len: int = 30,
        chunk_size: int = 2048
    ) -> torch.Tensor:
        """Batch construct recency-weighted user embeddings in memory-safe chunks on device."""
        total = len(histories)
        if total <= chunk_size:
            return self._build_user_vectors_subchunk(histories, max_hist_len=max_hist_len)

        out_chunks = []
        for i in range(0, total, chunk_size):
            chunk = histories[i : i + chunk_size]
            out_chunks.append(self._build_user_vectors_subchunk(chunk, max_hist_len=max_hist_len))
        return torch.cat(out_chunks, dim=0)

    def retrieve_candidates(self, user_vec: np.ndarray, K: int = 200) -> Tuple[List[int], List[float]]:
        """Mode A: Top-K semantic candidate retrieval over catalog using device inner products."""
        k = min(K, self.num_articles)
        with torch.no_grad():
            user_vec_t = torch.from_numpy(user_vec).to(self.device, dtype=torch.float32).view(-1, 1)
            sims = torch.matmul(self.embeddings_tensor, user_vec_t).squeeze(-1)  # (N,)
            topk_scores, topk_indices = torch.topk(sims, k=k, dim=0)

            scores_list = topk_scores.cpu().numpy().tolist()
            doc_indices = topk_indices.cpu().numpy()
            candidate_ids = [int(self.article_ids[idx]) for idx in doc_indices]
            return candidate_ids, scores_list

    def score_inview(self, user_vec: np.ndarray, inview_ids: List[int]) -> Dict[int, float]:
        """Mode B: In-place exact dot-product candidate scoring for impression re-ranking.

        Fix S3: Articles missing from the index are scored as 0.0 (not via global_mean),
        to avoid degenerate all-same-score ties that corrupt per-impression AUC when all
        or most candidates map to unknown_idx.
        """
        if not inview_ids:
            return {}

        scores_out: Dict[int, float] = {}
        known_ids: List[int] = []
        known_indices: List[int] = []

        for aid in inview_ids:
            # Fix S1: explicit int cast for robustness against numpy scalar types from Polars
            aid_int = int(aid)
            idx = self.article_id_to_idx.get(aid_int)
            self.inview_total += 1
            if idx is not None:
                self.inview_hits += 1
                known_ids.append(aid_int)
                known_indices.append(idx)
            else:
                # Fix S3: score unknown articles as 0.0, not via global_mean fallback.
                # global_mean produces identical non-zero scores for all unknown articles,
                # destroying AUC when many/all candidates are unknown.
                scores_out[aid_int] = 0.0

        if known_indices:
            with torch.no_grad():
                indices_t = torch.tensor(known_indices, device=self.device, dtype=torch.long)
                inview_mat = self.embeddings_tensor[indices_t]  # (M_known, D)

                user_vec_t = torch.from_numpy(user_vec).to(self.device, dtype=torch.float32)
                scores = torch.mv(inview_mat, user_vec_t)
                scores = torch.nan_to_num(scores, nan=0.0)
                scores_np = scores.cpu().numpy()

            for aid_int, s in zip(known_ids, scores_np):
                scores_out[aid_int] = float(s)

        return scores_out

    def _rank_inviews_subchunk(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30
    ) -> List[str]:
        """Rank a subchunk of impressions on GPU with strict memory safety."""
        batch_size = len(inviews)
        if batch_size == 0:
            return []

        user_vecs = self._build_user_vectors_subchunk(histories, max_hist_len=max_hist_len)

        flat_inview_idx = []
        row_splits = [0]
        for inv in inviews:
            for aid in inv:
                flat_inview_idx.append(self.article_id_to_idx.get(int(aid), self.unknown_idx))
            row_splits.append(len(flat_inview_idx))

        total_inviews = len(flat_inview_idx)
        if total_inviews == 0:
            return ["[]"] * batch_size

        with torch.no_grad():
            flat_inview_idx_t = torch.tensor(flat_inview_idx, dtype=torch.long, device=self.device)
            inview_embs = self.emb_table[flat_inview_idx_t]

            counts = [len(inv) for inv in inviews]
            repeat_indices = torch.repeat_interleave(
                torch.arange(batch_size, device=self.device),
                torch.tensor(counts, device=self.device)
            )
            user_vecs_expanded = user_vecs[repeat_indices]

            scores = (inview_embs * user_vecs_expanded).sum(dim=-1)
            scores = torch.nan_to_num(scores, nan=0.0).cpu().numpy()
            scores[np.array(flat_inview_idx) == self.unknown_idx] = 0.0

        ranked_strings = []
        for i in range(batch_size):
            s = row_splits[i]
            e = row_splits[i + 1]
            if s == e:
                ranked_strings.append("[]")
            else:
                sc = scores[s:e]
                ranks = np.argsort(np.argsort(sc)[::-1]) + 1
                ranked_strings.append("[" + ",".join(map(str, ranks)) + "]")

        return ranked_strings

    def rank_inviews_batch(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30,
        chunk_size: int = 2048
    ) -> List[str]:
        """Batch compute user vectors, score inviews, and generate rank strings in memory-safe chunks."""
        total = len(inviews)
        if total <= chunk_size:
            return self._rank_inviews_subchunk(histories, inviews, max_hist_len=max_hist_len)

        all_ranked = []
        for i in range(0, total, chunk_size):
            h_chunk = histories[i : i + chunk_size]
            inv_chunk = inviews[i : i + chunk_size]
            all_ranked.extend(self._rank_inviews_subchunk(h_chunk, inv_chunk, max_hist_len=max_hist_len))
        return all_ranked

    def _score_inviews_subchunk(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30
    ) -> List[Dict[int, float]]:
        """Compute inview candidate dot-product scores on GPU."""
        batch_size = len(inviews)
        if batch_size == 0:
            return []

        user_vecs = self._build_user_vectors_subchunk(histories, max_hist_len=max_hist_len)

        flat_inview_idx = []
        row_splits = [0]
        for inv in inviews:
            for aid in inv:
                flat_inview_idx.append(self.article_id_to_idx.get(int(aid), self.unknown_idx))
            row_splits.append(len(flat_inview_idx))

        total_inviews = len(flat_inview_idx)
        if total_inviews == 0:
            return [{}] * batch_size

        with torch.no_grad():
            flat_inview_idx_t = torch.tensor(flat_inview_idx, dtype=torch.long, device=self.device)
            inview_embs = self.emb_table[flat_inview_idx_t]

            counts = [len(inv) for inv in inviews]
            repeat_indices = torch.repeat_interleave(
                torch.arange(batch_size, device=self.device),
                torch.tensor(counts, device=self.device)
            )
            user_vecs_expanded = user_vecs[repeat_indices]

            scores = (inview_embs * user_vecs_expanded).sum(dim=-1)
            scores = torch.nan_to_num(scores, nan=0.0).cpu().numpy()
            scores[np.array(flat_inview_idx) == self.unknown_idx] = 0.0

        scores_out = []
        for i in range(batch_size):
            s = row_splits[i]
            e = row_splits[i + 1]
            inv = inviews[i]
            if s == e or not inv:
                scores_out.append({})
            else:
                sc = scores[s:e]
                scores_out.append({int(aid): float(sc[j]) for j, aid in enumerate(inv)})

        return scores_out

    def score_inviews_batch(
        self,
        histories: List[Optional[List[int]]],
        inviews: List[List[int]],
        max_hist_len: int = 30,
        chunk_size: int = 2048
    ) -> List[Dict[int, float]]:
        """Batch compute user vectors and score inviews on GPU in memory-safe chunks."""
        total = len(inviews)
        if total == 0:
            return []

        all_scores = []
        for i in range(0, total, chunk_size):
            h_chunk = histories[i : i + chunk_size]
            inv_chunk = inviews[i : i + chunk_size]
            all_scores.extend(self._score_inviews_subchunk(h_chunk, inv_chunk, max_hist_len=max_hist_len))
        return all_scores

def evaluate_embedding_recall(config_path: str, max_impressions: Optional[int] = 5000, batch_size: int = 2000):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    retriever = EmbeddingRetriever(config_path)

    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")
    if max_impressions is not None and len(val_df) > max_impressions:
        val_df = val_df.head(max_impressions)

    ks = config.get("embeddings", {}).get("top_k_eval", config["bm25"]["top_k_eval"])
    hits_at_k = {k: 0 for k in ks}
    total_clicked = 0
    total_evaluated = 0
    max_k = max(ks)

    print(f"\n=== Evaluating Embedding Recall@K on {len(val_df)} validation impressions ===")
    t0 = time.time()

    histories_all = val_df["article_id_fixed"].to_list()
    clicked_all = val_df["article_ids_clicked"].to_list()

    for start_idx in range(0, len(val_df), batch_size):
        batch_hist = histories_all[start_idx : start_idx + batch_size]
        batch_clicked = clicked_all[start_idx : start_idx + batch_size]

        user_vecs = retriever.build_user_vectors_batch(batch_hist)
        with torch.no_grad():
            all_sims = torch.matmul(user_vecs, retriever.embeddings_tensor.T)
            _, topk_indices = torch.topk(all_sims, k=min(max_k, retriever.num_articles), dim=1)
            topk_np = topk_indices.cpu().numpy()

        for row_i, clicked in enumerate(batch_clicked):
            if not clicked:
                continue
            clicked_set = set(clicked)
            row_candidates = [int(retriever.article_ids[idx]) for idx in topk_np[row_i]]

            for k in ks:
                cand_set = set(row_candidates[:k])
                hits = len(cand_set.intersection(clicked_set))
                hits_at_k[k] += hits

            total_clicked += len(clicked_set)
            total_evaluated += 1

    elapsed = time.time() - t0
    recall_results = {
        f"recall@{k}": hits_at_k[k] / total_clicked if total_clicked > 0 else 0.0
        for k in ks
    }
    recall_results["total_impressions_evaluated"] = total_evaluated
    recall_results["total_clicked_evaluated"] = total_clicked
    recall_results["evaluation_time_sec"] = elapsed

    print(f"Embedding recall results for {dataset.upper()}:")
    for k, v in recall_results.items():
        print(f"  {k}: {v}")

    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}_emb_recall.json"
    with open(out_path, "w") as f:
        json.dump(recall_results, f, indent=2)
    print(f"Saved recall evaluation to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    parser.add_argument("--device", type=str, default=None, help="Device to use: 'cuda', 'cpu'")
    args = parser.parse_args()

    config_map = {
        "mind": "config/mind.yaml",
        "ebnerd": "config/ebnerd.yaml",
    }
    evaluate_embedding_recall(config_map[args.dataset])

if __name__ == "__main__":
    main()
