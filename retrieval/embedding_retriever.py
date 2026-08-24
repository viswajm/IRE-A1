import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import polars as pl
import yaml
import faiss

from ebrec.utils._decay import exponential_decay_weights

class EmbeddingRetriever:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.dataset = self.config["dataset"]
        self.index_dir = Path(f"data/index/{self.dataset}_faiss")
        self.lambda_decay = self.config["embeddings"]["lambda_decay"]

        print(f"Loading FAISS index from {self.index_dir}...")
        self.index = faiss.read_index(str(self.index_dir / "index.bin"))
        self.article_ids = np.load(self.index_dir / "article_ids.npy")
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.global_mean = np.load(self.index_dir / "global_mean.npy")

        # Fast lookup mapping from article_id -> embedding vector
        self.article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(self.article_ids)}

    def build_user_vector(self, history_ids: List[int]) -> np.ndarray:
        """Construct recency-weighted user embedding with epsilon and finite norm guards."""
        valid_vecs = []
        for aid in history_ids:
            idx = self.article_id_to_idx.get(aid)
            if idx is not None:
                valid_vecs.append(self.embeddings[idx])

        if not valid_vecs:
            return self.global_mean.copy()

        n = len(valid_vecs)
        # Most recent click is last in list -> gets highest weight
        weights = exponential_decay_weights(n=n, lambda_factor=self.lambda_decay, ascending=True)
        # Take the tail weights to match length
        weights = weights[-n:]

        user_vec = np.average(valid_vecs, axis=0, weights=weights)

        # Guard against zero/NaN norm
        norm = np.linalg.norm(user_vec)
        if norm < 1e-7 or not np.isfinite(norm):
            return self.global_mean.copy()

        return (user_vec / norm).astype(np.float32)

    def retrieve_candidates(self, user_vec: np.ndarray, K: int = 200) -> Tuple[List[int], List[float]]:
        """Mode A: Top-K semantic candidate retrieval over catalog using FAISS."""
        k = min(K, self.index.ntotal)
        query_vec = user_vec.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_vec, k)

        doc_indices = indices[0]
        scores_list = scores[0].tolist()
        candidate_ids = [int(self.article_ids[idx]) for idx in doc_indices]
        return candidate_ids, scores_list

    def score_inview(self, user_vec: np.ndarray, inview_ids: List[int]) -> Dict[int, float]:
        """Mode B: In-place exact dot-product candidate scoring for impression re-ranking."""
        if not inview_ids:
            return {}

        inview_vectors = []
        for aid in inview_ids:
            idx = self.article_id_to_idx.get(aid)
            if idx is not None:
                inview_vectors.append(self.embeddings[idx])
            else:
                inview_vectors.append(self.global_mean)

        inview_mat = np.array(inview_vectors, dtype=np.float32)
        scores = np.dot(inview_mat, user_vec)

        # Guard against NaNs in dot product
        scores = np.nan_to_num(scores, nan=0.0)

        return {int(aid): float(s) for aid, s in zip(inview_ids, scores)}

def evaluate_embedding_recall(config_path: str, max_impressions: Optional[int] = 5000):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    retriever = EmbeddingRetriever(config_path)

    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")
    if max_impressions is not None and len(val_df) > max_impressions:
        val_df = val_df.head(max_impressions)

    ks = config["bm25"]["top_k_eval"]
    hits_at_k = {k: 0 for k in ks}
    total_clicked = 0
    total_evaluated = 0

    print(f"\n=== Evaluating Embedding Recall@K on {len(val_df)} validation impressions ===")
    t0 = time.time()

    for row in val_df.iter_rows(named=True):
        history = row["article_id_fixed"]
        clicked = set(row["article_ids_clicked"])
        if not clicked:
            continue

        user_vec = retriever.build_user_vector(history)
        candidates_max_k, _ = retriever.retrieve_candidates(user_vec, K=max(ks))

        for k in ks:
            cand_set = set(candidates_max_k[:k])
            hits = len(cand_set.intersection(clicked))
            hits_at_k[k] += hits

        total_clicked += len(clicked)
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
    parser.add_argument("--mode", choices=["eval", "index"], default="eval")
    args = parser.parse_args()

    config_map = {
        "mind": "config/mind.yaml",
        "ebnerd": "config/ebnerd.yaml",
    }
    evaluate_embedding_recall(config_map[args.dataset])

if __name__ == "__main__":
    main()
