import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import polars as pl
import yaml
import bm25s

# Token pattern matching bm25s default tokenization at index-build time
_BM25_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")

class BM25Retriever:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.dataset = self.config["dataset"]
        self.stopwords = self.config["bm25"]["stopwords"]
        self.stopwords_param = self.stopwords if self.stopwords != "none" else None
        self.index_dir = Path(f"data/index/{self.dataset}_bm25")

        print(f"Loading BM25 index from {self.index_dir}...")
        self.index = bm25s.BM25.load(str(self.index_dir), load_corpus=False)
        self.article_ids = np.load(self.index_dir / "article_ids.npy")

        with open(self.index_dir / "article_id_to_idx.json") as f:
            self.article_id_to_idx = {int(k): int(v) for k, v in json.load(f).items()}

        # Load article titles for query building
        proc_dir = Path(self.config["paths"]["processed_dir"])
        articles_df = pl.read_parquet(proc_dir / "articles.parquet")
        self.title_lookup = dict(zip(
            articles_df["article_id"].to_list(),
            articles_df["title"].fill_null("").to_list()
        ))

    def build_query_from_history(self, history_ids: Optional[List[int]], max_items: int = 5) -> str:
        if not history_ids:
            return ""
        recent_ids = [aid for aid in history_ids[-max_items:] if aid is not None and aid != 0]
        titles = [self.title_lookup[aid] for aid in recent_ids if aid in self.title_lookup and self.title_lookup[aid]]
        return " ".join(titles).strip()

    def retrieve_candidates(self, query: str, K: int = 200) -> Tuple[List[int], List[float]]:
        """Mode A: Candidate generation over the full article catalog"""
        if not query.strip():
            return list(self.article_ids[:K]), [0.0] * min(K, len(self.article_ids))

        query_tokens = bm25s.tokenize([query], stopwords=self.stopwords_param, show_progress=False)
        k = min(K, len(self.article_ids))
        results, scores = self.index.retrieve(query_tokens, k=k, show_progress=False)
        
        doc_indices = results[0]
        scores_list = scores[0].tolist()
        candidate_ids = [int(self.article_ids[idx]) for idx in doc_indices]
        return candidate_ids, scores_list

    def score_inview(self, query: str, inview_ids: List[int]) -> Dict[int, float]:
        """Mode B: Fast per-candidate BM25 scoring for impression re-ranking.

        Fix S9: uses the same regex token pattern as bm25s at index-build time
        (r'(?u)\\b\\w\\w+\\b', lowercase) instead of naive split(), so query tokens
        are consistent with the indexed vocabulary.
        Fix S1: explicit int cast on inview article IDs for Polars type safety.
        """
        if not query.strip() or not inview_ids:
            return {int(aid): 0.0 for aid in inview_ids}

        # Fix S9: use the same tokenization regex bm25s uses at index time
        words = [w for w in _BM25_TOKEN_PATTERN.findall(query.lower()) if w in self.index.vocab_dict]
        if not words:
            return {int(aid): 0.0 for aid in inview_ids}

        try:
            all_scores = self.index.get_scores(words)
        except Exception:
            return {int(aid): 0.0 for aid in inview_ids}

        scores_out = {}
        for aid in inview_ids:
            # Fix S1: explicit int cast for Polars type robustness
            aid_int = int(aid)
            doc_idx = self.article_id_to_idx.get(aid_int)
            if doc_idx is None:
                scores_out[aid_int] = 0.0
            else:
                scores_out[aid_int] = float(all_scores[doc_idx])

        return scores_out


def evaluate_bm25_recall(config_path: str, max_impressions: Optional[int] = 5000):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    retriever = BM25Retriever(config_path)

    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")
    if max_impressions is not None and len(val_df) > max_impressions:
        val_df = val_df.head(max_impressions)

    ks = config["bm25"]["top_k_eval"]
    hits_at_k = {k: 0 for k in ks}
    total_clicked = 0
    total_evaluated = 0

    print(f"\n=== Evaluating BM25 Recall@K on {len(val_df)} validation impressions ===")
    t0 = time.time()

    for row in val_df.iter_rows(named=True):
        history = row["article_id_fixed"]
        clicked = set(row["article_ids_clicked"])
        if not clicked:
            continue

        query = retriever.build_query_from_history(history, max_items=config["bm25"]["query_history_len"])
        candidates_max_k, _ = retriever.retrieve_candidates(query, K=max(ks))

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

    print(f"Recall results for {dataset.upper()}:")
    for k, v in recall_results.items():
        print(f"  {k}: {v}")

    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}_bm25_recall.json"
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
    evaluate_bm25_recall(config_map[args.dataset])

if __name__ == "__main__":
    main()
