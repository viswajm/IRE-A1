import argparse
import os
import sys
import zipfile
from pathlib import Path
from typing import List

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import polars as pl
from tqdm import tqdm

from ebrec.utils._python import rank_predictions_by_score, write_submission_file
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever

def parse_mind_nid(nid: str) -> int:
    if nid.startswith("N"):
        return int(nid[1:])
    return int(nid)

def generate_mind_predictions(retriever_type: str = "bm25", batch_size: int = 10000):
    parquet_path = Path("data/raw/mind/large_test/behaviors.parquet")
    tsv_path = Path("data/raw/mind/large_test/behaviors.tsv")

    if not parquet_path.exists() and not tsv_path.exists():
        print("[WARNING] MIND large test behaviors file not found.")
        print("Please download and unzip MINDlarge_test.zip to generate leaderboard predictions.")
        return

    out_dir = Path("outputs/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pred_txt = out_dir / f"prediction_mind_{retriever_type}.txt"
    zip_pred_file = out_dir / f"prediction_mind_{retriever_type}.zip"

    print(f"\n=== Generating MIND Codabench Predictions ({retriever_type.upper()}) ===")
    if retriever_type == "bm25":
        retriever = BM25Retriever("config/mind.yaml")
    else:
        retriever = EmbeddingRetriever("config/mind.yaml")

    # If parquet exists, scan with lazy batches; otherwise read TSV batched
    if parquet_path.exists():
        scanner = pl.scan_parquet(parquet_path)
        batch_iter = scanner.collect_in_batches(batch_size)
    else:
        reader = pl.read_csv_batched(
            str(tsv_path),
            separator="\t",
            has_header=False,
            new_columns=["impression_id", "user_id", "time", "history", "impressions"],
            batch_size=batch_size,
        )
        def _iter_batches():
            while True:
                batches = reader.next_batches(1)
                if not batches:
                    break
                yield batches[0]
        batch_iter = _iter_batches()

    total_written = 0
    with open(raw_pred_txt, "w") as f:
        for batch_df in batch_iter:
            imp_ids = batch_df["impression_id"].to_list()
            histories = batch_df["history"].fill_null("").to_list()
            imprssns = batch_df["impressions"].fill_null("").to_list()

            for imp_id, hist_str, imp_str in zip(imp_ids, histories, imprssns):
                # Parse history and inview
                hist_ids = [parse_mind_nid(x) for x in hist_str.strip().split()] if hist_str.strip() else []
                inview_ids = [parse_mind_nid(x.split("-")[0]) for x in imp_str.strip().split()] if imp_str.strip() else []

                if not inview_ids:
                    continue

                if retriever_type == "bm25":
                    query = retriever.build_query_from_history(hist_ids)
                    scores_dict = retriever.score_inview(query, inview_ids)
                else:
                    user_vec = retriever.build_user_vector(hist_ids)
                    scores_dict = retriever.score_inview(user_vec, inview_ids)

                scores_arr = [scores_dict.get(aid, 0.0) for aid in inview_ids]
                ranks = rank_predictions_by_score(scores_arr)
                ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                f.write(f"{imp_id} {ranks_str}\n")
                total_written += 1
                if total_written % 50000 == 0:
                    print(f"Generated {total_written:,} predictions...", end="\r", flush=True)

    print(f"\nGenerated {total_written:,} predictions. Zipping submission...") 
    with zipfile.ZipFile(zip_pred_file, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(raw_pred_txt, arcname="prediction.txt")
    print(f"MIND submission package ready: {zip_pred_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=["bm25", "emb"], default="bm25")
    args = parser.parse_args()
    generate_mind_predictions(retriever_type=args.retriever)

if __name__ == "__main__":
    main()
