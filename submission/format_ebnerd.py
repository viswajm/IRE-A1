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
from ebrec.utils._behaviors import ebnerd_from_path
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever

def generate_ebnerd_predictions(retriever_type: str = "bm25", batch_size: int = 10000):
    testset_dir = Path("data/raw/ebnerd/testset")
    behaviors_file = testset_dir / "behaviors.parquet"

    if not testset_dir.exists() or not behaviors_file.exists():
        print("[WARNING] EB-NeRD testset directory not found at data/raw/ebnerd/testset.")
        print("To generate leaderboard predictions, download ebnerd_testset.zip into data/raw/ebnerd/testset.")
        return

    out_dir = Path("outputs/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pred_txt = out_dir / f"prediction_ebnerd_{retriever_type}.txt"
    zip_pred_file = out_dir / f"prediction_ebnerd_{retriever_type}.zip"

    print(f"\n=== Generating EB-NeRD Codabench Predictions ({retriever_type.upper()}) ===")
    if retriever_type == "bm25":
        retriever = BM25Retriever("config/ebnerd.yaml")
    else:
        retriever = EmbeddingRetriever("config/ebnerd.yaml")

    # Load test behaviors joined with history via official loader
    print("Loading test behaviors joined with history.parquet...")
    test_df = ebnerd_from_path(
        path=testset_dir,
        history_size=30,
    )
    print(f"Loaded {len(test_df)} test impressions. Streaming predictions...")

    total_written = 0
    with open(raw_pred_txt, "w") as f:
        for batch_df in test_df.iter_slices(n_rows=batch_size):
            imp_ids = batch_df["impression_id"].to_list()
            histories = batch_df["article_id_fixed"].to_list()
            inviews = batch_df["article_ids_inview"].to_list()

            for imp_id, hist_ids, inview_ids in zip(imp_ids, histories, inviews):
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
    print(f"EB-NeRD submission package ready: {zip_pred_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=["bm25", "emb"], default="bm25")
    args = parser.parse_args()
    generate_ebnerd_predictions(retriever_type=args.retriever)

if __name__ == "__main__":
    main()
