import argparse
import os
import sys
import zipfile
from pathlib import Path
from typing import List, Optional

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import polars as pl
from tqdm import tqdm

from ebrec.utils._python import rank_predictions_by_score
from ebrec.utils._behaviors import ebnerd_from_path
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever

def find_ebnerd_testset_dir(custom_path: Optional[str] = None) -> Optional[Path]:
    if custom_path and Path(custom_path).exists():
        return Path(custom_path)
    
    candidates = [
        Path("data/raw/ebnerd/testset"),
        Path("data/raw/ebnerd/ebnerd_testset/test"),
        Path("data/raw/ebnerd/test"),
        Path("data/raw/ebnerd/ebnerd_testset"),
    ]
    for c in candidates:
        if (c / "behaviors.parquet").exists():
            return c
    return None

def generate_ebnerd_predictions(
    retriever_type: str = "bm25",
    batch_size: int = 10000,
    testset_dir_str: Optional[str] = None,
    out_dir_str: str = "outputs/predictions",
    use_reranker: bool = False,
    reranker_model: Optional[str] = None,
):
    testset_dir = find_ebnerd_testset_dir(testset_dir_str)
    if testset_dir is None:
        print("[WARNING] EB-NeRD testset directory not found.")
        print("Expected 'behaviors.parquet' under data/raw/ebnerd/testset or data/raw/ebnerd/ebnerd_testset/test.")
        print("To generate leaderboard predictions, download ebnerd_testset.zip from https://recsys.eb.dk/.")
        return

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pred_txt = out_dir / "predictions.txt"
    suffix = f"_{retriever_type}_reranked" if use_reranker else f"_{retriever_type}"
    zip_pred_file = out_dir / f"predictions_ebnerd{suffix}.zip"

    print(f"\n=== Generating EB-NeRD Codabench Predictions ({retriever_type.upper()}{' + RERANKER' if use_reranker else ''}) ===")
    print(f"Testset directory: {testset_dir}")
    
    pipeline = None
    if use_reranker:
        from reranker.pipeline import TwoStagePipeline
        pipeline = TwoStagePipeline("config/ebnerd.yaml", retriever_type=retriever_type, model_path=reranker_model)
    elif retriever_type == "bm25":
        retriever = BM25Retriever("config/ebnerd.yaml")
    else:
        retriever = EmbeddingRetriever("config/ebnerd.yaml")

    # Load test behaviors joined with history via official loader
    print("Loading test behaviors joined with history.parquet...")
    test_df = ebnerd_from_path(
        path=testset_dir,
        history_size=30,
    )
    total_impressions = len(test_df)
    print(f"Loaded {total_impressions:,} test impressions. Streaming predictions...")

    total_written = 0
    with open(raw_pred_txt, "w") as f:
        for batch_df in test_df.iter_slices(n_rows=batch_size):
            imp_ids = batch_df["impression_id"].to_list()
            user_ids = batch_df["user_id"].to_list()
            imp_times = batch_df["impression_time"].to_list()
            session_ids = batch_df["session_id"].to_list() if "session_id" in batch_df.columns else [None]*len(imp_ids)
            histories = batch_df["article_id_fixed"].to_list()
            inviews = batch_df["article_ids_inview"].to_list()

            if use_reranker and pipeline is not None:
                for imp_id, u_id, i_time, s_id, hist_ids, inview_ids in zip(imp_ids, user_ids, imp_times, session_ids, histories, inviews):
                    if not inview_ids:
                        f.write(f"{imp_id} []\n")
                        total_written += 1
                        continue

                    scores_dict = pipeline.score_impression(
                        history=hist_ids,
                        inview_ids=inview_ids,
                        impression_time=i_time,
                        user_id=u_id,
                        session_id=s_id,
                        session_click_count=0,
                    )
                    scores_arr = [scores_dict.get(aid, 0.0) for aid in inview_ids]
                    ranks = rank_predictions_by_score(scores_arr)
                    ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                    f.write(f"{imp_id} {ranks_str}\n")
                    total_written += 1
                rank_strings = pipeline.rank_impressions_batch(
                    histories=histories,
                    inviews=inviews,
                    impression_times=imp_times,
                    user_ids=user_ids,
                    session_ids=session_ids,
                    chunk_size=batch_size,
                )
                lines = [f"{imp_id} {r}\n" for imp_id, r in zip(imp_ids, rank_strings)]
                f.writelines(lines)
                total_written += len(lines)
            elif retriever_type == "emb":
                rank_strings = retriever.rank_inviews_batch(histories, inviews, max_hist_len=30)
                lines = [f"{imp_id} {r}\n" for imp_id, r in zip(imp_ids, rank_strings)]
                f.writelines(lines)
                total_written += len(lines)
            else:
                for imp_id, hist_ids, inview_ids in zip(imp_ids, histories, inviews):
                    if not inview_ids:
                        f.write(f"{imp_id} []\n")
                        total_written += 1
                        continue

                    query = retriever.build_query_from_history(hist_ids)
                    scores_dict = retriever.score_inview(query, inview_ids)
                    scores_arr = [scores_dict.get(aid, 0.0) for aid in inview_ids]
                    ranks = rank_predictions_by_score(scores_arr)
                    ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                    f.write(f"{imp_id} {ranks_str}\n")
                    total_written += 1

            if total_written % 100000 == 0 or total_written >= total_impressions:
                print(f"Generated {total_written:,} / {total_impressions:,} predictions...", end="\r", flush=True)

    print(f"\nGenerated {total_written:,} predictions. Writing zip archive...")
    # Codabench submission requirement: A zip file containing only a single root 'predictions.txt'
    with zipfile.ZipFile(zip_pred_file, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(raw_pred_txt, arcname="predictions.txt")

    # Validate archive strictly
    with zipfile.ZipFile(zip_pred_file, "r") as zf:
        names = zf.namelist()
        assert names == ["predictions.txt"], f"Invalid zip contents: {names}, expected exactly ['predictions.txt']"
        assert not any("__MACOSX" in n for n in names), f"Disallowed __MACOSX file found in archive: {names}"
    
    print(f"✓ Submission package validated: {zip_pred_file}")
    print(f"  Archive contains: {names}")
    print(f"  Total lines written: {total_written:,} (matches {total_impressions:,} impressions)")

def main():
    parser = argparse.ArgumentParser(description="Generate Codabench submission zip for EB-NeRD")
    parser.add_argument("--retriever", choices=["bm25", "emb", "hybrid"], default="bm25")
    parser.add_argument("--reranker", action="store_true", help="Use TwoStagePipeline with LightGBM reranker")
    parser.add_argument("--reranker_model", type=str, default=None, help="Path to trained reranker model")
    parser.add_argument("--batch_size", type=int, default=20000)
    parser.add_argument("--testset_dir", type=str, default=None, help="Path to ebnerd_testset directory")
    parser.add_argument("--out_dir", type=str, default="outputs/predictions")
    args = parser.parse_args()
    generate_ebnerd_predictions(
        retriever_type=args.retriever,
        batch_size=args.batch_size,
        testset_dir_str=args.testset_dir,
        out_dir_str=args.out_dir,
        use_reranker=args.reranker,
        reranker_model=args.reranker_model,
    )

if __name__ == "__main__":
    main()
