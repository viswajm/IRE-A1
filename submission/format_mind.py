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
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever

def parse_mind_nid(nid: str) -> int:
    if nid.startswith("N"):
        return int(nid[1:])
    return int(nid)

def generate_mind_predictions(
    retriever_type: str = "bm25",
    batch_size: int = 10000,
    out_dir_str: str = "outputs/predictions",
    use_reranker: bool = False,
    reranker_model: Optional[str] = None,
):
    parquet_path = Path("data/raw/mind/large_test/behaviors.parquet")
    tsv_path = Path("data/raw/mind/large_test/behaviors.tsv")

    if not parquet_path.exists() and not tsv_path.exists():
        print("[WARNING] MIND large test behaviors file not found.")
        print("Please download and unzip MINDlarge_test.zip to generate leaderboard predictions.")
        return

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pred_txt = out_dir / "predictions.txt"
    raw_pred_txt = out_dir / "prediction.txt"
    suffix = f"_{retriever_type}_reranked" if use_reranker else f"_{retriever_type}"
    zip_pred_file = out_dir / f"predictions_mind{suffix}.zip"

    print(f"\n=== Generating MIND Codabench Predictions ({retriever_type.upper()}{' + RERANKER' if use_reranker else ''}) ===")
    
    pipeline = None
    if use_reranker:
        from reranker.pipeline import TwoStagePipeline
        pipeline = TwoStagePipeline("config/mind.yaml", retriever_type=retriever_type, model_path=reranker_model)
    elif retriever_type == "bm25":
        retriever = BM25Retriever("config/mind.yaml")
    else:
        retriever = EmbeddingRetriever("config/mind.yaml")

    # If parquet exists, scan with lazy batches; otherwise read TSV batched
    if parquet_path.exists():
        df = pl.read_parquet(parquet_path)
        batch_iter = df.iter_slices(n_rows=batch_size)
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
            user_ids = batch_df["user_id"].to_list()
            histories = batch_df["history"].fill_null("").to_list()
            imprssns = batch_df["impressions"].fill_null("").to_list()

            parsed_histories = [
                [parse_mind_nid(x) for x in hist_str.strip().split()] if hist_str.strip() else []
                for hist_str in histories
            ]
            parsed_inviews = [
                [parse_mind_nid(x.split("-")[0]) for x in imp_str.strip().split()] if imp_str.strip() else []
                for imp_str in imprssns
            ]

            if use_reranker and pipeline is not None:
                for imp_id, u_id, hist_ids, inview_ids in zip(imp_ids, user_ids, parsed_histories, parsed_inviews):
                    if not inview_ids:
                        f.write(f"{imp_id} []\n")
                        total_written += 1
                        continue

                    scores_dict = pipeline.score_impression(
                        history=hist_ids,
                        inview_ids=inview_ids,
                        impression_time=None,
                        user_id=u_id,
                        session_id=None,
                        session_click_count=0,
                    )
                    scores_arr = [scores_dict.get(aid, 0.0) for aid in inview_ids]
                    ranks = rank_predictions_by_score(scores_arr)
                    ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                    f.write(f"{imp_id} {ranks_str}\n")
                    total_written += 1
                rank_strings = pipeline.rank_impressions_batch(
                    histories=parsed_histories,
                    inviews=parsed_inviews,
                    user_ids=user_ids,
                    chunk_size=batch_size,
                )
                lines = [f"{imp_id} {r}\n" for imp_id, r in zip(imp_ids, rank_strings)]
                f.writelines(lines)
                total_written += len(lines)
            elif retriever_type == "emb":
                rank_strings = retriever.rank_inviews_batch(parsed_histories, parsed_inviews, max_hist_len=30)
                lines = [f"{imp_id} {r}\n" for imp_id, r in zip(imp_ids, rank_strings)]
                f.writelines(lines)
                total_written += len(lines)
            else:
                for imp_id, hist_ids, inview_ids in zip(imp_ids, parsed_histories, parsed_inviews):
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

            if total_written % 100000 == 0:
                print(f"Generated {total_written:,} predictions...", end="\r", flush=True)

    print(f"\nGenerated {total_written:,} predictions. Writing zip archive...")
    with zipfile.ZipFile(zip_pred_file, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(raw_pred_txt, arcname="prediction.txt")

    with zipfile.ZipFile(zip_pred_file, "r") as zf:
        names = zf.namelist()
        assert names == ["prediction.txt"], f"Invalid zip contents: {names}"
        assert not any("__MACOSX" in n for n in names), f"Disallowed __MACOSX file found in archive: {names}"

    print(f"✓ MIND submission package ready: {zip_pred_file}")
    print(f"  Archive contains: {names}")
    print(f"  Total lines written: {total_written:,}")

def main():
    parser = argparse.ArgumentParser(description="Generate Codabench submission zip for MIND")
    parser.add_argument("--retriever", choices=["bm25", "emb", "hybrid"], default="bm25")
    parser.add_argument("--reranker", action="store_true", help="Use TwoStagePipeline with LightGBM reranker")
    parser.add_argument("--reranker_model", type=str, default=None, help="Path to trained reranker model")
    parser.add_argument("--batch_size", type=int, default=20000)
    parser.add_argument("--out_dir", type=str, default="outputs/predictions")
    args = parser.parse_args()
    generate_mind_predictions(
        retriever_type=args.retriever,
        batch_size=args.batch_size,
        out_dir_str=args.out_dir,
        use_reranker=args.reranker,
        reranker_model=args.reranker_model,
    )

if __name__ == "__main__":
    main()
