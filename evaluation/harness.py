import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import polars as pl
import yaml
from sklearn.metrics.pairwise import cosine_distances

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.evaluation import (
    MetricEvaluator,
    AucScore,
    MrrScore,
    NdcgScore,
    IntralistDiversity,
    Novelty,
    Coverage,
)
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever
from evaluation.slicing import DatasetSlicer

from evaluation.bootstrap import compute_bootstrap_ci, filter_valid_samples

def evaluate_retriever_pipeline(
    dataset: str,
    retriever_type: str,
    max_impressions: int = 10000,
    n_bootstrap: int = 1000,
    use_reranker: bool = False,
    reranker_model: Optional[str] = None,
):
    config_map = {
        "mind": "config/mind.yaml",
        "ebnerd": "config/ebnerd.yaml",
    }
    config_path = config_map[dataset]
    with open(config_path) as f:
        config = yaml.safe_load(f)

    proc_dir = Path(config["paths"]["processed_dir"])
    reranker_str = " + Stage 2 (GBDT Re-Ranker)" if use_reranker else ""
    print(f"\n=======================================================")
    print(f"Running Evaluation Harness: {dataset.upper()} | Retriever: {retriever_type.upper()}{reranker_str}")
    print(f"=======================================================")

    # Initialize retriever / pipeline
    pipeline = None
    if use_reranker:
        from reranker.pipeline import TwoStagePipeline
        pipeline = TwoStagePipeline(config_path, retriever_type=retriever_type, model_path=reranker_model)
    elif retriever_type == "bm25":
        retriever = BM25Retriever(config_path)
    elif retriever_type == "emb":
        retriever = EmbeddingRetriever(config_path)
    elif retriever_type == "hybrid":
        retriever = HybridRetriever(config_path)
    else:
        raise ValueError(f"Unknown retriever: {retriever_type}")

    # Load data
    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")
    if max_impressions is not None and len(val_df) > max_impressions:
        # Fix S8: use seeded random sample instead of .head() to avoid temporal bias
        val_df = val_df.sample(n=max_impressions, seed=42)
    print(f"Loaded {len(val_df)} validation impressions.")

    # Load slicer
    slicer = DatasetSlicer(proc_dir)

    # Fix S6: report how many val users are unseen in the train warmth dict (labeled cold by default)
    all_val_users = val_df["user_id"].to_list()
    unmatched_users = sum(1 for uid in all_val_users if uid not in slicer.user_warmth)
    print(f"[Slicer] {unmatched_users}/{len(all_val_users)} val users not in train warmth dict (labeled cold by default)")

    # Load article catalog for coverage and beyond-accuracy
    articles_df = pl.read_parquet(proc_dir / "articles.parquet")
    catalog_ids = set(articles_df["article_id"].to_list())

    # Build popularity lookup from train click counts
    slices_df = pl.read_parquet(proc_dir / "slices.parquet")
    total_train_users = max(len(pl.read_parquet(proc_dir / "user_warmth.parquet")), 1)
    pop_raw = dict(zip(slices_df["article_id"].to_list(), slices_df["train_click_count"].to_list()))
    popularity_dict = {
        aid: max(float(pop_raw.get(aid, 0)) / total_train_users, 1e-6)
        for aid in catalog_ids
    }

    # Load embeddings for ILD
    faiss_emb_dir = Path(f"data/index/{dataset}_faiss")
    if (faiss_emb_dir / "embeddings.npy").exists():
        faiss_aids = np.load(faiss_emb_dir / "article_ids.npy")
        faiss_embs = np.load(faiss_emb_dir / "embeddings.npy")
        emb_lookup = {int(aid): faiss_embs[idx] for idx, aid in enumerate(faiss_aids)}
    else:
        d = 384 if dataset == "mind" else 768
        emb_lookup = {aid: np.zeros(d, dtype=np.float32) for aid in catalog_ids}

    # Scoring loop
    print("Scoring validation impressions (Mode B in-place candidate scoring)...")
    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []
    recommended_lists: List[List[int]] = []  # top-10 per impression for beyond accuracy

    cold_idx, warm_idx = [], []
    head_idx, tail_idx = [], []

    t0 = time.time()
    for idx, row in enumerate(val_df.iter_rows(named=True)):
        # Fix S1: normalize Polars list element types to Python int at source
        history = [int(aid) for aid in row["article_id_fixed"]] if row["article_id_fixed"] else []
        inview_ids = [int(aid) for aid in row["article_ids_inview"]]
        labels = np.array(row["labels"], dtype=np.int8)

        if len(inview_ids) == 0:
            continue

        if use_reranker and pipeline is not None:
            imp_time = row.get("impression_time")
            session_id = row.get("session_id")
            user_id = row.get("user_id")
            scores_dict = pipeline.score_impression(
                history=history,
                inview_ids=inview_ids,
                impression_time=imp_time,
                user_id=user_id,
                session_id=session_id,
            )
        elif retriever_type == "bm25":
            query = retriever.build_query_from_history(history)
            scores_dict = retriever.score_inview(query, inview_ids)
        elif retriever_type == "hybrid":
            scores_dict = retriever.score_inview(history, inview_ids)
        else:
            user_vec = retriever.build_user_vector(history)
            scores_dict = retriever.score_inview(user_vec, inview_ids)

        # Fix S1: normalize Polars list element types to Python int before dict lookup
        preds = np.array([scores_dict.get(int(aid), 0.0) for aid in inview_ids], dtype=np.float32)

        # Record overall
        y_true_all.append(labels)
        y_pred_all.append(preds)

        # Rank candidates for top-10 beyond accuracy
        ranked_order = np.argsort(-preds)
        top10_ids = [inview_ids[i] for i in ranked_order[:10]]
        recommended_lists.append(top10_ids)

        # Record slices
        user_warmth = slicer.get_user_slice(row["user_id"])
        if user_warmth == "cold":
            cold_idx.append(len(y_true_all) - 1)
        elif user_warmth == "warm":
            warm_idx.append(len(y_true_all) - 1)

        if slicer.has_head_article(inview_ids):
            head_idx.append(len(y_true_all) - 1)
        if slicer.has_tail_article(inview_ids):
            tail_idx.append(len(y_true_all) - 1)

    scoring_time = time.time() - t0
    print(f"Scoring completed in {scoring_time:.2f}s ({len(y_true_all)} impressions).")

    # --- Phase 1 diagnostic counters ---
    if retriever_type == "emb" and not use_reranker and hasattr(retriever, "inview_hits"):
        inview_hit_rate = (
            retriever.inview_hits / retriever.inview_total
            if retriever.inview_total > 0 else float("nan")
        )
        norm_guard_rate = (
            retriever.norm_guard_fallbacks / retriever.total_user_vecs_built
            if retriever.total_user_vecs_built > 0 else float("nan")
        )
        print(f"\n--- Phase 1 Diagnostic Counters ---")
        print(f"  Inview lookup hit rate : {retriever.inview_hits}/{retriever.inview_total} "
              f"({100*inview_hit_rate:.2f}% found in index)")
        print(f"  Norm-guard fallback rate: {retriever.norm_guard_fallbacks}/{retriever.total_user_vecs_built} "
              f"({100*norm_guard_rate:.2f}% of user vectors fell back to global_mean)")

    # 1. Overall Accuracy Metrics
    v_true, v_pred = filter_valid_samples(y_true_all, y_pred_all)
    overall_evaluator = MetricEvaluator(
        labels=v_true,
        predictions=v_pred,
        metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)],
    )
    overall_metrics = overall_evaluator.evaluate().evaluations
    print(f"\n--- Overall Metrics ({len(v_true)} valid impressions) ---")
    for k, v in overall_metrics.items():
        print(f"  {k}: {v:.4f}")

    # 2. Slice Evaluations
    def evaluate_slice(indices: List[int], slice_name: str) -> Dict[str, float]:
        if not indices:
            return {"count": 0, "auc": 0.0, "mrr": 0.0, "ndcg@5": 0.0, "ndcg@10": 0.0}
        sub_true = [y_true_all[i] for i in indices]
        sub_pred = [y_pred_all[i] for i in indices]
        f_true, f_pred = filter_valid_samples(sub_true, sub_pred)
        if len(f_true) < 5:
            return {"count": len(indices), "auc": 0.0, "mrr": 0.0, "ndcg@5": 0.0, "ndcg@10": 0.0}
        ev = MetricEvaluator(
            labels=f_true,
            predictions=f_pred,
            metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)],
        )
        res = ev.evaluate().evaluations
        res["valid_count"] = len(f_true)
        res["total_count"] = len(indices)
        return res

    print("\n--- Evaluating Slices ---")
    cold_results = evaluate_slice(cold_idx, "Cold Users")
    warm_results = evaluate_slice(warm_idx, "Warm Users")
    head_results = evaluate_slice(head_idx, "Head Articles")
    tail_results = evaluate_slice(tail_idx, "Tail Articles")

    print(f"  Cold Users (n={cold_results.get('valid_count', 0)}): AUC={cold_results.get('auc', 0):.4f}")
    print(f"  Warm Users (n={warm_results.get('valid_count', 0)}): AUC={warm_results.get('auc', 0):.4f}")
    print(f"  Head Articles (n={head_results.get('valid_count', 0)}): AUC={head_results.get('auc', 0):.4f}")
    print(f"  Tail Articles (n={tail_results.get('valid_count', 0)}): AUC={tail_results.get('auc', 0):.4f}")

    # 3. Beyond-Accuracy Metrics
    print("\n--- Computing Beyond-Accuracy Metrics ---")
    lookup_dict = {
        aid: {
            "vector": emb_lookup.get(aid, np.zeros(384 if dataset == "mind" else 768, dtype=np.float32)),
            "popularity": popularity_dict.get(aid, 1e-6)
        }
        for aid in catalog_ids
    }

    ild_scores = IntralistDiversity()(
        recommended_lists,
        lookup_dict,
        "vector",
        cosine_distances,
    )
    ild_val = float(np.nanmean(ild_scores))

    nov_scores = Novelty()(
        recommended_lists,
        lookup_dict,
        "popularity",
    )
    nov_val = float(np.nanmean(nov_scores))

    from ebrec.evaluation.metrics._beyond_accuracy import coverage_count, coverage_fraction
    flat_recs = np.array([aid for r in recommended_lists for aid in r])
    cov_count = int(coverage_count(flat_recs))
    cov_frac = float(coverage_fraction(flat_recs, np.array(list(catalog_ids))))

    beyond_acc = {
        "intralist_diversity": ild_val,
        "novelty": nov_val,
        "coverage_count": cov_count,
        "coverage_fraction": cov_frac,
    }
    print(f"  ILD (cosine): {ild_val:.4f}")
    print(f"  Novelty: {nov_val:.4f}")
    print(f"  Coverage: {cov_count} / {len(catalog_ids)} ({cov_frac*100:.2f}%)")

    # 4. Bootstrap Confidence Intervals
    print("\n--- Computing Bootstrap 95% Confidence Intervals ---")
    bootstrap_results = compute_bootstrap_ci(
        labels=y_true_all,
        predictions=y_pred_all,
        n_resamples=n_bootstrap,
        ci=0.95,
    )
    for m, vals in bootstrap_results.items():
        print(f"  {m}: {vals['mean']:.4f} [95% CI: {vals['ci_lower']:.4f} - {vals['ci_upper']:.4f}]")

    # Save Output
    report = {
        "dataset": dataset,
        "retriever": retriever_type,
        "use_reranker": use_reranker,
        "impressions_evaluated": len(y_true_all),
        "valid_impressions": len(v_true),
        "metrics": overall_metrics,
        "beyond_accuracy": beyond_acc,
        "cold_slice": cold_results,
        "warm_slice": warm_results,
        "head_slice": head_results,
        "tail_slice": tail_results,
        "bootstrap_ci": bootstrap_results,
        "scoring_time_sec": scoring_time,
    }

    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{dataset}_{retriever_type}_reranked_eval.json" if use_reranker else f"{dataset}_{retriever_type}_eval.json"
    out_path = out_dir / suffix
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full evaluation report to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    parser.add_argument("--retriever", choices=["bm25", "emb", "hybrid"], required=True)
    parser.add_argument("--reranker", action="store_true", help="Use two-stage re-ranker pipeline")
    parser.add_argument("--reranker_model", type=str, default=None, help="Path to trained LightGBM model")
    parser.add_argument("--max_impressions", type=int, default=10000)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    args = parser.parse_args()

    evaluate_retriever_pipeline(
        dataset=args.dataset,
        retriever_type=args.retriever,
        max_impressions=args.max_impressions,
        n_bootstrap=args.n_bootstrap,
        use_reranker=args.reranker,
        reranker_model=args.reranker_model,
    )

if __name__ == "__main__":
    main()
