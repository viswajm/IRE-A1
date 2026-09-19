"""Training script for IRE-A2 GBDT Re-Ranker.

Trains LightGBM LambdaRank on behavioral feature matrices and prints
a detailed Before vs. After metric comparison (AUC, MRR, nDCG@5, nDCG@10).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import polars as pl
import yaml

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from features.build import build_feature_matrix, get_feature_names
from reranker.model import ReRanker
from ebrec.evaluation import (
    MetricEvaluator,
    AucScore,
    MrrScore,
    NdcgScore,
)
from evaluation.bootstrap import filter_valid_samples


def evaluate_ranking_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    group_sizes: np.ndarray,
) -> Dict[str, float]:
    """Compute standard news ranking metrics (AUC, MRR, nDCG@5, nDCG@10) on grouped predictions."""
    y_true_grouped: List[np.ndarray] = []
    y_pred_grouped: List[np.ndarray] = []

    offset = 0
    for g_len in group_sizes:
        if g_len <= 0:
            continue
        g_labels = labels[offset : offset + g_len]
        g_scores = scores[offset : offset + g_len]
        y_true_grouped.append(g_labels)
        y_pred_grouped.append(g_scores)
        offset += g_len

    v_true, v_pred = filter_valid_samples(y_true_grouped, y_pred_grouped)
    if not v_true:
        return {"auc": 0.0, "mrr": 0.0, "ndcg@5": 0.0, "ndcg@10": 0.0}

    evaluator = MetricEvaluator(
        labels=v_true,
        predictions=v_pred,
        metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)],
    )
    return evaluator.evaluate().evaluations


def print_before_after_report(
    metrics_before: Dict[str, float],
    metrics_after: Dict[str, float],
    retriever_name: str = "Stage 1",
):
    """Print clean terminal comparison table."""
    print("\n" + "=" * 80)
    print(f"  TWO-STAGE RE-RANKING METRIC COMPARISON (Validation Split)")
    print("=" * 80)
    print(f"  {'Metric':<15} | {f'Before ({retriever_name})':<22} | {'After (Stage 1+2 GBDT)':<22} | {'Delta':<12}")
    print("-" * 80)

    metric_keys = ["auc", "mrr", "ndcg@5", "ndcg@10"]
    for m in metric_keys:
        b_val = metrics_before.get(m, 0.0)
        a_val = metrics_after.get(m, 0.0)
        delta = a_val - b_val
        pct = (delta / b_val * 100.0) if b_val > 0 else 0.0
        sign = "+" if delta >= 0 else ""
        print(f"  {m.upper():<15} | {b_val:<22.4f} | {a_val:<22.4f} | {f'{sign}{delta:.4f} ({sign}{pct:.1f}%)':<12}")
    print("=" * 80 + "\n")


def train_reranker_pipeline(
    dataset: str,
    config_path: Optional[str] = None,
    retriever_type: str = "emb",
    use_attention: bool = False,
    max_impressions: Optional[int] = None,
    save_model: bool = True,
) -> Tuple[ReRanker, Dict[str, float], Dict[str, float]]:
    """End-to-end training and evaluation pipeline for GBDT Re-Ranker."""
    config_path = config_path or f"config/{dataset}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    reranker_cfg = config.get("reranker", {})
    feature_names = get_feature_names(use_attention=use_attention)

    print(f"\n================================================================================")
    print(f"Training GBDT Re-Ranker: {dataset.upper()} | Stage 1: {retriever_type.upper()} | Attention: {use_attention}")
    print(f"Features: {feature_names}")
    print(f"================================================================================")

    # 1. Build Training Feature Matrix
    print("\n[1/4] Building feature matrix for TRAIN split...")
    t0 = time.time()
    X_train, y_train, groups_train = build_feature_matrix(
        config_path=config_path,
        split="train",
        use_attention=use_attention,
        retriever_type=retriever_type,
        max_impressions=max_impressions,
    )
    print(f"Train set: {len(groups_train)} impressions, {len(y_train)} candidates ({time.time() - t0:.1f}s)")

    # 2. Build Validation Feature Matrix
    print("\n[2/4] Building feature matrix for VAL split...")
    t0 = time.time()
    X_val, y_val, groups_val = build_feature_matrix(
        config_path=config_path,
        split="val",
        use_attention=use_attention,
        retriever_type=retriever_type,
        max_impressions=max_impressions,
    )
    print(f"Val set: {len(groups_val)} impressions, {len(y_val)} candidates ({time.time() - t0:.1f}s)")

    # 3. Train LightGBM Model
    print("\n[3/4] Training LightGBM LambdaRank...")
    lgbm_params = {
        "n_estimators": int(reranker_cfg.get("lgbm_n_estimators", 300)),
        "learning_rate": float(reranker_cfg.get("lgbm_learning_rate", 0.05)),
        "num_leaves": int(reranker_cfg.get("lgbm_num_leaves", 63)),
    }
    # Enable GPU training if configured
    lgbm_device = reranker_cfg.get("lgbm_device", "cpu")
    if lgbm_device == "gpu":
        lgbm_params["device"] = "gpu"
        lgbm_params["gpu_use_dp"] = False  # use single precision for speed

    reranker = ReRanker(**lgbm_params)
    t0 = time.time()
    reranker.train(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        X_val=X_val,
        y_val=y_val,
        groups_val=groups_val,
        feature_names=feature_names,
    )
    try:
        reranker.train(
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            X_val=X_val,
            y_val=y_val,
            groups_val=groups_val,
            feature_names=feature_names,
        )
    except Exception as e:
        if "GPU" in str(e) or "OpenCL" in str(e):
            print(f"[Warning] LightGBM GPU learner not compiled in this build ({e}). Falling back to CPU...")
            lgbm_params.pop("device", None)
            lgbm_params.pop("gpu_use_dp", None)
            reranker = ReRanker(**lgbm_params)
            reranker.train(
                X_train=X_train,
                y_train=y_train,
                groups_train=groups_train,
                X_val=X_val,
                y_val=y_val,
                groups_val=groups_val,
                feature_names=feature_names,
            )
        else:
            raise e
    print(f"Training complete in {time.time() - t0:.2f}s")

    # Feature Importances
    importances = reranker.feature_importance(importance_type="gain")
    print("\nFeature Importances (Gain):")
    for feat, imp in importances.items():
        print(f"  - {feat:<25}: {imp:.4f} ({imp*100:.1f}%)")

    # 4. Before vs. After Evaluation
    print("\n[4/4] Computing Before vs. After Re-Ranking Metrics on Validation Set...")
    # Before: Stage 1 scores (feature column 0)
    scores_before = X_val[:, 0]
    metrics_before = evaluate_ranking_scores(y_val, scores_before, groups_val)

    # After: Stage 2 re-ranked scores
    scores_after = reranker.predict(X_val)
    metrics_after = evaluate_ranking_scores(y_val, scores_after, groups_val)

    print_before_after_report(metrics_before, metrics_after, retriever_name=retriever_type.upper())

    # Save Model Checkpoint
    if save_model:
        model_dir = Path(reranker_cfg.get("model_dir", "data/models"))
        prefix = f"{dataset}_att_reranker.lgb" if use_attention else f"{dataset}_reranker.lgb"
        save_path = model_dir / prefix
        reranker.save(save_path)

    return reranker, metrics_before, metrics_after


def main():
    parser = argparse.ArgumentParser(description="Train GBDT Re-Ranker for IRE-A2.")
    parser.add_argument("--dataset", type=str, required=True, choices=["mind", "ebnerd"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--retriever", type=str, default="emb", choices=["emb", "bm25", "hybrid"])
    parser.add_argument("--use_attention", action="store_true")
    parser.add_argument("--max_impressions", type=int, default=None)
    parser.add_argument("--no_save", action="store_true")
    args = parser.parse_args()

    train_reranker_pipeline(
        dataset=args.dataset,
        config_path=args.config,
        retriever_type=args.retriever,
        use_attention=args.use_attention,
        max_impressions=args.max_impressions,
        save_model=not args.no_save,
    )


if __name__ == "__main__":
    main()
