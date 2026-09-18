import argparse
import sys
import yaml
from pathlib import Path
import numpy as np

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from features.build import build_feature_matrix, get_feature_names
from reranker.train import train_reranker_pipeline
from evaluation.bootstrap import compute_paired_bootstrap_ci

def group_predictions(labels: np.ndarray, scores: np.ndarray, group_sizes: np.ndarray):
    grouped_labels = []
    grouped_scores = []
    offset = 0
    for g_len in group_sizes:
        if g_len > 0:
            grouped_labels.append(labels[offset : offset + g_len])
            grouped_scores.append(scores[offset : offset + g_len])
        offset += g_len
    return grouped_labels, grouped_scores

def run_ablation(dataset: str, config_path: str):
    print(f"\n{'='*80}\nStarting Ablation Study for {dataset.upper()}\n{'='*80}")
    
    # 1. Attention vs Mean-Pool
    print("\n--- 1. Training Model A: WITH Attention ---")
    model_A, _, _ = train_reranker_pipeline(
        dataset=dataset, config_path=config_path, use_attention=True, save_model=False
    )
    
    print("\n--- 2. Training Model B: WITHOUT Attention (Mean-Pool Only) ---")
    model_B, _, _ = train_reranker_pipeline(
        dataset=dataset, config_path=config_path, use_attention=False, save_model=False
    )
    
    # Evaluate
    print("\n--- 3. Evaluating and computing paired bootstrap CI ---")
    X_val_A, y_val_A, groups_val_A = build_feature_matrix(
        config_path=config_path, split="val", use_attention=True
    )
    scores_A = model_A.predict(X_val_A)
    
    X_val_B, y_val_B, groups_val_B = build_feature_matrix(
        config_path=config_path, split="val", use_attention=False
    )
    scores_B = model_B.predict(X_val_B)
    
    assert np.array_equal(y_val_A, y_val_B)
    assert np.array_equal(groups_val_A, groups_val_B)
    
    labels_grouped, scores_A_grouped = group_predictions(y_val_A, scores_A, groups_val_A)
    _, scores_B_grouped = group_predictions(y_val_B, scores_B, groups_val_B)
    
    ci_res = compute_paired_bootstrap_ci(
        labels=labels_grouped,
        predictions_a=scores_A_grouped,
        predictions_b=scores_B_grouped,
        n_resamples=1000,
        ci=0.95
    )
    
    print("\nAttention vs Mean-Pool Improvement (Model A - Model B):")
    for metric, stats in ci_res.items():
        sig = "Yes" if stats["significant_improvement"] else "No"
        print(f"  {metric.upper()}: Mean Delta = {stats['mean']:.4f} | "
              f"95% CI [{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}] | "
              f"Significant: {sig}")
              
    # 4. Anti-Gaming (No Popularity / Freshness)
    print("\n--- 4. Training Model C: Anti-Gaming (No Popularity/Freshness) ---")
    feat_names_A = get_feature_names(use_attention=True)
    mask = [i for i, f in enumerate(feat_names_A) if f not in ("popularity", "freshness_hours")]
    feat_names_C = [feat_names_A[i] for i in mask]
    
    X_train_A, y_train_A, groups_train_A = build_feature_matrix(
        config_path=config_path, split="train", use_attention=True
    )
    X_train_C = X_train_A[:, mask]
    X_val_C = X_val_A[:, mask]
    
    from reranker.model import ReRanker
    with open(config_path) as f:
        config = yaml.safe_load(f)
    reranker_cfg = config.get("reranker", {})
    lgbm_params = {
        "n_estimators": int(reranker_cfg.get("lgbm_n_estimators", 300)),
        "learning_rate": float(reranker_cfg.get("lgbm_learning_rate", 0.05)),
        "num_leaves": int(reranker_cfg.get("lgbm_num_leaves", 63)),
    }
    
    model_C = ReRanker(**lgbm_params)
    model_C.train(
        X_train=X_train_C, y_train=y_train_A, groups_train=groups_train_A,
        X_val=X_val_C, y_val=y_val_A, groups_val=groups_val_A,
        feature_names=feat_names_C
    )
    
    scores_C = model_C.predict(X_val_C)
    _, scores_C_grouped = group_predictions(y_val_A, scores_C, groups_val_A)
    
    from ebrec.evaluation import MetricEvaluator, AucScore, NdcgScore, MrrScore
    from evaluation.bootstrap import filter_valid_samples
    
    v_true, v_pred = filter_valid_samples(labels_grouped, scores_C_grouped)
    evaluator = MetricEvaluator(
        labels=v_true, predictions=v_pred, 
        metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)]
    )
    metrics_C = evaluator.evaluate().evaluations
    print("\nAnti-Gaming Model (No Popularity/Freshness) Metrics:")
    for metric, val in metrics_C.items():
        print(f"  {metric.upper()}: {val:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["mind", "ebnerd"])
    args = parser.parse_args()
    config_path = f"config/{args.dataset}.yaml"
    run_ablation(args.dataset, config_path)
