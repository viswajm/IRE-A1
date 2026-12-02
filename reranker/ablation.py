import argparse
import json
import sys
import yaml
from pathlib import Path
from typing import Dict, List, Any
import numpy as np

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.evaluation import MetricEvaluator, AucScore, NdcgScore, MrrScore
from evaluation.bootstrap import compute_paired_bootstrap_ci, filter_valid_samples
from features.build import build_feature_matrix, get_feature_names
from reranker.model import ReRanker
from reranker.train import train_reranker_pipeline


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


def evaluate_grouped(grouped_labels: List[np.ndarray], grouped_scores: List[np.ndarray]) -> Dict[str, float]:
    v_true, v_pred = filter_valid_samples(grouped_labels, grouped_scores)
    evaluator = MetricEvaluator(
        labels=v_true,
        predictions=v_pred,
        metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)],
    )
    res = evaluator.evaluate().evaluations
    return {k.lower(): float(v) for k, v in res.items()}


def run_ablation(dataset: str, config_path: str, skip_attention: bool = False):
    print(f"\n{'='*80}\nStarting Ablation Study for {dataset.upper()}\n{'='*80}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    proc_dir = Path(config["paths"]["processed_dir"])
    reranker_cfg = config.get("reranker", {})
    lgbm_params = {
        "n_estimators": int(reranker_cfg.get("lgbm_n_estimators", 300)),
        "learning_rate": float(reranker_cfg.get("lgbm_learning_rate", 0.05)),
        "num_leaves": int(reranker_cfg.get("lgbm_num_leaves", 63)),
        "device": str(reranker_cfg.get("lgbm_device", "cpu")),
    }

    out_results: Dict[str, Any] = {
        "dataset": dataset,
        "models": {},
        "paired_bootstrap_ci": {},
    }

    # Check if attention feature scores are available
    has_attention_files = (
        (proc_dir / "train_nrms_scores.npy").exists()
        and (proc_dir / "val_nrms_scores.npy").exists()
    )

    if has_attention_files and not skip_attention:
        print("\n--- 1. Attention vs Mean-Pool Ablation ---")
        print("Training Model A: WITH Attention...")
        model_A, _, _ = train_reranker_pipeline(
            dataset=dataset, config_path=config_path, use_attention=True, save_model=False
        )

        print("Training Model B: WITHOUT Attention (Mean-Pool Only)...")
        model_B, _, _ = train_reranker_pipeline(
            dataset=dataset, config_path=config_path, use_attention=False, save_model=False
        )

        X_val_A, y_val_A, groups_val_A = build_feature_matrix(
            config_path=config_path, split="val", use_attention=True
        )
        scores_A = model_A.predict(X_val_A)

        X_val_B, y_val_B, groups_val_B = build_feature_matrix(
            config_path=config_path, split="val", use_attention=False
        )
        scores_B = model_B.predict(X_val_B)

        labels_grouped, scores_A_grouped = group_predictions(y_val_A, scores_A, groups_val_A)
        _, scores_B_grouped = group_predictions(y_val_B, scores_B, groups_val_B)

        metrics_A = evaluate_grouped(labels_grouped, scores_A_grouped)
        metrics_B = evaluate_grouped(labels_grouped, scores_B_grouped)
        out_results["models"]["with_attention"] = metrics_A
        out_results["models"]["mean_pool_only"] = metrics_B

        ci_att = compute_paired_bootstrap_ci(
            labels=labels_grouped,
            predictions_a=scores_A_grouped,
            predictions_b=scores_B_grouped,
            n_resamples=1000,
            ci=0.95,
        )
        out_results["paired_bootstrap_ci"]["attention_vs_mean_pool"] = ci_att

        print("\nAttention vs Mean-Pool Improvement (Model A - Model B):")
        for metric, stats in ci_att.items():
            sig = "Yes" if stats["significant_improvement"] else "No"
            print(
                f"  {metric.upper()}: Mean Delta = {stats['mean']:+.4f} | "
                f"95% CI [{stats['ci_lower']:+.4f}, {stats['ci_upper']:+.4f}] | "
                f"Significant: {sig}"
            )
    else:
        print(
            "\n[Notice] Precomputed NRMS attention scores not present on disk. "
            "Running feature ablation suite (Category-Personalization & Anti-Gaming)."
        )

    # 2. Build Base Feature Matrices (7 features)
    print("\n[Feature Ablation] Building feature matrices (7 standard features)...")
    feat_names = get_feature_names(use_attention=False)
    X_train, y_train, groups_train = build_feature_matrix(
        config_path=config_path, split="train", use_attention=False
    )
    X_val, y_val, groups_val = build_feature_matrix(
        config_path=config_path, split="val", use_attention=False
    )

    labels_grouped, _ = group_predictions(y_val, y_val.astype(np.float32), groups_val)

    # 2a. Train Model Full (All 7 features)
    print("\n--- Training Full GBDT Re-Ranker (7 Features) ---")
    model_full = ReRanker(**lgbm_params)
    model_full.train(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        X_val=X_val,
        y_val=y_val,
        groups_val=groups_val,
        feature_names=feat_names,
    )
    scores_full = model_full.predict(X_val)
    _, scores_full_grouped = group_predictions(y_val, scores_full, groups_val)
    metrics_full = evaluate_grouped(labels_grouped, scores_full_grouped)
    out_results["models"]["full_model"] = metrics_full

    # 2b. Ablation 1: Without Category Match (Isolating Principled Category Feature, F10)
    print("\n--- Training Ablation Model 1: Without Category Match (F10) ---")
    mask_no_cat = [i for i, f in enumerate(feat_names) if f != "category_match"]
    feat_names_no_cat = [feat_names[i] for i in mask_no_cat]
    X_train_no_cat = X_train[:, mask_no_cat]
    X_val_no_cat = X_val[:, mask_no_cat]

    model_no_cat = ReRanker(**lgbm_params)
    model_no_cat.train(
        X_train=X_train_no_cat,
        y_train=y_train,
        groups_train=groups_train,
        X_val=X_val_no_cat,
        y_val=y_val,
        groups_val=groups_val,
        feature_names=feat_names_no_cat,
    )
    scores_no_cat = model_no_cat.predict(X_val_no_cat)
    _, scores_no_cat_grouped = group_predictions(y_val, scores_no_cat, groups_val)
    metrics_no_cat = evaluate_grouped(labels_grouped, scores_no_cat_grouped)
    out_results["models"]["no_category_match"] = metrics_no_cat

    # Paired Bootstrap CI: Full Model vs No-Category Model (Full - NoCategory)
    ci_cat = compute_paired_bootstrap_ci(
        labels=labels_grouped,
        predictions_a=scores_full_grouped,
        predictions_b=scores_no_cat_grouped,
        n_resamples=1000,
        ci=0.95,
    )
    out_results["paired_bootstrap_ci"]["full_vs_no_category"] = ci_cat

    # 2c. Ablation 2: Anti-Gaming / Without Serving-Unavailable Features (AG1)
    print("\n--- Training Ablation Model 2: Anti-Gaming (No Popularity / Freshness, AG1) ---")
    mask_anti_gaming = [
        i for i, f in enumerate(feat_names) if f not in ("popularity", "freshness_hours")
    ]
    feat_names_anti_gaming = [feat_names[i] for i in mask_anti_gaming]
    X_train_anti_gaming = X_train[:, mask_anti_gaming]
    X_val_anti_gaming = X_val[:, mask_anti_gaming]

    model_anti_gaming = ReRanker(**lgbm_params)
    model_anti_gaming.train(
        X_train=X_train_anti_gaming,
        y_train=y_train,
        groups_train=groups_train,
        X_val=X_val_anti_gaming,
        y_val=y_val,
        groups_val=groups_val,
        feature_names=feat_names_anti_gaming,
    )
    scores_anti_gaming = model_anti_gaming.predict(X_val_anti_gaming)
    _, scores_anti_gaming_grouped = group_predictions(y_val, scores_anti_gaming, groups_val)
    metrics_anti_gaming = evaluate_grouped(labels_grouped, scores_anti_gaming_grouped)
    out_results["models"]["anti_gaming_no_pop_fresh"] = metrics_anti_gaming

    # Paired Bootstrap CI: Full Model vs Anti-Gaming Model (Full - AntiGaming)
    ci_anti_gaming = compute_paired_bootstrap_ci(
        labels=labels_grouped,
        predictions_a=scores_full_grouped,
        predictions_b=scores_anti_gaming_grouped,
        n_resamples=1000,
        ci=0.95,
    )
    out_results["paired_bootstrap_ci"]["full_vs_anti_gaming"] = ci_anti_gaming

    # Print Summary Tables
    print(f"\n{'='*80}")
    print(f"  ABLATION STUDY SUMMARY: {dataset.upper()}")
    print(f"{'='*80}")
    print(
        f"{'Model':<35} | {'AUC':<8} | {'MRR':<8} | {'NDCG@5':<8} | {'NDCG@10':<8}"
    )
    print(f"{'-'*75}")
    for m_name, m_dict in out_results["models"].items():
        auc_str = f"{m_dict.get('auc', 0.0):.4f}"
        mrr_str = f"{m_dict.get('mrr', 0.0):.4f}"
        n5_str = f"{m_dict.get('ndcg@5', 0.0):.4f}"
        n10_str = f"{m_dict.get('ndcg@10', 0.0):.4f}"
        print(f"{m_name:<35} | {auc_str:<8} | {mrr_str:<8} | {n5_str:<8} | {n10_str:<8}")
    print(f"{'='*80}")

    print("\n--- Paired Bootstrap 95% Confidence Intervals (Full Model - Ablated Model) ---")
    print(
        f"{'Comparison':<30} | {'Metric':<8} | {'Mean Delta':<11} | {'95% CI':<22} | {'Significant':<11}"
    )
    print(f"{'-'*90}")
    for comp_name, ci_dict in out_results["paired_bootstrap_ci"].items():
        for metric, stats in ci_dict.items():
            sig = "Yes" if stats["significant_improvement"] else "No"
            ci_bounds = f"[{stats['ci_lower']:+.4f}, {stats['ci_upper']:+.4f}]"
            print(
                f"{comp_name:<30} | {metric.upper():<8} | {stats['mean']:+10.4f}  | {ci_bounds:<22} | {sig:<11}"
            )
    print(f"{'='*90}")

    # Save to disk
    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{dataset}_ablation_results.json"
    with open(out_file, "w") as f:
        json.dump(out_results, f, indent=2)
    print(f"\nSaved ablation study results to {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Run ablation study and statistical tests.")
    parser.add_argument("--dataset", required=True, choices=["mind", "ebnerd"])
    parser.add_argument(
        "--skip-attention",
        action="store_true",
        help="Skip attention vs mean-pool ablation and run feature ablations only",
    )
    args = parser.parse_args()
    config_path = f"config/{args.dataset}.yaml"
    run_ablation(args.dataset, config_path, skip_attention=args.skip_attention)


if __name__ == "__main__":
    main()
