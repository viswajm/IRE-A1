import sys
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.evaluation.metrics import roc_auc_score, mrr_score, ndcg_score

def filter_valid_samples(y_true: List[np.ndarray], y_pred: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Filter out impressions where all labels are 0 or all labels are 1 (AUC undefined)."""
    valid_true = []
    valid_pred = []
    for yt, yp in zip(y_true, y_pred):
        sum_val = np.sum(yt)
        if 0 < sum_val < len(yt):
            valid_true.append(yt)
            valid_pred.append(yp)
    return valid_true, valid_pred

def compute_bootstrap_ci(
    labels: List[np.ndarray],
    predictions: List[np.ndarray],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """Calculate non-parametric bootstrap confidence intervals at the impression level.
    
    Optimized: Precomputes per-impression scores once, then resamples impression means.
    """
    valid_true, valid_pred = filter_valid_samples(labels, predictions)
    n_samples = len(valid_true)
    if n_samples == 0:
        return {}

    # Precompute per-impression metrics
    auc_list = []
    mrr_list = []
    ndcg5_list = []
    ndcg10_list = []

    for yt, yp in zip(valid_true, valid_pred):
        auc_list.append(roc_auc_score(yt, yp))
        mrr_list.append(mrr_score(yt, yp))
        ndcg5_list.append(ndcg_score(yt, yp, k=5))
        ndcg10_list.append(ndcg_score(yt, yp, k=10))

    auc_arr = np.array(auc_list, dtype=np.float32)
    mrr_arr = np.array(mrr_list, dtype=np.float32)
    ndcg5_arr = np.array(ndcg5_list, dtype=np.float32)
    ndcg10_arr = np.array(ndcg10_list, dtype=np.float32)

    rng = np.random.RandomState(seed)
    alpha = (1.0 - ci) / 2.0
    lower_pct = alpha * 100
    upper_pct = (1.0 - alpha) * 100

    # Resample indices matrix: shape (n_resamples, n_samples)
    resample_idx = rng.randint(0, n_samples, size=(n_resamples, n_samples))

    boot_auc = np.mean(auc_arr[resample_idx], axis=1)
    boot_mrr = np.mean(mrr_arr[resample_idx], axis=1)
    boot_ndcg5 = np.mean(ndcg5_arr[resample_idx], axis=1)
    boot_ndcg10 = np.mean(ndcg10_arr[resample_idx], axis=1)

    metric_arrays = {
        "auc": boot_auc,
        "mrr": boot_mrr,
        "ndcg@5": boot_ndcg5,
        "ndcg@10": boot_ndcg10,
    }

    results_ci = {}
    for k, b_arr in metric_arrays.items():
        results_ci[k] = {
            "mean": float(np.mean(b_arr)),
            "ci_lower": float(np.percentile(b_arr, lower_pct)),
            "ci_upper": float(np.percentile(b_arr, upper_pct)),
            "ci_level": ci,
        }

    return results_ci

def compute_paired_bootstrap_ci(
    labels: List[np.ndarray],
    predictions_a: List[np.ndarray],
    predictions_b: List[np.ndarray],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """Paired non-parametric bootstrap: resample impression-level metric deltas (A - B).
    
    predictions_a: improved model (e.g., with attention)
    predictions_b: baseline model (e.g., without attention)
    
    Returns CI for each metric's delta (A - B).
    """
    valid_true, valid_pred_a, valid_pred_b = [], [], []
    for yt, yp_a, yp_b in zip(labels, predictions_a, predictions_b):
        sum_val = np.sum(yt)
        if 0 < sum_val < len(yt):
            valid_true.append(yt)
            valid_pred_a.append(yp_a)
            valid_pred_b.append(yp_b)
    
    n_samples = len(valid_true)
    if n_samples == 0:
        return {}

    auc_delta = []
    mrr_delta = []
    ndcg5_delta = []
    ndcg10_delta = []

    for yt, yp_a, yp_b in zip(valid_true, valid_pred_a, valid_pred_b):
        auc_delta.append(roc_auc_score(yt, yp_a) - roc_auc_score(yt, yp_b))
        mrr_delta.append(mrr_score(yt, yp_a) - mrr_score(yt, yp_b))
        ndcg5_delta.append(ndcg_score(yt, yp_a, k=5) - ndcg_score(yt, yp_b, k=5))
        ndcg10_delta.append(ndcg_score(yt, yp_a, k=10) - ndcg_score(yt, yp_b, k=10))

    auc_arr = np.array(auc_delta, dtype=np.float32)
    mrr_arr = np.array(mrr_delta, dtype=np.float32)
    ndcg5_arr = np.array(ndcg5_delta, dtype=np.float32)
    ndcg10_arr = np.array(ndcg10_delta, dtype=np.float32)

    rng = np.random.RandomState(seed)
    alpha = (1.0 - ci) / 2.0
    lower_pct = alpha * 100
    upper_pct = (1.0 - alpha) * 100

    resample_idx = rng.randint(0, n_samples, size=(n_resamples, n_samples))

    boot_auc = np.mean(auc_arr[resample_idx], axis=1)
    boot_mrr = np.mean(mrr_arr[resample_idx], axis=1)
    boot_ndcg5 = np.mean(ndcg5_arr[resample_idx], axis=1)
    boot_ndcg10 = np.mean(ndcg10_arr[resample_idx], axis=1)

    metric_arrays = {
        "auc_delta": boot_auc,
        "mrr_delta": boot_mrr,
        "ndcg@5_delta": boot_ndcg5,
        "ndcg@10_delta": boot_ndcg10,
    }

    results_ci = {}
    for k, b_arr in metric_arrays.items():
        results_ci[k] = {
            "mean": float(np.mean(b_arr)),
            "ci_lower": float(np.percentile(b_arr, lower_pct)),
            "ci_upper": float(np.percentile(b_arr, upper_pct)),
            "ci_level": ci,
            "significant_improvement": float(np.percentile(b_arr, lower_pct)) > 0,
        }

    return results_ci
