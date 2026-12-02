import pytest
import numpy as np
from sklearn.metrics.pairwise import cosine_distances

from ebrec.evaluation import (
    MetricEvaluator,
    AucScore,
    MrrScore,
    NdcgScore,
    IntralistDiversity,
    Novelty,
    Coverage,
)
from evaluation.bootstrap import compute_bootstrap_ci, filter_valid_samples, compute_paired_bootstrap_ci

def test_perfect_ranking_metrics():
    labels = [
        np.array([1, 0, 0, 0]),
        np.array([0, 1, 0, 0]),
        np.array([0, 0, 1, 0]),
    ]
    predictions = [
        np.array([1.0, 0.5, 0.2, 0.1]),
        np.array([0.1, 0.9, 0.4, 0.2]),
        np.array([0.1, 0.2, 0.8, 0.3]),
    ]
    evaluator = MetricEvaluator(
        labels=labels,
        predictions=predictions,
        metric_functions=[AucScore(), MrrScore(), NdcgScore(5), NdcgScore(10)],
    )
    res = evaluator.evaluate().evaluations
    assert res["auc"] == 1.0, "Perfect ranking must yield AUC=1.0"
    assert res["mrr"] == 1.0, "Perfect ranking must yield MRR=1.0"
    assert res["ndcg@5"] == 1.0, "Perfect ranking must yield nDCG@5=1.0"
    assert res["ndcg@10"] == 1.0, "Perfect ranking must yield nDCG@10=1.0"

def test_reverse_ranking_metrics():
    labels = [
        np.array([1, 0, 0, 0]),
    ]
    predictions = [
        np.array([0.1, 0.4, 0.6, 0.9]),
    ]
    evaluator = MetricEvaluator(
        labels=labels,
        predictions=predictions,
        metric_functions=[AucScore(), MrrScore()],
    )
    res = evaluator.evaluate().evaluations
    assert res["auc"] == 0.0, "Reverse ranking must yield AUC=0.0"
    assert res["mrr"] == 0.25, "4th position rank must yield MRR=0.25"

def test_beyond_accuracy_ild():
    R = [["item1", "item2"], ["item2", "item3"]]
    lookup_dict = {
        "item1": {"vector": np.array([1.0, 0.0])},
        "item2": {"vector": np.array([0.0, 1.0])},
        "item3": {"vector": np.array([1.0, 0.0])},
    }
    div = IntralistDiversity()
    scores = div(R, lookup_dict, "vector", cosine_distances)
    assert len(scores) == 2
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 1.0)

def test_beyond_accuracy_novelty():
    R = [["item1", "item2"]]
    lookup_dict = {
        "item1": {"popularity": 0.5},
        "item2": {"popularity": 0.5},
    }
    nov = Novelty()
    scores = nov(R, lookup_dict, "popularity")
    assert len(scores) == 1
    assert np.isclose(scores[0], 1.0)

def test_beyond_accuracy_coverage():
    R = np.array([["item1", "item2"], ["item2", "item3"], ["item4", "item3"]])
    C = np.array(["item1", "item2", "item3", "item4", "item5", "item6"])
    cov = Coverage()
    cov_count, cov_frac = cov(R, C)
    assert cov_count == 4
    assert np.isclose(cov_frac, 4 / 6)

def test_bootstrap_ci_bounds():
    labels = [np.array([1, 0, 0])] * 50 + [np.array([0, 1, 0])] * 50
    predictions = [np.array([0.8, 0.2, 0.1])] * 50 + [np.array([0.1, 0.9, 0.2])] * 50
    ci_res = compute_bootstrap_ci(labels, predictions, n_resamples=100, ci=0.95)
    assert "auc" in ci_res
    assert ci_res["auc"]["ci_lower"] <= ci_res["auc"]["mean"] <= ci_res["auc"]["ci_upper"]


def test_paired_bootstrap_ci_significant():
    labels = [np.array([1, 0, 0])] * 50 + [np.array([0, 1, 0])] * 50
    
    # Model A is strictly better than Model B
    predictions_a = [np.array([0.9, 0.1, 0.1])] * 50 + [np.array([0.1, 0.9, 0.1])] * 50
    predictions_b = [np.array([0.1, 0.9, 0.1])] * 50 + [np.array([0.9, 0.1, 0.1])] * 50
    
    ci_res = compute_paired_bootstrap_ci(labels, predictions_a, predictions_b, n_resamples=100, ci=0.95)
    
    assert "auc_delta" in ci_res
    assert ci_res["auc_delta"]["mean"] > 0
    assert ci_res["auc_delta"]["ci_lower"] > 0
    assert ci_res["auc_delta"]["significant_improvement"] == True

def test_paired_bootstrap_ci_not_significant():
    labels = [np.array([1, 0, 0])] * 50 + [np.array([0, 1, 0])] * 50
    
    # Model A is slightly better, but barely, so it might not be significant
    # Actually, if we use the same predictions for A and B, delta is exactly 0
    predictions_a = [np.array([0.5, 0.5, 0.1])] * 50 + [np.array([0.5, 0.5, 0.1])] * 50
    predictions_b = [np.array([0.5, 0.5, 0.1])] * 50 + [np.array([0.5, 0.5, 0.1])] * 50
    
    ci_res = compute_paired_bootstrap_ci(labels, predictions_a, predictions_b, n_resamples=100, ci=0.95)
    
    assert "auc_delta" in ci_res
    assert ci_res["auc_delta"]["mean"] == 0
    assert ci_res["auc_delta"]["significant_improvement"] == False
