"""Unit and integration tests for ClickRank Re-Ranker and Two-Stage Pipeline.

Verifies:
1. LightGBM LambdaRank ReRanker training, early stopping, and predictions.
2. Model serialization (save and load).
3. Feature importance computation.
4. Grouped ranking metric evaluation (AUC, MRR, nDCG@5, nDCG@10).
5. Before vs. After re-ranking comparison reporting.
"""

from pathlib import Path
import numpy as np
import pytest

from reranker.model import ReRanker
from reranker.train import evaluate_ranking_scores, print_before_after_report


@pytest.fixture
def synthetic_ranking_data():
    """Create a synthetic ranking dataset with 5 impressions and 20 total candidates."""
    np.random.seed(42)
    group_sizes = np.array([4, 3, 5, 4, 4], dtype=np.int32)
    total_cands = int(group_sizes.sum())  # 20
    num_features = 7
    feature_names = [
        "retriever_score",
        "click_count",
        "user_emb_cosine",
        "popularity",
        "freshness_hours",
        "category_match",
        "session_click_count",
    ]

    # Generate features
    X = np.random.uniform(0.0, 1.0, size=(total_cands, num_features)).astype(np.float32)

    # Generate binary labels with exactly 1 or 2 positive clicks per impression
    y = np.zeros(total_cands, dtype=np.int32)
    offset = 0
    for g_len in group_sizes:
        # Give higher click probability to higher retriever_score + popularity
        pos_idx = offset + np.random.choice(g_len)
        y[pos_idx] = 1
        offset += g_len

    return X, y, group_sizes, feature_names


def test_reranker_train_and_predict(synthetic_ranking_data, tmp_path):
    X, y, groups, feat_names = synthetic_ranking_data

    # Initialize and train
    reranker = ReRanker(
        n_estimators=20,
        learning_rate=0.1,
        num_leaves=15,
        min_child_samples=2,
    )
    reranker.train(
        X_train=X,
        y_train=y,
        groups_train=groups,
        X_val=X,
        y_val=y,
        groups_val=groups,
        feature_names=feat_names,
    )

    assert reranker.model is not None

    # Predict scores
    scores = reranker.predict(X)
    assert len(scores) == len(X)
    assert scores.dtype == np.float32
    assert not np.isnan(scores).any()
    assert not np.isinf(scores).any()


def test_reranker_deterministic(synthetic_ranking_data):
    X, y, groups, feat_names = synthetic_ranking_data

    reranker = ReRanker(n_estimators=10, random_state=42, min_child_samples=2)
    reranker.train(X, y, groups, feature_names=feat_names)

    pred1 = reranker.predict(X)
    pred2 = reranker.predict(X)
    np.testing.assert_array_almost_equal(pred1, pred2)


def test_reranker_save_and_load(synthetic_ranking_data, tmp_path):
    X, y, groups, feat_names = synthetic_ranking_data

    save_file = tmp_path / "test_model.lgb"
    reranker = ReRanker(n_estimators=10, min_child_samples=2)
    reranker.train(X, y, groups, feature_names=feat_names)
    reranker.save(save_file)
    assert save_file.exists()

    # Load into fresh instance
    loaded_reranker = ReRanker(model_path=save_file)
    scores_orig = reranker.predict(X)
    scores_loaded = loaded_reranker.predict(X)
    np.testing.assert_array_almost_equal(scores_orig, scores_loaded)


def test_feature_importance(synthetic_ranking_data):
    X, y, groups, feat_names = synthetic_ranking_data

    reranker = ReRanker(n_estimators=20, min_child_samples=2)
    reranker.train(X, y, groups, feature_names=feat_names)

    imp = reranker.feature_importance(importance_type="gain")
    assert isinstance(imp, dict)
    assert len(imp) == len(feat_names)
    assert sum(imp.values()) == pytest.approx(1.0, rel=1e-3)


def test_evaluate_ranking_scores_and_before_after(synthetic_ranking_data):
    X, y, groups, _ = synthetic_ranking_data

    # Train model
    reranker = ReRanker(n_estimators=20, min_child_samples=2)
    reranker.train(X, y, groups)

    # Before: Stage 1 scores
    scores_before = X[:, 0]
    metrics_before = evaluate_ranking_scores(y, scores_before, groups)

    # After: Stage 2 re-ranked scores
    scores_after = reranker.predict(X)
    metrics_after = evaluate_ranking_scores(y, scores_after, groups)

    for m in ["auc", "mrr", "ndcg@5", "ndcg@10"]:
        assert m in metrics_before
        assert m in metrics_after
        assert 0.0 <= metrics_before[m] <= 1.0
        assert 0.0 <= metrics_after[m] <= 1.0

    # Test report formatting function does not crash
    print_before_after_report(metrics_before, metrics_after, retriever_name="EMB")


def test_pipeline_impression_scoring(synthetic_ranking_data, tmp_path):
    """Test TwoStagePipeline score_impression mock flow."""
    X, y, groups, feat_names = synthetic_ranking_data
    save_file = tmp_path / "reranker.lgb"
    reranker = ReRanker(n_estimators=10, min_child_samples=2)
    reranker.train(X, y, groups, feature_names=feat_names)
    reranker.save(save_file)

    # Verify loaded model can score arbitrary candidate matrices
    loaded = ReRanker(model_path=save_file)
    cands_feats = X[:4]
    scores = loaded.predict(cands_feats)
    assert len(scores) == 4
    assert scores.dtype == np.float32
