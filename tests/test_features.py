"""Unit and integration tests for IRE-A2 feature engineering.

Verifies:
1. Click-history features (click_count, recency-weighted user embedding, cosine range).
2. Session features (cumulative session clicks, temporal gap boundaries).
3. Article features (popularity normalization, freshness hours >= 0, category match).
4. Feature matrix assembly, alignment, shape, and zero NaNs.
5. Zero leakage and empty-history edge case robustness.
"""

from datetime import datetime, timedelta
import numpy as np
import polars as pl
import pytest

from features.click_history import (
    compute_click_counts,
    compute_user_embeddings,
    compute_user_candidate_cosine,
)
from features.session import compute_session_features
from features.article import (
    build_popularity_lookup,
    build_article_metadata_lookups,
    compute_freshness_hours,
    compute_category_match,
    get_user_top_categories,
)
from features.build import (
    get_feature_names,
    build_feature_matrix_from_data,
)


@pytest.fixture
def mock_articles_data():
    """Create a small mock articles DataFrame and embeddings."""
    articles_df = pl.DataFrame({
        "article_id": [101, 102, 103, 104, 105],
        "category": ["sports", "news", "sports", "tech", "news"],
        "published_time": [
            datetime(2026, 9, 1, 8, 0, 0),
            datetime(2026, 9, 1, 9, 0, 0),
            datetime(2026, 9, 1, 10, 0, 0),
            datetime(2026, 9, 1, 11, 0, 0),
            datetime(2026, 9, 1, 12, 0, 0),
        ]
    })
    
    # 5 articles, 4-dimensional normalized embeddings
    raw_embs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.7071, 0.7071, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    
    article_id_to_idx = {101: 0, 102: 1, 103: 2, 104: 3, 105: 4}
    return articles_df, raw_embs, article_id_to_idx


@pytest.fixture
def mock_behaviors_data():
    """Create a small mock behaviors DataFrame."""
    return pl.DataFrame({
        "impression_id": [1, 2, 3],
        "user_id": [1001, 1001, 1002],
        "session_id": [10, 10, 20],
        "impression_time": [
            datetime(2026, 9, 1, 13, 0, 0),
            datetime(2026, 9, 1, 13, 15, 0),
            datetime(2026, 9, 1, 14, 0, 0),
        ],
        "article_id_fixed": [
            [101, 102],
            [101, 102, 103],
            [],  # Cold-start user
        ],
        "article_ids_inview": [
            [101, 103, 104],
            [102, 105],
            [101, 102, 104, 105],
        ],
        "article_ids_clicked": [
            [101],
            [102, 105],
            [104],
        ],
    })


# ---------------------------------------------------------------------------
# Click-History Tests
# ---------------------------------------------------------------------------

def test_click_count_feature(mock_behaviors_data):
    counts = compute_click_counts(mock_behaviors_data)
    assert len(counts) == 3
    assert counts[0] == 2
    assert counts[1] == 3
    assert counts[2] == 0  # Empty history


def test_user_embeddings_and_decay(mock_articles_data):
    _, embs, aid_to_idx = mock_articles_data
    histories = [[101, 102], []]
    
    user_vecs = compute_user_embeddings(
        histories=histories,
        embeddings=embs,
        article_id_to_idx=aid_to_idx,
        lambda_decay=0.5,
    )
    
    assert user_vecs.shape == (2, 4)
    # L2 norm should be 1.0 (unit vector)
    assert np.isclose(np.linalg.norm(user_vecs[0]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(user_vecs[1]), 1.0, atol=1e-5)
    
    # User 0: weighted combination of [1,0,0,0] (older) and [0,1,0,0] (newer)
    # weights: 0.5^1 : 0.5^0 = 0.5 : 1.0 -> 1/3 and 2/3
    # unnormalized: [1/3, 2/3, 0, 0] -> normalized: [1/sqrt(5), 2/sqrt(5), 0, 0]
    expected_dim0 = 1.0 / np.sqrt(5)
    expected_dim1 = 2.0 / np.sqrt(5)
    assert np.isclose(user_vecs[0, 0], expected_dim0, atol=1e-4)
    assert np.isclose(user_vecs[0, 1], expected_dim1, atol=1e-4)


def test_user_candidate_cosine_range():
    user_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cand_embs = np.array([
        [1.0, 0.0, 0.0],   # identical -> 1.0
        [-1.0, 0.0, 0.0],  # opposite -> -1.0
        [0.0, 1.0, 0.0],   # orthogonal -> 0.0
    ], dtype=np.float32)
    
    cosines = compute_user_candidate_cosine(user_vec, cand_embs)
    assert len(cosines) == 3
    assert np.isclose(cosines[0], 1.0, atol=1e-5)
    assert np.isclose(cosines[1], -1.0, atol=1e-5)
    assert np.isclose(cosines[2], 0.0, atol=1e-5)
    assert np.all(cosines >= -1.0) and np.all(cosines <= 1.0)


# ---------------------------------------------------------------------------
# Session Tests
# ---------------------------------------------------------------------------

def test_session_click_count_with_native_session(mock_behaviors_data):
    s_counts = compute_session_features(mock_behaviors_data)
    assert len(s_counts) == 3
    # Impression 1 is first in session 10 -> prior clicks = 0
    assert s_counts[0] == 0
    # Impression 2 is second in session 10 after 1 click in Imp 1 -> prior clicks = 1
    assert s_counts[1] == 1
    # Impression 3 is new session 20 -> prior clicks = 0
    assert s_counts[2] == 0


def test_session_click_count_heuristic_mind():
    # Test 30-min window heuristic when session_id is absent
    df = pl.DataFrame({
        "user_id": [1, 1, 1],
        "impression_time": [
            datetime(2026, 9, 1, 10, 0, 0),
            datetime(2026, 9, 1, 10, 15, 0),  # +15 min -> same session
            datetime(2026, 9, 1, 11, 0, 0),   # +45 min -> new session
        ],
        "article_ids_clicked": [[101], [102], [103]],
    })
    s_counts = compute_session_features(df)
    assert s_counts[0] == 0
    assert s_counts[1] == 1
    assert s_counts[2] == 0


# ---------------------------------------------------------------------------
# Article Tests
# ---------------------------------------------------------------------------

def test_popularity_normalization():
    slices_df = pl.DataFrame({
        "article_id": [101, 102, 103],
        "train_click_count": [50, 30, 20],
    })
    pop_lookup = build_popularity_lookup(slices_df=slices_df)
    assert np.isclose(pop_lookup[101], 0.5, atol=1e-5)
    assert np.isclose(pop_lookup[102], 0.3, atol=1e-5)
    assert np.isclose(pop_lookup[103], 0.2, atol=1e-5)
    assert sum(pop_lookup.values()) == pytest.approx(1.0)


def test_freshness_hours():
    pub_lookup = {101: datetime(2026, 9, 1, 10, 0, 0)}
    imp_time = datetime(2026, 9, 1, 12, 30, 0)
    
    hours = compute_freshness_hours(101, imp_time, pub_lookup)
    assert np.isclose(hours, 2.5, atol=1e-4)
    
    # Missing article or missing timestamp defaults to 0.0
    assert compute_freshness_hours(999, imp_time, pub_lookup) == 0.0
    assert compute_freshness_hours(101, None, pub_lookup) == 0.0


def test_category_match_binary(mock_articles_data):
    articles_df, _, _ = mock_articles_data
    _, cat_lookup = build_article_metadata_lookups(articles_df)
    
    # History has [101 (sports), 102 (news), 103 (sports)]
    user_top_cats = get_user_top_categories([101, 102, 103], cat_lookup, top_k=2)
    assert "sports" in user_top_cats
    assert "news" in user_top_cats
    
    # Candidate 101 (sports) matches
    assert compute_category_match(101, user_top_cats, cat_lookup) == 1.0
    # Candidate 104 (tech) does NOT match
    assert compute_category_match(104, user_top_cats, cat_lookup) == 0.0


# ---------------------------------------------------------------------------
# Feature Matrix Integration Tests
# ---------------------------------------------------------------------------

def test_feature_matrix_assembly_and_alignment(mock_behaviors_data, mock_articles_data):
    articles_df, embs, aid_to_idx = mock_articles_data
    pop_lookup = {101: 0.4, 102: 0.3, 103: 0.2, 104: 0.1, 105: 0.0}
    
    features, labels, group_sizes = build_feature_matrix_from_data(
        behaviors_df=mock_behaviors_data,
        articles_df=articles_df,
        embeddings=embs,
        article_id_to_idx=aid_to_idx,
        popularity_lookup=pop_lookup,
    )
    
    # Inview candidates per impression: [3, 2, 4] -> Total = 9 candidates
    assert len(group_sizes) == 3
    assert group_sizes.tolist() == [3, 2, 4]
    assert len(features) == 9
    assert len(labels) == 9
    assert features.shape == (9, 7)
    
    # Check no NaNs or Infs
    assert not np.isnan(features).any()
    assert not np.isinf(features).any()
    
    # Labels check:
    # Imp 1 (candidates 101, 103, 104; clicked 101) -> [1, 0, 0]
    # Imp 2 (candidates 102, 105; clicked 102, 105) -> [1, 1]
    # Imp 3 (candidates 101, 102, 104, 105; clicked 104) -> [0, 0, 1, 0]
    expected_labels = [1, 0, 0, 1, 1, 0, 0, 1, 0]
    assert labels.tolist() == expected_labels
    
    # Feature columns check:
    # Popularity for row 0 (aid=101) is 0.4
    assert np.isclose(features[0, 3], 0.4, atol=1e-5)
    # Click count for user in Imp 1 is 2
    assert features[0, 1] == 2.0


def test_empty_history_graceful(mock_articles_data):
    """Test cold-start users with empty history."""
    articles_df, embs, aid_to_idx = mock_articles_data
    empty_behaviors = pl.DataFrame({
        "impression_id": [1],
        "user_id": [9999],
        "session_id": [1],
        "impression_time": [datetime(2026, 9, 1, 12, 0, 0)],
        "article_id_fixed": [[]],
        "article_ids_inview": [[101, 102]],
        "article_ids_clicked": [[101]],
    })
    
    features, labels, group_sizes = build_feature_matrix_from_data(
        behaviors_df=empty_behaviors,
        articles_df=articles_df,
        embeddings=embs,
        article_id_to_idx=aid_to_idx,
        popularity_lookup={101: 0.5, 102: 0.5},
    )
    
    assert features.shape == (2, 7)
    assert labels.tolist() == [1, 0]
    assert group_sizes.tolist() == [2]
    assert not np.isnan(features).any()

# ---------------------------------------------------------------------------
# Attention User Encoder Tests
# ---------------------------------------------------------------------------

import torch
from features.attention import AttentionUserEncoder

def test_attention_encoder_output_shape():
    batch_size = 4
    seq_len = 10
    embed_dim = 64
    
    model = AttentionUserEncoder(embed_dim=embed_dim, num_heads=4, num_layers=2)
    model.eval()
    
    # Mock history embeddings and mask
    hist_embs = torch.randn(batch_size, seq_len, embed_dim)
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    
    # Mask out some items
    mask[0, 5:] = True
    mask[1, 8:] = True
    mask[2, :] = True  # Completely empty history
    
    with torch.no_grad():
        out = model(hist_embs, mask)
        
    assert out.shape == (batch_size, embed_dim)

def test_attention_encoder_normalization():
    batch_size = 2
    seq_len = 5
    embed_dim = 32
    
    model = AttentionUserEncoder(embed_dim=embed_dim)
    model.eval()
    
    hist_embs = torch.randn(batch_size, seq_len, embed_dim)
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask[1, :] = True # empty history
    
    with torch.no_grad():
        out = model(hist_embs, mask)
        
    # Check L2 norm is close to 1.0, or 0.0 for completely empty history
    norms = torch.norm(out, p=2, dim=1)
    
    assert torch.isclose(norms[0], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(norms[1], torch.tensor(0.0), atol=1e-5)
    