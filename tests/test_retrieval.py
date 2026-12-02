import pytest
import numpy as np
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever

def test_bm25_retriever_sanity():
    retriever = BM25Retriever("config/mind.yaml")
    # Test query build
    query = retriever.build_query_from_history([1, 2, 3])
    assert isinstance(query, str)

    # Test Mode A: retrieve top-K
    candidates, scores = retriever.retrieve_candidates("news sports", K=10)
    assert len(candidates) <= 10
    assert len(scores) == len(candidates)
    # Check non-increasing score order in candidate generation
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i+1]

    # Test Mode B: in-place candidate scoring
    inview = list(retriever.article_ids[:5])
    inview_scores = retriever.score_inview("news sports", inview)
    assert len(inview_scores) == len(inview)
    assert all(isinstance(v, float) for v in inview_scores.values())

def test_embedding_retriever_norm_guard():
    retriever = EmbeddingRetriever("config/mind.yaml")
    # Empty history fallback
    vec_empty = retriever.build_user_vector([])
    assert np.allclose(vec_empty, retriever.global_mean)
    assert np.isfinite(vec_empty).all()

    # Normalization check
    sample_aids = list(retriever.article_ids[:3])
    user_vec = retriever.build_user_vector(sample_aids)
    assert np.isclose(np.linalg.norm(user_vec), 1.0, atol=1e-4)
    assert np.isfinite(user_vec).all()

    # Test Mode B in-place dot product
    inview = list(retriever.article_ids[:5])
    scores = retriever.score_inview(user_vec, inview)
    assert len(scores) == 5
    assert all(np.isfinite(v) for v in scores.values())

def test_hybrid_retriever_sanity():
    from retrieval.hybrid_retriever import HybridRetriever
    retriever = HybridRetriever("config/mind.yaml", alpha=0.5)

    sample_aids = list(retriever.emb.article_ids[:3])
    inview = list(retriever.emb.article_ids[:5])

    # 1. Single-impression scoring
    scores = retriever.score_inview(sample_aids, inview)
    assert len(scores) == 5
    assert all(np.isfinite(v) for v in scores.values())

    # 2. Batch score dicts
    batch_scores = retriever.score_inviews_batch([sample_aids], [inview])
    assert len(batch_scores) == 1
    assert len(batch_scores[0]) == 5
    assert all(np.isfinite(v) for v in batch_scores[0].values())

    # 3. Batch rank strings
    rank_strings = retriever.rank_inviews_batch([sample_aids], [inview])
    assert len(rank_strings) == 1
    assert rank_strings[0].startswith("[") and rank_strings[0].endswith("]")

