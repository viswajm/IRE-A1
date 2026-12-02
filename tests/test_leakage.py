import pytest
import polars as pl
from pathlib import Path
import numpy as np

def test_mind_temporal_boundary():
    train = pl.read_parquet("data/processed/mind/train_behaviors.parquet")
    val = pl.read_parquet("data/processed/mind/val_behaviors.parquet")
    assert train["impression_time"].max() < val["impression_time"].min(), (
        f"MIND temporal boundary violated: train max {train['impression_time'].max()} "
        f">= val min {val['impression_time'].min()}"
    )

def test_ebnerd_temporal_boundary():
    train = pl.read_parquet("data/processed/ebnerd/small/train_behaviors.parquet")
    val = pl.read_parquet("data/processed/ebnerd/small/val_behaviors.parquet")
    assert train["impression_time"].max() < val["impression_time"].min(), (
        f"EB-NeRD temporal boundary violated: train max {train['impression_time'].max()} "
        f">= val min {val['impression_time'].min()}"
    )

def test_mind_warmth_derived_from_train_only():
    warmth = pl.read_parquet("data/processed/mind/user_warmth.parquet")
    train = pl.read_parquet("data/processed/mind/train_behaviors.parquet")
    train_users = set(train["user_id"].to_list())
    warmth_users = set(warmth["user_id"].to_list())
    assert warmth_users.issubset(train_users), "User warmth contains users not present in training set"
    assert set(warmth["warmth"].unique().to_list()).issubset({"cold", "warm", "mid"})

def test_ebnerd_warmth_derived_from_train_only():
    warmth = pl.read_parquet("data/processed/ebnerd/small/user_warmth.parquet")
    train = pl.read_parquet("data/processed/ebnerd/small/train_behaviors.parquet")
    train_users = set(train["user_id"].to_list())
    warmth_users = set(warmth["user_id"].to_list())
    assert warmth_users.issubset(train_users), "User warmth contains users not present in training set"
    assert set(warmth["warmth"].unique().to_list()).issubset({"cold", "warm", "mid"})

def test_mind_slices_use_train_clicks_only():
    slices = pl.read_parquet("data/processed/mind/slices.parquet")
    train = pl.read_parquet("data/processed/mind/train_behaviors.parquet")
    train_clicked = set(train["article_ids_clicked"].explode().drop_nulls().to_list())
    slice_articles = set(slices["article_id"].to_list())
    assert slice_articles.issubset(train_clicked), "Item slices contain articles not clicked in training data"
    assert set(slices["head_tail_label"].unique().to_list()).issubset({"head", "tail", "mid"})

def test_ebnerd_slices_use_train_clicks_only():
    slices = pl.read_parquet("data/processed/ebnerd/small/slices.parquet")
    train = pl.read_parquet("data/processed/ebnerd/small/train_behaviors.parquet")
    train_clicked = set(train["article_ids_clicked"].explode().drop_nulls().to_list())
    slice_articles = set(slices["article_id"].to_list())
    assert slice_articles.issubset(train_clicked), "Item slices contain articles not clicked in training data"
    assert set(slices["head_tail_label"].unique().to_list()).issubset({"head", "tail", "mid"})

def test_articles_schema_has_no_split_column():
    for dataset_path in ["data/processed/mind/articles.parquet", "data/processed/ebnerd/small/articles.parquet"]:
        arts = pl.read_parquet(dataset_path)
        assert "split" not in arts.columns, f"{dataset_path} contains illegal 'split' column"
        assert "title" in arts.columns, f"{dataset_path} missing 'title' column"
        assert "article_id" in arts.columns, f"{dataset_path} missing 'article_id' column"
        assert arts["title"].null_count() == 0, f"{dataset_path} contains null titles"

def test_behavior_labels_consistency():
    for dataset_path in ["data/processed/mind/train_behaviors.parquet", "data/processed/ebnerd/small/train_behaviors.parquet"]:
        behaviors = pl.read_parquet(dataset_path)
        # Verify inview length matches labels length for all impressions
        inview_lens = behaviors["article_ids_inview"].list.len().to_numpy()
        label_lens = behaviors["labels"].list.len().to_numpy()
        assert np.array_equal(inview_lens, label_lens), f"{dataset_path} has mismatched inview and label lengths"

def test_feature_popularity_from_train_only():
    """Verify that popularity feature relies entirely on train clicks."""
    for dataset in ["mind", "ebnerd/small"]:
        slices = pl.read_parquet(f"data/processed/{dataset}/slices.parquet")
        train = pl.read_parquet(f"data/processed/{dataset}/train_behaviors.parquet")
        train_clicked = set(train["article_ids_clicked"].explode().drop_nulls().to_list())
        slice_articles = set(slices.filter(pl.col("train_click_count") > 0)["article_id"].to_list())
        assert slice_articles.issubset(train_clicked), f"{dataset}: Articles with >0 popularity feature were not clicked in train set."

def test_no_val_articles_in_train_features():
    """Verify that train features don't leak test/val only articles."""
    for dataset in ["mind", "ebnerd/small"]:
        train_features_path = Path(f"data/processed/{dataset}/train_features.parquet")
        if not train_features_path.exists():
            continue
        train_features = pl.read_parquet(train_features_path)
        train = pl.read_parquet(f"data/processed/{dataset}/train_behaviors.parquet")
        
        train_inviews = set(train["article_ids_inview"].explode().drop_nulls().to_list())
        feature_candidates = set(train_features["candidate_article_id"].to_list())
        assert feature_candidates.issubset(train_inviews), f"{dataset}: Train feature matrix contains candidates never shown in train inviews."
