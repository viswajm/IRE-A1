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
