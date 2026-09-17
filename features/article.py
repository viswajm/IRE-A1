"""Article-level feature engineering for IRE-A2.

Engineers candidate article features:
1. popularity: Normalized training-set click count (clicks_on_article / total_train_clicks).
   Computed strictly from the training split to avoid temporal data leakage.
2. freshness_hours: Hours elapsed between article published_time and impression_time.
3. category_match: Binary indicator (1/0) whether candidate category matches
   any of the user's top-3 historical clicked categories.
"""

from typing import Dict, List, Optional, Sequence, Set, Tuple
from collections import Counter
from datetime import datetime
import numpy as np
import polars as pl


def build_popularity_lookup(
    train_behaviors_df: Optional[pl.DataFrame] = None,
    slices_df: Optional[pl.DataFrame] = None,
    clicked_col: str = "article_ids_clicked",
) -> Dict[int, float]:
    """Build mapping from article_id -> normalized popularity in [0, 1].
    
    Can be built from slices_df (precomputed in split.py) or directly from train_behaviors_df.
    
    Args:
        train_behaviors_df: Training behaviors DataFrame.
        slices_df: Precomputed slices DataFrame with 'article_id' and 'train_click_count'.
        clicked_col: Name of clicked articles column.
        
    Returns:
        Dict mapping int article_id to float popularity score.
    """
    if slices_df is not None and "article_id" in slices_df.columns and "train_click_count" in slices_df.columns:
        total_clicks = slices_df["train_click_count"].sum()
        if total_clicks > 0:
            aids = slices_df["article_id"].to_list()
            counts = slices_df["train_click_count"].to_list()
            return {int(aid): float(c) / float(total_clicks) for aid, c in zip(aids, counts) if aid is not None}
        return {}

    if train_behaviors_df is not None and clicked_col in train_behaviors_df.columns:
        clicked_series = train_behaviors_df[clicked_col].explode().drop_nulls()
        if len(clicked_series) > 0:
            counts_df = clicked_series.value_counts()
            total_clicks = counts_df.columns[1]
            tot = counts_df[total_clicks].sum()
            if tot > 0:
                aids = counts_df[counts_df.columns[0]].to_list()
                cnts = counts_df[total_clicks].to_list()
                return {int(aid): float(c) / float(tot) for aid, c in zip(aids, cnts) if aid is not None}
                
    return {}


def build_article_metadata_lookups(
    articles_df: pl.DataFrame,
    id_col: str = "article_id",
    published_col: str = "published_time",
    category_col: str = "category",
) -> Tuple[Dict[int, Optional[datetime]], Dict[int, str]]:
    """Extract publish timestamp and category lookups from articles DataFrame.
    
    Args:
        articles_df: Polars DataFrame of article metadata.
        id_col: Article ID column.
        published_col: Published datetime column.
        category_col: Category column (e.g. 'category_str' or 'category').
        
    Returns:
        Tuple of (published_time_lookup, category_lookup).
    """
    pub_lookup: Dict[int, Optional[datetime]] = {}
    cat_lookup: Dict[int, str] = {}
    
    # Resolve category column name if variations exist
    resolved_cat_col = category_col
    if resolved_cat_col not in articles_df.columns:
        for candidate in ["category_str", "category", "category_id"]:
            if candidate in articles_df.columns:
                resolved_cat_col = candidate
                break

    aids = articles_df[id_col].to_list()
    
    has_pub = published_col in articles_df.columns
    has_cat = resolved_cat_col in articles_df.columns
    
    pubs = articles_df[published_col].to_list() if has_pub else [None] * len(aids)
    cats = articles_df[resolved_cat_col].fill_null("").to_list() if has_cat else [""] * len(aids)
    
    for aid, pub, cat in zip(aids, pubs, cats):
        if aid is not None:
            aid_int = int(aid)
            pub_lookup[aid_int] = pub
            cat_lookup[aid_int] = str(cat)
            
    return pub_lookup, cat_lookup


def compute_freshness_hours(
    candidate_id: int,
    impression_time: Optional[datetime],
    published_lookup: Dict[int, Optional[datetime]],
) -> float:
    """Compute hours elapsed between publication and impression time.
    
    Args:
        candidate_id: Article ID.
        impression_time: Timestamp of impression event.
        published_lookup: Dict mapping article_id -> publish datetime.
        
    Returns:
        Non-negative float representing hours since publication (default 0.0).
    """
    if impression_time is None:
        return 0.0
        
    pub_time = published_lookup.get(int(candidate_id))
    if pub_time is None:
        return 0.0
        
    try:
        # Calculate delta in hours
        delta_seconds = (impression_time - pub_time).total_seconds()
        hours = max(0.0, float(delta_seconds) / 3600.0)
        return hours
    except Exception:
        return 0.0


def compute_category_match(
    candidate_id: int,
    user_top_categories: Set[str],
    category_lookup: Dict[int, str],
) -> float:
    """Check if candidate article category matches user's top categories.
    
    Args:
        candidate_id: Candidate article ID.
        user_top_categories: Set of user's top historical categories.
        category_lookup: Dict mapping article_id -> category string.
        
    Returns:
        1.0 if match, 0.0 otherwise.
    """
    if not user_top_categories:
        return 0.0
        
    cat = category_lookup.get(int(candidate_id), "")
    if cat and cat in user_top_categories:
        return 1.0
    return 0.0


def get_user_top_categories(
    history_ids: Optional[Sequence[int]],
    category_lookup: Dict[int, str],
    top_k: int = 3,
) -> Set[str]:
    """Find the top-K most frequent categories in a user's click history.
    
    Args:
        history_ids: Sequence of historical article IDs.
        category_lookup: Dict mapping article_id -> category string.
        top_k: Number of top categories to select.
        
    Returns:
        Set of category strings.
    """
    if not history_ids:
        return set()
        
    cats = []
    for aid in history_ids:
        if aid is not None:
            c = category_lookup.get(int(aid), "")
            if c:
                cats.append(c)
                
    if not cats:
        return set()
        
    top_items = [cat for cat, _ in Counter(cats).most_common(top_k)]
    return set(top_items)
