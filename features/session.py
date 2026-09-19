"""Session feature engineering for IRE-A2.

Engineers within-session interaction patterns:
1. session_click_count: Number of prior clicks made within the same browsing session.
   - For EB-NeRD: uses native `session_id` column.
   - For MIND: uses temporal heuristic (same user within a 30-minute window).
"""

from typing import Optional
from datetime import timedelta
import numpy as np
import polars as pl


def compute_session_features(
    behaviors_df: pl.DataFrame,
    session_col: str = "session_id",
    user_col: str = "user_id",
    time_col: str = "impression_time",
    clicked_col: str = "article_ids_clicked",
    max_session_gap_minutes: int = 30,
) -> np.ndarray:
    """Compute session_click_count for each impression in behaviors_df.
    
    Args:
        behaviors_df: Polars DataFrame containing behavior logs.
        session_col: Name of session identifier column (if present).
        user_col: Name of user ID column.
        time_col: Name of impression timestamp column.
        clicked_col: Name of column containing list of clicked article IDs in the impression.
        max_session_gap_minutes: Time threshold to define new session if session_col is absent.
        
    Returns:
        1D int32 array of shape (N_impressions,) with session_click_count.
    """
    n_rows = len(behaviors_df)
    if n_rows == 0:
        return np.zeros(0, dtype=np.int32)

    # Case 1: Native session_id column exists (EB-NeRD)
    if session_col in behaviors_df.columns and behaviors_df.schema[session_col] != pl.Null:
        # Calculate number of clicks per impression
        imp_clicks_expr = pl.col(clicked_col).list.len().fill_null(0) if clicked_col in behaviors_df.columns else pl.lit(0)
        df = behaviors_df.with_columns([
            imp_clicks_expr.alias("_imp_clicks"),
            pl.int_range(0, pl.len()).alias("_row_id"),
        ])
        
        # Sort by session_id and time/row to compute cumulative clicks within session
        sort_cols = [session_col]
        if time_col in df.columns and behaviors_df.schema[time_col] != pl.Null:
            sort_cols.append(time_col)
        sort_cols.append("_row_id")
        
        df_sorted = df.sort(sort_cols)
        
        # Cumulative sum of clicks within session, shifted by 1 so current impression clicks aren't counted
        df_sorted = df_sorted.with_columns([
            (pl.col("_imp_clicks").cum_sum().over(session_col) - pl.col("_imp_clicks"))
            .fill_null(0)
            .cast(pl.Int32)
            .alias("session_click_count")
        ])
        
        # Re-sort to original order
        df_orig = df_sorted.sort("_row_id")
        return df_orig["session_click_count"].to_numpy().astype(np.int32)

    # Case 2: Heuristic 30-min window based on user_id and impression_time (MIND)
    if user_col in behaviors_df.columns and time_col in behaviors_df.columns and behaviors_df.schema[user_col] != pl.Null and behaviors_df.schema[time_col] != pl.Null:
        imp_clicks_expr = pl.col(clicked_col).list.len().fill_null(0) if clicked_col in behaviors_df.columns else pl.lit(0)
        df = behaviors_df.with_columns([
            imp_clicks_expr.alias("_imp_clicks"),
            pl.int_range(0, pl.len()).alias("_row_id"),
        ])
        
        df_sorted = df.sort([user_col, time_col, "_row_id"])
        
        # Identify session boundaries: time difference > max_session_gap_minutes from previous impression
        time_diff = (pl.col(time_col) - pl.col(time_col).shift(1).over(user_col)).dt.total_seconds()
        
        df_sorted = df_sorted.with_columns([
            (time_diff.is_null() | (time_diff > max_session_gap_minutes * 60))
            .cast(pl.Int32)
            .alias("_is_new_session")
        ])
        
        df_sorted = df_sorted.with_columns([
            pl.col("_is_new_session").cum_sum().over(user_col).alias("_synth_session_id")
        ])
        
        df_sorted = df_sorted.with_columns([
            (pl.col("_imp_clicks").cum_sum().over([user_col, "_synth_session_id"]) - pl.col("_imp_clicks"))
            .fill_null(0)
            .cast(pl.Int32)
            .alias("session_click_count")
        ])
        
        df_orig = df_sorted.sort("_row_id")
        return df_orig["session_click_count"].to_numpy().astype(np.int32)

    # Fallback if neither session_col nor user/time is available
    return np.zeros(n_rows, dtype=np.int32)
