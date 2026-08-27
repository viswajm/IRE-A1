import polars as pl
from pathlib import Path
import yaml

def verify_temporal_boundary(train_df: pl.DataFrame, val_df: pl.DataFrame, dataset_name: str):
    max_train_time = train_df["impression_time"].max()
    min_val_time = val_df["impression_time"].min()
    print(f"[{dataset_name}] Max train time: {max_train_time} | Min val time: {min_val_time}")
    if max_train_time <= min_val_time:
        print(f"[{dataset_name}] Temporal split boundary verified: train time < val time.")
    else:
        # Check if timestamps overlap and log clearly
        overlap_count = val_df.filter(pl.col("impression_time") < max_train_time).height
        print(f"[{dataset_name}] Warning: {overlap_count} val impressions have timestamps < max train time.")

def compute_user_warmth(train_df: pl.DataFrame, cold_thresh: int = 3, warm_thresh: int = 10) -> pl.DataFrame:
    # Fix S5: warmth is based on total training impressions per user (how many times they appeared
    # in training), not on the history length at their first impression. The old approach using
    # article_id_fixed.list.len().first() measured cold-start proxy wrongly: a user who appeared
    # in many training impressions but had a short history at their *first* impression was
    # classified as cold despite being a high-engagement user.
    warmth_df = train_df.group_by("user_id").agg([
        pl.count().alias("impression_count")
    ]).with_columns([
        pl.when(pl.col("impression_count") <= cold_thresh)
        .then(pl.lit("cold"))
        .when(pl.col("impression_count") > warm_thresh)
        .then(pl.lit("warm"))
        .otherwise(pl.lit("mid"))
        .alias("warmth")
    ])
    return warmth_df

def compute_item_slices(train_df: pl.DataFrame, head_q: float = 0.80, tail_q: float = 0.20) -> pl.DataFrame:
    # Click counts derived exclusively from train_behaviors
    clicked_series = train_df["article_ids_clicked"].explode().drop_nulls()
    click_counts = clicked_series.value_counts()
    click_counts = click_counts.rename({
        click_counts.columns[0]: "article_id",
        click_counts.columns[1]: "train_click_count"
    })

    head_thresh = click_counts["train_click_count"].quantile(head_q)
    tail_thresh = click_counts["train_click_count"].quantile(tail_q)

    print(f"Slice thresholds: Tail <= {tail_thresh:.1f} clicks, Head >= {head_thresh:.1f} clicks")

    slices_df = click_counts.with_columns([
        pl.when(pl.col("train_click_count") >= head_thresh)
        .then(pl.lit("head"))
        .when(pl.col("train_click_count") <= tail_thresh)
        .then(pl.lit("tail"))
        .otherwise(pl.lit("mid"))
        .alias("head_tail_label")
    ])
    return slices_df

def process_dataset(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    proc_dir = Path(config["paths"]["processed_dir"])
    dataset = config["dataset"]
    print(f"\n=== Processing Slices & Warmth for {dataset.upper()} ===")

    train_df = pl.read_parquet(proc_dir / "train_behaviors.parquet")
    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")

    verify_temporal_boundary(train_df, val_df, dataset)

    # Compute warmth from train data only
    warmth_df = compute_user_warmth(
        train_df,
        cold_thresh=config["evaluation"]["slice_cold_threshold"],
        warm_thresh=config["evaluation"]["slice_warm_threshold"],
    )
    warmth_df.write_parquet(proc_dir / "user_warmth.parquet")
    print(f"Saved {len(warmth_df)} user warmth profiles to {proc_dir / 'user_warmth.parquet'}")

    # Compute item popularity head/tail slices from train data only
    slices_df = compute_item_slices(
        train_df,
        head_q=config["evaluation"]["slice_head_quantile"],
        tail_q=config["evaluation"]["slice_tail_quantile"],
    )
    slices_df.write_parquet(proc_dir / "slices.parquet")
    print(f"Saved {len(slices_df)} article slice labels to {proc_dir / 'slices.parquet'}")

def main():
    process_dataset("config/mind.yaml")
    process_dataset("config/ebnerd.yaml")

if __name__ == "__main__":
    main()
