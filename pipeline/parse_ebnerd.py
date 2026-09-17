import sys
from pathlib import Path
import polars as pl
import yaml

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.utils._behaviors import (
    ebnerd_from_path,
    truncate_history,
    create_binary_labels_column,
)
from ebrec.utils._constants import (
    DEFAULT_ARTICLE_ID_COL,
    DEFAULT_IMPRESSION_ID_COL,
    DEFAULT_USER_COL,
    DEFAULT_IMPRESSION_TIMESTAMP_COL,
    DEFAULT_HISTORY_ARTICLE_ID_COL,
    DEFAULT_INVIEW_ARTICLES_COL,
    DEFAULT_CLICKED_ARTICLES_COL,
    DEFAULT_LABELS_COL,
)

def parse_ebnerd_articles(raw_articles_path: Path) -> pl.DataFrame:
    df = pl.read_parquet(raw_articles_path)
    cols_to_select = [
        pl.col(DEFAULT_ARTICLE_ID_COL).cast(pl.Int32).alias("article_id"),
        pl.col("title").fill_null(""),
        pl.col("subtitle").fill_null("").alias("abstract") if "subtitle" in df.columns else pl.lit("").alias("abstract"),
        pl.col("category_str").fill_null("unknown").alias("category") if "category_str" in df.columns else pl.lit("unknown").alias("category"),
    ]
    if "subcategory" in df.columns:
        cols_to_select.append(pl.col("subcategory"))
    if "published_time" in df.columns:
        cols_to_select.append(pl.col("published_time"))

    articles_df = df.select(cols_to_select)
    return articles_df

def parse_ebnerd_behaviors(split_dir: Path, split_name: str, history_max_len: int = 30) -> pl.DataFrame:
    split_dir = Path(split_dir)
    # Use ebrec official loader which joins history.parquet and behaviors.parquet
    df = ebnerd_from_path(
        path=split_dir,
        history_size=history_max_len,
    )

    if DEFAULT_HISTORY_ARTICLE_ID_COL in df.columns:
        df = truncate_history(df, column=DEFAULT_HISTORY_ARTICLE_ID_COL, history_size=history_max_len)
    else:
        df = df.with_columns(pl.lit([]).cast(pl.List(pl.Int32)).alias(DEFAULT_HISTORY_ARTICLE_ID_COL))

    # Standardize column names
    rename_dict = {}
    if DEFAULT_IMPRESSION_TIMESTAMP_COL in df.columns:
        rename_dict[DEFAULT_IMPRESSION_TIMESTAMP_COL] = "impression_time"
    if DEFAULT_HISTORY_ARTICLE_ID_COL in df.columns:
        rename_dict[DEFAULT_HISTORY_ARTICLE_ID_COL] = "article_id_fixed"
    if DEFAULT_INVIEW_ARTICLES_COL in df.columns:
        rename_dict[DEFAULT_INVIEW_ARTICLES_COL] = "article_ids_inview"
    if DEFAULT_CLICKED_ARTICLES_COL in df.columns:
        rename_dict[DEFAULT_CLICKED_ARTICLES_COL] = "article_ids_clicked"
    if DEFAULT_IMPRESSION_ID_COL in df.columns:
        rename_dict[DEFAULT_IMPRESSION_ID_COL] = "impression_id"
    if DEFAULT_USER_COL in df.columns:
        rename_dict[DEFAULT_USER_COL] = "user_id"

    df = df.rename(rename_dict)
    
    if DEFAULT_LABELS_COL in df.columns:
        df = df.rename({DEFAULT_LABELS_COL: "labels"})
    elif "labels" not in df.columns:
        df = create_binary_labels_column(
            df,
            inview_col="article_ids_inview",
            clicked_col="article_ids_clicked"
        )

    # Cast types consistently
    df = df.with_columns([
        pl.col("impression_id").cast(pl.Int64),
        pl.col("article_id_fixed").cast(pl.List(pl.Int32)),
        pl.col("article_ids_inview").cast(pl.List(pl.Int32)),
        pl.col("article_ids_clicked").cast(pl.List(pl.Int32)),
        pl.col("labels").cast(pl.List(pl.Int8)),
        pl.lit(split_name).alias("split"),
    ])

    return df

def main():
    with open("config/ebnerd.yaml") as f:
        config = yaml.safe_load(f)

    raw_articles = Path(config["raw_files"]["articles_parquet"])
    train_dir = Path(config["raw_files"]["train_dir"])
    val_dir = Path(config["raw_files"]["val_dir"])
    proc_dir = Path(config["paths"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parsing EB-NeRD articles from {raw_articles}...")
    articles_df = parse_ebnerd_articles(raw_articles)
    articles_df.write_parquet(proc_dir / "articles.parquet")
    print(f"Saved {len(articles_df)} articles to {proc_dir / 'articles.parquet'}")

    print(f"Parsing EB-NeRD train behaviors from {train_dir}...")
    train_df = parse_ebnerd_behaviors(train_dir, "train")
    train_df.write_parquet(proc_dir / "train_behaviors.parquet")
    print(f"Saved {len(train_df)} train impressions to {proc_dir / 'train_behaviors.parquet'}")

    print(f"Parsing EB-NeRD val behaviors from {val_dir}...")
    val_df = parse_ebnerd_behaviors(val_dir, "val")
    val_df.write_parquet(proc_dir / "val_behaviors.parquet")
    print(f"Saved {len(val_df)} val impressions to {proc_dir / 'val_behaviors.parquet'}")

if __name__ == "__main__":
    main()
