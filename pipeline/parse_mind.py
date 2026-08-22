import polars as pl
from pathlib import Path
from typing import Tuple, List, Dict
import yaml

def parse_news_id(nid: str) -> int:
    if nid.startswith("N"):
        return int(nid[1:])
    return int(nid)

def parse_mind_articles(train_news_path: Path, dev_news_path: Path) -> pl.DataFrame:
    news_cols = [
        "news_id", "category", "subcategory", "title",
        "abstract", "url", "title_entities", "abstract_entities"
    ]
    seen_ids = set()
    rows = []

    for path in [train_news_path, dev_news_path]:
        if path.exists():
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.rstrip("\r\n").split("\t")
                    if not parts or not parts[0]:
                        continue
                    nid = parts[0]
                    if nid in seen_ids:
                        continue
                    seen_ids.add(nid)
                    if len(parts) < 8:
                        parts += [""] * (8 - len(parts))
                    rows.append(parts[:8])

    if not rows:
        raise FileNotFoundError(f"Neither {train_news_path} nor {dev_news_path} found.")

    raw_df = pl.DataFrame(rows, schema=news_cols, orient="row")

    articles_df = raw_df.select([
        pl.col("news_id").map_elements(parse_news_id, return_dtype=pl.Int32).alias("article_id"),
        pl.col("news_id"),
        pl.col("title").fill_null(""),
        pl.col("abstract").fill_null(""),
        pl.col("category").fill_null("unknown"),
        pl.col("subcategory").fill_null("unknown"),
    ])
    return articles_df

def parse_mind_behaviors(tsv_path: Path, split_name: str) -> pl.DataFrame:
    behavior_cols = ["impression_id", "user_id", "time", "history", "impressions"]
    rows = []
    with open(tsv_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if not parts or not parts[0]:
                continue
            if len(parts) < 5:
                parts += [""] * (5 - len(parts))
            rows.append(parts[:5])

    df = pl.DataFrame(rows, schema=behavior_cols, orient="row")

    # Parse time: format is "11/11/2019 9:05:58 AM"
    df = df.with_columns(
        pl.col("time").str.to_datetime("%m/%d/%Y %I:%M:%S %p").alias("impression_time")
    )

    def parse_imp_str(imp_str: str) -> Tuple[List[int], List[int], List[int]]:
        if not imp_str:
            return [], [], []
        inview = []
        clicked = []
        labels = []
        for item in imp_str.strip().split():
            parts = item.split("-")
            if len(parts) == 2:
                aid = parse_news_id(parts[0])
                label = int(parts[1])
                inview.append(aid)
                labels.append(label)
                if label == 1:
                    clicked.append(aid)
        return inview, clicked, labels

    def parse_hist_str(hist_str: str) -> List[int]:
        if not hist_str:
            return []
        return [parse_news_id(nid) for nid in hist_str.strip().split()]

    parsed_inview = []
    parsed_clicked = []
    parsed_labels = []
    parsed_history = []

    for hist_s, imp_s in zip(df["history"].to_list(), df["impressions"].to_list()):
        h = parse_hist_str(hist_s)
        inv, clk, lbl = parse_imp_str(imp_s)
        parsed_history.append(h)
        parsed_inview.append(inv)
        parsed_clicked.append(clk)
        parsed_labels.append(lbl)

    result_df = pl.DataFrame({
        "impression_id": df["impression_id"].cast(pl.Int64),
        "user_id": df["user_id"],
        "impression_time": df["impression_time"],
        "article_id_fixed": pl.Series(parsed_history, dtype=pl.List(pl.Int32)),
        "article_ids_inview": pl.Series(parsed_inview, dtype=pl.List(pl.Int32)),
        "article_ids_clicked": pl.Series(parsed_clicked, dtype=pl.List(pl.Int32)),
        "labels": pl.Series(parsed_labels, dtype=pl.List(pl.Int8)),
        "split": pl.Series([split_name] * len(df), dtype=pl.Utf8),
    })

    return result_df

def main():
    with open("config/mind.yaml") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["paths"]["raw_dir"])
    proc_dir = Path(config["paths"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("Parsing MIND articles (train + dev)...")
    articles_df = parse_mind_articles(
        raw_dir / "small_train/news.tsv",
        raw_dir / "small_dev/news.tsv"
    )
    articles_df.write_parquet(proc_dir / "articles.parquet")
    print(f"Saved {len(articles_df)} articles to {proc_dir / 'articles.parquet'}")

    print("Parsing MIND train behaviors...")
    train_df = parse_mind_behaviors(raw_dir / "small_train/behaviors.tsv", "train")
    train_df.write_parquet(proc_dir / "train_behaviors.parquet")
    print(f"Saved {len(train_df)} train impressions to {proc_dir / 'train_behaviors.parquet'}")

    print("Parsing MIND dev behaviors...")
    val_df = parse_mind_behaviors(raw_dir / "small_dev/behaviors.tsv", "val")
    val_df.write_parquet(proc_dir / "val_behaviors.parquet")
    print(f"Saved {len(val_df)} val impressions to {proc_dir / 'val_behaviors.parquet'}")

if __name__ == "__main__":
    main()
