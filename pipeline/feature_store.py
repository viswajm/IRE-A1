import polars as pl
from pathlib import Path
from typing import Optional, Union, Dict, Any
import yaml

ARTICLE_SCHEMA = {
    "article_id": [pl.Int32, pl.Int64],
    "title": [pl.Utf8, pl.String],
    "abstract": [pl.Utf8, pl.String, pl.Null],
    "category": [pl.Utf8, pl.String],
    "subcategory": [pl.Utf8, pl.String, pl.Null],
}

BEHAVIOR_SCHEMA = {
    "impression_id": [pl.Int64, pl.Int32],
    "user_id": [pl.Utf8, pl.String],
    "impression_time": [pl.Datetime],
    "article_id_fixed": [pl.List(pl.Int32), pl.List(pl.Int64)],
    "article_ids_inview": [pl.List(pl.Int32), pl.List(pl.Int64)],
}

class FeatureStore:
    def __init__(self, config_path: Union[str, Path]):
        config_path = Path(config_path)
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.dataset = self.config["dataset"]
        self.processed_dir = Path(self.config["paths"]["processed_dir"])
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def save_articles(self, df: pl.DataFrame, filename: str = "articles.parquet") -> Path:
        assert "split" not in df.columns, "articles table must not have a 'split' column"
        assert "title" in df.columns, "articles table missing 'title' column"
        assert "article_id" in df.columns, "articles table missing 'article_id' column"
        out_path = self.processed_dir / filename
        df.write_parquet(out_path)
        print(f"[{self.dataset}] Saved articles: {len(df)} rows -> {out_path}")
        return out_path

    def load_articles(self, filename: str = "articles.parquet") -> pl.DataFrame:
        path = self.processed_dir / filename
        return pl.read_parquet(path)

    def save_behaviors(self, df: pl.DataFrame, split: str) -> Path:
        assert "impression_id" in df.columns, "behaviors table missing 'impression_id'"
        assert "article_ids_inview" in df.columns, "behaviors table missing 'article_ids_inview'"
        assert "article_id_fixed" in df.columns, "behaviors table missing 'article_id_fixed'"
        filename = f"{split}_behaviors.parquet"
        out_path = self.processed_dir / filename
        df.write_parquet(out_path)
        print(f"[{self.dataset}] Saved {split} behaviors: {len(df)} rows -> {out_path}")
        return out_path

    def load_behaviors(self, split: str) -> pl.DataFrame:
        path = self.processed_dir / f"{split}_behaviors.parquet"
        return pl.read_parquet(path)

    def save_slices(self, df: pl.DataFrame) -> Path:
        out_path = self.processed_dir / "slices.parquet"
        df.write_parquet(out_path)
        print(f"[{self.dataset}] Saved slices -> {out_path}")
        return out_path

    def load_slices(self) -> pl.DataFrame:
        return pl.read_parquet(self.processed_dir / "slices.parquet")

    def save_user_warmth(self, df: pl.DataFrame) -> Path:
        out_path = self.processed_dir / "user_warmth.parquet"
        df.write_parquet(out_path)
        print(f"[{self.dataset}] Saved user warmth -> {out_path}")
        return out_path

    def load_user_warmth(self) -> pl.DataFrame:
        return pl.read_parquet(self.processed_dir / "user_warmth.parquet")
