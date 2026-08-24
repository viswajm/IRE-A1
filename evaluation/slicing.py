from pathlib import Path
from typing import Dict, List, Set
import polars as pl

class DatasetSlicer:
    def __init__(self, processed_dir: Path):
        self.processed_dir = Path(processed_dir)
        self.user_warmth = self._load_warmth()
        self.head_articles, self.tail_articles = self._load_article_slices()

    def _load_warmth(self) -> Dict[str, str]:
        warmth_path = self.processed_dir / "user_warmth.parquet"
        if not warmth_path.exists():
            return {}
        df = pl.read_parquet(warmth_path)
        return dict(zip(df["user_id"].to_list(), df["warmth"].to_list()))

    def _load_article_slices(self) -> (Set[int], Set[int]):
        slices_path = self.processed_dir / "slices.parquet"
        if not slices_path.exists():
            return set(), set()
        df = pl.read_parquet(slices_path)
        head = set(df.filter(pl.col("head_tail_label") == "head")["article_id"].to_list())
        tail = set(df.filter(pl.col("head_tail_label") == "tail")["article_id"].to_list())
        return head, tail

    def get_user_slice(self, user_id: str) -> str:
        return self.user_warmth.get(user_id, "cold")

    def has_head_article(self, inview_ids: List[int]) -> bool:
        return bool(any(aid in self.head_articles for aid in inview_ids))

    def has_tail_article(self, inview_ids: List[int]) -> bool:
        return bool(any(aid in self.tail_articles for aid in inview_ids))
