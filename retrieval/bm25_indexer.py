import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
import yaml
import bm25s

def build_bm25_index(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    index_dir = Path(f"data/index/{dataset}_bm25")
    index_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Building BM25 Index for {dataset.upper()} ===")
    articles_df = pl.read_parquet(proc_dir / "articles.parquet")
    print(f"Loaded {len(articles_df)} articles.")

    article_ids = articles_df["article_id"].to_numpy().astype(np.int64)
    titles = articles_df["title"].fill_null("").to_list()
    abstracts = articles_df["abstract"].fill_null("").to_list()

    # Concatenate title and abstract
    corpus = [f"{t} {a}".strip() for t, a in zip(titles, abstracts)]

    stopwords = config["bm25"]["stopwords"]
    print(f"Tokenizing corpus ({len(corpus)} documents, stopwords={stopwords})...")
    corpus_tokens = bm25s.tokenize(corpus, stopwords=stopwords if stopwords != "none" else None)

    k1 = config["bm25"]["k1"]
    b = config["bm25"]["b"]
    print(f"Indexing with BM25 (k1={k1}, b={b})...")
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(corpus_tokens)

    # Save index
    retriever.save(str(index_dir), corpus=None)
    np.save(index_dir / "article_ids.npy", article_ids)

    # Save article_id to row index mapping
    article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(article_ids)}
    with open(index_dir / "article_id_to_idx.json", "w") as f:
        json.dump(article_id_to_idx, f)

    print(f"BM25 index successfully saved to {index_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    args = parser.parse_args()

    config_map = {
        "mind": "config/mind.yaml",
        "ebnerd": "config/ebnerd.yaml",
    }
    build_bm25_index(config_map[args.dataset])

if __name__ == "__main__":
    main()
