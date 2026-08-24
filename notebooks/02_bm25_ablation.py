import json
import time
from pathlib import Path
import numpy as np
import polars as pl
import yaml
import bm25s

def run_bm25_ablation(dataset: str = "mind", max_impressions: int = 3000):
    config_path = f"config/{dataset}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    proc_dir = Path(config["paths"]["processed_dir"])
    articles_df = pl.read_parquet(proc_dir / "articles.parquet")
    article_ids = articles_df["article_id"].to_numpy().astype(np.int64)
    titles = articles_df["title"].fill_null("").to_list()
    abstracts = articles_df["abstract"].fill_null("").to_list()
    corpus = [f"{t} {a}".strip() for t, a in zip(titles, abstracts)]

    stopwords = config["bm25"]["stopwords"]
    stopwords_param = stopwords if stopwords != "none" else None
    corpus_tokens = bm25s.tokenize(corpus, stopwords=stopwords_param)

    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet").head(max_impressions)
    title_lookup = dict(zip(articles_df["article_id"].to_list(), titles))

    k1_values = [1.2, 1.5, 2.0]
    history_lens = [1, 3, 5, 10]
    ks = [50, 100, 200]

    ablation_results = {}

    print(f"\n=== Running BM25 Ablation on {dataset.upper()} ({len(val_df)} impressions) ===")
    for k1 in k1_values:
        print(f"Building BM25 with k1={k1}, b=0.75...")
        model = bm25s.BM25(k1=k1, b=0.75)
        model.index(corpus_tokens)

        for h_len in history_lens:
            hits_at_k = {k: 0 for k in ks}
            total_clicked = 0
            t0 = time.time()

            for row in val_df.iter_rows(named=True):
                hist = row["article_id_fixed"][-h_len:] if row["article_id_fixed"] else []
                clicked = set(row["article_ids_clicked"])
                if not clicked:
                    continue

                q_titles = [title_lookup[aid] for aid in hist if aid in title_lookup and title_lookup[aid]]
                query = " ".join(q_titles).strip()
                if not query:
                    continue

                q_tokens = bm25s.tokenize([query], stopwords=stopwords_param)
                res, _ = model.retrieve(q_tokens, k=max(ks))
                cands = [article_ids[i] for i in res[0]]

                for k in ks:
                    hits_at_k[k] += len(set(cands[:k]).intersection(clicked))
                total_clicked += len(clicked)

            elapsed = time.time() - t0
            recalls = {f"recall@{k}": hits_at_k[k] / total_clicked if total_clicked > 0 else 0.0 for k in ks}
            key = f"k1_{k1}_history_{h_len}"
            ablation_results[key] = {
                "k1": k1,
                "history_len": h_len,
                "recalls": recalls,
                "time_sec": elapsed,
            }
            print(f"  k1={k1}, history={h_len} -> R@50: {recalls['recall@50']:.4f}, R@100: {recalls['recall@100']:.4f}, R@200: {recalls['recall@200']:.4f}")

    out_path = Path(f"outputs/evaluation/{dataset}_bm25_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(ablation_results, f, indent=2)
    print(f"Saved BM25 ablation results to {out_path}")

if __name__ == "__main__":
    run_bm25_ablation("mind", max_impressions=2000)
