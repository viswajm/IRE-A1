import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np
import polars as pl
import yaml
import faiss
import torch
from sentence_transformers import SentenceTransformer

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.utils._articles import load_article_id_embeddings

def build_ebnerd_embeddings(config: Dict[str, Any], index_dir: Path):
    proc_dir = Path(config["paths"]["processed_dir"])
    bert_path = Path(config["raw_files"]["bert_embeddings"])
    articles_df = pl.read_parquet(proc_dir / "articles.parquet")

    print(f"[EB-NeRD] Loading precomputed BERT embeddings from {bert_path}...")
    emb_df = pl.read_parquet(bert_path)
    emb_col = emb_df.columns[1]
    emb_lookup = dict(zip(emb_df["article_id"].to_list(), [np.array(v, dtype=np.float32) for v in emb_df[emb_col].to_list()]))

    article_ids = []
    emb_list = []
    d = config["embeddings"]["dimension"]
    zero_vec = np.zeros(d, dtype=np.float32)

    # --- Phase 1 instrumentation: count missing BERT embeddings ---
    missing = 0
    total = 0

    for aid in articles_df["article_id"].to_list():
        total += 1
        vec = emb_lookup.get(aid)
        if vec is None:
            missing += 1
            vec = zero_vec
        article_ids.append(aid)
        emb_list.append(vec)

    print(f"[embedding_indexer] {missing}/{total} articles ({100*missing/total:.1f}%) had no BERT embedding")

    emb_matrix = np.array(emb_list, dtype=np.float32)
    print(f"[EB-NeRD] Embedding matrix shape: {emb_matrix.shape}")

    # Mean-centering fix: subtract corpus mean before L2 normalization to resolve BERT embedding anisotropy
    valid_mask = np.linalg.norm(emb_matrix, axis=1) > 1e-7
    if valid_mask.sum() > 0:
        corpus_mean = np.mean(emb_matrix[valid_mask], axis=0, keepdims=True)
        emb_matrix[valid_mask] = emb_matrix[valid_mask] - corpus_mean
        print(f"[embedding_indexer] Mean-centered {int(valid_mask.sum())}/{len(emb_matrix)} valid article embeddings")

    # L2-normalize centered embeddings
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_matrix = emb_matrix / norms

    # Compute global mean over normalized centered embeddings for cold start fallback
    global_mean = np.mean(emb_matrix[valid_mask], axis=0)
    global_mean /= (np.linalg.norm(global_mean) + 1e-9)
    print(f"[embedding_indexer] Global mean computed from {int(valid_mask.sum())}/{len(emb_matrix)} valid embeddings")

    # Build FAISS exact inner-product index
    index = faiss.IndexFlatIP(d)
    index.add(emb_matrix)

    # Persist
    faiss.write_index(index, str(index_dir / "index.bin"))
    np.save(index_dir / "article_ids.npy", np.array(article_ids, dtype=np.int64))
    np.save(index_dir / "embeddings.npy", emb_matrix)
    np.save(index_dir / "global_mean.npy", global_mean)

    print(f"[EB-NeRD] FAISS index ({index.ntotal} vectors) saved to {index_dir}")

def build_mind_embeddings(config: Dict[str, Any], index_dir: Path):
    proc_dir = Path(config["paths"]["processed_dir"])
    articles_df = pl.read_parquet(proc_dir / "articles.parquet")

    model_name = config["embeddings"]["model_name"]
    batch_size = config["embeddings"]["batch_size"]
    d = config["embeddings"]["dimension"]

    print(f"[MIND] Generating embeddings with {model_name} on {len(articles_df)} articles...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MIND] Using device: {device}")
    model = SentenceTransformer(model_name, device=device)

    # Combine title + abstract
    titles = articles_df["title"].fill_null("").to_list()
    abstracts = articles_df["abstract"].fill_null("").to_list()
    texts = [f"{t} {a}".strip() or "News Article" for t, a in zip(titles, abstracts)]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    article_ids = articles_df["article_id"].to_numpy().astype(np.int64)

    # Global mean
    global_mean = np.mean(embeddings, axis=0)
    global_mean /= (np.linalg.norm(global_mean) + 1e-9)

    # Build FAISS index
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    # Persist
    faiss.write_index(index, str(index_dir / "index.bin"))
    np.save(index_dir / "article_ids.npy", article_ids)
    np.save(index_dir / "embeddings.npy", embeddings)
    np.save(index_dir / "global_mean.npy", global_mean)

    print(f"[MIND] FAISS index ({index.ntotal} vectors) saved to {index_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    args = parser.parse_args()

    config_map = {
        "mind": "config/mind.yaml",
        "ebnerd": "config/ebnerd.yaml",
    }
    config_path = config_map[args.dataset]
    with open(config_path) as f:
        config = yaml.safe_load(f)

    index_dir = Path(f"data/index/{args.dataset}_faiss")
    index_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "ebnerd":
        build_ebnerd_embeddings(config, index_dir)
    else:
        build_mind_embeddings(config, index_dir)

if __name__ == "__main__":
    main()
