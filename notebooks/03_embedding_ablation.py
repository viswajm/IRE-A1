import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))

import json
import time
import numpy as np
import polars as pl
import yaml
import faiss

from ebrec.utils._decay import exponential_decay_weights
from evaluation.slicing import DatasetSlicer

def run_embedding_ablation(dataset: str = "mind", max_impressions: int = 3000):
    config_path = f"config/{dataset}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    proc_dir = Path(config["paths"]["processed_dir"])
    index_dir = Path(f"data/index/{dataset}_faiss")

    index = faiss.read_index(str(index_dir / "index.bin"))
    article_ids = np.load(index_dir / "article_ids.npy")
    embeddings = np.load(index_dir / "embeddings.npy")
    global_mean = np.load(index_dir / "global_mean.npy")
    article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(article_ids)}

    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet").head(max_impressions)
    slicer = DatasetSlicer(proc_dir)

    lambdas = [0.0, 0.1, 0.5, 0.9]  # 0.0 represents uniform mean
    ks = [50, 100, 200]
    ablation_results = {}

    print(f"\n=== Running Embedding Ablation on {dataset.upper()} ({len(val_df)} impressions) ===")
    for lam in lambdas:
        hits_overall = {k: 0 for k in ks}
        hits_cold = {k: 0 for k in ks}
        hits_warm = {k: 0 for k in ks}

        tot_clicked_overall = 0
        tot_clicked_cold = 0
        tot_clicked_warm = 0

        t0 = time.time()
        for row in val_df.iter_rows(named=True):
            history = row["article_id_fixed"]
            clicked = set(row["article_ids_clicked"])
            if not clicked:
                continue

            valid_vecs = [embeddings[article_id_to_idx[aid]] for aid in history if aid in article_id_to_idx]
            if not valid_vecs:
                user_vec = global_mean.copy()
            elif lam == 0.0:
                # Uniform mean
                user_vec = np.mean(valid_vecs, axis=0)
            else:
                n = len(valid_vecs)
                w = exponential_decay_weights(n=n, lambda_factor=lam, ascending=True)[-n:]
                user_vec = np.average(valid_vecs, axis=0, weights=w)

            norm = np.linalg.norm(user_vec)
            if norm < 1e-7 or not np.isfinite(norm):
                user_vec = global_mean.copy()
            else:
                user_vec = (user_vec / norm).astype(np.float32)

            # Retrieve top-K
            q = user_vec.reshape(1, -1)
            _, ind = index.search(q, max(ks))
            cands = [article_ids[i] for i in ind[0]]

            user_slice = slicer.get_user_slice(row["user_id"])

            for k in ks:
                h = len(set(cands[:k]).intersection(clicked))
                hits_overall[k] += h
                if user_slice == "cold":
                    hits_cold[k] += h
                elif user_slice == "warm":
                    hits_warm[k] += h

            tot_clicked_overall += len(clicked)
            if user_slice == "cold":
                tot_clicked_cold += len(clicked)
            elif user_slice == "warm":
                tot_clicked_warm += len(clicked)

        elapsed = time.time() - t0
        r_overall = {f"recall@{k}": hits_overall[k] / tot_clicked_overall if tot_clicked_overall > 0 else 0.0 for k in ks}
        r_cold = {f"recall@{k}": hits_cold[k] / tot_clicked_cold if tot_clicked_cold > 0 else 0.0 for k in ks}
        r_warm = {f"recall@{k}": hits_warm[k] / tot_clicked_warm if tot_clicked_warm > 0 else 0.0 for k in ks}

        key = f"lambda_{lam}"
        ablation_results[key] = {
            "lambda": lam,
            "overall": r_overall,
            "cold": r_cold,
            "warm": r_warm,
            "time_sec": elapsed,
        }
        print(f"  Lambda={lam} -> Overall R@50: {r_overall['recall@50']:.4f} | Cold R@50: {r_cold['recall@50']:.4f} | Warm R@50: {r_warm['recall@50']:.4f}")

    out_path = Path(f"outputs/evaluation/{dataset}_emb_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(ablation_results, f, indent=2)
    print(f"Saved embedding ablation results to {out_path}")

if __name__ == "__main__":
    run_embedding_ablation("mind", max_impressions=2000)
