import argparse
import sys
import yaml
import time
from pathlib import Path
import numpy as np
import polars as pl
import tensorflow as tf

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.models.newsrec.dataloader import NRMSDataLoader
from ebrec.utils._behaviors import truncate_history


def load_behaviors(path: Path, history_size: int = 30) -> pl.DataFrame:
    df = pl.read_parquet(path)
    if "article_id_fixed" in df.columns:
        df = df.with_columns(
            pl.col("article_id_fixed").alias("article_id_history")
        )
    # Truncate history
    df = df.pipe(
        truncate_history,
        column="article_id_history",
        history_size=history_size,
        padding_value=0,
        enable_warning=False,
    )
    return df


def encode_with_nrms_scorer(
    config_path: str,
    split: str = "train",
) -> Path:
    """Load trained NRMSDocVec scorer, score each impression's candidates."""
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    index_dir = Path(config["paths"]["index_dir"]).parent / f"{dataset}_faiss"
    model_dir = Path(config.get("reranker", {}).get("model_dir", "data/models"))
    model_save_dir = model_dir / f"{dataset}_nrms"
    scorer_path = model_save_dir / "scorer"
    
    if not scorer_path.exists():
        raise FileNotFoundError(
            f"NRMS scorer not found at {scorer_path}. Run 'make baseline' first."
        )

    print(f"\n[{dataset.upper()}] Loading NRMS scorer from {scorer_path}...")
    # Load the Keras SavedModel
    scorer = tf.keras.models.load_model(scorer_path)
    
    print("Loading article embeddings...")
    embeddings = np.load(index_dir / "embeddings.npy")
    article_ids = np.load(index_dir / "article_ids.npy")
    
    # Create dictionary mapping article_id to its embedding vector
    article_dict = {
        int(aid): emb for aid, emb in zip(article_ids, embeddings)
    }
    # Add dummy zero embedding for unknown/padding
    article_dict[0] = np.zeros(embeddings.shape[1], dtype=np.float32)

    HISTORY_SIZE = int(config.get("embeddings", {}).get("history_max_len", 30))
    
    behaviors_path = proc_dir / f"{split}_behaviors.parquet"
    print(f"Loading {split} behaviors from {behaviors_path}...")
    df_behaviors = load_behaviors(behaviors_path, history_size=HISTORY_SIZE)
    
    # Filter out empty impressions
    df_behaviors = df_behaviors.filter(pl.col("article_ids_inview").list.len() > 0)
    
    # Ensure labels column exists for dataloader (even though we just predict)
    df_behaviors = df_behaviors.with_columns(
        pl.col("article_ids_inview").list.eval(pl.element() * 0).alias("labels")
    )
    
    print(f"Initializing NRMSDataLoader for {len(df_behaviors)} impressions...")
    dataloader = NRMSDataLoader(
        behaviors=df_behaviors,
        article_dict=article_dict,
        unknown_representation="zeros",
        history_column="article_id_history",
        eval_mode=True,
        batch_size=64,
    )
    
    print("Scoring candidates (this may take a while)...")
    t0 = time.time()
    flat_scores = scorer.predict(dataloader)
    print(f"Scoring complete in {time.time() - t0:.2f}s")
    
    # Group flat scores back into lists per impression
    from ebrec.utils._behaviors import add_prediction_scores
    df_behaviors = add_prediction_scores(df_behaviors, flat_scores.tolist())
    
    # Extract the score lists as a numpy object array
    scores_lists = [np.array(s, dtype=np.float32) for s in df_behaviors["scores"].to_list()]
    scores_array = np.array(scores_lists, dtype=object)
    
    out_file = proc_dir / f"{split}_nrms_scores.npy"
    np.save(out_file, scores_array)
    print(f"Saved {len(scores_array)} per-impression score lists to {out_file}")
    
    return out_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    parser.add_argument("--mode", type=str, default="encode")
    args = parser.parse_args()
    
    config_path = f"config/{args.dataset}.yaml"
    
    # In Option 2, the 'attention' target just runs encoding (inference).
    # Training is handled by baseline_nrms.py
    encode_with_nrms_scorer(config_path, split="train")
    encode_with_nrms_scorer(config_path, split="val")

if __name__ == "__main__":
    main()
