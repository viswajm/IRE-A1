import argparse
import sys
import os
import gc
import yaml
from pathlib import Path
import datetime as dt

import polars as pl
import numpy as np
import tensorflow as tf

# Ensure project root and src/ are in sys.path
root_dir = Path(__file__).resolve().parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from ebrec.utils._behaviors import (
    create_binary_labels_column,
    sampling_strategy_wu2019,
    add_prediction_scores,
    truncate_history,
)
from ebrec.utils._python import rank_predictions_by_score
from ebrec.models.newsrec.dataloader import NRMSDataLoaderPretransform, NRMSDataLoader
from ebrec.models.newsrec.model_config import hparams_nrms_docvec
from ebrec.models.newsrec.nrms_docvec import NRMSDocVec
from ebrec.evaluation import MetricEvaluator, AucScore, NdcgScore, MrrScore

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

def run_baseline(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    dataset = config["dataset"]
    print(f"\n=== Reproducing NRMSDocVec Baseline for {dataset.upper()} ===")
    
    proc_dir = Path(config["paths"]["processed_dir"])
    index_dir = Path(config["paths"]["index_dir"]).parent / f"{dataset}_faiss"
    
    # 1. Load Embeddings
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
    BATCH_SIZE_TRAIN = 64
    BATCH_SIZE_VAL = 64
    EPOCHS = 5
    
    # Configure model
    hparams_nrms_docvec.history_size = HISTORY_SIZE
    hparams_nrms_docvec.title_size = embeddings.shape[1]
    
    # Optional: adjust dense layers based on config if provided, else keep default [512,512,512]
    if "attention_layers" in config:
        # Just an example mapping, we'll keep the default if not heavily tuned
        pass
    
    # 2. Prepare Data
    print("Loading train behaviors...")
    df_train = load_behaviors(proc_dir / "train_behaviors.parquet", history_size=HISTORY_SIZE)
    # Require clicks for training
    df_train = df_train.filter(pl.col("article_ids_clicked").list.len() > 0)
    df_train = df_train.pipe(
        sampling_strategy_wu2019,
        npratio=4,
        shuffle=True,
        with_replacement=True,
        seed=42,
    )
    if "labels" in df_train.columns:
        df_train = df_train.drop("labels")
    df_train = df_train.pipe(create_binary_labels_column)
    
    print("Loading val behaviors...")
    df_val = load_behaviors(proc_dir / "val_behaviors.parquet", history_size=HISTORY_SIZE)
    # Filter out empty impressions
    df_val = df_val.filter(pl.col("article_ids_inview").list.len() > 0)
    # Ensure labels column exists for validation
    if "labels" in df_val.columns:
        df_val = df_val.drop("labels")
    df_val = df_val.with_columns(
        pl.col("article_ids_inview").list.eval(pl.element() * 0).alias("labels")
    )
    
    print("Init DataLoaders...")
    train_dataloader = NRMSDataLoader(
        behaviors=df_train,
        article_dict=article_dict,
        unknown_representation="zeros",
        history_column="article_id_history",
        eval_mode=False,
        batch_size=BATCH_SIZE_TRAIN,
    )
    
    val_dataloader = NRMSDataLoader(
        behaviors=df_val,
        article_dict=article_dict,
        unknown_representation="zeros",
        history_column="article_id_history",
        eval_mode=True,
        batch_size=BATCH_SIZE_VAL,
    )
    
    # 3. Model Training
    print("Building NRMSDocVec...")
    model = NRMSDocVec(hparams=hparams_nrms_docvec, seed=42)
    
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2)
    
    print("Training...")
    model.model.fit(
        train_dataloader,
        epochs=EPOCHS,
        callbacks=[early_stopping],
    )
    
    # 4. Evaluation
    print("Predicting on validation set...")
    scores = model.scorer.predict(val_dataloader)
    
    df_val = add_prediction_scores(df_val, scores.tolist())
    
    # We need true labels for evaluation
    # Compute true binary labels based on article_ids_clicked
    # But wait, df_val doesn't have create_binary_labels_column applied because it evaluates all inview
    # Let's manually construct binary labels
    inview = df_val["article_ids_inview"].to_list()
    clicked = df_val["article_ids_clicked"].to_list()
    true_labels = []
    for inv, clk in zip(inview, clicked):
        if clk is None:
            clk = []
        clk_set = set(clk)
        true_labels.append(np.array([1 if x in clk_set else 0 for x in inv]))
        
    predictions = [np.array(s) for s in df_val["scores"].to_list()]
    
    metrics = MetricEvaluator(
        labels=true_labels,
        predictions=predictions,
        metric_functions=[AucScore(), MrrScore(), NdcgScore(k=5), NdcgScore(k=10)],
    )
    print("Evaluating metrics...")
    eval_res = metrics.evaluate()
    
    print("\n--- NRMS Baseline Results ---")
    for metric, val in eval_res.evaluations.items():
        print(f"{metric.upper()}: {val:.4f}")
        
    # Save predictions
    out_file = proc_dir / "val_nrms_predictions.npy"
    np.save(out_file, np.array(predictions, dtype=object))
    print(f"Saved predictions to {out_file}")

    # Save model weights and scorer
    model_dir = Path(config.get("reranker", {}).get("model_dir", "data/models"))
    model_save_dir = model_dir / f"{dataset}_nrms"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving model weights to {model_save_dir}")
    model.model.save_weights(model_save_dir / "model.weights.h5")
    model.scorer.save(model_save_dir / "scorer")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    args = parser.parse_args()
    
    config_path = f"config/{args.dataset}.yaml"
    run_baseline(config_path)

if __name__ == "__main__":
    main()
