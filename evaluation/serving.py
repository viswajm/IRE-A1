import argparse
import sys
import time
import os
import psutil
from pathlib import Path
from datetime import datetime
import yaml

import numpy as np
import polars as pl

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

def measure_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def measure_serving_characteristics(config_path: str, retriever_type: str = "emb", use_attention: bool = False) -> dict:
    """Measures serving memory, latency, and cost/QPS scaling."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    dataset = config["dataset"]
    print(f"\n=== Measuring Serving Characteristics for {dataset.upper()} ({retriever_type.upper()}) ===")
    
    # 1. Measure Memory
    mem_before = measure_memory_mb()
    from reranker.pipeline import TwoStagePipeline
    
    print("Loading TwoStagePipeline (index and feature stores)...")
    pipeline = TwoStagePipeline(config_path, retriever_type=retriever_type, use_attention=use_attention)
    mem_after = measure_memory_mb()
    
    pipeline_memory_mb = mem_after - mem_before
    print(f"Pipeline Memory Overhead: {pipeline_memory_mb:.2f} MB")
    
    # 2. Prepare synthetic requests
    num_requests = 1000
    print(f"Simulating {num_requests} sequential single-user impression requests...")
    
    # Sample a real history and inview from val_behaviors to make simulation realistic
    proc_dir = Path(config["paths"]["processed_dir"])
    val_df = pl.read_parquet(proc_dir / "val_behaviors.parquet")
    
    # Take the first 1000 non-empty impressions
    valid_impressions = val_df.filter(
        pl.col("article_ids_inview").list.len() > 0
    ).head(num_requests)
    
    histories = valid_impressions["article_id_fixed"].to_list()
    inviews = valid_impressions["article_ids_inview"].to_list()
    if "impression_time" in valid_impressions.columns:
        times = valid_impressions["impression_time"].to_list()
    else:
        times = [datetime.now()] * len(inviews)
        
    user_ids = valid_impressions["user_id"].to_list() if "user_id" in valid_impressions.columns else [1] * len(inviews)
    
    latencies = []
    
    # Warmup
    if len(histories) > 0:
        pipeline.score_impression(histories[0], inviews[0], times[0], user_ids[0])
        
    # Measure Latency
    for i in range(len(histories)):
        t0 = time.time()
        pipeline.score_impression(
            history=histories[i],
            inview_ids=inviews[i],
            impression_time=times[i],
            user_id=user_ids[i],
        )
        t1 = time.time()
        latencies.append((t1 - t0) * 1000.0)  # ms
        
    latencies = np.array(latencies)
    mean_latency = np.mean(latencies)
    p50_latency = np.percentile(latencies, 50)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    
    print(f"Latency stats over {len(latencies)} queries:")
    print(f"  Mean: {mean_latency:.2f} ms")
    print(f"  p50:  {p50_latency:.2f} ms")
    print(f"  p95:  {p95_latency:.2f} ms")
    print(f"  p99:  {p99_latency:.2f} ms")
    
    # 3. Cost / QPS Scaling Heuristics
    # Assume target SLA is 200ms
    target_sla_ms = 200.0
    if p99_latency < target_sla_ms:
        qps_per_core = 1000.0 / mean_latency
    else:
        qps_per_core = 1000.0 / p99_latency  # Bottlenecked heavily
        
    print(f"\nEstimated throughput per CPU core: ~{qps_per_core:.1f} QPS")
    
    # 10x Scaling argument
    # If we need 10x QPS, we just replicate the stateless pipeline pod 10 times.
    # Cost heuristic: 1 CPU core ~ $0.05/hr ~ $36/month
    target_qps = qps_per_core * 10
    cost_per_month = 10 * 36
    cost_per_1000_queries = (0.05 / 3600) / (qps_per_core / 1000)
    
    print("10x Scaling Projections:")
    print(f"  To achieve {target_qps:.1f} QPS, scale to 10 CPU cores.")
    print(f"  Estimated Infrastructure Cost: ${cost_per_month}/month")
    print(f"  Estimated Cost per 1000 queries: ${cost_per_1000_queries:.6f}")
    
    return {
        "pipeline_memory_mb": pipeline_memory_mb,
        "mean_latency_ms": mean_latency,
        "p50_latency_ms": p50_latency,
        "p95_latency_ms": p95_latency,
        "p99_latency_ms": p99_latency,
        "qps_per_core": qps_per_core,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    parser.add_argument("--retriever", choices=["bm25", "emb", "hybrid"], default="emb")
    parser.add_argument("--use_attention", action="store_true", help="Include attention scorer in pipeline")
    args = parser.parse_args()
    
    config_path = f"config/{args.dataset}.yaml"
    measure_serving_characteristics(config_path, args.retriever)
    measure_serving_characteristics(config_path, args.retriever, use_attention=args.use_attention)

if __name__ == "__main__":
    main()
