import sys

def test_imports():
    print("Testing ebrec core imports...")
    from ebrec.evaluation import MetricEvaluator, AucScore, MrrScore, NdcgScore
    from ebrec.evaluation import IntralistDiversity, Novelty, Coverage
    from ebrec.utils._decay import exponential_decay_weights
    from ebrec.utils._python import write_submission_file, rank_predictions_by_score, write_json_file
    from ebrec.utils._constants import DEFAULT_IMPRESSION_ID_COL, DEFAULT_USER_COL
    from ebrec.utils._behaviors import create_binary_labels_column
    print("ebrec imports OK.")

    print("Testing third-party dependencies...")
    import bm25s
    import faiss
    import polars as pl
    import numpy as np
    import sklearn
    import pyarrow
    import yaml
    import tqdm
    import pytest
    import lightgbm as lgb
    import psutil
    import features
    import reranker
    print(f"polars version: {pl.__version__}")
    print(f"numpy version: {np.__version__}")
    print(f"bm25s version: {bm25s.__version__}")
    print(f"lightgbm version: {lgb.__version__}")
    print(f"psutil version: {psutil.__version__}")
    print(f"faiss version: {faiss.__version__ if hasattr(faiss, '__version__') else 'installed'}")
    print("All ClickRank smoke test imports succeeded!")

if __name__ == "__main__":
    test_imports()
