PYTHON ?= python3
PIP ?= pip

.PHONY: help env download data large_data bm25 embeddings eval submit test all clean features attention reranker eval_reranked ablation baseline serving submit_reranked all_reranker

help:
	@echo "Available Makefile targets:"
	@echo "  make env            - Install project requirements and editable package"
	@echo "  make download       - Download raw development dataset archives (idempotent)"
	@echo "  make download_large - Download development + large test datasets"
	@echo "  make data           - Clean, parse, and build feature store for development datasets"
	@echo "  make large_data     - Convert large test sets for prediction packaging"
	@echo "  make bm25           - Build BM25 indices and run lexical retrieval evaluation"
	@echo "  make embeddings     - Build FAISS indices and run semantic retrieval evaluation"
	@echo "  make eval           - Run Stage 1 offline evaluation harness (accuracy, beyond-accuracy, slices, CIs)"
	@echo "  make features       - Build behavioral feature matrices for Stage 2 re-ranking"
	@echo "  make attention      - Train multi-head attention user encoder"
	@echo "  make reranker       - Train LightGBM LambdaRank Stage 2 re-ranker"
	@echo "  make eval_reranked  - Run offline evaluation harness with Stage 2 re-ranking"
	@echo "  make ablation       - Run feature and user-encoder ablation studies"
	@echo "  make baseline       - Run NRMSDocVec neural baseline"
	@echo "  make serving        - Benchmark serving latency, memory, and QPS"
	@echo "  make submit         - Generate Stage 1 prediction zip packages for MIND and EB-NeRD"
	@echo "  make submit_reranked- Generate Stage 2 re-ranked prediction zip packages"
	@echo "  make test           - Run test suite (leakage prevention, metrics, retrieval, features, reranker)"
	@echo "  make all            - Run Stage 1 end-to-end pipeline up to offline evaluation"
	@echo "  make all_reranker   - Run Stage 2 training, evaluation, ablation, serving, and tests"

env:
	$(PIP) install -e .
	$(PIP) install -r requirements.txt

download:
	$(PYTHON) pipeline/download.py

download_large:
	$(PYTHON) pipeline/download.py --include-large-test

data:
	$(PYTHON) pipeline/parse_mind.py
	$(PYTHON) pipeline/parse_ebnerd.py
	$(PYTHON) pipeline/split.py

large_data:
	$(PYTHON) pipeline/convert_large_test.py

bm25:
	$(PYTHON) -m retrieval.bm25_indexer --dataset mind
	$(PYTHON) -m retrieval.bm25_indexer --dataset ebnerd
	$(PYTHON) -m retrieval.bm25_retriever --dataset mind --mode eval
	$(PYTHON) -m retrieval.bm25_retriever --dataset ebnerd --mode eval

embeddings:
	$(PYTHON) -m retrieval.embedding_indexer --dataset mind
	$(PYTHON) -m retrieval.embedding_indexer --dataset ebnerd
	$(PYTHON) -m retrieval.embedding_retriever --dataset mind --mode eval
	$(PYTHON) -m retrieval.embedding_retriever --dataset ebnerd --mode eval

eval:
	$(PYTHON) -m evaluation.harness --dataset mind --retriever bm25
	$(PYTHON) -m evaluation.harness --dataset mind --retriever emb
	$(PYTHON) -m evaluation.harness --dataset ebnerd --retriever bm25
	$(PYTHON) -m evaluation.harness --dataset ebnerd --retriever emb

submit: large_data
	$(PYTHON) -m submission.format_mind
	$(PYTHON) -m submission.format_ebnerd

test:
	$(PYTHON) -m pytest tests/ -v

all: data bm25 embeddings eval test

features:
	$(PYTHON) -m features.build --dataset mind --split train
	$(PYTHON) -m features.build --dataset mind --split val
	$(PYTHON) -m features.build --dataset ebnerd --split train
	$(PYTHON) -m features.build --dataset ebnerd --split val

attention:
	$(PYTHON) -m features.attention --dataset mind --mode train
	$(PYTHON) -m features.attention --dataset ebnerd --mode train

reranker:
	$(PYTHON) -m reranker.train --dataset mind
	$(PYTHON) -m reranker.train --dataset ebnerd

eval_reranked:
	$(PYTHON) -m evaluation.harness --dataset mind --retriever emb --reranker
	$(PYTHON) -m evaluation.harness --dataset ebnerd --retriever emb --reranker

ablation:
	$(PYTHON) -m reranker.ablation --dataset mind
	$(PYTHON) -m reranker.ablation --dataset ebnerd

baseline:
	$(PYTHON) -m reranker.baseline_nrms --dataset mind
	$(PYTHON) -m reranker.baseline_nrms --dataset ebnerd

serving:
	$(PYTHON) -m evaluation.serving --dataset mind
	$(PYTHON) -m evaluation.serving --dataset ebnerd

submit_reranked: large_data
	$(PYTHON) -m submission.format_mind --reranker
	$(PYTHON) -m submission.format_ebnerd --reranker

all_reranker: baseline attention features reranker eval_reranked ablation serving test
