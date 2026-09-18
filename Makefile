PYTHON ?= /home/viswajm/miniconda3/envs/.env/bin/python
PIP ?= /home/viswajm/miniconda3/envs/.env/bin/pip

.PHONY: help env download data large_data bm25 embeddings eval submit test all clean features attention reranker eval_reranked ablation baseline serving submit_reranked all_a2

help:
	@echo "Available Makefile targets:"
	@echo "  make env            - Install project requirements and editable ebrec package"
	@echo "  make download       - Download raw development dataset archives (idempotent)"
	@echo "  make download_large - Download development + large competition test datasets"
	@echo "  make data           - Clean, parse, and build feature store for development datasets"
	@echo "  make large_data     - Convert large test sets for Codabench submission (run before submit)"
	@echo "  make bm25           - Build BM25 indices and run lexical retrieval evaluation"
	@echo "  make embeddings     - Build FAISS indices and run semantic retrieval evaluation"
	@echo "  make eval           - Run offline evaluation harness (accuracy, beyond-accuracy, slices, CIs)"
	@echo "  make submit         - Generate Codabench prediction zip packages for MIND and EB-NeRD"
	@echo "  make test           - Run test suite (leakage prevention, metrics, retrieval sanity)"
	@echo "  make all            - Run end-to-end pipeline up to offline evaluation"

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

all_a2: baseline attention features reranker eval_reranked ablation serving test
