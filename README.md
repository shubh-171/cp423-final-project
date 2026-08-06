# CP423 RAG Final Project

Retrieval-Augmented Generation system over a corpus of IETF RFC documents. The project compares BM25 and dense retrieval, then generates answers with a locally hosted instruction-tuned LLM that must cite retrieved chunks and say "I don't know" when the context is insufficient.

## Team

- Student 1: Shubh Upadhyay, ID: 169024283
- Student 2: Aaryan Brahmbhatt, ID: 169031348

## Project layout

```text
configs/default.yaml          # seeds, model names, paths
data/raw/documents.jsonl      # downloaded RFC documents
data/processed/chunks.jsonl   # retrieval chunks with metadata
data/eval/                    # diagnostic + gold evaluation sets
src/                          # corpus, retrieval, generation, evaluation
scripts/demo.py               # interactive query demo
run_all.py                    # reproduce all results/tables
results/                      # metrics, per-query outputs, tables
requirements.txt              # pinned dependencies
```

## Setup

Python 3.10+ recommended (developed with 3.12). In PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`pip install` downloads and installs all pinned packages from `requirements.txt` (this can take a few minutes). The first run of `run_all.py` also downloads the embedding model and local LLM from Hugging Face into your cache. A CPU machine is enough for the default 0.5B model.

## Reproduce all reported results

From the repository root (with the venv activated):

```powershell
python run_all.py
```

This single command:

1. Builds or loads the RFC corpus and chunks
2. Builds BM25 and dense indexes
3. Evaluates retrieval for BM25 and dense
4. Runs the no-context diagnostic (10 questions)
5. Runs RAG generation evaluation for BM25 and dense
6. Writes JSON/CSV summaries under `results/`

Useful options:

```powershell
python run_all.py --force-corpus      # re-download RFCs
python run_all.py --force-indexes     # rebuild indexes
python run_all.py --skip-generation   # retrieval metrics only
```
