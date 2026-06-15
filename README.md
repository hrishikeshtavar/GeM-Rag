# GeM Tender Intelligence — RAG System
## IB9LQ0 Individual Assignment 2 | MSc Business Analytics | Warwick Business School

A Retrieval-Augmented Generation system for Indian technology companies to query
GeM (Government e-Marketplace) software tender requirements with cited answers.

---

## Requirements

- Python 3.11 (via Anaconda recommended)
- Groq API key (free at console.groq.com)
- ~2GB disk space (for embedding model download)

---

## Setup

### Step 1 — Create environment
conda create -n gem_rag python=3.11 -y
conda activate gem_rag

### Step 2 — Install dependencies
pip install -r requirements.txt

### Step 3 — Add API key
Create a .env file in the project root:
GROQ_API_KEY=your_groq_api_key_here

### Step 4 — Add tender PDFs
Place GeM tender PDF documents in data/raw/
(9 NICSI/MeitY tenders from March-May 2026 used in this project)

---

## Run Order

### 1. Check data
python scripts/01_collect_data.py --source local

### 2. Build index (parses PDFs, creates embeddings, builds ChromaDB + BM25)
python scripts/02_build_index.py
Note: Downloads BAAI/bge-large-en-v1.5 model on first run (~1.3GB). Takes ~55 mins on CPU.

### 3. Run baseline pipeline
python scripts/03_run_baseline.py
Output: results/baseline_results.json

### 4. Run enhanced pipeline
python scripts/04_run_enhanced.py
Output: results/enhanced_results.json

### 5. Evaluate
python scripts/05_evaluate.py
Output: results/evaluation_summary.csv

---

## TenderIQ Frontend

A browser-based chat interface for querying the tender corpus interactively.

### Run
cd frontend
python3 -m http.server 3000

Open http://localhost:3000 in your browser.
No build step required. Works in any modern browser.

---

## Tech Stack

Component          | Tool
---                | ---
LLM                | Groq API (llama-3.3-70b-versatile / llama-3.1-8b-instant) - free
Embeddings         | BAAI/bge-large-en-v1.5 via sentence-transformers - local, free
Vector Store       | ChromaDB - local, free
Sparse Retrieval   | rank-bm25 - free
Re-ranker          | cross-encoder/ms-marco-MiniLM-L-6-v2 - local, free
PDF Parsing        | PyMuPDF + pdfplumber
Evaluation         | Custom metrics (answer rate, citation rate, precision/recall, MRR)

---

## Advanced RAG Techniques Implemented

1. Hierarchical parent-child chunking (256 token child / 1024 token parent)
2. Hybrid retrieval — BM25 sparse + BGE dense, fused via Reciprocal Rank Fusion
3. HyDE — Hypothetical Document Embeddings for improved query-document matching
4. Cross-encoder re-ranking — joint (query, chunk) scoring via ms-marco model
5. LLM query rewriting — GeM-specific terminology expansion before retrieval

---

## Project Structure

gem_rag/
├── config.py                  Central configuration
├── requirements.txt           Python dependencies
├── src/
│   ├── ingestion/             PDF parser, chunker, embedder
│   ├── retrieval/             Dense, sparse, hybrid, reranker, HyDE, query rewriter
│   ├── generation/            Prompt templates, LLM generator
│   └── evaluation/            Metrics, 40-query test set
├── pipelines/
│   ├── baseline.py            Naive dense retrieval + vanilla prompt
│   └── enhanced.py            Full 5-technique advanced RAG pipeline
├── scripts/                   Run in order 01 to 05
├── data/
│   ├── raw/                   GeM tender PDFs (place here)
│   ├── chroma_db/             ChromaDB vector store (auto-generated)
│   └── bm25_index.pkl         BM25 index (auto-generated)
├── results/                   Evaluation outputs (JSON + CSV)
├── demo_log/demo_log.txt      Sample inputs, outputs, commentary
└── frontend/index.html        TenderIQ browser interface

---

## Corpus

9 real GeM tenders from NICSI / MeitY (March-May 2026):
GEM/2026/B/7352840  MongoDB NoSQL Enterprise Edition
GEM/2026/B/7377278  Fingerprint Scanner (UIDAI spec)
GEM/2026/B/7411628  SAN Storage Solution
GEM/2026/B/7463900  Software Procurement (14-month contract)
GEM/2026/B/7488011  IT Software/Services
GEM/2026/B/7504418  Red Hat Enterprise Linux Premium
GEM/2026/B/7507524  IT Software/Services
GEM/2026/B/7523930  IT Software (1-year contract)
GEM/2026/B/7538245  Tableau Enterprise Creator + Explorer

---

## Notes

- Groq free tier: 100K tokens/day for 70B model, 500K/day for 8B model
- If rate limited mid-run, wait a few minutes and rerun the same script
- The enhanced pipeline makes 3 API calls per query (rewrite + HyDE + generation)
- All embedding and re-ranking runs locally with no API cost
