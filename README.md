# BIS Standards Recommendation Engine

A Retrieval Augmented Generation (RAG) system for the BIS x Sigma Squad Hackathon that helps Micro and Small Enterprises identify relevant Bureau of Indian Standards from a plain product description.

The project focuses on the Building Materials category, including cement, concrete, aggregates, pipes, masonry blocks, roofing sheets, and related standards from the provided BIS SP 21 dataset. Given a product query, the system returns the top relevant IS standard identifiers in the strict format required by the hackathon evaluation script.

## Hackathon Requirement

The official judging entry point is [inference.py](inference.py). Judges can test the project with:

```bash
python inference.py --input hidden_private_dataset.json --output team_results.json
```

The input file can be placed anywhere, as long as the correct path is passed to `--input`. For example, if judges place their private test file inside `data/`, they can run:

```bash
python inference.py --input data/hidden_private_dataset.json --output data/results/team_results.json
```

The output JSON is written automatically to the path passed in `--output`.

## Evaluation Results

Public test set performance:

| Metric | Score | Target |
|--------|-------|--------|
| Hit Rate @3 | **100.00%** | > 80% |
| MRR @5 | **0.9500** | > 0.7 |
| Avg Latency | **1.63 sec** | < 5 sec |

These results were produced with:

```bash
python inference.py --input data/public_test_set.json --output data/results/public_results.json
python eval_script.py --results data/results/public_results.json
```

## Quick Start for Judges

### Option A: If prebuilt indexes are included

Use this option when the submitted zip contains:

```text
data/dataset.pdf
data/chroma_db/
data/chunks/all_chunks.json
data/chunks/bm25_index.pkl
```

Steps:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Then run inference:

```bash
python inference.py --input data/hidden_private_dataset.json --output data/results/team_results.json
```

If the private test file is in the project root instead, run:

```bash
python inference.py --input hidden_private_dataset.json --output team_results.json
```

### Option B: If indexes are not included

Use this option when the repo does not include `data/chroma_db/` or `data/chunks/`.

Steps:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Place the organizer-provided BIS dataset PDF at:

```text
data/dataset.pdf
```

Build the retrieval indexes:

```bash
python src/ingest.py
python src/embed.py
```

Then run inference:

```bash
python inference.py --input data/hidden_private_dataset.json --output data/results/team_results.json
```

## Input File Format

The judge/private test file should be a JSON list. Each item should contain an `id` and a `query` field:

```json
[
  {
    "id": "PRIVATE-01",
    "query": "Product description goes here"
  }
]
```

The code also supports `query_id` instead of `id`, and `product_description` instead of `query`, but the recommended format is `id` plus `query`.

## Output Format

[inference.py](inference.py) writes a JSON list in this format:

```json
[
  {
    "id": "PRIVATE-01",
    "retrieved_standards": [
      "IS 269: 1989",
      "IS 8112: 1989",
      "IS 8043: 1991"
    ],
    "latency_seconds": 1.24
  }
]
```

`retrieved_standards` contains IS identifier strings, not internal chunk IDs. This is important because the evaluation script normalizes and compares these standard identifiers directly.

## Local Public Test Evaluation

Run inference on the public test set:

```bash
python inference.py --input data/public_test_set.json --output data/results/public_results.json
```

Evaluate the generated results:

```bash
python eval_script.py --results data/results/public_results.json
```

## System Architecture

```text
Product Description
       |
       v
  HyDE Expansion ---- Groq LLM (llama-3.3-70b-versatile)
       |
       +----> Dense Retrieval  (ChromaDB + BAAI/bge-base-en-v1.5)
       |
       +----> Sparse Retrieval (BM25Okapi)
                |
                v
          RRF Fusion (top 20)
                |
                v
       Cross-Encoder Re-rank (MiniLM-L-6-v2)
                |
                v
        Top 5 IS Standards
                |
                v
  Optional rationale generation ---- Groq LLM (qwen/qwen3-32b)
```

| Component | Choice |
|-----------|--------|
| Embeddings | `BAAI/bge-base-en-v1.5` |
| Vector DB | ChromaDB persistent store |
| Sparse retrieval | BM25Okapi |
| Fusion | Reciprocal Rank Fusion |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| HyDE model | `llama-3.3-70b-versatile` via Groq |
| Rationale model | `qwen/qwen3-32b` via Groq |
| API | FastAPI + uvicorn |
| Frontend | Static HTML/CSS/JS served by FastAPI |

## Repository Structure

```text
src/
  config.py        # Environment-driven configuration
  ingest.py        # PDF parsing and chunking
  embed.py         # ChromaDB + BM25 index builder
  retrieve.py      # Hybrid retrieval pipeline
  generate.py      # LLM rationale generation
  pipeline.py      # End-to-end orchestrator
main.py            # FastAPI backend and static UI server
static/index.html  # Browser UI
data/
  public_test_set.json
  results/public_results.json
inference.py       # Mandatory judge entry point
eval_script.py     # Mandatory evaluation script
requirements.txt
.env.example
```

Generated indexes and the organizer-provided PDF are ignored by Git by default:

```text
data/chroma_db/
data/chunks/bm25_index.pkl
data/chunks/all_chunks.json
data/dataset.pdf
```

For zip submission, include these files/folders if allowed by the organizers so judges can skip rebuilding the indexes.

## Creating a Zip with Prebuilt Indexes

Before creating the zip, make sure these paths exist:

```text
data/dataset.pdf
data/chroma_db/
data/chunks/all_chunks.json
data/chunks/bm25_index.pkl
```

If they do not exist, build them:

```bash
python src/ingest.py
python src/embed.py
```

On Windows PowerShell, create a zip from the project parent folder:

```powershell
Compress-Archive -Path "BIS Rag project" -DestinationPath "BIS_RAG_submission.zip" -Force
```

Before submitting, open the zip and confirm it contains:

```text
inference.py
eval_script.py
requirements.txt
README.md
src/
data/public_test_set.json
data/results/public_results.json
data/dataset.pdf
data/chroma_db/
data/chunks/all_chunks.json
data/chunks/bm25_index.pkl
```

## Running the Web App

```bash
uvicorn main:app --reload --port 8000
```

Open:

```text
http://localhost:8000
```

## Chunking and Retrieval Strategy

**Chunking:** The source PDF uses inline `IS XXXX: YYYY` identifiers rather than clean section headers. The ingest step detects standard identifiers and assigns surrounding content to the most relevant standard, skipping table-of-contents stubs and preserving the actual standard summary text.

**Retrieval:**

1. HyDE expansion generates a short hypothetical standards description to improve dense retrieval recall.
2. Dense retrieval uses BGE embeddings with ChromaDB.
3. Sparse retrieval uses BM25 for exact and keyword-heavy matches.
4. Reciprocal Rank Fusion merges dense and sparse rankings.
5. A cross-encoder re-ranks the top candidates.
6. The final output returns the top IS standard identifiers.

## External APIs and Models

This project uses:

```text
Groq API
BAAI/bge-base-en-v1.5
cross-encoder/ms-marco-MiniLM-L-6-v2
llama-3.3-70b-versatile
qwen/qwen3-32b
```

The first run may require internet access to download Hugging Face models. Groq calls require `GROQ_API_KEY` in `.env`.
