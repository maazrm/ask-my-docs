# Ask My Docs — Baseline Vector RAG

A modular RAG pipeline that lets you ask questions about your own documents.

## What it does

Drop PDF, TXT, or Markdown files into `data/`, run ingestion once, then ask questions in plain English. The pipeline chunks your documents, embeds them with OpenAI, stores vectors in a local ChromaDB collection, retrieves the most relevant chunks for each query, and generates a grounded answer using GPT-4o-mini. The LLM is constrained to answer only from the retrieved context — it will say "I don't know" rather than hallucinate.

## Prerequisites

- Python 3.10+
- An OpenAI API key

## Setup

```bash
git clone <repo-url>
cd ask-my-docs
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
OPENAI_API_KEY=your-key-here
```

## Add documents

Drop `.pdf`, `.txt`, or `.md` files into the `data/` directory.

## Run

```bash
# Build the vector index (run once; safe to re-run — skips if index already exists)
python -m src.ingest

# Ask questions
python app.py
```

## Project structure

```
ask-my-docs/
├── data/                  # source docs (gitignored)
├── storage/               # persisted Chroma store (gitignored)
├── src/
│   ├── config.py          # frozen dataclass, all knobs in one place
│   ├── models.py          # Chunk dataclass + make_id helper
│   ├── ingest.py          # load → chunk → embed → persist
│   ├── retrieve.py        # Retriever Protocol + VectorRetriever
│   ├── generate.py        # strict grounded generation
│   └── pipeline.py        # RagPipeline.ask() — single entry point
├── app.py                 # thin CLI
├── requirements.txt
└── .env.example
```

All tunables (chunk size, overlap, models, `top_k`) live in `src/config.py`.

## Known limitations

Pure vector search fails on exact-token queries — model names (`all-MiniLM-L6-v2`), version strings, numeric IDs. These carry no semantic signal so the embedding model has nothing to match against.

**Recorded failure:** querying `"What is all-MiniLM-L6-v2?"` returns 5 unrelated chunks and the answer "I don't know", even though the corpus contains a clear description of that model.

Project 2 fixes this by adding BM25 keyword search alongside vector search (hybrid retrieval with Reciprocal Rank Fusion). BM25 matches exact tokens instantly.

## Part of a 5-project ladder

This is rung 1 of 5. The architecture is deliberately built for extension — the `Retriever` Protocol and dependency injection mean Projects 2–5 each add one new capability (hybrid search, reranking, citations, eval) by swapping a single argument, without touching `pipeline.py`.
