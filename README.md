# Ask My Docs — Hybrid RAG (BM25 + Vector)

A modular RAG pipeline that lets you ask questions about your own documents. It
retrieves with a hybrid of keyword search and vector search, fused with
Reciprocal Rank Fusion.

## What it does

Drop PDF, TXT, or Markdown files into `data/`, run ingestion once, then ask
questions in plain English. The pipeline parses your documents with Docling into
structure-aware chunks (keeping prose and tables intact), embeds them with
OpenAI, and stores the vectors in a local ChromaDB collection. For each query it
runs two retrievers, a vector retriever for meaning and a BM25 retriever for
exact terms, merges their rankings with Reciprocal Rank Fusion, and generates a
grounded answer with GPT-4o-mini. The model is constrained to answer only from
the retrieved context, so it says "I don't know" rather than make something up.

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
# Build the vector index (run once; safe to re-run, skips if the index exists)
python -m src.ingest

# Ask questions (uses the hybrid retriever)
python app.py
```

## Parsing and chunking

Ingestion uses Docling instead of a plain PDF-to-text read. `DocumentConverter`
parses each file into a structured document (headings, paragraphs, code blocks,
and tables reconstructed with the TableFormer model), and `HybridChunker` cuts on
those structural boundaries before trimming to a token budget. Each chunk is
stored as its heading-enriched form (`chunker.contextualize`), so a chunk carries
the section it came from.

This matters because character-based chunking cut blindly at a fixed width, which
buried a definition sentence inside a code block and split table values from their
labels. Structure-aware chunking keeps a prose note as its own chunk and a table
together.

## Retrieval design

The pipeline takes any object that satisfies the `Retriever` protocol
(`retrieve(query, k) -> list[Chunk]`). Swapping the retrieval strategy is a
one-line change at the call site and touches nothing in `pipeline.py`:

```python
pipeline = RagPipeline(retriever=HybridRetriever())
```

The hybrid retriever over-fetches candidates from both the vector and BM25
retrievers (20 each by default), then fuses them:

- **BM25** ranks chunks by exact keyword overlap. It catches model names,
  version strings, and other exact tokens that vector search misses. It tokenizes
  on runs of letters and digits, so punctuation, slashes, and PDF line breaks do
  not stop a match.
- **Vector** ranks chunks by semantic similarity, so it catches paraphrases.
- **Reciprocal Rank Fusion** merges the two ranked lists by rank position, using
  `1 / (rrf_k + rank)`. It uses rank instead of raw score because cosine distance
  and BM25 scores are on different scales and cannot be added directly.

## Project structure

```
ask-my-docs/
├── data/                  # source docs (gitignored)
├── storage/               # persisted Chroma store (gitignored)
├── src/
│   ├── config.py          # frozen dataclass, all knobs in one place
│   ├── models.py          # Chunk dataclass + make_id helper
│   ├── ingest.py          # parse (Docling), chunk (HybridChunker), embed, persist
│   ├── retrieve.py        # Retriever protocol, VectorRetriever, BM25Retriever,
│   │                      # HybridRetriever, reciprocal_rank_fusion
│   ├── generate.py        # strict grounded generation
│   └── pipeline.py        # RagPipeline.ask(), single entry point
├── app.py                 # thin CLI
├── requirements.txt
└── .env.example
```

All tunables (chunk size, overlap, models, `top_k`, `rrf_k`, candidate pool
sizes) live in `src/config.py`.

## What Project 2 fixed

Project 1 failed on the query `"What is all-MiniLM-L6-v2?"`, returning "I don't
know." Vector search could not retrieve the chunk that describes the model,
because an exact token like a model name carries no semantic signal.

With hybrid retrieval, that chunk goes from absent in the vector top 10 to rank 4
in the final top 5. BM25 finds it by exact match, and widening the fusion
candidate pool to 20 gives it a second vote so it clears the cutoff the model
sees. Retrieval on that query is fixed and measurable.

See `docs/project2-writeup.md` for the full before-and-after, including the three
problems hit along the way and how each was diagnosed.

## What the Docling mini-rung fixed

Project 2 fixed retrieval on `all-MiniLM-L6-v2` but the answer still failed,
because the definition sentence was buried in a code-heavy chunk. Switching
ingestion to Docling put that sentence in its own clean prose chunk, and the query
now answers end to end. Only `ingest.py` and `config.py` changed; retrieval,
generation, and the pipeline were untouched.

The BLEU4 query improved too. The value now lands in one chunk with its table
instead of being split off, so the model correctly describes the score instead of
guessing. Recovering the exact number is still limited by how the table
linearizes, which is left as a known limitation.

## Known limitation

Docling keeps a table in a single chunk, but its default table serialization can
flatten a dense numeric grid into a hard-to-read line, so a specific cell value
(like the exact BLEU-4GRAM figure) may not be cleanly extractable. A Markdown
table serializer or a reranking step is the likely path to recovering those.

## Part of a 5-project ladder

This repo is on rung 2 of a five-project ladder toward a production RAG system.
Each rung adds one capability (hybrid search, reranking, citations, evaluation) by
swapping a single argument, without touching `pipeline.py`. Project 1 built the
architecture, Project 2 added hybrid retrieval, and a mini-rung (v2.1) replaced the
PDF parsing with Docling for structure-aware chunks.
