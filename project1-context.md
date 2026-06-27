# Project 1 — Ask My Docs: Baseline Vector RAG
## Context for Claude Code — README Generation

---

## What this project is

A modular retrieval-augmented generation pipeline built from scratch. Rung 1 of a
5-project ladder. The real lesson is **architecture, not RAG** — a swappable retriever
pattern using Python `Protocol` and dependency injection so Projects 2–5 can each add
one new thing without rewriting anything.

---

## Project structure

```
ask-my-docs/
├── data/                  # source docs (gitignored)
├── storage/               # persisted Chroma store (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py          # frozen dataclass, all knobs in one place
│   ├── models.py          # Chunk dataclass + make_id helper
│   ├── ingest.py          # load → chunk → embed → persist
│   ├── retrieve.py        # Retriever Protocol + VectorRetriever
│   ├── generate.py        # strict grounded generation
│   └── pipeline.py        # RagPipeline.ask() — single entry point
├── app.py                 # thin CLI
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Vector store | Chroma (persistent, cosine space) | Easy persistence, metadata, explicit IDs |
| Embeddings | `text-embedding-3-small` | Cheap, strong, isolated behind `embed_texts()` |
| LLM | `gpt-4o-mini` at `temperature=0` | Cheap baseline, deterministic for eval later |
| Splitter | `RecursiveCharacterTextSplitter` | Respects natural boundaries |
| PDF parser | `pypdf` | Minimal, fine for digital PDFs |

---

## Key architecture decisions

**Retriever Protocol (swappable retriever):**
```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Chunk]: ...

class RagPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
```
Projects 2–5 swap in `HybridRetriever`, reranker etc. by changing one argument.
`pipeline.py` never changes.

**Stable chunk IDs:**
```python
def make_id(source: str, index: int) -> str:
    return f"{source}::{index}"
# e.g. "LangChain.pdf::12"
```
Re-ingesting same docs produces identical IDs — no duplicates in the store.

**Grounded generation:**
- System prompt: answer only from context, say "I don't know" otherwise
- Numbered context blocks `[1]`, `[2]` (hook for Project 4 citations)
- `temperature=0` for deterministic output (needed for Project 5 eval)

---

## Config knobs (all in config.py)

| Knob | Default |
|---|---|
| `chunk_size` | 800 chars |
| `chunk_overlap` | 120 chars |
| `embedding_model` | `text-embedding-3-small` |
| `llm_model` | `gpt-4o-mini` |
| `top_k` | 5 |
| `data_dir` | `data/` |
| `storage_dir` | `storage/` |

---

## Requirements

```
openai
chromadb
langchain-text-splitters
pypdf
python-dotenv
numpy
```

---

## How to run

```bash
# 1. clone and set up
git clone <repo-url>
cd ask-my-docs
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt

# 2. add API key
cp .env.example .env
# edit .env and add: OPENAI_API_KEY=your-key-here

# 3. add documents
# drop .txt, .md, or .pdf files into data/

# 4. build the index (run once)
python -m src.ingest

# 5. ask questions
python app.py
```

---

## Corpus used

Three documents on LangChain and machine translation:
- `LangChain.pdf` — Mavroudis paper on LangChain architecture
- `2412.03801v1.pdf` — Agent AI with LangGraph for machine translation
- `langchain-basics-with-llama.pdf` — LangChain beginner tutorial

113 chunks total at 800-char size / 120-char overlap.

---

## Test results

| Query type | Example | Result |
|---|---|---|
| Direct fact | "What is LangSmith used for?" | ✅ Correct |
| Paraphrase | "How does LangChain help developers?" | ✅ Correct |
| Exact agent name | "What does TranslateFrenchAgent do?" | ✅ Correct |
| Exact model ID | "What is all-MiniLM-L6-v2?" | ❌ Wrong chunks — no semantic signal |
| Numeric result | "What is the BLEU4 score?" | ❌ Table chunked badly |
| Out-of-corpus | "What is the capital of France?" | ✅ Refused correctly |

---

## Known limitation — Project 2 motivation

Pure vector search fails on exact tokens: model names (`all-MiniLM-L6-v2`),
version strings, numeric identifiers. These carry no semantic signal so the
embedding model has nothing to grab onto.

**Recorded failure:**
- Query: `"What is all-MiniLM-L6-v2?"`
- Expected: chunk from `langchain-basics-with-llama.pdf` describing the HuggingFace embedding model
- Got: 5 unrelated chunks, answer = "I don't know"
- Fix: Project 2 adds BM25 keyword search alongside vector search (hybrid retrieval
  with Reciprocal Rank Fusion) — BM25 matches exact tokens instantly

---

## What the 5-rung ladder builds toward

| Hook built in Project 1 | Pays off in |
|---|---|
| `Retriever` Protocol + injected retriever | Project 2 (hybrid) & 3 (rerank) swap in with one line |
| Stable chunk IDs | Project 4 maps citations back to real chunks |
| Numbered context blocks in prompt | Project 4 tells model to cite `[2]` |
| `ask()` returns `Answer{text, chunks}` | Project 5 eval needs both to score faithfulness |
| Fixed corpus | Projects 2–5 measure real improvement |

---

## Instructions for Claude Code

Generate a clean `README.md` for this project using the context above.

The README should include:
1. Project title and one-line description
2. What it does (brief, 3-4 sentences)
3. Prerequisites (Python 3.10+, OpenAI API key)
4. Setup instructions (clone, venv, pip install, .env)
5. How to add documents
6. How to run (ingest then app.py)
7. Project structure (the file tree above)
8. Known limitations and what Project 2 will fix
9. Part of a 5-project ladder — brief mention

Keep it concise and practical. No fluff. A stranger should be able to clone and run
it in under 5 minutes from reading the README alone.
