# Mini-Rung 1 — Better PDF Parsing with Docling

**Status:** Not started
**Goal:** Replace the `pypdf` + `RecursiveCharacterTextSplitter` ingestion path with
Docling, so chunks respect document structure (prose, code, tables) instead of being cut
at a fixed character count. This fixes the two failures that survived Project 2, both of
which trace back to bad chunk boundaries, not retrieval.

---

## 1. Why this rung exists

Project 2 fixed retrieval. Two queries still fail, and both fail at ingestion, not
retrieval:

- **`"What is all-MiniLM-L6-v2?"`** — retrieval now puts the right chunk (`::9`) in the
  top 5, but the definition sentence is buried at the tail of ~700 characters of Python
  code inside that chunk. The model reads the chunk as code and misses the one prose
  sentence. Proven: given the sentence alone, the model answers; given it inside the code
  chunk, it says "I don't know."
- **`"What is the BLEU4 score?"`** — the value was split from its label when the table was
  flattened to text and cut mid-table by the character splitter.

Both are the same root problem: the splitter cuts blindly. Docling parses layout first
(headings, paragraphs, code blocks, tables) and chunks on those boundaries, so a table
stays whole and a prose note doesn't get welded to a code block.

The architectural point: this rung touches **only `ingest.py`**. `retrieve.py`,
`generate.py`, `pipeline.py`, `models.py`, and `app.py` do not change. The retrievers read
chunks out of Chroma and don't care how the chunks were produced. That is the same
decoupling payoff we've leaned on the whole ladder.

---

## 2. Learning objectives

By the end you should be able to:

- Explain the difference between character-based chunking and layout-aware chunking.
- Convert a PDF to a structured document with Docling and inspect the result.
- Chunk a Docling document with `HybridChunker` and explain what "context-enriched"
  (`serialize()`) chunk text is and why you embed that form.
- Show a before/after on the two failing queries and explain why parsing, not retrieval,
  was the fix.

---

## 3. Scope

**In scope**
- Swap the PDF parser to Docling's `DocumentConverter`.
- Chunk with Docling's `HybridChunker` instead of `RecursiveCharacterTextSplitter`.
- Store the context-enriched chunk text (from `chunker.serialize`) in Chroma.
- Full re-ingest: delete `storage/`, re-embed all chunks.
- Before/after on `all-MiniLM-L6-v2` and BLEU4.

**Out of scope (later rungs or deliberately skipped)**
- Cross-encoder reranking → Project 3.
- Any change to retrieval, fusion, generation, or the pipeline.
- Docling's VLM pipeline (we use the default TableFormer model; the VLM mode can
  hallucinate on dense numeric tables, which is exactly what we're trying to get right).
- OCR for scanned PDFs (our corpus is digital).

---

## 4. The one variable

**Change only the ingestion (parse + chunk). Hold everything else constant.**
Same corpus, same embedding model, same retriever (hybrid from Project 2), same generation,
same prompt. If the two target queries improve, it is because of parsing, nothing else.

Note this breaks the "same 113 chunks" baseline from Project 2 on purpose. Docling chunks
by structure and token budget, not by an 800-character window, so the chunk count and IDs
will change. That is expected: chunking is the variable this rung is testing. We compare on
the specific queries, not on chunk count.

---

## 5. Architecture

Only `ingest.py` changes:

```
ask-my-docs/
├── src/
│   ├── ingest.py     # parse with Docling, chunk with HybridChunker (REWRITTEN)
│   ├── config.py     # + a couple of Docling knobs
│   └── ...           # retrieve.py, generate.py, pipeline.py, models.py UNCHANGED
├── app.py            # UNCHANGED
```

**Data flow (only the front half changes)**

```
data/*.pdf
     │  DocumentConverter().convert(path).document      (Docling: layout, tables, reading order)
     ▼
 DoclingDocument
     │  HybridChunker().chunk(dl_doc=doc)                (structure- + token-aware chunks)
     ▼
 chunks  ──chunker.serialize(chunk)──►  enriched text  ──embed──►  Chroma (rebuilt)
                                                                       │
                            (everything downstream is unchanged: retrieve → fuse → generate)
```

---

## 6. Component responsibilities

| Module | Change | Key contract |
|---|---|---|
| `ingest.py` | Parse with Docling, chunk with `HybridChunker`, store `serialize()` text | still `build_index() -> int` |
| `config.py` | Add Docling knobs (e.g. `chunk_max_tokens`) | same `config` singleton |
| everything else | none | unchanged |

`build_index`, `embed_texts`, and the `Chunk` type keep their signatures. Only how we get
from a file to a `list[Chunk]` changes.

---

## 7. Tech stack & rationale

| Choice | Why |
|---|---|
| **Docling `DocumentConverter`** | Layout-aware parsing: recognizes headings, paragraphs, code, and tables; reconstructs tables with the TableFormer model |
| **Docling `HybridChunker`** | Chunks on document structure, then refines to a token budget; keeps tables whole and prose separate from code |
| **`chunker.serialize(chunk)` text** | The context-enriched form (prepends section headings to the chunk). Docling recommends embedding this, not the bare `chunk.text` |
| **Default TableFormer (not VLM)** | Reliable on numeric tables; the VLM pipeline can hallucinate column names and values |
| **Reuse OpenAI embeddings + Chroma** | Embedding and storage don't change; only the chunks feeding them do |

> Heads-up: `pip install docling` pulls in `torch` and downloads model weights (layout +
> table models) on the first `convert()` call. First run is slow and needs disk space and
> network. After that the models are cached locally.

---

## 8. Build plan (ordered tasks)

- [ ] `pip install docling` and add it to `requirements.txt`.
- [ ] Study the two API calls: `DocumentConverter().convert(path).document` and
      `HybridChunker().chunk(dl_doc=doc)`; look at `chunk.text` vs `chunker.serialize(chunk)`.
- [ ] Throwaway script: convert `langchain-basics-with-llama.pdf`, print the chunks, and
      confirm the `all-MiniLM-L6-v2` definition lands in a clean prose chunk (not glued to
      code). Do the same for the BLEU4 table in `2412.03801v1.pdf`.
- [ ] `config.py`: add `chunk_max_tokens` (and drop or mark `chunk_size` / `chunk_overlap`
      as legacy, since Docling doesn't use them).
- [ ] `ingest.py`: rewrite `load_documents` / `chunk_documents` to use Docling. For each
      PDF, convert, chunk, and build `Chunk(id=make_id(source, i), text=serialize(chunk),
      source=source)`.
- [ ] Keep `embed_texts` and `build_index` as they are.
- [ ] Delete `storage/` contents, then run ingestion. Confirm the new chunk count prints.
- [ ] Re-run the full Project 1 / 2 test set through `app.py` (or the harness).
- [ ] Record before/after for `all-MiniLM-L6-v2` and BLEU4. Note any regressions.
- [ ] Update `README.md` (parsing section, mark the two failures fixed). Commit, tag `v2.1`.

---

## 9. Configuration knobs

| Knob | Default | Note |
|---|---|---|
| `chunk_max_tokens` | 512 | HybridChunker token budget per chunk; 512 matches its default tokenizer |
| `chunk_size` | (legacy) | no longer used once Docling replaces the char splitter |
| `chunk_overlap` | (legacy) | same |
| `top_k`, `rrf_k`, pool sizes | unchanged | retrieval is not touched this rung |

> The HybridChunker's default tokenizer is `sentence-transformers/all-MiniLM-L6-v2`, used
> only to count tokens for sizing. We still embed with OpenAI `text-embedding-3-small`. The
> two are independent: one measures chunk length, the other makes the vectors.

---

## 10. Definition of done

1. `ingest.py` uses Docling for parsing and chunking; `storage/` rebuilds cleanly.
2. `"What is all-MiniLM-L6-v2?"` returns a correct grounded answer end to end.
3. `"What is the BLEU4 score?"` returns the actual value (or is clearly closer, with the
   label and value now in one chunk).
4. No regressions: LangSmith, TranslateFrenchAgent still answer; France still refused.
5. Only `ingest.py` and `config.py` changed. `retrieve.py`, `generate.py`, `pipeline.py`,
   `models.py`, `app.py` are unchanged.
6. `README.md` documents the Docling parsing step and the fixed failures.

---

## 11. Manual test plan

| # | Query | Before (Project 2) | This rung's expectation |
|---|---|---|---|
| 1 | "What is LangSmith used for?" | correct | still correct |
| 2 | "What does TranslateFrenchAgent do?" | correct | still correct |
| 3 | **"What is all-MiniLM-L6-v2?"** | retrieved but "I don't know" | correct grounded answer |
| 4 | **"What is the BLEU4 score?"** | wrong / vague (table split) | actual value, label + value in one chunk |
| 5 | "What is the capital of France?" | refused | still refused |

Tests 3 and 4 are the headline. For each, save the retrieved chunk that now carries the
answer, next to the old broken chunk. That side-by-side is the deliverable.

---

## 12. Common pitfalls

- **Embedding the wrong text.** Embed `chunker.serialize(chunk)` (heading-enriched), not the
  bare `chunk.text`. The enriched form is what carries context.
- **Forgetting to rebuild `storage/`.** `build_index` skips work if the collection is
  non-empty. New chunks won't be embedded until you clear `storage/`.
- **Expecting 113 chunks again.** Docling produces a different chunk count. That's correct;
  don't chase the old number.
- **First-run model download.** The first `convert()` downloads model weights. Budget time
  and disk; it's a one-time cost.
- **The `>512 tokens` tokenizer warning.** Docling notes this is a false alarm from the
  transformers tokenizer; ignore it.
- **Code-heavy tutorial PDFs.** Our corpus is unusually code-dense. Verify the two target
  chunks specifically; if a table still comes out wrong, note it rather than over-tuning.

---

## 13. Key concepts to study before building

**Character chunking vs layout-aware chunking.** `RecursiveCharacterTextSplitter` walks the
raw text and cuts every ~800 characters, trying to break on separators like newlines. It has
no idea what a table or a code block is, so it can split a table row from its header or weld a
prose sentence onto code. Docling first builds a structured model of the document (a
`DoclingDocument` with headings, paragraphs, lists, code, and reconstructed tables), then the
`HybridChunker` cuts on those structural boundaries and only then trims to a token budget. The
chunk boundaries line up with meaning instead of with a character count.

**Context-enriched chunk text (`serialize`).** A Docling chunk knows which section it came
from. `chunker.serialize(chunk)` returns the chunk text with its section headings prepended
(for example, `IBM\n1910s-1950s\n<chunk text>`). Embedding that enriched form gives the vector
more context than the bare sentence, which improves retrieval. This is the text you store and
embed.

**Why this fixes generation, not just retrieval.** In Project 2 the model was handed the right
chunk but the answer was drowned in code. A cleaner chunk boundary means the definition
sentence arrives as prose on its own, so the model can actually use it. The fix is upstream of
both retrieval and generation: get the chunk right and both improve.

---

## 14. Estimated effort

~1 weekend, most of it spent installing Docling, waiting on the first model download, and
eyeballing the new chunks to confirm the two target passages come out clean. The code change
is small and contained to `ingest.py`.

---

## Starting context for the build chat

Have ready:
- This plan
- The Project 2 writeup (`docs/project2-writeup.md`) for the two failures being fixed
- Current `ingest.py` and `config.py`

Then: *"I want to study the Docling concepts first, then build the mini-rung myself with
guidance, same approach as Projects 1 and 2."*
