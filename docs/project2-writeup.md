# Project 2 writeup: hybrid retrieval, and the three problems I hit

This is my working record of Project 2. It covers what I built, the three
problems that showed up once the new code ran, how I tracked each one down, and
what I changed to fix it. I wrote it mainly so I can answer interview questions
like "what problem did you face and how did you solve it" with real detail
instead of a vague story.

## What I set out to do

Project 1 was a plain vector RAG pipeline. It failed on one recorded query:
"What is all-MiniLM-L6-v2?" returned "I don't know," even though the answer was
in the corpus. The reason is that exact tokens like model names carry no
semantic meaning, so the embedding search had nothing to match on.

Project 2's job was to fix that by adding keyword search (BM25) next to the
vector search and merging the two result lists with Reciprocal Rank Fusion
(RRF). The design goal was that the new retriever had to satisfy the same
`Retriever` interface from Project 1, so swapping it in meant changing one line
in `app.py` and nothing in the pipeline.

## What I built

Three pieces, all in `retrieve.py`:

- `BM25Retriever`: loads the chunk text out of the existing Chroma store, builds
  a BM25 index over it, and ranks chunks by keyword overlap.
- `reciprocal_rank_fusion(...)`: takes the vector list and the BM25 list and
  merges them by rank position, giving each chunk a score of
  `1 / (rrf_k + rank)` summed across the lists it appears in.
- `HybridRetriever`: calls both retrievers, over-fetches candidates from each,
  and passes them to the fusion function. It satisfies the same interface, so
  the pipeline never changed.

The one-line swap did work as designed: `RagPipeline(retriever=HybridRetriever())`
was the only real change at the call site. That part went smoothly. The
interesting part was everything that broke after it ran.

## Problem 1: BM25 scored zero for every chunk

The first time I ran BM25 on its own against "all-MiniLM-L6-v2," every chunk
came back with a score of 0.0. The retriever just returned the first five chunks
in storage order, which is what a sort does when all the scores are tied. So
BM25 was finding nothing at all.

How I analyzed it: I wrote a small script that searched the raw chunk text for
the substring "minilm" and printed the surrounding characters, plus how my
tokenizer split that text. The term was in the corpus, in four chunks. But my
tokenizer was `text.lower().split()`, which only splits on whitespace, so
punctuation stayed glued to the words. The model name showed up as
`sentence-transformers/all-minilm-l6-v2` or `all-` and `minilm-l6-v2")` because
the PDF had broken it across a line and quotes and slashes were attached. My
query was the clean token `all-minilm-l6-v2`, which matched none of those.

The fix: tokenize on runs of letters and digits instead of on whitespace, using
the regex `[a-z0-9]+`. That turns every slash, quote, hyphen, and line break into
a boundary, so `sentence-transformers/all-MiniLM-L6-v2` becomes
`[sentence, transformers, all, minilm, l6, v2]` and the query splits the same
way. The important detail is that the corpus and the query have to use the exact
same tokenizer, so I put it in one shared function and called it in both places.

After the fix, BM25 ranked the four correct chunks in the top four with scores
around 11 to 12, and the next result dropped to 2.0. Problem solved, and it was
a good lesson in how much retrieval quality depends on tokenization.

## Problem 2: hybrid retrieved the right chunk, but the answer was still "I don't know"

With BM25 working and fused into the hybrid retriever, I re-ran the full test
set. BM25 alone had found the answer, so I expected the end-to-end query to work.
It didn't. "What is all-MiniLM-L6-v2?" still returned "I don't know."

How I analyzed it: I printed the vector ranking, the BM25 ranking, and the fused
ranking side by side, and flagged which chunks actually contained the definition.
This is what I found. The only chunk that defines the model (chunk `::9`, which
says the model "is lightweight and works well for basic retrieval tasks") sat at
BM25 rank 4, was absent from the vector top 10 entirely, and landed at rank 9 in
the fused list. The pipeline only passes the top 5 chunks to the model, so the
one useful chunk was two slots out of reach.

The root cause was in how RRF works. It rewards agreement between the two
retrievers. Chunk `::9` only got a vote from BM25, because vector search never
surfaced it, so it scored lower than chunks that both retrievers had ranked. The
chunks that filled the top 5 were ones that mention the model name inside a code
line but never explain what it is. RRF can't tell "defines the model" from
"mentions the model," because it only sees rank position.

The fix: I measured where `::9` sat in the full vector ranking. It was at rank
15, just past my candidate pool of 10. So I raised the pool that each retriever
contributes to fusion from 10 to 20. That let vector's rank-15 result count,
which gave `::9` a second vote, which moved it from fused rank 9 up to rank 4,
inside the top 5. I tested pool sizes of 20, 30, 50, and the full corpus, and
they all put it at rank 4, so 20 was enough. This stayed inside Project 2's scope
because it only touched the retrieval config, not the pipeline.

## Problem 3: even with the right chunk in front of it, the model wouldn't answer

Retrieval was now correct. Chunk `::9` was in the top 5 and being handed to the
model. And the query still returned "I don't know."

How I analyzed it: I separated retrieval from generation. I called the generator
with only chunk `::9`, and it still failed. Then I called it with just the clean
definition sentence, stripped out of the surrounding code, and it answered
correctly for all three phrasings I tried, including the exact query. So the
prompt was fine and the model was capable. The problem was the chunk itself.

Chunk `::9` is about 700 characters of Python (things like `n_ctx=2048` and
`qa_chain = RetrievalQA...`) with the one useful sentence tacked on at the end.
When the definition is buried in that much code, the model reads the chunk as a
code block and skips the prose. Pull the sentence out on its own and it answers
immediately.

This is a chunking problem, not a retrieval problem, so it falls outside what
Project 2 was meant to fix. It is the same root cause as the BLEU4 failure I
noted in Project 1: a value separated from its meaning by bad chunk boundaries.
Both are the target of the next step, which is re-parsing the PDFs with Docling
so chunks respect the document structure instead of cutting blindly at a
character count.

## Where that left Project 2

Project 2's job was retrieval, and retrieval is fixed and measurable. The
definition chunk went from invisible to vector search to rank 4 in the top 5,
through the combination of BM25, RRF, and the pool-size change. That is a real
before-and-after on the exact query Project 1 failed on.

The end-to-end answer still needs better chunking, which is the next rung. I am
closing Project 2 on the retrieval result and moving the generation failure to
the chunking work, where it belongs.

## Short interview answers

**"What was a problem you faced and how did you solve it?"**

The headline query kept failing even after I added keyword search, and it failed
for three different reasons at three different stages, which I had to separate one
at a time. First, BM25 scored zero on everything because my tokenizer split on
whitespace and left punctuation attached to words, so the model name never
matched. I switched to a regex tokenizer that splits on non-alphanumeric
characters and used it for both the documents and the query. Second, once BM25
worked, fusion still buried the one useful chunk just outside the top 5, because
Reciprocal Rank Fusion rewards chunks that both retrievers agree on, and only one
retriever had found it. I measured where that chunk sat in each ranking, saw it
was at vector rank 15, and widened the candidate pool from 10 to 20 so it earned
a second vote and moved into the top 5. Third, even with the right chunk
retrieved, the model wouldn't answer, so I isolated generation from retrieval and
found the definition sentence was buried in code inside the chunk. That last one
is a chunking problem, which is the next thing I'm fixing.

**"What did you learn?"**

That "the retriever found the right document" and "the system answered the
question" are two different claims, and a failure can live in the gap between
them. I got in the habit of measuring at each stage instead of guessing, and most
of the fixes came from a small diagnostic script rather than from reading code.

**"Why RRF instead of just adding the scores?"**

Cosine distance and BM25 scores are on completely different scales, so adding or
averaging them lets one signal dominate. RRF uses rank position instead of raw
score, so it merges the two lists without needing them to be comparable.

**"What would you do differently or next?"**

Fix chunking earlier. Two of the failures I hit trace back to chunks that cut
across meaning, and no amount of retrieval tuning fixes a chunk that doesn't hold
a complete thought. That is the next project.
