import re
from typing import Protocol
import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

from src.config import config
from src.models import Chunk


# Split on runs of letters/digits, dropping all punctuation, slashes,
# quotes, and line breaks. Used for BOTH the corpus and the query so
# they tokenize identically (e.g. "all-MiniLM-L6-v2" -> all, minilm, l6, v2).
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Retriever(Protocol):
    def retrieve (self, query: str, k: int) -> list[Chunk]:
        ...

class VectorRetriever:
    def __init__(self):
        client = chromadb.PersistentClient(path=config.storage_dir)

        self.collection = client.get_or_create_collection(
            name="ask_my_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def retrieve(self, query: str, k:int) -> list[Chunk]:
        client = OpenAI()
        response = client.embeddings.create(
            model= config.embedding_model,
            input= query
        )
        vector = response.data[0].embedding

        results = self.collection.query(
            query_embeddings= [vector],
            n_results= k
        )

        chunks = []
        for i in range(len(results["ids"][0])):
            chunk = Chunk(
                id=results["ids"][0][i],
                text= results["documents"][0][i],
                source= results["metadatas"][0][i]["source"],
                score= results["distances"][0][i],
            )
            chunks.append(chunk)
        return chunks
    
class BM25Retriever:
    def __init__(self):
        client = chromadb.PersistentClient(path=config.storage_dir)

        self.collection = client.get_or_create_collection(
        name="ask_my_docs",
        metadata={"hnsw:space": "cosine"},
        )

        data = self.collection.get()
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.sources = [m["source"] for m in data["metadatas"]]

        tokenized_corpus = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)


    def retrieve(self, query:str, k:int) -> list[Chunk]:
        tokens = tokenize(query)

        scores = self.bm25.get_scores(tokens)

        top_indices = sorted(range(len(scores)), key = lambda i: scores[i], reverse=True)[:k]

        chunks = []
        for i in top_indices:
            chunk = Chunk(
                id = self.ids[i],
                text = self.texts[i],
                source = self.sources[i],
                score = scores[i],
            )
            chunks.append(chunk)

        return chunks

def reciprocal_rank_fusion(vector_results: list[Chunk], bm25_results: list[Chunk], k: int) -> list[Chunk]:
    fused_scores = {}
    chunk_by_id = {}

    # walk BOTH ranked lists
    for results in (vector_results, bm25_results):
        for rank, chunk in enumerate(results, start=1):
            fused_scores[chunk.id] = fused_scores.get(chunk.id, 0.0) + 1 / (config.rrf_k + rank)

            chunk_by_id[chunk.id] = chunk
        
    top_ids = sorted(fused_scores, key = lambda cid: fused_scores[cid], reverse=True)[:k]

     # rebuild Chunk list; stash the fused score onto each chunk

    fused = []
    for cid in top_ids:
        chunk = chunk_by_id[cid]
        chunk.score = fused_scores[cid]
        fused.append(chunk)
    return fused

class HybridRetriever:
    def __init__(self):
        self.vector = VectorRetriever()
        self.bm25 = BM25Retriever()

    def retrieve(self, query: str, k:int) -> list[Chunk]:
        vector_results = self.vector.retrieve(query, config.vector_top_k)
        bm25_results = self.bm25.retrieve(query, config.bm25_top_k)

        return reciprocal_rank_fusion(vector_results, bm25_results, k)