from typing import Protocol
import chromadb
from openai import OpenAI

from src.config import config
from src.models import Chunk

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