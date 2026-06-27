from dataclasses import dataclass
from src.config import config
from src.models import Chunk
from src.retrieve import Retriever
from src.generate import generate_answer

@dataclass
class Answer:
    text: str
    chunks: list[Chunk]

class RagPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
    
    def ask(self, query: str) -> Answer:
        # 1. retrieve top-k chunks using self.retriever
        # 2. generate answer using the chunks
        # 3. return Answer object with both text and chunks
        chunks = self.retriever.retrieve(query, config.top_k)
        text = generate_answer(query, chunks)

        return Answer(text=text, chunks=chunks)

