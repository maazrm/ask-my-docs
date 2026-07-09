from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Config:
    chunk_size: int = 800
    chunk_overlap: int = 120
    chunk_max_tokens: int = 512
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    top_k: int = 5
    data_dir: str = "data/"
    storage_dir: str = "storage/"

    # Project 2 — hybrid retrieval knobs
    rrf_k: int = 60          # RRF smoothing constant (standard default)
    bm25_top_k: int = 20     # BM25 candidates to fuse (> top_k on purpose)
    vector_top_k: int = 20   # vector candidates to fuse; 20 lets the definition
                             # chunk (vector rank 15) earn its 2nd RRF vote

config = Config()