from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Config:
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    top_k: int = 5
    data_dir: str = "data/"
    storage_dir: str = "storage/"

config = Config()