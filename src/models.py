#  `Chunk` dataclass with stable `id` (`"{source}::{index}"`).

from dataclasses import dataclass

@dataclass
class Chunk:
    id: str
    text: str
    source: str
    score: float = 0.0

def make_id(source: str, index: int) -> str:
    return f"{source}::{index}"
