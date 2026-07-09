from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import chromadb
from openai import OpenAI

from src.config import config
from src.models import Chunk, make_id

#docling
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

def load_documents(data_dir: str) -> list[tuple[str, object]]:
    converter = DocumentConverter()
    results = []
    for file in Path(data_dir).iterdir():
        if not file.is_file():
            continue
        if file.suffix in (".pdf", ".md", ".txt"):
            doc = converter.convert(str(file)).document
            results.append((file.name, doc))
            print(f"Loaded: {file.name}")
    return results


def chunk_documents(documents: list[tuple[str, object]]) -> list[Chunk]:
    chunker = HybridChunker(max_tokens = config.chunk_max_tokens)
    chunks = []
    for source, doc in documents:
        for i, ch in enumerate(chunker.chunk(dl_doc=doc)):
            text = chunker.contextualize(chunk = ch)
            chunk = Chunk(
                id = make_id(source, i),
                text = text,
                source = source
            )
            chunks.append(chunk)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    # create OpenAI client
    # call client.embeddings.create with config.embedding_model
    # return list of vectors
    client = OpenAI()
    response = client.embeddings.create(
        model = config.embedding_model,
        input=texts
    )
    vectors = [item.embedding for item in response.data]
    print(f"Length of chunks: {len(vectors)}")
    return vectors


# documents = load_documents(config.data_dir)
# chunks = chunk_documents(documents)
# vectors = embed_texts([chunk.text for chunk in chunks])

def build_index(chunks: list[Chunk]) -> int:

    client = chromadb.PersistentClient(path=config.storage_dir)

    collection = client.get_or_create_collection(
        name="ask_my_docs",
        metadata={"hnsw:space": "cosine"}
    )

    if collection.count()  == 0:
        texts = [chunk.text for chunk in chunks]
        vectors = embed_texts(texts)
        collection.add(
            ids = [chunk.id for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"source": chunk.source} for chunk in chunks]
        )
    return collection.count()
