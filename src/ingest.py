from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import chromadb
from openai import OpenAI

from src.config import config
from src.models import Chunk, make_id

def load_documents(data_dir: str) -> list[tuple[str, str]]:
    results = []
    for file in Path(data_dir).iterdir():
        if not file.is_file():
            continue

        source = file.name
        suffix = file.suffix
        if suffix in [".txt", ".md"]:
            text = file.read_text(encoding="utf-8")
            results.append((source, text))
            print(f"Loaded: {file.name}")
        elif suffix == ".pdf":
            reader = PdfReader(file)
            text = ""
            for page in reader.pages:
                text += (page.extract_text() or "").encode("utf-8", "surrogatepass").decode("utf-8", "ignore")
            results.append((source, text))
            print(f"Loaded: {file.name}")
    return results

def chunk_documents(documents: list[tuple[str, str]]) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = config.chunk_size,
        chunk_overlap = config.chunk_overlap
    )
    chunks = []

    for source, text in documents:
        pieces = splitter.split_text(text)

        for index, piece in enumerate(pieces):
            chunk = Chunk(
                id = make_id(source, index),
                text = piece,
                source= source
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
