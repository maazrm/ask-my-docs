from dotenv import load_dotenv
load_dotenv()

from src.config import config
from src.ingest import load_documents, chunk_documents, build_index
from src.retrieve import VectorRetriever, HybridRetriever
from src.pipeline import RagPipeline

def main():
    documents = load_documents(config.data_dir)
    chunks = chunk_documents(documents)
    count = build_index(chunks)
    print(f"Index ready — {count} chunks")

    pipeline = RagPipeline(retriever=HybridRetriever())

    question = input("\nAsk a question:")

    answer = pipeline.ask(question)

    # step 5 - print answer
    print(f"\nAnswer: {answer.text}")

    # step 6 - print chunks
    print("\nRetrieved chunks:")
    for chunk in answer.chunks:
        print("---")
        print(f"source: {chunk.source}")
        print(f"score:  {chunk.score}")
        print(f"text:   {chunk.text[:100]}...")

if __name__ == "__main__":
    main()