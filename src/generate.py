from openai import OpenAI
from src.config import config
from src.models import Chunk

def generate_answer(query: str, chunks: list[Chunk]) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[{i+1}] source: {chunk.source}\n"
        context += f"{chunk.text}\n\n"

    system_prompt = """You are a helpful assistant.
    Answer the user's question using ONLY the context provided below.
    If the answer is not in the context, say "I don't know."
    Do not use any outside knowledge.

    Context:
    """ + context

    client = OpenAI()

    response = client.chat.completions.create(
        model = config.llm_model,
        temperature = 0,
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
    )

    return response.choices[0].message.content