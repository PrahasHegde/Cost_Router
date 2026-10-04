from app.ollama_client import ollama


def embed_text(text: str) -> list[float]:

    return ollama.embed(text)