import numpy as np
from openai import OpenAI
from src.core.config import Config

client = OpenAI(
    base_url=Config.OLLAMA_BASE_URL,
    api_key=Config.OLLAMA_API_KEY,
)

def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / (norms + 1e-10)

def get_embedding(text):
    response = client.embeddings.create(
        model=Config.EMBED_MODEL,
        input=text
    )

    embeddings = [item.embedding for item in response.data]
    emb = np.array(embeddings, dtype="float32")

    if emb.ndim == 1:
        emb = np.expand_dims(emb, axis=0)

    return normalize(emb)