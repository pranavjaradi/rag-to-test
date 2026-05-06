import os
import re
from src.core.config import Config
from src.retrieval.vector_store import VectorStore
from src.llm.embeddings import get_embedding
from src.core.logger import get_logger

logger = get_logger(__name__)

# -----------------------------
# Chunking
# -----------------------------
def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
    """
    A slightly smarter chunker that tries to split by sentences rather than just words.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    # Rough sentence split (handles ., !, ?)
    sentences = re.split(r'(?<=[.!?]) +', text)
    
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        words = sentence.split()
        if current_length + len(words) > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            # Keep overlap words from the end of current_chunk for the next chunk
            overlap_words = []
            words_to_keep = overlap
            for s in reversed(current_chunk):
                s_words = s.split()
                if len(s_words) <= words_to_keep:
                    overlap_words.insert(0, s)
                    words_to_keep -= len(s_words)
                else:
                    break
            current_chunk = overlap_words
            current_length = sum(len(s.split()) for s in current_chunk)

        current_chunk.append(sentence)
        current_length += len(words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# -----------------------------
# Load Data
# -----------------------------
def load_data() -> list[dict]:
    if not os.path.exists(Config.DATA_FILE):
        raise FileNotFoundError(f"{Config.DATA_FILE} not found")

    with open(Config.DATA_FILE, "r") as f:
        text = f.read().strip()

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No data to index")

    documents = []
    for i, chunk in enumerate(chunks):
        documents.append({
            "id": i,
            "text": chunk,
            "source": Config.DATA_FILE
        })

    return documents

# -----------------------------
# Build Index
# -----------------------------
def build_index(documents: list[dict]):
    texts = [doc["text"] for doc in documents]
    
    logger.info(f"Embedding {len(texts)} chunks...")
    try:
        # Instead of embedding all at once, batched or single is fine since local. Let's do batch for local simplicity
        # If it fails due to context limits, we might need batching. get_embedding handles array.
        embeddings = get_embedding(texts)
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise RuntimeError(f"Embedding failed: {e}")

    store = VectorStore()
    store.add(embeddings, documents)
    return store

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    logger.info("Starting ingestion process...")
    documents = load_data()
    store = build_index(documents)
    store.save()

    logger.info("🚀 Ingestion complete")