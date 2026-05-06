from src.retrieval.vector_store import VectorStore
from src.llm.client import LLMClient
from src.core.time_utils import TimeUtils
from src.core.logger import get_logger

logger = get_logger(__name__)

# -----------------------------
# Initialize
# -----------------------------
store = VectorStore()
try:
    store.load()
except FileNotFoundError:
    logger.warning("Vector store not found. Please run ingest.py first.")

llm_client = LLMClient()

# -----------------------------
# Search
# -----------------------------
@TimeUtils.time_it
def search(query: str, k: int = 5) -> list[dict]:
    return store.search(query, k)

# -----------------------------
# Generate
# -----------------------------
def generate_answer(query: str, contexts: list[dict]) -> str:
    context_text = "\n\n".join([doc["text"] for doc in contexts])
    return llm_client.generate_answer(query, context_text)

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    query_text = "What is sadness?"

    logger.info(f"Query: {query_text}")
    results = search(query_text)
    
    logger.info(f"Found {len(results)} relevant contexts.")
    for i, res in enumerate(results):
        logger.info(f"  [{i+1}] Source: {res['source']}, ID: {res['id']}")

    answer = generate_answer(query_text, results)

    logger.info("--- Answer ---")
    logger.info(answer)