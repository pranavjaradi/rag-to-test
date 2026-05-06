import os
import pickle
import faiss
import numpy as np
from src.llm.embeddings import get_embedding, normalize
from src.core.config import Config
from src.core.logger import get_logger

logger = get_logger(__name__)

class VectorStore:
    def __init__(self, dim: int = None):
        self.dim = dim
        if dim:
            self.index = faiss.IndexFlatIP(dim)
        else:
            self.index = None
        self.documents = []

    def add(self, embeddings: np.ndarray, documents: list[dict]):
        if len(embeddings) == 0:
            return
            
        embeddings = normalize(embeddings)
        
        if self.index is None:
            self.dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(self.dim)
            
        self.index.add(embeddings)
        self.documents.extend(documents)
        logger.info(f"✅ Added {len(documents)} chunks to Vector Store. Total: {self.index.ntotal}")

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not self.index or self.index.ntotal == 0:
            return []
            
        q_emb = get_embedding(query)
        distances, indices = self.index.search(q_emb, k)
        
        results = []
        for i in indices[0]:
            if i != -1 and i < len(self.documents):
                results.append(self.documents[i])
                
        return results

    def save(self):
        os.makedirs(Config.DB_DIR, exist_ok=True)
        if self.index:
            faiss.write_index(self.index, Config.INDEX_FILE)
            with open(Config.TEXT_FILE, "wb") as f:
                pickle.dump(self.documents, f)
            logger.info("💾 Index + metadata saved")

    def load(self):
        if os.path.exists(Config.INDEX_FILE) and os.path.exists(Config.TEXT_FILE):
            self.index = faiss.read_index(Config.INDEX_FILE)
            with open(Config.TEXT_FILE, "rb") as f:
                self.documents = pickle.load(f)
            self.dim = self.index.d
            logger.info(f"📂 Loaded Vector Store with {self.index.ntotal} items.")
        else:
            raise FileNotFoundError("Vector store files not found.")
