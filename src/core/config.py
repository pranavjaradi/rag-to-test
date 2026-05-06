import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # LLM Settings
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1/")
    OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
    LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text-v2-moe")
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    DB_DIR = os.path.join(BASE_DIR, "db")
    
    DATA_FILE = os.path.join(DATA_DIR, "data.txt")
    INDEX_FILE = os.path.join(DB_DIR, "index.faiss")
    TEXT_FILE = os.path.join(DB_DIR, "texts.pkl")
    
    # Optional constraints
    MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "4096"))
