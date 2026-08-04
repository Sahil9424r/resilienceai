"""
Loads configuration from environment variables / .env file.
A single GEMINI_API_KEY is used for both the embedding model and the
generation model, since both are Gemini API calls.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root, if present

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Gemini embedding model - used for both documents and queries
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

# Gemini generation model - used to produce the final grounded answer
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")

DOCS_DIR = os.getenv("DOCS_DIR", "docs")
DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "disaster_management_docs"

TOP_K = int(os.getenv("TOP_K", 3))
REFUSAL_TEXT = "Not found in the provided documents."

if not GEMINI_API_KEY:
    print(
        "WARNING: GEMINI_API_KEY not set. Copy .env.example to .env "
        "and add your key before running ingest.py or main.py."
    )
