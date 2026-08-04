"""
Run this once (or whenever docs/ changes) to build the Chroma vector store
using Gemini embeddings.

Usage:
    python3 ingest.py
"""
from src.chunking import get_chunks
from src.vector_store import build_vector_store
from src.config import CHROMA_DIR

if __name__ == "__main__":
    print("Loading and chunking documents...")
    chunks = get_chunks()
    print(f"  -> {len(chunks)} chunks from {len(set(c['file_name'] for c in chunks))} documents")

    print(f"Building vector store at '{CHROMA_DIR}/'...")
    build_vector_store(chunks)
    print("Done. Vector store is ready for querying.")
