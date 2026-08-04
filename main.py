"""
Ask questions against the RAG assistant.

Usage:
    python main.py                   # interactive mode - type questions in terminal
    python main.py "your question"   # single question mode
"""
import sys
from src.vector_store import load_vector_store, retrieve
from src.generation import generate_answer
from src.config import TOP_K


def ask(question, top_k=TOP_K):
    collection = load_vector_store()
    retrieved = retrieve(question, collection, top_k=top_k)
    answer = generate_answer(question, retrieved)
    return answer, retrieved


def print_answer(question, answer, retrieved):
    """Neatly prints the question, answer, and sources."""
    print(f"\nQ: {question}\n")
    print(f"A: {answer}\n")
    print("Retrieved sections used:")
    for r in retrieved:
        print(f"  - {r['section_id']} ({r['document_title']}), score={r['score']:.3f}")
    print()  # blank line for readability


if __name__ == "__main__":

    # ── Mode 1: Question passed as command-line argument ──────────────────────
    if len(sys.argv) >= 2:
        question = sys.argv[1]
        answer, retrieved = ask(question)
        print_answer(question, answer, retrieved)

    # ── Mode 2: Interactive terminal input loop ───────────────────────────────
    else:
        print("=" * 60)
        print("  RAG Assistant — Disaster Management Q&A")
        print("  Type your question and press Enter.")
        print("  Type 'exit' or 'quit' to stop.")
        print("=" * 60)

        # Load the vector store once — reused for all questions in the loop
        print("\nLoading vector store...")
        collection = load_vector_store()
        print("Ready! Ask your question.\n")

        while True:
            try:
                question = input("Your question: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if not question:
                print("  (Please type a question)\n")
                continue

            if question.lower() in ("exit", "quit"):
                print("Goodbye!")
                break

            # Get answer and retrieved chunks
            retrieved = retrieve(question, collection, top_k=TOP_K)
            answer = generate_answer(question, retrieved)
            print_answer(question, answer, retrieved)
