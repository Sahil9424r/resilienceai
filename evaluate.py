"""
Runs the full RAG pipeline over data/test_questions.csv, scores retrieval
and refusal accuracy, and writes results.csv + an error analysis printout.

Usage:
    python3 evaluate.py
"""
import os
import time
import pandas as pd

from src.vector_store import load_vector_store, retrieve
from src.generation import generate_answer
from src.config import DATA_DIR, REFUSAL_TEXT, TOP_K

# Free-tier limit: 5 requests per minute for gemini-2.5-flash
# Sleep 13s between calls to stay safely within the limit
SLEEP_BETWEEN_QUESTIONS = 13  # seconds
MAX_RETRIES = 3               # retries on 429 rate-limit errors


def generate_answer_with_retry(question, retrieved):
    """Wraps generate_answer with retry logic for 429 rate-limit errors."""
    for attempt in range(MAX_RETRIES):
        try:
            return generate_answer(question, retrieved)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                # Parse retry delay from error if possible, else use backoff
                wait = 60 * (attempt + 1)
                print(f"  Rate limit hit. Waiting {wait}s before retry {attempt + 1}/{MAX_RETRIES}...")
                time.sleep(wait)
            else:
                raise  # re-raise non-rate-limit errors immediately
    raise RuntimeError(f"Max retries exceeded for question: {question}")


def run_evaluation():
    collection = load_vector_store()
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_questions.csv"))

    rows = []
    for _, row in test_df.iterrows():
        question = row["question"]
        expected_present = row["answer_present_in_documents"]
        expected_doc = row["likely_source_document"]

        retrieved = retrieve(question, collection, top_k=TOP_K)
        answer = generate_answer_with_retry(question, retrieved)

        refused = answer.strip() == REFUSAL_TEXT
        top_file = retrieved[0]["file_name"] if retrieved else None
        top_score = retrieved[0]["score"] if retrieved else 0

        if expected_present == "No":
            correct = refused
        else:
            correct = (not refused) and (top_file == expected_doc)

        rows.append({
            "question_id": row["question_id"],
            "question": question,
            "expected_present": expected_present,
            "expected_doc": expected_doc,
            "retrieved_doc": top_file,
            "retrieved_section": retrieved[0]["section_id"] if retrieved else None,
            "top_score": round(top_score, 3),
            "answer": answer,
            "refused": refused,
            "correct": correct,
        })
        print(f"  {row['question_id']} done")
        time.sleep(SLEEP_BETWEEN_QUESTIONS)  # respect free-tier 5 RPM limit

    return pd.DataFrame(rows)


def error_analysis(results_df):
    errors = results_df[~results_df["correct"]]
    print(f"\nTotal questions: {len(results_df)}")
    print(f"Correct: {results_df['correct'].sum()}")

    retrieval_acc = results_df[results_df["expected_present"] == "Yes"]["correct"].mean()
    refusal_acc = results_df[results_df["expected_present"] == "No"]["correct"].mean()
    print(f"Retrieval accuracy (answerable): {retrieval_acc:.2%}")
    print(f"Refusal accuracy (unanswerable): {refusal_acc:.2%}")

    if len(errors) > 0:
        print("\n--- Errors ---")
        for _, e in errors.iterrows():
            print(f"[{e['question_id']}] {e['question']}")
            print(f"   expected_present={e['expected_present']}, expected_doc={e['expected_doc']}")
            print(f"   retrieved_doc={e['retrieved_doc']}, refused={e['refused']}\n")


if __name__ == "__main__":
    print("Running evaluation over test_questions.csv (calls the Gemini API for each question)...")
    results_df = run_evaluation()
    results_df.to_csv("results.csv", index=False)
    error_analysis(results_df)
    print("\nSaved results.csv")
