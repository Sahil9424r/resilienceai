"""
Calls the Gemini API to generate a grounded answer from retrieved chunks.
Uses the same GEMINI_API_KEY as the embedding step (src/vector_store.py) --
one key, two different Gemini model types (embedding + generation).
"""
from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GENERATION_MODEL, REFUSAL_TEXT

_client = None


def get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to a .env file (see .env.example)."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


SYSTEM_PROMPT = f"""You are a disaster-management guideline assistant.

Rules you must always follow:
1. Answer ONLY using the provided document sections below. Do not use outside knowledge.
2. Every answer must cite the section ID(s) used, e.g. "(FLOOD-3)".
3. If the answer is not present in the provided sections, respond with EXACTLY this text
   and nothing else: "{REFUSAL_TEXT}"
4. Never invent or guess specific facts that are not in the sections -- especially
   phone numbers, compensation amounts, vendor/brand names, laws, or statistics.
5. Keep answers concise (2-4 sentences) and in plain language.
"""


def build_context(retrieved_chunks):
    parts = []
    for c in retrieved_chunks:
        parts.append(f"[{c['section_id']}] {c['document_title']} -- {c['title']}\n{c['content']}")
    return "\n\n".join(parts)


def generate_answer(question, retrieved_chunks):
    context = build_context(retrieved_chunks)

    user_message = f"""Document sections:
{context}

Question: {question}"""

    client = get_client()
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=300,
            temperature=0.2,
        ),
    )

    return response.text.strip()
