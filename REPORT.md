# RAG Assistant — Methodology & Analysis (Gemini edition)

## 1. Architecture

| Stage | Tool | Notes |
|---|---|---|
| Chunking | Custom regex | Splits on `## SECTION-ID: Title`, preserving IDs exactly |
| Metadata | pandas + `source_metadata.csv` | Adds document_id/title to every chunk |
| Embedding | Gemini `text-embedding-004` | One API call type; asymmetric doc/query task types |
| Vector DB | Chroma (persistent, local) | `chroma_db/`, cosine distance |
| Generation | Gemini `gemini-2.5-flash` | Grounded, cited, refusal-aware system prompt |
| Secrets | `.env` via `python-dotenv` | Single `GEMINI_API_KEY` for both embedding + generation |

## 2. Why these choices

**Single-provider design:** using Gemini for both embedding and generation
means one API key, one billing account, and one client library
(`google-genai`) to manage — simpler than mixing providers, and Gemini's
embedding model is specifically designed to pair well with Gemini
generation models.

**Asymmetric embeddings (`retrieval_document` vs `retrieval_query`):**
Gemini's embedding API accepts a `task_type` parameter. Documents are
embedded once at ingest time with `task_type="retrieval_document"`;
incoming questions are embedded at search time with
`task_type="retrieval_query"`. This produces better-aligned vectors for
retrieval than embedding both the same way, since the model is trained
to expect this asymmetry for search use cases specifically (as opposed to,
say, semantic similarity or classification use cases).

**Chroma as the vector store:** unchanged rationale from the TF-IDF
iteration — persistent local storage, native metadata alongside vectors,
simple query API. The only thing that changed is *what* generates the
vectors (Gemini instead of TF-IDF); Chroma's interface (`build_vector_store`,
`load_vector_store`, `retrieve`) stayed identical, which is the benefit of
isolating the embedding function behind Chroma's standard interface.

**LLM generation (`gemini-2.5-flash`) over extractive templating:** lets
answers be reworded naturally while a strict system prompt (see
`src/generation.py`) keeps them grounded: answer only from provided
sections, cite section IDs, and use an exact refusal string when the fact
isn't present.

## 3. Hallucination-control strategy

1. **Constrained context** — the LLM only ever sees the top-k retrieved
   sections in its prompt, never the full document set.
2. **Explicit refusal instruction** — the system prompt requires the exact
   string `"Not found in the provided documents."` when the answer isn't
   present.
3. **Explicit "never invent" list** — phone numbers, compensation amounts,
   vendor names, and laws are called out by name in the system prompt,
   matching the categories `test_questions.csv`'s unanswerable questions
   probe for (Q008 vendor, Q012 phone number, Q019 specific figure).
4. **Citation requirement** — forcing every answer to cite a section ID
   makes fabrication auditable: an answer with a citation can be checked
   against the actual source text.
5. **Low temperature (0.2)** for generation — reduces creative
   embellishment in favor of sticking closely to the retrieved text.

## 4. Known limitation to test for

Semantic embeddings (Gemini) generally reduce the "surface word overlap"
failure mode seen with TF-IDF (e.g. a flood-prevention question wrongly
matching a heatwave section due to shared vocabulary), since embeddings
capture meaning rather than exact words. However, they can introduce a
different risk: a "trap" question (e.g. asking for a specific phone number)
may still retrieve a topically-related section (e.g. about communication
protocols) with high semantic similarity, even though the specific fact
isn't there. The LLM's refusal instinct is still the real second line of
defense — retrieval similarity alone is never sufficient proof that an
answer exists in the source. Running `evaluate.py` and checking refusal
accuracy on Q007/Q008/Q012/Q016/Q019 tests exactly this.

## 5. Suggested next steps
- Compare Gemini embedding retrieval accuracy against the earlier TF-IDF
  baseline on the same 20 test questions, to quantify the improvement.
- Add a second LLM pass that explicitly verifies "does this retrieved
  section literally answer this question?" before generation, as an extra
  hallucination guard beyond the system prompt alone.
- Expand `test_questions.csv` beyond 20 questions for a statistically
  firmer accuracy estimate.
- Consider Gemini's `gemini-embedding-001` model (higher-dimensional,
  more recent) if retrieval quality needs further improvement, at the cost
  of slightly higher latency/cost per embedding call.
