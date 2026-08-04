# RAG Assistant for Disaster Management Guidelines (Gemini edition)

A small Retrieval-Augmented Generation system that answers questions from
disaster-management SOPs, citing section IDs (e.g. `FLOOD-3`) and refusing
to answer when the fact isn't in the documents. Both the embedding model
and the generation model are Gemini API calls, authenticated with a single
`GEMINI_API_KEY`.

## Architecture

```
Question
   │
   ▼
Gemini embedding (text-embedding-004, task_type=retrieval_query)
   │
   ▼
Chroma (persistent vector DB)  ──►  top-k sections
                                        │
                                        ▼
                          Gemini generation (gemini-2.5-flash)
                          produces grounded answer, citing section
                          IDs, or refuses if not found
```

- **Vector database:** [Chroma](https://www.trychroma.com/), persisted locally in `chroma_db/`, cosine distance.
- **Embeddings:** Gemini `text-embedding-004`, called through a custom Chroma
  embedding function. Documents are embedded with `task_type="retrieval_document"`
  at ingest time; queries are embedded with `task_type="retrieval_query"` at
  search time — Gemini's embedding model is tuned to produce better matches
  when these are set correctly for retrieval use cases.
- **Generation:** Gemini `gemini-2.5-flash`, called with a system prompt that
  enforces grounding, citation, and refusal behaviour.
- **Secrets:** a single `GEMINI_API_KEY` is loaded from `.env` via
  `python-dotenv` and reused for both the embedding and generation calls —
  never hardcoded, never committed (`.env` is gitignored).

## Project structure

```
project5-rag-assistant/
├── .env.example              # template for your API key — copy to .env
├── .gitignore                # excludes .env, chroma_db/, results.csv, caches
├── requirements.txt
├── README.md                  # this file
├── REPORT.md                  # methodology + error analysis writeup
├── ingest.py                  # builds/rebuilds the vector store (run once)
├── main.py                    # ask a single question from the CLI
├── evaluate.py                # runs the full test set + scoring
├── docs/                      # source SOP markdown files (the knowledge base)
│   ├── flood_sop.md
│   ├── heatwave_action_plan.md
│   ├── cyclone_preparedness_sop.md
│   ├── district_incident_response_protocol.md
│   ├── relief_shelter_management_guidelines.md
│   └── risk_communication_checklist.md
├── data/
│   ├── source_metadata.csv    # document_id/title/department per file
│   └── test_questions.csv     # 20 eval questions with ground truth
├── src/
│   ├── config.py               # loads .env, holds all settings
│   ├── chunking.py             # splits docs into section-level chunks
│   ├── vector_store.py         # Chroma + Gemini embedding logic
│   └── generation.py           # Gemini generation call + grounding prompt
├── chroma_db/                  # persisted vector store (gitignored, auto-created)
└── results.csv                 # produced by evaluate.py
```

## Setup

```bash
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste in your real GEMINI_API_KEY
# get a free key at https://aistudio.google.com/apikey
```

## Usage

**1. Build the vector store** (run once, or after editing files in `docs/`):
```bash
python3 ingest.py
```

**2. Ask a single question:**
```bash
python3 main.py "When should the district control room be activated?"
```

**3. Run the full evaluation set** (scores retrieval + refusal accuracy, writes `results.csv`):
```bash
python3 evaluate.py
```

## Required behaviour (enforced via the system prompt in `src/generation.py`)
- Every answer cites a section ID, e.g. `(FLOOD-3)`.
- If the answer isn't in the documents, the assistant responds exactly:
  `"Not found in the provided documents."`
- The assistant is instructed never to invent phone numbers, compensation
  amounts, vendor names, or laws not present in the source sections.

## Notes on API usage
- `evaluate.py` makes one embedding call (for retrieval) and one generation
  call per test question (20 questions = ~20 of each), with a 1-second
  pause between questions to stay comfortably within free-tier rate limits.
  Adjust or remove the `time.sleep(1)` in `evaluate.py` if you're on a paid
  tier with higher limits.
- `ingest.py` batches embedding calls (10 chunks per call) to reduce the
  total number of API round-trips at build time.

See `REPORT.md` for the full methodology writeup and error analysis.
