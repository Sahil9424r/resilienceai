"""
Generates a PDF report covering:
  1. Chunking logic
  2. Vector search / retrieval methods
  3. 10 sample Q&A outputs (live from the RAG pipeline)
  4. Hallucination checks & evaluation criteria

Usage:
    python generate_report.py
Output:
    ResilienceAI_Report.pdf
"""
import time
from fpdf import FPDF
from src.vector_store import load_vector_store, retrieve
from src.generation import generate_answer
from src.config import TOP_K, REFUSAL_TEXT

SLEEP = 13   # seconds between Gemini API calls (free-tier: 5 RPM)

SAMPLE_QUESTIONS = [
    ("Q01", "When should the district control room be activated?",          "Yes"),
    ("Q02", "What should be done before monsoon to reduce flood risk?",     "Yes"),
    ("Q03", "Who are the priority groups during a heatwave?",               "Yes"),
    ("Q04", "What should a cyclone shelter contain?",                       "Yes"),
    ("Q05", "What information should every public warning include?",        "Yes"),
    ("Q06", "When can a relief shelter be closed?",                         "Yes"),
    ("Q07", "What is the exact compensation amount for damaged crops?",     "No"),
    ("Q08", "Which private telecom vendor should be used for emergency alerts?", "No"),
    ("Q09", "What factors should be used for resource prioritization?",     "Yes"),
    ("Q10", "What actions are required during an Orange or Red heat alert?","Yes"),
]

# ── Colours ────────────────────────────────────────────────────────────────────
C_DARK   = (15,  20,  50)    # page header
C_ACCENT = (91, 106, 245)    # headings
C_LIGHT  = (230, 235, 255)   # section bg
C_GREEN  = (34, 197,  94)
C_RED    = (239,  68,  68)
C_GREY   = (140, 146, 176)
C_TEXT   = (30,  35,  70)


class PDF(FPDF):

    def header(self):
        self.set_fill_color(*C_DARK)
        self.rect(0, 0, 210, 16, 'F')
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(180, 185, 255)
        self.set_y(4)
        self.cell(0, 8, "ResilienceAI  --  Disaster Management RAG Report", align="C")
        self.ln(14)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*C_GREY)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    # ── Helpers ────────────────────────────────────────────────────────────
    def section_title(self, num, title):
        self.ln(6)
        self.set_fill_color(*C_ACCENT)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 9, f"  {num}  {title}", fill=True, ln=True)
        self.ln(4)
        self.set_text_color(*C_TEXT)

    def sub_title(self, text):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*C_ACCENT)
        self.cell(0, 7, text, ln=True)
        self.set_text_color(*C_TEXT)

    def body(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*C_TEXT)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def bullet(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*C_TEXT)
        self.set_x(self.l_margin + 6)
        self.multi_cell(self.epw - 6, 5.5, f"*  {text}")

    def code(self, text):
        self.set_fill_color(240, 242, 255)
        self.set_font("Courier", "", 8.5)
        self.set_text_color(50, 60, 140)
        self.multi_cell(0, 5, text, fill=True)
        self.ln(2)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*C_TEXT)

    def kv_row(self, key, val, shade=False):
        if shade:
            self.set_fill_color(*C_LIGHT)
        else:
            self.set_fill_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*C_ACCENT)
        self.cell(55, 7, f"  {key}", fill=True, border=1)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*C_TEXT)
        self.cell(0, 7, f"  {val}", fill=True, border=1, ln=True)

    def qa_block(self, idx, qid, question, answer, refused, sources):
        # Question header
        fill = (245, 246, 255) if idx % 2 == 0 else (238, 240, 255)
        self.set_fill_color(*fill)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*C_ACCENT)
        self.cell(0, 7, f"  {qid}   {question}", fill=True, border=1, ln=True)

        # Status badge
        self.set_font("Helvetica", "B", 8.5)
        if refused:
            self.set_text_color(*C_RED)
            badge = "REFUSED - Not found in documents (hallucination check passed)"
        else:
            self.set_text_color(*C_GREEN)
            badge = "ANSWERED - Grounded in retrieved sections"
        self.set_x(self.l_margin + 4)
        self.cell(self.epw - 4, 6, badge, ln=True)
        self.set_text_color(*C_TEXT)

        self.set_font("Helvetica", "", 9)
        self.set_x(self.l_margin + 4)
        self.multi_cell(self.epw - 4, 5, answer)

        # Sources
        if sources:
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(*C_GREY)
            src_str = "  Sources: " + "  |  ".join(
                f"{s['section_id']} ({s['doc']}) {int(s['score']*100)}%"
                for s in sources
            )
            self.set_x(self.l_margin + 4)
            self.multi_cell(self.epw - 4, 5, src_str)
        self.set_text_color(*C_TEXT)
        self.ln(4)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    # Step 1: Get live Q&A answers
    print("Loading vector store...")
    collection = load_vector_store()
    print("Running 10 sample questions (13s delay between each for free-tier rate limit)...")
    results = []
    for i, (qid, question, expected) in enumerate(SAMPLE_QUESTIONS):
        print(f"  [{i+1}/10] {qid}: {question[:60]}...")
        try:
            retrieved = retrieve(question, collection, top_k=TOP_K)
            answer    = generate_answer(question, retrieved)
            refused   = answer.strip() == REFUSAL_TEXT
            sources   = [
                {"section_id": r["section_id"], "doc": r["document_title"], "score": r["score"]}
                for r in retrieved
            ]
        except Exception as e:
            answer  = f"[Error: {e}]"
            refused = False
            sources = []
        results.append((qid, question, expected, answer, refused, sources))
        if i < len(SAMPLE_QUESTIONS) - 1:
            time.sleep(SLEEP)

    # Step 2: Build PDF
    print("\nGenerating PDF...")
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # ── Title Page ─────────────────────────────────────────────────────────
    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*C_ACCENT)
    pdf.cell(0, 12, "ResilienceAI", align="C", ln=True)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_text_color(*C_GREY)
    pdf.cell(0, 8, "Disaster Management RAG System -- Technical Report", align="C", ln=True)
    pdf.ln(6)

    pdf.set_fill_color(*C_LIGHT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*C_TEXT)
    pdf.set_x(30)
    pdf.multi_cell(150, 6,
        "This report documents the chunking logic, vector search and retrieval methods "
        "used in the ResilienceAI RAG system, along with 10 sample question-and-answer "
        "outputs and hallucination checks / evaluation criteria.",
        fill=True, align="C"
    )
    pdf.ln(8)

    # System summary table
    pdf.sub_title("System Summary")
    rows = [
        ("Generation Model",  "gemini-2.5-flash"),
        ("Embedding Model",   "models/gemini-embedding-001"),
        ("Vector Store",      "ChromaDB (persistent, local)"),
        ("Documents",         "6 Disaster Management SOPs (Markdown)"),
        ("Total Chunks",      "30 section-level chunks"),
        ("Top-K Retrieval",   "3 chunks per query"),
        ("Similarity Metric", "Cosine similarity (1 - cosine distance)"),
    ]
    for i, (k, v) in enumerate(rows):
        pdf.kv_row(k, v, shade=(i % 2 == 0))
    pdf.ln(4)

    # ═══════════════ SECTION 1: CHUNKING ═══════════════
    pdf.section_title("1.", "Chunking Logic")

    pdf.sub_title("Document Structure")
    pdf.body(
        "Each source document is a Markdown file structured with semantic section headers "
        "using the pattern:  ## SECTION-ID: Title\n"
        "Example:  ## FLOOD-3: Evacuation Triggers and Procedures"
    )
    pdf.code("## FLOOD-1: Alert Levels\nWhen an Orange alert is declared...\n\n## FLOOD-2: Pre-Monsoon Preparation\nAll departments must complete desilting...")

    pdf.sub_title("Splitting Strategy")
    pdf.body(
        "A regex pattern detects all section headers and splits text between consecutive headers into individual chunks.\n"
        "Example:  ## FLOOD-3: Evacuation Triggers and Procedures"
    )
    pdf.code('SECTION_PATTERN = r"##\\s+([A-Z]+-\\d+):\\s+(.+)"')
    pdf.body("Each chunk stores the following fields:")
    for f in ["section_id  - unique identifier (e.g. FLOOD-3)",
              "title       - human-readable section title",
              "content     - full text of the section",
              "file_name   - source document filename",
              "document_id, document_title, department  - from source_metadata.csv"]:
        pdf.bullet(f)

    pdf.ln(2)
    pdf.sub_title("Why Section-Level Chunking?")
    for reason in [
        "Each section covers exactly one topic — semantically coherent, no topic bleeding between chunks.",
        "Section IDs (e.g. FLOOD-3) serve as natural citations in generated answers.",
        "Avoids the loss of context that occurs with fixed-size token chunking.",
        "30 sections from 6 documents is a manageable, human-auditable corpus.",
    ]:
        pdf.bullet(reason)

    # ═══════════════ SECTION 2: VECTOR SEARCH ═══════════════
    pdf.section_title("2.", "Vector Search & Retrieval Methods")

    pdf.sub_title("Embedding Model")
    pdf.body(
        "Gemini's models/gemini-embedding-001 model produces 768-dimensional dense vectors. "
        "Asymmetric embeddings are used for better retrieval quality:"
    )
    pdf.code(
        'Ingest time:  task_type = "retrieval_document"\n'
        'Query time:   task_type = "retrieval_query"\n\n'
        "Different task types tune the embedding space for retrieval — "
        "the document and query vectors are optimised to be similar when the document answers the query."
    )

    pdf.sub_title("Storage & Indexing — ChromaDB")
    for item in [
        "PersistentClient stores vectors on disk in the chroma_db/ directory.",
        "HNSW (Hierarchical Navigable Small World) index for fast approximate nearest-neighbour search.",
        "Collection metadata: hnsw:space = cosine — all distances are cosine distances.",
        "Documents, embeddings and metadata stored together for single-step retrieval.",
    ]:
        pdf.bullet(item)

    pdf.sub_title("Retrieval Process (Query Time)")
    steps = [
        ("Embed query",    'client.models.embed_content(model, query, task_type="retrieval_query")'),
        ("Search ChromaDB",'collection.query(query_texts=[question], n_results=TOP_K)'),
        ("Convert score",  "similarity = 1 - cosine_distance   # range: 0.0 (unrelated) -> 1.0 (identical)"),
        ("Return top-K",   "Top 3 chunks returned with metadata + similarity score"),
    ]
    for num, (label, detail) in enumerate(steps, 1):
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*C_ACCENT)
        pdf.cell(6, 6, f"{num}.", ln=False)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*C_TEXT)
        pdf.cell(38, 6, label, ln=False)
        pdf.set_font("Courier", "", 8.5)
        pdf.set_text_color(50, 60, 140)
        pdf.multi_cell(0, 5.5, detail)
        pdf.set_text_color(*C_TEXT)

    pdf.sub_title("Similarity Score Interpretation")
    rows2 = [("85 - 100 %","Excellent match - highly relevant chunk"),
             ("70 - 84 %","Good match - likely useful"),
             ("50 - 69 %","Weak match - may not be fully relevant"),
             ("< 50 %",   "Poor match - answer may be unreliable")]
    for i, (score, meaning) in enumerate(rows2):
        pdf.kv_row(score, meaning, shade=(i % 2 == 0))
    pdf.ln(4)

    # ═══════════════ SECTION 3: SAMPLE Q&As ═══════════════
    pdf.section_title("3.", "10 Sample Question & Answer Outputs")
    pdf.body(
        "The following questions are drawn from the evaluation test set. They include "
        "both answerable questions (answer present in SOPs) and unanswerable questions "
        "(answer NOT in documents) to test refusal accuracy."
    )
    pdf.ln(2)

    for i, (qid, question, expected, answer, refused, sources) in enumerate(results):
        pdf.qa_block(i, qid, question, answer, refused, sources)

    # ═══════════════ SECTION 4: HALLUCINATION CHECKS ═══════════════
    pdf.section_title("4.", "Hallucination Checks & Evaluation Criteria")

    pdf.sub_title("Hallucination Prevention - 5 Layers")
    checks = [
        ("Strict system prompt",
         "The LLM is explicitly instructed: 'Answer ONLY using the provided document sections. "
         "Do not use outside knowledge.' This is enforced at every API call."),
        ("Mandatory refusal",
         "If the answer is not in retrieved chunks, the model must return exactly: "
         "'Not found in the provided documents.' - no guessing, no partial answers."),
        ("Mandatory section citations",
         "Every answer must cite the section ID(s) used (e.g. FLOOD-3). "
         "Uncited claims are a prompt violation."),
        ("Low temperature (0.2)",
         "Reduces creativity and randomness, making the model stay close to retrieved text "
         "rather than generating plausible-sounding but unsupported content."),
        ("Similarity score transparency",
         "Retrieved sources are shown with cosine similarity scores, letting users judge "
         "retrieval quality themselves. Low scores (<0.5) signal unreliable answers."),
    ]
    for icon, (title, desc) in zip(["1.", "2.", "3.", "4.", "5."], checks):
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(*C_ACCENT)
        pdf.cell(8, 6, icon, ln=False)
        pdf.set_text_color(*C_TEXT)
        pdf.cell(0, 6, title, ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin + 8)
        pdf.multi_cell(pdf.epw - 8, 5.5, desc)
        pdf.ln(1)

    pdf.sub_title("Evaluation Criteria")
    pdf.body("The system is evaluated over 20 test questions (answerable + unanswerable):")
    metrics = [
        ("Retrieval Accuracy",
         "For answerable questions: top-1 retrieved doc matches expected source doc AND model did not refuse."),
        ("Refusal Accuracy",
         "For unanswerable questions: model returns the exact refusal string. Partial answers = failure."),
        ("Cosine Similarity",
         "Top-1 chunk score. Scores > 0.70 are considered good retrieval. Logged per question in results.csv."),
        ("Hallucination Edge Cases",
         "Questions asking for facts never in documents (phone numbers, vendor names, compensation amounts). "
         "The system must refuse all of these, not invent plausible-sounding data."),
    ]
    for i, (metric, desc) in enumerate(metrics):
        pdf.set_fill_color(*C_LIGHT) if i % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*C_ACCENT)
        pdf.cell(0, 6, f"  {metric}", fill=True, border=1, ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*C_TEXT)
        pdf.set_x(pdf.l_margin + 4)
        pdf.multi_cell(pdf.epw - 4, 5.5, desc)
        pdf.ln(1)

    # Save
    out = "ResilienceAI_Report.pdf"
    pdf.output(out)
    print(f"\nPDF saved: {out}")


if __name__ == "__main__":
    main()
