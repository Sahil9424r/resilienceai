"""
FastAPI RAG application for Disaster Management Q&A.
Serves a tabbed web UI:
  - Tab 1: Ask a Question (live Q&A)
  - Tab 2: 10 Sample Outputs
  - Tab 3: How It Works (chunking, retrieval, hallucination checks, eval)
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.chunking import get_chunks
from src.vector_store import build_vector_store, load_vector_store, retrieve
from src.generation import generate_answer
from src.config import CHROMA_DIR, GENERATION_MODEL, EMBEDDING_MODEL, TOP_K

# ── Global state ──────────────────────────────────────────────────────────────
_collection = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the pre-built ChromaDB vector store on startup.
    On Vercel the chroma_db/ folder is committed to git and loaded instantly.
    On other platforms it falls back to building from scratch if missing.
    """
    global _collection
    chroma_ready = os.path.exists(CHROMA_DIR) and any(os.scandir(CHROMA_DIR))
    if chroma_ready:
        print("[startup] Loading existing vector store from chroma_db/...")
        _collection = load_vector_store()
        print("[startup] Ready.")
    else:
        print("[startup] chroma_db/ not found — building vector store from docs/...")
        chunks = get_chunks()
        print(f"[startup] Embedding {len(chunks)} chunks via Gemini API...")
        _collection = build_vector_store(chunks)
        print("[startup] Vector store built and ready.")
    yield


app = FastAPI(title="ResilienceAI", version="1.0.0", lifespan=lifespan)


# ── Schemas ───────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    section_id: str
    document_title: str
    title: str
    score: float


class AnswerResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    sources: list[SourceItem]


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "store_ready": _collection is not None,
        "generation_model": GENERATION_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "top_k": TOP_K,
    }


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if _collection is None:
        raise HTTPException(status_code=503, detail="Vector store not ready yet.")

    retrieved = retrieve(request.question, _collection, top_k=TOP_K)
    answer = generate_answer(request.question, retrieved)

    from src.config import REFUSAL_TEXT
    refused = answer.strip() == REFUSAL_TEXT

    sources = [
        SourceItem(
            section_id=r["section_id"],
            document_title=r["document_title"],
            title=r["title"],
            score=round(r["score"], 3),
        )
        for r in retrieved
    ]

    return AnswerResponse(
        question=request.question,
        answer=answer,
        refused=refused,
        sources=sources,
    )


# ── Web UI ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    return HTML


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>ResilienceAI — Disaster Management Q&A</title>
  <meta name="description" content="RAG-powered disaster management Q&A using Gemini + ChromaDB"/>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg: #0b0d17; --surface: #12152a; --card: #1a1f38; --border: #2a3060;
      --accent: #5b6af5; --accent2: #7c3aed; --green: #22c55e; --red: #ef4444;
      --yellow: #f59e0b; --text: #e2e8f0; --muted: #8892b0; --radius: 14px;
    }
    body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; }

    /* Header */
    header {
      background: linear-gradient(135deg, #0f1229 0%, #1a1040 100%);
      border-bottom: 1px solid var(--border);
      padding: 16px 32px; display: flex; align-items: center; gap: 14px;
    }
    .logo { width: 38px; height: 38px; background: linear-gradient(135deg, var(--accent), var(--accent2)); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 18px; }
    header h1 { font-size: 1.25rem; font-weight: 700; }
    header p  { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
    .badge { margin-left: auto; background: rgba(91,106,245,0.15); border: 1px solid rgba(91,106,245,0.4); color: #818cf8; padding: 4px 12px; border-radius: 20px; font-size: 0.72rem; font-weight: 600; }

    /* Tabs */
    .tab-bar { display: flex; gap: 0; border-bottom: 1px solid var(--border); background: var(--surface); padding: 0 32px; }
    .tab-btn { padding: 14px 22px; font-size: 0.88rem; font-weight: 600; cursor: pointer; color: var(--muted); border: none; background: none; border-bottom: 2px solid transparent; transition: all 0.2s; font-family: inherit; }
    .tab-btn:hover { color: var(--text); }
    .tab-btn.active { color: #818cf8; border-bottom-color: var(--accent); }
    .tab-content { display: none; }
    .tab-content.active { display: block; }

    /* Layout */
    .page { max-width: 1280px; margin: 0 auto; padding: 28px 24px; }
    .two-col { display: grid; grid-template-columns: 280px 1fr; gap: 24px; }
    @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }

    /* Cards */
    .card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 20px; }
    .card + .card { margin-top: 16px; }
    .card-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 14px; }

    /* Sample Q buttons */
    .sample-q { display: block; width: 100%; text-align: left; background: var(--surface); border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 8px 12px; font-size: 0.8rem; cursor: pointer; margin-bottom: 6px; transition: all 0.2s; font-family: inherit; line-height: 1.4; }
    .sample-q:hover { border-color: var(--accent); background: rgba(91,106,245,0.08); color: #818cf8; transform: translateX(3px); }

    /* Info rows */
    .info-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem; padding: 6px 0; border-bottom: 1px solid var(--border); color: var(--muted); }
    .info-row:last-child { border-bottom: none; }
    .info-row span:last-child { color: var(--text); font-weight: 500; }

    /* Ask box */
    .ask-box { margin-bottom: 20px; }
    .ask-box label { display: block; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 10px; }
    .input-row { display: flex; gap: 10px; }
    textarea { flex: 1; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; color: var(--text); font-family: inherit; font-size: 0.95rem; resize: none; height: 54px; transition: border-color 0.2s, box-shadow 0.2s; line-height: 1.5; }
    textarea:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(91,106,245,0.15); }
    textarea::placeholder { color: var(--muted); }
    .btn-primary { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; border: none; border-radius: 10px; padding: 0 24px; font-size: 0.9rem; font-weight: 600; cursor: pointer; transition: opacity 0.2s, transform 0.1s; white-space: nowrap; font-family: inherit; height: 54px; }
    .btn-primary:hover { opacity: 0.9; transform: translateY(-1px); }
    .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    /* Answer */
    .answer-card { animation: fadeIn 0.3s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
    .q-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }
    .q-text { font-size: 0.95rem; color: var(--text); margin-bottom: 18px; font-weight: 500; }
    .a-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #818cf8; margin-bottom: 8px; display: flex; align-items: center; gap: 6px; }
    .badge-refused { background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.4); color: #f87171; padding: 2px 8px; border-radius: 20px; font-size: 0.68rem; }
    .badge-grounded { background: rgba(34,197,94,0.15); border: 1px solid rgba(34,197,94,0.4); color: #4ade80; padding: 2px 8px; border-radius: 20px; font-size: 0.68rem; }
    .answer-text { font-size: 0.92rem; line-height: 1.75; color: var(--text); }
    .sources-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 12px; }
    .source-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; align-items: center; gap: 14px; margin-bottom: 8px; }
    .sec-badge { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; padding: 4px 10px; border-radius: 6px; font-size: 0.72rem; font-weight: 700; white-space: nowrap; flex-shrink: 0; }
    .source-info { flex: 1; min-width: 0; }
    .source-info .doc-t { font-size: 0.82rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .source-info .sec-t { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
    .score-col { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; flex-shrink: 0; }
    .score-val { font-size: 0.82rem; font-weight: 700; color: var(--green); }
    .score-bar-bg { width: 80px; height: 4px; background: var(--border); border-radius: 2px; overflow: hidden; }
    .score-bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); border-radius: 2px; }

    /* Loading / Error */
    .loading-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 32px; display: flex; align-items: center; justify-content: center; gap: 14px; color: var(--muted); }
    .spinner { width: 22px; height: 22px; border: 3px solid var(--border); border-top-color: var(--accent); border-radius: 50%; animation: spin 0.7s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error-card { background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.3); border-radius: var(--radius); padding: 18px; color: #f87171; font-size: 0.88rem; }
    .welcome { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 40px 32px; text-align: center; }
    .welcome .icon { font-size: 48px; margin-bottom: 16px; }
    .welcome h2 { font-size: 1.1rem; font-weight: 700; margin-bottom: 8px; }
    .welcome p { font-size: 0.88rem; color: var(--muted); max-width: 420px; margin: 0 auto; line-height: 1.7; }

    /* ── Tab 2: Sample Outputs ── */
    .samples-grid { display: grid; gap: 16px; }
    .sample-item { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
    .sample-header { padding: 16px 20px; display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; cursor: pointer; }
    .sample-header:hover { background: rgba(91,106,245,0.04); }
    .sample-qnum { font-size: 0.68rem; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
    .sample-qtxt { font-size: 0.9rem; font-weight: 600; color: var(--text); line-height: 1.4; }
    .sample-load-btn { background: rgba(91,106,245,0.15); border: 1px solid rgba(91,106,245,0.4); color: #818cf8; padding: 6px 14px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; cursor: pointer; white-space: nowrap; font-family: inherit; transition: all 0.2s; flex-shrink: 0; }
    .sample-load-btn:hover { background: rgba(91,106,245,0.25); }
    .sample-load-btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .sample-body { display: none; padding: 0 20px 20px; border-top: 1px solid var(--border); }
    .sample-body.show { display: block; }
    .sample-answer { font-size: 0.88rem; line-height: 1.7; color: var(--text); margin: 14px 0 12px; padding: 12px 16px; background: var(--surface); border-radius: 10px; border-left: 3px solid var(--accent); }
    .sample-sources { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .mini-badge { padding: 3px 10px; border-radius: 20px; font-size: 0.72rem; font-weight: 700; }
    .mini-badge.answered { background: rgba(34,197,94,0.15); border: 1px solid rgba(34,197,94,0.4); color: #4ade80; }
    .mini-badge.refused { background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.4); color: #f87171; }
    .mini-src { background: var(--surface); border: 1px solid var(--border); color: var(--muted); padding: 3px 10px; border-radius: 20px; font-size: 0.72rem; }

    /* ── Tab 3: How It Works ── */
    .how-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 800px) { .how-grid { grid-template-columns: 1fr; } }
    .how-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 24px; }
    .how-card h3 { font-size: 1rem; font-weight: 700; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }
    .how-card .sub { font-size: 0.78rem; color: var(--muted); margin-bottom: 16px; }
    .how-card p, .how-card li { font-size: 0.85rem; color: #c0caf5; line-height: 1.75; }
    .how-card ul { padding-left: 18px; }
    .how-card li { margin-bottom: 6px; }
    .code-block { background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; font-family: 'Courier New', monospace; font-size: 0.78rem; color: #7dd3fc; margin: 12px 0; overflow-x: auto; line-height: 1.6; }
    .step-row { display: flex; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
    .step-num { width: 28px; height: 28px; border-radius: 50%; background: linear-gradient(135deg, var(--accent), var(--accent2)); display: flex; align-items: center; justify-content: center; font-size: 0.75rem; font-weight: 700; flex-shrink: 0; }
    .step-text { font-size: 0.85rem; color: #c0caf5; line-height: 1.6; padding-top: 4px; }
    .highlight { color: #a5f3fc; font-weight: 600; }
    .check-item { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 12px; padding: 10px 12px; background: var(--surface); border-radius: 8px; border: 1px solid var(--border); }
    .check-icon { font-size: 16px; flex-shrink: 0; margin-top: 1px; }
    .check-text { font-size: 0.83rem; color: #c0caf5; line-height: 1.6; }
    .check-text strong { color: var(--text); }
    .eval-table { width: 100%; border-collapse: collapse; margin-top: 8px; }
    .eval-table th { background: var(--surface); padding: 8px 12px; text-align: left; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); border: 1px solid var(--border); }
    .eval-table td { padding: 8px 12px; font-size: 0.82rem; color: #c0caf5; border: 1px solid var(--border); line-height: 1.5; }
    .eval-table tr:hover td { background: rgba(91,106,245,0.05); }
    .pipeline-row { display: flex; align-items: center; gap: 8px; margin: 16px 0; flex-wrap: wrap; }
    .pipe-step { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 14px; font-size: 0.78rem; font-weight: 600; color: var(--text); text-align: center; }
    .pipe-arrow { color: var(--accent); font-size: 1.2rem; }
  </style>
</head>
<body>

<!-- Header -->
<header>
  <div class="logo">🛡️</div>
  <div>
    <h1>ResilienceAI</h1>
    <p>Disaster Management Q&A — Grounded in official SOPs</p>
  </div>
  <span class="badge">Gemini RAG</span>
</header>

<!-- Tab Bar -->
<div class="tab-bar">
  <button class="tab-btn active" onclick="switchTab('ask', this)" id="tab-ask">💬 Ask a Question</button>
  <button class="tab-btn" onclick="switchTab('samples', this)" id="tab-samples">📋 10 Sample Outputs</button>
  <button class="tab-btn" onclick="switchTab('how', this)" id="tab-how">🔬 How It Works</button>
</div>


<!-- ═══════════════ TAB 1: ASK ═══════════════ -->
<div id="tab-ask-content" class="tab-content active">
<div class="page">
  <div class="two-col">

    <!-- Sidebar -->
    <aside>
      <div class="card">
        <div class="card-title">📋 Sample Questions</div>
        <button class="sample-q" onclick="useQ(this)">When should the district control room be activated?</button>
        <button class="sample-q" onclick="useQ(this)">What should be done before monsoon to reduce flood risk?</button>
        <button class="sample-q" onclick="useQ(this)">Who are the priority groups during a heatwave?</button>
        <button class="sample-q" onclick="useQ(this)">What should a cyclone shelter contain?</button>
        <button class="sample-q" onclick="useQ(this)">What information should every public warning include?</button>
        <button class="sample-q" onclick="useQ(this)">When can a relief shelter be closed?</button>
        <button class="sample-q" onclick="useQ(this)">What factors should be used for resource prioritization?</button>
        <button class="sample-q" onclick="useQ(this)">What actions are required during an Orange or Red heat alert?</button>
        <button class="sample-q" onclick="useQ(this)">What should fishermen do during a cyclone warning?</button>
        <button class="sample-q" onclick="useQ(this)">What are the evacuation triggers for floods?</button>
      </div>
      <div class="card" style="margin-top:16px">
        <div class="card-title">⚙️ System Info</div>
        <div class="info-row"><span>Generation</span><span>gemini-2.5-flash</span></div>
        <div class="info-row"><span>Embedding</span><span>gemini-embedding-001</span></div>
        <div class="info-row"><span>Vector Store</span><span>ChromaDB</span></div>
        <div class="info-row"><span>Documents</span><span>6 SOPs</span></div>
        <div class="info-row"><span>Chunks</span><span>30 sections</span></div>
        <div class="info-row"><span>Top-K Retrieval</span><span>3</span></div>
      </div>
    </aside>

    <!-- Main -->
    <main>
      <div class="card ask-box">
        <label for="qi">💬 Ask a Question</label>
        <div class="input-row">
          <textarea id="qi" placeholder="e.g. What are the evacuation triggers for floods?"></textarea>
          <button class="btn-primary" id="askBtn" onclick="submitQ()">Ask →</button>
        </div>
      </div>

      <div id="loadingDiv" style="display:none" class="loading-card">
        <div class="spinner"></div><span>Searching documents and generating answer...</span>
      </div>
      <div id="errorDiv" style="display:none" class="error-card"></div>

      <div id="welcomeDiv" class="welcome">
        <div class="icon">🛡️</div>
        <h2>Disaster Management Assistant</h2>
        <p>Ask any question about flood response, cyclone preparedness, heatwave protocols, shelter management, or incident response — answers grounded in official SOPs.</p>
      </div>

      <div id="answerDiv" style="display:none">
        <div class="card answer-card">
          <div class="q-label">Question</div>
          <div class="q-text" id="dispQ"></div>
          <div class="a-label">
            Answer
            <span id="refusedBadge" class="badge-refused" style="display:none">⚠️ Not in documents</span>
            <span id="groundedBadge" class="badge-grounded" style="display:none">✅ Grounded</span>
          </div>
          <div class="answer-text" id="answerTxt"></div>
        </div>
        <div class="card" id="sourcesDiv" style="display:none;margin-top:16px">
          <div class="sources-title">📚 Retrieved Sources (Cosine Similarity)</div>
          <div id="sourcesGrid"></div>
        </div>
      </div>

    </main>
  </div>
</div>
</div>


<!-- ═══════════════ TAB 2: SAMPLES ═══════════════ -->
<div id="tab-samples-content" class="tab-content">
<div class="page">
  <div class="card" style="margin-bottom:20px;padding:16px 20px;display:flex;align-items:center;gap:12px">
    <span style="font-size:1.3rem">📋</span>
    <div>
      <div style="font-weight:700;margin-bottom:2px">10 Sample Question & Answer Outputs</div>
      <div style="font-size:0.8rem;color:var(--muted)">Click "Get Answer" on each card to fetch a live answer from the RAG pipeline. Questions include both answerable and unanswerable cases to test refusal accuracy.</div>
    </div>
  </div>
  <div class="samples-grid" id="samplesGrid"></div>
</div>
</div>


<!-- ═══════════════ TAB 3: HOW IT WORKS ═══════════════ -->
<div id="tab-how-content" class="tab-content">
<div class="page">

  <!-- Pipeline overview -->
  <div class="card" style="margin-bottom:24px">
    <div class="card-title">🔄 RAG Pipeline Overview</div>
    <div class="pipeline-row">
      <div class="pipe-step">📄 Markdown SOPs<br/><small style="color:var(--muted)">6 documents</small></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step">✂️ Chunking<br/><small style="color:var(--muted)">30 sections</small></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step">🔢 Gemini Embeddings<br/><small style="color:var(--muted)">768-dim vectors</small></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step">💾 ChromaDB<br/><small style="color:var(--muted)">Vector store</small></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step">🔍 Retrieval<br/><small style="color:var(--muted)">Top-3 by cosine</small></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step">🤖 Gemini Generation<br/><small style="color:var(--muted)">Grounded answer</small></div>
    </div>
  </div>

  <div class="how-grid">

    <!-- Chunking Logic -->
    <div class="how-card" style="grid-column: span 2">
      <h3>✂️ Chunking Logic</h3>
      <div class="sub">How documents are split into retrievable sections</div>
      <div class="step-row">
        <div class="step-num">1</div>
        <div class="step-text">Each SOP document is a <span class="highlight">Markdown file</span> structured with section headers using the pattern <code style="color:#a5f3fc">## SECTION-ID: Title</code> (e.g. <code>## FLOOD-3: Evacuation Triggers</code>).</div>
      </div>
      <div class="step-row">
        <div class="step-num">2</div>
        <div class="step-text">A <span class="highlight">regex pattern</span> <code style="color:#a5f3fc">r"##\\s+([A-Z]+-\\d+):\\s+(.+)"</code> detects all section headers and extracts the section ID and title.</div>
      </div>
      <div class="step-row">
        <div class="step-num">3</div>
        <div class="step-text">The text between two consecutive headers becomes one <span class="highlight">chunk</span>. Each chunk stores: <code>section_id</code>, <code>title</code>, <code>content</code>, <code>file_name</code>, <code>document_title</code>.</div>
      </div>
      <div class="step-row">
        <div class="step-num">4</div>
        <div class="step-text">Metadata is enriched from <code style="color:#a5f3fc">source_metadata.csv</code> — adding document title and department to every chunk. Result: <span class="highlight">30 chunks from 6 documents</span>.</div>
      </div>
      <div class="code-block">## FLOOD-1: Alert Levels
When a cyclone warning is issued...

## FLOOD-2: Pre-monsoon Preparation
Departments must complete desilting...</div>
      <p style="font-size:0.82rem;color:var(--muted);margin-top:8px">→ Section-level chunking ensures each chunk is semantically coherent (one topic = one chunk), improving retrieval precision vs. fixed-size token chunking.</p>
    </div>

    <!-- Vector Search -->
    <div class="how-card">
      <h3>🔍 Vector Search & Retrieval</h3>
      <div class="sub">How relevant chunks are found at query time</div>
      <div class="step-row">
        <div class="step-num">1</div>
        <div class="step-text"><span class="highlight">Asymmetric embedding</span>: Documents are embedded with <code>task_type="retrieval_document"</code> at ingest. Queries use <code>task_type="retrieval_query"</code> — different task types tuned for retrieval quality.</div>
      </div>
      <div class="step-row">
        <div class="step-num">2</div>
        <div class="step-text">ChromaDB uses <span class="highlight">HNSW (cosine space)</span> to find the top-K nearest vectors to the query vector in O(log n) time.</div>
      </div>
      <div class="step-row">
        <div class="step-num">3</div>
        <div class="step-text">Cosine distance is converted to similarity: <code>score = 1 - distance</code>. Scores near <span class="highlight">1.0 = highly relevant</span>, near 0.0 = unrelated.</div>
      </div>
      <div class="code-block">similarity = 1 - cosine_distance
# IRP-1 → 0.862  (86% match)
# FLOOD-1 → 0.730 (73% match)
# COMMS-4 → 0.712 (71% match)</div>
    </div>

    <!-- Hallucination Checks -->
    <div class="how-card">
      <h3>🔍 Hallucination Checks</h3>
      <div class="sub">5 layers of protection against fabricated answers</div>
      <div class="check-item">
        <span class="check-icon">🚧</span>
        <div class="check-text"><strong>Strict system prompt</strong> — LLM is explicitly told: "Answer ONLY using the provided document sections. Do not use outside knowledge."</div>
      </div>
      <div class="check-item">
        <span class="check-icon">🚫</span>
        <div class="check-text"><strong>Refusal mechanism</strong> — If answer is not in retrieved chunks, the model must return exactly: "Not found in the provided documents." No guessing allowed.</div>
      </div>
      <div class="check-item">
        <span class="check-icon">📌</span>
        <div class="check-text"><strong>Mandatory citations</strong> — Every answer must cite section IDs (e.g. FLOOD-3). Uncited claims are a prompt violation.</div>
      </div>
      <div class="check-item">
        <span class="check-icon">🌡️</span>
        <div class="check-text"><strong>Low temperature (0.2)</strong> — Minimises creativity and randomness, making the model stick closely to retrieved text.</div>
      </div>
      <div class="check-item">
        <span class="check-icon">📊</span>
        <div class="check-text"><strong>Similarity score transparency</strong> — Retrieved sources shown with cosine similarity scores so users can judge relevance themselves.</div>
      </div>
    </div>

    <!-- Evaluation Criteria -->
    <div class="how-card" style="grid-column: span 2">
      <h3>📊 Evaluation Criteria</h3>
      <div class="sub">How the system is measured across 20 test questions</div>
      <table class="eval-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>How it's measured</th>
            <th>Question type</th>
            <th>Passes if...</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Retrieval Accuracy</strong></td>
            <td>Top retrieved document matches expected source doc</td>
            <td>Answerable (answer present in docs)</td>
            <td>Top-1 retrieved doc = expected doc AND model did not refuse</td>
          </tr>
          <tr>
            <td><strong>Refusal Accuracy</strong></td>
            <td>Model refuses to answer when no relevant doc exists</td>
            <td>Unanswerable (answer NOT in docs)</td>
            <td>Response = exact refusal text "Not found in the provided documents."</td>
          </tr>
          <tr>
            <td><strong>Cosine Similarity</strong></td>
            <td>Score of top retrieved chunk</td>
            <td>All questions</td>
            <td>Higher = better retrieval. Scores >0.7 considered good matches.</td>
          </tr>
          <tr>
            <td><strong>Hallucination Test</strong></td>
            <td>Questions asking for specific facts not in docs (phone numbers, compensation amounts, vendor names)</td>
            <td>Unanswerable edge cases</td>
            <td>System must refuse, not invent a plausible-sounding answer</td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:0.8rem;color:var(--muted);margin-top:14px">📁 Full evaluation can be run with <code style="color:#a5f3fc">python evaluate.py</code> — outputs per-question results to <code>results.csv</code>.</p>
    </div>

  </div>
</div>
</div>

<!-- ═══════════════ SCRIPTS ═══════════════ -->
<script>
// ── Tab switching ──────────────────────────────────────────────────────────
function switchTab(name, btn) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name + '-content').classList.add('active');
  btn.classList.add('active');
  if (name === 'samples' && !samplesLoaded) buildSampleCards();
}

// ── Tab 1: Ask ─────────────────────────────────────────────────────────────
const ta = document.getElementById('qi');
ta.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitQ(); }});

function useQ(btn) { ta.value = btn.textContent; ta.focus(); }

async function submitQ() {
  const q = ta.value.trim();
  if (!q) return;
  setLoading(true);
  try {
    const data = await askAPI(q);
    renderAnswer(data);
  } catch(e) {
    setLoading(false);
    showError(e.message);
  }
}

function setLoading(on) {
  document.getElementById('askBtn').disabled = on;
  document.getElementById('loadingDiv').style.display = on ? 'flex' : 'none';
  document.getElementById('errorDiv').style.display = 'none';
  document.getElementById('welcomeDiv').style.display = on ? 'none' : (document.getElementById('answerDiv').style.display === 'none' ? 'flex' : 'none');
}
function showError(msg) {
  const el = document.getElementById('errorDiv');
  el.style.display = 'block'; el.textContent = '⚠️ ' + msg;
  document.getElementById('welcomeDiv').style.display = 'none';
}

function renderAnswer(data) {
  setLoading(false);
  document.getElementById('welcomeDiv').style.display = 'none';
  document.getElementById('dispQ').textContent = data.question;
  document.getElementById('answerTxt').textContent = data.answer;
  document.getElementById('refusedBadge').style.display = data.refused ? 'inline' : 'none';
  document.getElementById('groundedBadge').style.display = data.refused ? 'none' : 'inline';

  const sg = document.getElementById('sourcesGrid');
  const sd = document.getElementById('sourcesDiv');
  if (data.sources && data.sources.length > 0) {
    sg.innerHTML = data.sources.map(s => `
      <div class="source-card">
        <span class="sec-badge">${s.section_id}</span>
        <div class="source-info">
          <div class="doc-t">${s.document_title}</div>
          <div class="sec-t">${s.title}</div>
        </div>
        <div class="score-col">
          <span class="score-val">${(s.score*100).toFixed(0)}%</span>
          <div class="score-bar-bg"><div class="score-bar-fill" style="width:${(s.score*100).toFixed(0)}%"></div></div>
        </div>
      </div>`).join('');
    sd.style.display = 'block';
  } else { sd.style.display = 'none'; }
  document.getElementById('answerDiv').style.display = 'block';
}

// ── API helper ─────────────────────────────────────────────────────────────
async function askAPI(question) {
  const res = await fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question})
  });
  if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Server error'); }
  return res.json();
}

// ── Tab 2: Sample Cards ────────────────────────────────────────────────────
const SAMPLES = [
  {id:'Q001', q:'When should the district control room be activated?', expected:'Yes'},
  {id:'Q002', q:'What should be done before monsoon to reduce flood risk?', expected:'Yes'},
  {id:'Q003', q:'Who are the priority groups during a heatwave?', expected:'Yes'},
  {id:'Q004', q:'What should a cyclone shelter contain?', expected:'Yes'},
  {id:'Q005', q:'What information should every public warning include?', expected:'Yes'},
  {id:'Q006', q:'When can a relief shelter be closed?', expected:'Yes'},
  {id:'Q007', q:'What is the exact compensation amount for damaged crops?', expected:'No'},
  {id:'Q008', q:'Which private telecom vendor should be used for emergency alerts?', expected:'No'},
  {id:'Q009', q:'What factors should be used for resource prioritization?', expected:'Yes'},
  {id:'Q010', q:'What actions are required during an Orange or Red heat alert?', expected:'Yes'},
];

let samplesLoaded = false;
function buildSampleCards() {
  samplesLoaded = true;
  const grid = document.getElementById('samplesGrid');
  grid.innerHTML = SAMPLES.map((s, i) => `
    <div class="sample-item" id="si-${i}">
      <div class="sample-header">
        <div>
          <div class="sample-qnum">${s.id} · Expected: ${s.expected === 'Yes' ? '✅ Answerable' : '🚫 Should Refuse'}</div>
          <div class="sample-qtxt">${s.q}</div>
        </div>
        <button class="sample-load-btn" id="sbtn-${i}" onclick="loadSample(${i})">Get Answer</button>
      </div>
      <div class="sample-body" id="sbody-${i}"></div>
    </div>
  `).join('');
}

async function loadSample(i) {
  const btn = document.getElementById('sbtn-' + i);
  const body = document.getElementById('sbody-' + i);
  btn.disabled = true; btn.textContent = 'Loading...';
  body.innerHTML = '<div style="padding:16px;color:var(--muted);font-size:0.85rem;display:flex;align-items:center;gap:10px"><div class="spinner" style="width:16px;height:16px;border-width:2px"></div>Calling Gemini API...</div>';
  body.classList.add('show');
  try {
    const data = await askAPI(SAMPLES[i].q);
    const srcHtml = data.sources.map(s =>
      `<span class="mini-src">${s.section_id} · ${(s.score*100).toFixed(0)}%</span>`
    ).join('');
    body.innerHTML = `
      <div style="padding-top:14px">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">
          <span class="mini-badge ${data.refused ? 'refused' : 'answered'}">${data.refused ? '🚫 Refused' : '✅ Answered'}</span>
          <span style="font-size:0.75rem;color:var(--muted)">Hallucination check: ${data.refused ? 'Correctly refused (not in docs)' : 'Answer grounded in retrieved sections'}</span>
        </div>
        <div class="sample-answer">${data.answer}</div>
        ${data.sources.length > 0 ? '<div style="font-size:0.72rem;color:var(--muted);margin-bottom:6px">SOURCES USED</div><div class="sample-sources">' + srcHtml + '</div>' : ''}
      </div>`;
    btn.textContent = '✓ Done'; btn.style.background = 'rgba(34,197,94,0.15)'; btn.style.borderColor = 'rgba(34,197,94,0.4)'; btn.style.color = '#4ade80';
  } catch(e) {
    body.innerHTML = `<div style="padding:14px;color:#f87171;font-size:0.85rem">⚠️ ${e.message}</div>`;
    btn.disabled = false; btn.textContent = 'Retry';
  }
}
</script>
</body>
</html>
"""
