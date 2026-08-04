"""
FastAPI RAG application for Disaster Management Q&A.
Serves a web UI at GET / and a REST endpoint at POST /ask.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.chunking import get_chunks
from src.vector_store import build_vector_store, load_vector_store, retrieve
from src.generation import generate_answer
from src.config import CHROMA_DIR, COLLECTION_NAME, GENERATION_MODEL, EMBEDDING_MODEL, TOP_K

# ── Global state ──────────────────────────────────────────────────────────────
_collection = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build or load the ChromaDB vector store on startup."""
    global _collection
    chroma_ready = os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR)

    if chroma_ready:
        print("[startup] Loading existing vector store...")
        _collection = load_vector_store()
    else:
        print("[startup] Vector store not found — running ingest...")
        chunks = get_chunks()
        print(f"[startup] Ingesting {len(chunks)} chunks from {len(set(c['file_name'] for c in chunks))} docs...")
        _collection = build_vector_store(chunks)
        print("[startup] Vector store ready.")

    yield  # app runs here

    print("[shutdown] Goodbye!")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ResilienceAI — Disaster Management RAG",
    description="Ask questions grounded in disaster-management SOPs.",
    version="1.0.0",
    lifespan=lifespan,
)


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
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>ResilienceAI — Disaster Management Q&A</title>
  <meta name="description" content="Ask questions grounded in disaster-management SOPs powered by Gemini RAG."/>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg:        #0b0d17;
      --surface:   #12152a;
      --card:      #1a1f38;
      --border:    #2a3060;
      --accent:    #5b6af5;
      --accent2:   #7c3aed;
      --green:     #22c55e;
      --red:       #ef4444;
      --yellow:    #f59e0b;
      --text:      #e2e8f0;
      --muted:     #8892b0;
      --radius:    14px;
    }

    body {
      font-family: 'Inter', sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }

    /* ── Header ── */
    header {
      background: linear-gradient(135deg, #0f1229 0%, #1a1040 100%);
      border-bottom: 1px solid var(--border);
      padding: 18px 32px;
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .logo {
      width: 40px; height: 40px;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      border-radius: 10px;
      display: flex; align-items: center; justify-content: center;
      font-size: 20px;
    }
    header h1 { font-size: 1.3rem; font-weight: 700; }
    header p  { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .badge {
      margin-left: auto;
      background: rgba(91,106,245,0.15);
      border: 1px solid rgba(91,106,245,0.4);
      color: #818cf8;
      padding: 4px 12px;
      border-radius: 20px;
      font-size: 0.72rem;
      font-weight: 600;
    }

    /* ── Layout ── */
    .layout {
      display: flex;
      flex: 1;
      gap: 0;
      max-width: 1300px;
      width: 100%;
      margin: 0 auto;
      padding: 28px 24px;
      gap: 24px;
    }

    /* ── Sidebar ── */
    .sidebar {
      width: 300px;
      flex-shrink: 0;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .sidebar-section {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px;
    }
    .sidebar-section h3 {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 12px;
    }
    .sample-q {
      display: block;
      width: 100%;
      text-align: left;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 0.8rem;
      cursor: pointer;
      margin-bottom: 6px;
      transition: all 0.2s;
      line-height: 1.4;
      font-family: inherit;
    }
    .sample-q:hover {
      border-color: var(--accent);
      background: rgba(91,106,245,0.08);
      color: #818cf8;
      transform: translateX(3px);
    }
    .info-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.78rem;
      padding: 5px 0;
      border-bottom: 1px solid var(--border);
      color: var(--muted);
    }
    .info-row:last-child { border-bottom: none; }
    .info-row span:last-child { color: var(--text); font-weight: 500; }
    .hallucination-check {
      display: flex; align-items: flex-start; gap: 8px;
      font-size: 0.78rem; color: var(--muted);
      padding: 6px 0;
    }
    .hallucination-check .icon { font-size: 14px; margin-top: 1px; flex-shrink: 0; }
    .hallucination-check span { line-height: 1.5; }

    /* ── Main ── */
    .main { flex: 1; display: flex; flex-direction: column; gap: 20px; min-width: 0; }

    /* ── Ask box ── */
    .ask-box {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
    }
    .ask-box label {
      display: block;
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 10px;
    }
    .input-row { display: flex; gap: 10px; }
    textarea {
      flex: 1;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
      resize: none;
      height: 54px;
      transition: border-color 0.2s, box-shadow 0.2s;
      line-height: 1.5;
    }
    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(91,106,245,0.15);
    }
    textarea::placeholder { color: var(--muted); }
    #askBtn {
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 0 24px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.2s, transform 0.1s;
      white-space: nowrap;
      font-family: inherit;
    }
    #askBtn:hover { opacity: 0.9; transform: translateY(-1px); }
    #askBtn:active { transform: translateY(0); }
    #askBtn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    /* ── Answer panel ── */
    #answerPanel { display: none; flex-direction: column; gap: 16px; }

    .answer-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px;
      animation: fadeIn 0.3s ease;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

    .answer-card .q-label {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .answer-card .q-text {
      font-size: 0.95rem;
      color: var(--text);
      margin-bottom: 18px;
      font-weight: 500;
    }
    .answer-card .a-label {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #818cf8;
      margin-bottom: 6px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .refused-badge {
      background: rgba(239,68,68,0.15);
      border: 1px solid rgba(239,68,68,0.4);
      color: #f87171;
      padding: 2px 8px;
      border-radius: 20px;
      font-size: 0.68rem;
    }
    .grounded-badge {
      background: rgba(34,197,94,0.15);
      border: 1px solid rgba(34,197,94,0.4);
      color: #4ade80;
      padding: 2px 8px;
      border-radius: 20px;
      font-size: 0.68rem;
    }
    .answer-text {
      font-size: 0.95rem;
      line-height: 1.75;
      color: var(--text);
    }

    /* ── Sources ── */
    .sources-title {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 12px;
    }
    .sources-grid { display: flex; flex-direction: column; gap: 8px; }
    .source-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .section-badge {
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #fff;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 0.72rem;
      font-weight: 700;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .source-info { flex: 1; min-width: 0; }
    .source-info .doc-title {
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .source-info .sec-title {
      font-size: 0.75rem;
      color: var(--muted);
      margin-top: 2px;
    }
    .score-col { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; flex-shrink: 0; }
    .score-val { font-size: 0.82rem; font-weight: 700; color: var(--green); }
    .score-bar-bg { width: 80px; height: 4px; background: var(--border); border-radius: 2px; overflow: hidden; }
    .score-bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); border-radius: 2px; transition: width 0.6s ease; }

    /* ── History ── */
    #historySection { display: none; }
    .history-label {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 12px;
    }
    .history-grid { display: flex; flex-direction: column; gap: 10px; }
    .history-item {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      cursor: pointer;
      transition: border-color 0.2s, background 0.2s;
    }
    .history-item:hover { border-color: var(--accent); background: rgba(91,106,245,0.05); }
    .history-item .hi-q { font-size: 0.82rem; font-weight: 600; color: var(--text); margin-bottom: 4px; }
    .history-item .hi-a { font-size: 0.78rem; color: var(--muted); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }

    /* ── Loading ── */
    .loading-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 32px;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 14px;
      color: var(--muted);
    }
    .spinner {
      width: 22px; height: 22px;
      border: 3px solid var(--border);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Welcome ── */
    .welcome {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 40px 32px;
      text-align: center;
      animation: fadeIn 0.4s ease;
    }
    .welcome .icon { font-size: 48px; margin-bottom: 16px; }
    .welcome h2 { font-size: 1.2rem; font-weight: 700; margin-bottom: 8px; }
    .welcome p { font-size: 0.88rem; color: var(--muted); max-width: 400px; margin: 0 auto; line-height: 1.7; }

    /* ── Error ── */
    .error-card {
      background: rgba(239,68,68,0.08);
      border: 1px solid rgba(239,68,68,0.3);
      border-radius: var(--radius);
      padding: 18px;
      color: #f87171;
      font-size: 0.88rem;
    }

    /* ── Responsive ── */
    @media (max-width: 900px) {
      .layout { flex-direction: column; padding: 16px; }
      .sidebar { width: 100%; }
    }
  </style>
</head>
<body>

<!-- Header -->
<header>
  <div class="logo">🛡️</div>
  <div>
    <h1>ResilienceAI</h1>
    <p>Disaster Management Q&amp;A — Grounded in official SOPs</p>
  </div>
  <span class="badge">Gemini RAG</span>
</header>

<!-- Layout -->
<div class="layout">

  <!-- Sidebar -->
  <aside class="sidebar">

    <!-- Sample Questions -->
    <div class="sidebar-section">
      <h3>📋 Sample Questions</h3>
      <button class="sample-q" onclick="useQuestion(this)">When should the district control room be activated?</button>
      <button class="sample-q" onclick="useQuestion(this)">What should be done before monsoon to reduce flood risk?</button>
      <button class="sample-q" onclick="useQuestion(this)">Who are the priority groups during a heatwave?</button>
      <button class="sample-q" onclick="useQuestion(this)">What should a cyclone shelter contain?</button>
      <button class="sample-q" onclick="useQuestion(this)">What information should every public warning include?</button>
      <button class="sample-q" onclick="useQuestion(this)">When can a relief shelter be closed?</button>
      <button class="sample-q" onclick="useQuestion(this)">What factors should be used for resource prioritization?</button>
      <button class="sample-q" onclick="useQuestion(this)">What actions are required during an Orange or Red heat alert?</button>
      <button class="sample-q" onclick="useQuestion(this)">What should fishermen do during a cyclone warning?</button>
      <button class="sample-q" onclick="useQuestion(this)">What are the evacuation triggers for floods?</button>
    </div>

    <!-- Model Info -->
    <div class="sidebar-section">
      <h3>⚙️ System Info</h3>
      <div class="info-row"><span>Generation</span><span>gemini-2.5-flash</span></div>
      <div class="info-row"><span>Embedding</span><span>gemini-embedding-001</span></div>
      <div class="info-row"><span>Vector Store</span><span>ChromaDB</span></div>
      <div class="info-row"><span>Documents</span><span>6 SOPs</span></div>
      <div class="info-row"><span>Chunks</span><span>30 sections</span></div>
      <div class="info-row"><span>Top-K Retrieval</span><span>3</span></div>
    </div>

    <!-- Hallucination Checks -->
    <div class="sidebar-section">
      <h3>🔍 Hallucination Checks</h3>
      <div class="hallucination-check"><span class="icon">✅</span><span><strong>Grounded answers only</strong> — LLM is restricted to provided document chunks</span></div>
      <div class="hallucination-check"><span class="icon">🚫</span><span><strong>Refusal on unknown</strong> — Returns a standard refusal if answer is not in docs</span></div>
      <div class="hallucination-check"><span class="icon">📌</span><span><strong>Section citations</strong> — Every answer must cite section IDs (e.g. FLOOD-1)</span></div>
      <div class="hallucination-check"><span class="icon">🌡️</span><span><strong>Low temperature (0.2)</strong> — Reduces creativity/hallucination in generation</span></div>
      <div class="hallucination-check"><span class="icon">📊</span><span><strong>Similarity scores</strong> — Retrieved chunks shown with cosine similarity</span></div>
    </div>

  </aside>

  <!-- Main -->
  <main class="main">

    <!-- Ask Box -->
    <div class="ask-box">
      <label for="questionInput">💬 Ask a Question</label>
      <div class="input-row">
        <textarea id="questionInput" placeholder="e.g. What should be done before monsoon to reduce flood risk?" rows="1"></textarea>
        <button id="askBtn" onclick="submitQuestion()">Ask →</button>
      </div>
    </div>

    <!-- Loading -->
    <div id="loadingCard" style="display:none" class="loading-card">
      <div class="spinner"></div>
      <span>Searching documents and generating answer...</span>
    </div>

    <!-- Error -->
    <div id="errorCard" style="display:none" class="error-card"></div>

    <!-- Welcome state -->
    <div id="welcomeCard" class="welcome">
      <div class="icon">🛡️</div>
      <h2>Disaster Management Assistant</h2>
      <p>Ask any question about flood response, cyclone preparedness, heatwave protocols, shelter management, or incident response — grounded in official SOPs.</p>
    </div>

    <!-- Answer panel -->
    <div id="answerPanel">
      <div class="answer-card" id="answerCard">
        <div class="q-label">Question</div>
        <div class="q-text" id="displayQuestion"></div>
        <div class="a-label">
          Answer
          <span id="refusedBadge" class="refused-badge" style="display:none">⚠️ Not in documents</span>
          <span id="groundedBadge" class="grounded-badge" style="display:none">✅ Grounded</span>
        </div>
        <div class="answer-text" id="answerText"></div>
      </div>

      <div class="answer-card" id="sourcesCard" style="display:none">
        <div class="sources-title">📚 Retrieved Sources</div>
        <div class="sources-grid" id="sourcesGrid"></div>
      </div>
    </div>

    <!-- History -->
    <div id="historySection">
      <div class="history-label">🕒 Recent Questions</div>
      <div class="history-grid" id="historyGrid"></div>
    </div>

  </main>
</div>

<script>
  const history = [];

  // Auto-resize textarea
  const ta = document.getElementById('questionInput');
  ta.addEventListener('input', () => {
    ta.style.height = '54px';
    ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
  });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitQuestion(); }
  });

  function useQuestion(btn) {
    ta.value = btn.textContent;
    ta.style.height = '54px';
    ta.focus();
  }

  function setLoading(on) {
    document.getElementById('askBtn').disabled = on;
    document.getElementById('loadingCard').style.display = on ? 'flex' : 'none';
    document.getElementById('errorCard').style.display = 'none';
    document.getElementById('answerPanel').style.display = on ? 'none' : '';
    if (on) document.getElementById('welcomeCard').style.display = 'none';
  }

  function showError(msg) {
    const el = document.getElementById('errorCard');
    el.style.display = 'block';
    el.textContent = '⚠️ ' + msg;
    document.getElementById('welcomeCard').style.display = 'none';
  }

  async function submitQuestion() {
    const q = ta.value.trim();
    if (!q) { ta.focus(); return; }

    setLoading(true);

    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Server error');
      }

      const data = await res.json();
      renderAnswer(data);
      addHistory(data);
    } catch (err) {
      setLoading(false);
      showError(err.message);
    }
  }

  function renderAnswer(data) {
    setLoading(false);

    document.getElementById('welcomeCard').style.display = 'none';
    document.getElementById('displayQuestion').textContent = data.question;
    document.getElementById('answerText').textContent = data.answer;

    document.getElementById('refusedBadge').style.display = data.refused ? 'inline' : 'none';
    document.getElementById('groundedBadge').style.display = data.refused ? 'none' : 'inline';

    const sourcesCard = document.getElementById('sourcesCard');
    const sourcesGrid = document.getElementById('sourcesGrid');

    if (data.sources && data.sources.length > 0) {
      sourcesGrid.innerHTML = data.sources.map(s => `
        <div class="source-card">
          <span class="section-badge">${s.section_id}</span>
          <div class="source-info">
            <div class="doc-title">${s.document_title}</div>
            <div class="sec-title">${s.title}</div>
          </div>
          <div class="score-col">
            <span class="score-val">${(s.score * 100).toFixed(0)}%</span>
            <div class="score-bar-bg">
              <div class="score-bar-fill" style="width:${(s.score * 100).toFixed(0)}%"></div>
            </div>
          </div>
        </div>
      `).join('');
      sourcesCard.style.display = 'block';
    } else {
      sourcesCard.style.display = 'none';
    }

    document.getElementById('answerPanel').style.display = 'flex';
  }

  function addHistory(data) {
    history.unshift(data);
    if (history.length > 5) history.pop();

    const section = document.getElementById('historySection');
    const grid    = document.getElementById('historyGrid');
    section.style.display = 'block';

    grid.innerHTML = history.map((h, i) => `
      <div class="history-item" onclick="replayHistory(${i})">
        <div class="hi-q">${h.question}</div>
        <div class="hi-a">${h.answer}</div>
      </div>
    `).join('');
  }

  function replayHistory(i) {
    renderAnswer(history[i]);
    ta.value = history[i].question;
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
</script>
</body>
</html>
"""
