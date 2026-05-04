"""
FastAPI backend for BIS Standards RAG — serves the query API and static UI.

Run:
    uvicorn main:app --reload --port 8000
"""

import asyncio
import json
import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

# Title lookup: standard_id → title, populated at startup
_standard_titles: dict[str, str] = {}
_models_ready: bool = False


def _load_titles() -> None:
    chunks_path = Path("data/chunks/all_chunks.json")
    if not chunks_path.exists():
        return
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)
    for chunk in chunks:
        sid = chunk.get("standard_id", "")
        if sid and sid not in _standard_titles:
            _standard_titles[sid] = chunk.get("title", "")


def _warmup_sync() -> None:
    global _models_ready
    print("[startup] pre-warming retrieval models…")
    try:
        from src.retrieve import retrieve
        retrieve("cement concrete structural", top_k_final=1)  # return value intentionally ignored
        print("[startup] models ready")
    except Exception as e:
        print(f"[startup] pre-warm query failed (models still loaded): {e}")
    finally:
        # Mark ready regardless — models are loaded even if the test query hit a race condition
        _models_ready = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_titles()
    # Run heavy model loading in a thread so the event loop stays free
    # (health checks and static files work immediately while models load)
    loop = asyncio.get_event_loop()
    asyncio.ensure_future(loop.run_in_executor(None, _warmup_sync))
    yield


app = FastAPI(title="BIS Standards Recommender", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class StandardResult(BaseModel):
    standard_id: str
    title: str
    rationale: str


class QueryResponse(BaseModel):
    retrieved_standards: list[StandardResult]
    latency_seconds: float


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/api/query", response_model=QueryResponse)
async def query_standards(req: QueryRequest):
    if not _models_ready:
        raise HTTPException(status_code=503, detail="Models are still loading — please wait a few seconds and try again.")
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")
    try:
        from src.retrieve import retrieve
        from src.generate import generate_per_standard_rationale

        t0 = time.time()
        standards, chunk_texts = retrieve(req.query.strip(), top_k_final=req.top_k)
        latency = round(time.time() - t0, 3)
        rationales = generate_per_standard_rationale(req.query.strip(), standards, _standard_titles, chunk_texts)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    enriched = [
        StandardResult(
            standard_id=sid,
            title=_standard_titles.get(sid, ""),
            rationale=rationales.get(sid, ""),
        )
        for sid in standards
    ]
    return QueryResponse(retrieved_standards=enriched, latency_seconds=latency)


@app.get("/api/health")
def health():
    return {
        "status": "ready" if _models_ready else "warming",
        "indexed_standards": len(_standard_titles),
        "models_ready": _models_ready,
    }


# ── Static files (must be last) ────────────────────────────────────────────────

static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")
