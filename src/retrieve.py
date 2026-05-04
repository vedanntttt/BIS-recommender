"""
STEP 3: Hybrid retrieval pipeline.

Flow:
  query
   → HyDE expansion (Groq LLM, optional)
   → dense retrieval  (ChromaDB + BGE embeddings)
   + sparse retrieval (BM25Okapi)
   → RRF fusion → top 20
   → cross-encoder re-rank → top 5
   → deduplicate by standard_id
   → return list of IS identifier strings
"""

import pickle
import sys
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    CHROMA_PATH, CHUNKS_DIR, EMBED_MODEL, RERANK_MODEL,
    GROQ_API_KEY, LLM_MODEL, HYDE_MODEL, USE_HYDE, TOP_K_RETRIEVE, TOP_K_FINAL, BM25_WEIGHT,
)

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from groq import Groq

# Module-level singletons — loaded once, reused across calls
_dense_model = None
_reranker = None
_chroma_collection = None
_bm25_data = None
_groq_client = None


def _get_dense_model() -> SentenceTransformer:
    global _dense_model
    if _dense_model is None:
        print(f"  [load] embedding model: {EMBED_MODEL}")
        _dense_model = SentenceTransformer(EMBED_MODEL)
    return _dense_model


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print(f"  [load] re-ranker: {RERANK_MODEL}")
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def _get_chroma_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_collection("bis_standards")
    return _chroma_collection


def _get_bm25_data() -> dict:
    global _bm25_data
    if _bm25_data is None:
        bm25_path = Path(CHUNKS_DIR) / 'bm25_index.pkl'
        with open(bm25_path, 'rb') as f:
            _bm25_data = pickle.load(f)
    return _bm25_data


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


# ---------------------------------------------------------------------------
# BM25 synonym expansion
# ---------------------------------------------------------------------------

# BIS standards use British spellings; queries often use American spellings.
# These mappings bridge the gap without any LLM call or added latency.
_SYNONYMS: dict[str, list[str]] = {
    'sulfate':    ['sulphate'],
    'sulphate':   ['sulfate'],
    'sulfuric':   ['sulphuric'],
    'sulphuric':  ['sulfuric'],
    'sulfur':     ['sulphur'],
    'sulphur':    ['sulfur'],
    'fiber':      ['fibre'],
    'fibre':      ['fiber'],
    'aluminum':   ['aluminium'],
    'aluminium':  ['aluminum'],
    'color':      ['colour'],
    'colour':     ['color'],
    'coastal':    ['marine'],
    'marine':     ['coastal'],
    # morphological variants for high-idf BIS terms
    'resistance': ['resisting', 'resistant'],
    'resistant':  ['resisting', 'resistance'],
    'resisting':  ['resistant', 'resistance'],
    'waterproof': ['waterproofing'],
    'fireproof':  ['fireproofing'],
}


def _expand_tokens(tokens: list[str]) -> list[str]:
    """Add synonym tokens to a BM25 token list. O(n), zero latency impact."""
    extra: list[str] = []
    for t in tokens:
        if t in _SYNONYMS:
            extra.extend(_SYNONYMS[t])
    return tokens + extra


# ---------------------------------------------------------------------------
# HyDE expansion
# ---------------------------------------------------------------------------

def hyde_expand(query: str) -> str:
    """Generate a hypothetical document snippet to boost dense retrieval accuracy."""
    if not GROQ_API_KEY:
        return query
    try:
        client = _get_groq_client()
        response = client.chat.completions.create(
            model=HYDE_MODEL,
            messages=[{
                "role": "user",
                "content": (
                    f"Write a concise technical description (2-3 sentences) of the BIS Indian Standard "
                    f"that directly addresses ALL of these requirements: '{query}'. "
                    f"Cover every technical aspect mentioned. Include IS number if known. Be specific."
                ),
            }],
            max_tokens=150,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return query


# ---------------------------------------------------------------------------
# Retrieval primitives
# ---------------------------------------------------------------------------

def dense_retrieve(query_text: str, top_k: int) -> List[Dict]:
    model = _get_dense_model()
    embedding = model.encode(query_text, normalize_embeddings=True).tolist()
    collection = _get_chroma_collection()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, collection.count()),
        include=['metadatas', 'documents', 'distances'],
    )

    candidates = []
    for i, (meta, doc, dist) in enumerate(zip(
        results['metadatas'][0],
        results['documents'][0],
        results['distances'][0],
    )):
        candidates.append({
            'standard_id': meta['standard_id'],
            'title': meta.get('title', ''),
            'text': doc,
            'dense_rank': i + 1,
            'dense_score': 1.0 - float(dist),
        })
    return candidates


def bm25_retrieve(query_text: str, top_k: int) -> List[Dict]:
    data = _get_bm25_data()
    bm25: BM25Okapi = data['bm25']
    chunks = data['chunks']
    embed_texts = data['embed_texts']

    tokenized_query = _expand_tokens(query_text.lower().split())
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    candidates = []
    for rank, idx in enumerate(top_indices):
        candidates.append({
            'standard_id': chunks[idx]['standard_id'],
            'title': chunks[idx].get('title', ''),
            'text': embed_texts[idx],
            'bm25_rank': rank + 1,
            'bm25_score': float(scores[idx]),
        })
    return candidates


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def rrf_fuse(dense_results: List[Dict], bm25_results: List[Dict], k: int = 60) -> List[Dict]:
    """Reciprocal Rank Fusion — merges dense and sparse rankings."""
    scores: Dict[str, float] = {}
    info: Dict[str, Dict] = {}

    for item in dense_results:
        sid = item['standard_id']
        scores[sid] = scores.get(sid, 0.0) + 1.0 / (k + item['dense_rank'])
        info[sid] = item

    for item in bm25_results:
        sid = item['standard_id']
        scores[sid] = scores.get(sid, 0.0) + BM25_WEIGHT / (k + item['bm25_rank'])
        if sid not in info:
            info[sid] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    fused = []
    for sid, rrf_score in ranked:
        entry = info[sid].copy()
        entry['rrf_score'] = rrf_score
        fused.append(entry)
    return fused


# ---------------------------------------------------------------------------
# Cross-encoder re-rank
# ---------------------------------------------------------------------------

def rerank(query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
    if not candidates:
        return []

    reranker = _get_reranker()
    pairs = [(query, f"{c.get('title', '')} {c['text']}"[:512]) for c in candidates]
    scores = reranker.predict(pairs)

    for c, score in zip(candidates, scores):
        c['rerank_score'] = float(score)

    reranked = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)
    return reranked[:top_k]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve(query: str, top_k_final: int = None) -> tuple[List[str], dict]:
    """
    Full hybrid retrieval.

    Returns:
        (standard_ids, chunk_texts) where chunk_texts maps standard_id → snippet string
    """
    top_k_final = top_k_final or TOP_K_FINAL

    # HyDE expansion — 70b model needed so it can name actual IS numbers
    if USE_HYDE:
        hyde_text = hyde_expand(query)
        dense_query = f"{query} {hyde_text}" if hyde_text != query else query
    else:
        dense_query = query

    dense_results = dense_retrieve(dense_query, TOP_K_RETRIEVE)
    bm25_results = bm25_retrieve(query, TOP_K_RETRIEVE)

    # Fuse and re-rank
    fused = rrf_fuse(dense_results, bm25_results)
    reranked = rerank(query, fused[:TOP_K_RETRIEVE], top_k_final)

    def _norm(s): return s.replace(' ', '').lower()

    seen_norm = set()
    results: List[str] = []
    chunk_texts: dict = {}
    for item in reranked:
        sid = item['standard_id']
        key = _norm(sid)
        if key not in seen_norm:
            seen_norm.add(key)
            results.append(sid)
            chunk_texts[sid] = item.get('text', '')[:400]
        if len(results) >= top_k_final:
            break

    return results, chunk_texts


if __name__ == '__main__':
    test_query = sys.argv[1] if len(sys.argv) > 1 else "OPC cement for construction"
    print(f"Query: {test_query}")
    results, _ = retrieve(test_query)
    print(f"Top {len(results)} results:")
    for r in results:
        print(f"  {r}")
