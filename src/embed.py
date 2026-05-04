"""
STEP 2: Build ChromaDB (dense) and BM25 (sparse) indexes from all_chunks.json.

Run: python src/embed.py
Outputs:
  data/chroma_db/       — persistent ChromaDB with cosine similarity
  data/chunks/bm25_index.pkl  — BM25 index + chunks + embed_texts
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import CHUNKS_DIR, CHROMA_PATH, EMBED_MODEL

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


def make_embed_text(chunk: dict) -> str:
    """Combine standard_id + title + text for richer embeddings."""
    parts = [chunk['standard_id']]
    if chunk.get('title'):
        parts.append(chunk['title'])
    parts.append(chunk['text'])
    return ' '.join(parts)


def build_indexes(chunks_path: str = None, chroma_path: str = None, embed_model: str = None):
    chunks_path = chunks_path or str(Path(CHUNKS_DIR) / 'all_chunks.json')
    chroma_path = chroma_path or CHROMA_PATH
    embed_model = embed_model or EMBED_MODEL

    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    print(f"  Loaded {len(chunks)} chunks")

    embed_texts = [make_embed_text(c) for c in chunks]

    # --- ChromaDB (dense) ---
    print(f"\nBuilding ChromaDB with {embed_model}...")
    model = SentenceTransformer(embed_model)

    Path(chroma_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path)

    try:
        client.delete_collection("bis_standards")
        print("  Deleted existing collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name="bis_standards",
        metadata={"hnsw:space": "cosine"},
    )

    BATCH = 64
    all_embeddings = []
    for i in range(0, len(embed_texts), BATCH):
        batch = embed_texts[i:i + BATCH]
        embs = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        all_embeddings.extend(embs.tolist())
        print(f"  Embedded {min(i + BATCH, len(embed_texts))}/{len(embed_texts)}")

    collection.add(
        ids=[c['id'] for c in chunks],
        embeddings=all_embeddings,
        documents=embed_texts,
        metadatas=[{
            'standard_id': c['standard_id'],
            'is_number': c['is_number'],
            'year': c['year'],
            'title': c.get('title', ''),
        } for c in chunks],
    )
    print(f"ChromaDB built: {collection.count()} documents at {chroma_path}")

    # --- BM25 (sparse) ---
    print("\nBuilding BM25 index...")
    tokenized = [t.lower().split() for t in embed_texts]
    bm25 = BM25Okapi(tokenized)

    bm25_path = Path(CHUNKS_DIR) / 'bm25_index.pkl'
    with open(bm25_path, 'wb') as f:
        pickle.dump({'bm25': bm25, 'chunks': chunks, 'embed_texts': embed_texts}, f)
    print(f"BM25 index saved -> {bm25_path}")

    print("\nDone. Both indexes ready.")
    return chunks


if __name__ == '__main__':
    build_indexes()
