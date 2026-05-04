import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
CHROMA_PATH = os.getenv('CHROMA_PATH', './data/chroma_db')
PDF_PATH = os.getenv('PDF_PATH', './data/dataset.pdf')
CHUNKS_DIR = os.getenv('CHUNKS_DIR', './data/chunks')
EMBED_MODEL = os.getenv('EMBED_MODEL', 'BAAI/bge-base-en-v1.5')
RERANK_MODEL = os.getenv('RERANK_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
LLM_MODEL = os.getenv('LLM_MODEL', 'llama-3.3-70b-versatile')
HYDE_MODEL = os.getenv('HYDE_MODEL', 'llama-3.3-70b-versatile')  # needs domain knowledge to name IS numbers
USE_HYDE = os.getenv('USE_HYDE', 'true').lower() == 'true'    # on by default — improves indirect queries

TOP_K_RETRIEVE = 20   # retrieve this many, then re-rank to TOP_K_FINAL
TOP_K_FINAL = 5
BM25_WEIGHT = 1.2     # reduced — 1.8 over-boosted exact keywords, drowning semantic matches
