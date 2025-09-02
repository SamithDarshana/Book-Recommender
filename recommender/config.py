from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)


BOOKS_CSV = DATA_DIR / 'BooksDataset.csv'
print("BOOKS_CSV path:", BOOKS_CSV)
SBERT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EMB_NPY = MODELS_DIR / 'sbert_embeddings.npy'
ID_MAP = MODELS_DIR / 'book_id_map.json'
FAISS_INDEX = MODELS_DIR / 'faiss.index'
VAE_PATH = MODELS_DIR / 'vae.pt'


# LLM settings (for llm_prompt)
LLM_PROVIDER = 'openai'  # 'openai' or 'local' (stub)
OPENAI_API_KEY_ENV = 'OPENAI_API_KEY'
