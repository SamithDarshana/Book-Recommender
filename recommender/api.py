from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import EMB_NPY, FAISS_INDEX, BOOKS_CSV
from .faiss_index import search_by_vector
from .utils import load_id_map
from .llm_prompt import llm_rerank


router = APIRouter()


# load dataset and resources on import
BOOKS = pd.read_csv(BOOKS_CSV)
EMBS = np.load(EMB_NPY)
MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
IDX_MAP = load_id_map()
FAISS_INDEX_PATH = FAISS_INDEX


@router.post('/recommend/from_text')
async def recommend_from_text(pref: dict):
    # TODO: Implement recommendation logic here
    return {"message": "Recommendation endpoint not yet implemented."}
