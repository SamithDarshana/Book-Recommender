from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import joblib
import math
import json
import uvicorn

# === Load Models ===
sbert = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("faiss_index.bin")
book_titles = joblib.load("book_titles.pkl")
book_metadata = joblib.load("book_metadata.pkl")

app = FastAPI()

# Request schema


class QueryRequest(BaseModel):
    query: str


def safe_float(val):
    """Ensure float is safe for JSON (replace NaN/Inf)."""
    if val is None:
        return 0.0
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return f
    except:
        return 0.0


@app.post("/recommend")
def recommend_books_post(req: QueryRequest):
    query = req.query

    # Embed query
    query_vec = sbert.encode([query])
    query_vec = np.array(query_vec).astype("float32")

    # Search FAISS (top 10 results)
    D, I = index.search(query_vec, 10)

    # Collect recommendations with metadata
    candidates = []
    for dist, i in zip(D[0], I[0]):
        if i < 0:
            continue  # skip invalid indices

        title = book_titles[i]
        score = safe_float(dist)  # fully sanitized

        candidates.append({
            "title": title,
            "author": book_metadata.get(title, {}).get("author", ""),
            "description": book_metadata.get(title, {}).get("description", ""),
            "category": book_metadata.get(title, {}).get("category", ""),
            "similarity_score": score
        })

    # Final JSON-safe response
    return json.loads(json.dumps({
        "query": query,
        "recommendations": candidates
    }))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


# ========================================================================================

# from fastapi import FastAPI
# from pydantic import BaseModel
# from sentence_transformers import SentenceTransformer
# import faiss
# import numpy as np
# import joblib
# import uvicorn
# import math

# # === Load Models ===
# sbert = SentenceTransformer("all-MiniLM-L6-v2")
# index = faiss.read_index("faiss_index.bin")
# book_titles = joblib.load("book_titles.pkl")
# book_metadata = joblib.load("book_metadata.pkl")

# app = FastAPI()

# # Request schema


# class QueryRequest(BaseModel):
#     query: str


# @app.post("/recommend")
# def recommend_books_post(req: QueryRequest):
#     query = req.query

#     # Embed query
#     query_vec = sbert.encode([query])
#     query_vec = np.array(query_vec).astype("float32")

#     # Search FAISS (top 10 results)
#     D, I = index.search(query_vec, 10)
#     candidates = [book_titles[i] for i in I[0]]

#     return {"query": query, "recommendations": candidates}


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
