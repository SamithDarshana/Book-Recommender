import os
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import joblib
from recommender.vae_model import train_vae
from recommender.config import BOOKS_CSV, EMB_NPY

# === Output folder ===
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# === Load Dataset ===
df = pd.read_csv(BOOKS_CSV)
book_titles = df["Title"].astype(str).tolist()

# === SBERT Embeddings ===
sbert = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = sbert.encode(book_titles, convert_to_numpy=True)

# === Save Embeddings + Titles ===
# <-- save to the path used by vae_model.py
np.save(EMB_NPY, embeddings)
joblib.dump(book_titles, "book_titles.pkl")

# === Save Embeddings + Titles ===
np.save(os.path.join(MODEL_DIR, "sbert_embeddings.npy"), embeddings)
joblib.dump(book_titles, os.path.join(MODEL_DIR, "book_titles.pkl"))

# === Build FAISS Index ===
d = embeddings.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embeddings)
faiss.write_index(index, os.path.join(MODEL_DIR, "faiss_index.bin"))

# === Train Generative VAE for synthetic book preference data ===
train_vae(epochs=10, batch_size=256)
# save_vae()

print("Pipeline completed. Artifacts saved in 'models/' folder:")
print(" - sbert_embeddings.npy")
print(" - book_titles.pkl")
print(" - faiss_index.bin")
print(" - VAE model")
