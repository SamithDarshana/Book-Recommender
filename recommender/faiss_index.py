import faiss
import numpy as np
import pandas as pd
from .config import EMB_NPY, FAISS_INDEX, BOOKS_CSV, ID_MAP
from .utils import load_id_map


def build_index():
    embs = np.load(EMB_NPY)
    dim = embs.shape[1]
    # using inner-product on normalized vectors = cosine
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    faiss.write_index(index, str(FAISS_INDEX))
    print('faiss index saved to', FAISS_INDEX)


def search_by_vector(vec, k=10):
    index = faiss.read_index(str(FAISS_INDEX))
    vec = vec.astype('float32')
    if vec.ndim == 1:
        vec = vec.reshape(1, -1)
    D, I = index.search(vec, k)
    return D, I


if __name__ == '__main__':
    build_index()
