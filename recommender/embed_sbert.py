import numpy as np
from sentence_transformers import SentenceTransformer
import pandas as pd
from tqdm import tqdm
from .config import SBERT_MODEL, EMB_NPY, ID_MAP, BOOKS_CSV
from .utils import save_id_map


def encode_books(batch_size=256):
    df = pd.read_csv(BOOKS_CSV)
    texts = df['text'].astype(str).tolist()
    book_ids = df.index.tolist()  # use DataFrame index as stable id

    model = SentenceTransformer(SBERT_MODEL)
    embs = []
    for i in tqdm(range(0, len(texts), batch_size)):
        chunk = texts[i:i+batch_size]
        e = model.encode(chunk, convert_to_numpy=True,
                         normalize_embeddings=True)
        embs.append(e)
    embs = np.vstack(embs).astype('float32')
    np.save(EMB_NPY, embs)

    idx_to_book = {i: int(i) for i in range(len(book_ids))}
    save_id_map(idx_to_book)
    print('saved embeddings and id map')


if __name__ == '__main__':
    encode_books()
