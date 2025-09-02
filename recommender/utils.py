import json
import numpy as np
import pandas as pd
from .config import ID_MAP


def save_id_map(idx_to_book):
    with open(ID_MAP, 'w', encoding='utf-8') as f:
        json.dump({int(k): int(v) for k, v in idx_to_book.items()}, f)


def load_id_map():
    with open(ID_MAP, 'r', encoding='utf-8') as f:
        m = json.load(f)
    return {int(k): int(v) for k, v in m.items()}


def normalize(x):
    x = np.asarray(x, dtype='float32')
    n = np.linalg.norm(x)
    if n < 1e-12:
        return x
    return x / n
