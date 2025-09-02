import pandas as pd
import re
from .config import BOOKS_CSV


def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ''
    t = t.lower()
    t = re.sub(r"\s+", ' ', t)
    t = re.sub(r"[^a-z0-9.,;:!?()\-']+", ' ', t)
    return t.strip()


def load_and_prepare(path: str = None):
    path = path or BOOKS_CSV
    df = pd.read_csv(path)
    # Ensure expected columns
    expected = ['Title', 'Authors', 'Description', 'Category', 'Publisher',
                'Price Starting With ($)', 'Publish Date (Month)', 'Publish Date (Year)']
    for c in expected:
        if c not in df.columns:
            df[c] = ''
    df = df.fillna('')
    # Build text field
    df['text'] = (
        df['Title'] + '. ' + df['Authors'] + '. ' + df['Category'] + '. ' +
        df['Publisher'] + '. ' + df['Description']
    ).progress_apply(clean_text) if hasattr(df, 'progress_apply') else (
        df['Title'] + '. ' + df['Authors'] + '. ' + df['Category'] + '. ' +
        df['Publisher'] + '. ' + df['Description']
    ).apply(clean_text)
    return df


if __name__ == '__main__':
    df = load_and_prepare()
    print(df.shape)
    print(df[['Title', 'Category']].head())
