import pandas as pd
import joblib
from config import BOOKS_CSV

# Load dataset
df = pd.read_csv(BOOKS_CSV)  # your dataset

# Create a dictionary {title: {author, description, category}}
book_metadata = {
    row["Title"]: {
        "author": row["Authors"],
        "description": row["Description"],
        "category": row["Category"]
    }
    for _, row in df.iterrows()
}

# Save for later
joblib.dump(book_metadata, "book_metadata.pkl")
print("✅ Metadata saved to book_metadata.pkl")
