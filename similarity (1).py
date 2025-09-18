"""
similarity.py
AUTHOR: Earaga
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load dataset
df = pd.read_csv("cleaned_documents.csv")

# Extract text data
docs = df["Text"].astype(str).tolist()

# Vectorize with TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(docs)

# Compute cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix)

# Set diagonal to -1 so self-similarity is ignored
np.fill_diagonal(cosine_sim, -1)

# Find max similarity indices
max_idx = np.unravel_index(np.argmax(cosine_sim), cosine_sim.shape)
doc1, doc2 = df.loc[max_idx[0], "Document_ID"], df.loc[max_idx[1], "Document_ID"]
max_sim = cosine_sim[max_idx]

# Output result
print(f"The most similar documents are document {doc1} and document {doc2} with cosine similarity = {max_sim:.4f}.")
