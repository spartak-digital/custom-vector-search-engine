import math
import numpy as np
from sentence_transformers import SentenceTransformer

# Initialize the global English AI model
print("⏳ Loading English Embedding Model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model loaded successfully!\n")


def get_embedding(text):
    """Translates raw English string into a 384-dimensional list of floats."""
    embedding = model.encode(text)
    return embedding.tolist()


# CUSTOM VECTOR DATABASE WITH MATRIX MATHEMATICS
class CustomVectorDB:
    def __init__(self):
        self.documents = []  # List of strings: ["text1", "text2"]
        self.matrix = []     # List of vectors: [[384 floats], [384 floats]]

    def add_document(self, text):
        """Generates embedding vector and saves the document to our storage."""
        vector = get_embedding(text)
        self.documents.append(text)
        self.matrix.append(vector)
        print(f"📥 Saved to DB: '{text}'")

    def search(self, query_text, top_k=1):
        """Optimized Matrix Mathematics via NumPy."""
        if not self.documents:
            return []

        # Convert everything to high-performance NumPy arrays
        query_vec = np.array(get_embedding(query_text))
        doc_matrix = np.array(self.matrix)

        # Advanced Matrix Cosine Similarity Formula
        dot_product = np.dot(doc_matrix, query_vec)
        doc_norms = np.linalg.norm(doc_matrix, axis=1)
        query_norm = np.linalg.norm(query_vec)

        # Prevent division by zero
        doc_norms[doc_norms == 0] = 1e-9
        if query_norm == 0:
            query_norm = 1e-9

        # Get similarity scores for all documents at once
        scores = dot_product / (doc_norms * query_norm)

        results = []
        for i in range(len(self.documents)):
            results.append((self.documents[i], float(scores[i])))

        results.sort(key=lambda x: x, reverse=True)
        return results[:top_k]
