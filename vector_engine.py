import math
from sentence_transformers import SentenceTransformer

# 1. Initialize the global English AI model
print("⏳ Loading English Embedding Model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model loaded successfully!\n")


def cosine_similarity(vector_a, vector_b):
    """Calculates the mathematical cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a = math.sqrt(sum(a ** 2 for a in vector_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vector_b))
    
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def get_embedding(text):
    """Translates raw English string into a 384-dimensional list of floats."""
    embedding = model.encode(text)
    return embedding.tolist()


# --- CLASSIC CUSTOM VECTOR DATABASE WITH SEARCH ENGINE ---
class CustomVectorDB:
    def __init__(self):
        # Dictionary to store pairs: { "raw_text": [vector_coordinates] }
        self.storage = {}

    def add_document(self, text):
        """Generates embedding vector and saves the document to our storage."""
        vector = get_embedding(text)
        self.storage[text] = vector
        print(f"📥 Saved to DB: '{text}'")

    def search(self, query_text, top_k=1):
        """
        Compares user query vector with all vectors in storage.
        Returns the top_k most semantically similar documents.
        """
        query_vector = get_embedding(query_text)
        results = []
        
        for doc_text, doc_vector in self.storage.items():
            score = cosine_similarity(query_vector, doc_vector)
            results.append((doc_text, score))
            
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


# --- TESTING CLASSIC TECH SUPPORT FAQ ---
if __name__ == "__main__":
    print("🚀 Testing LEVEL 4: Executing Classic Semantic Search Engine...")

    # Initialize our database and index classic IT documents
    db = CustomVectorDB()
    print("\n📦 Indexing IT Knowledge Base into Vector DB...")
    db.add_document("To reset your account password, go to the security settings page and click 'Forgot Password'.")
    db.add_document("We accept payments via credit cards, PayPal, and Bitcoin transactions.")
    db.add_document("Cloud server deployment takes approximately 5 to 10 minutes after payment verification.")
    
    print("\n🔎 --- LIVE SEMANTIC SEARCH TEST ---")
    
    # User's query uses slang and different words completely
    user_query = "Hey, how can I cash out or pay for my subscription with crypto?"
    print(f"User Question: '{user_query}'")
    
    # Perform the search
    search_results = db.search(user_query, top_k=1)
    
    # Display the top match
    best_match, similarity_score = search_results[0]
    print(f"\n🎯 Best Match found in DB:\n-> '{best_match}'")
    print(f"📈 Match Confidence Score: {similarity_score:.4f}")
