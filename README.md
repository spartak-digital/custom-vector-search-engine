# Custom Semantic Vector Search Engine from Scratch 🚀

A lightweight, high-performance Semantic Search Engine built in pure Python using **Sentence-Transformers** for generating document embeddings and raw mathematics for vector comparison. 

This project demonstrates the inner workings of modern Vector Databases (like Pinecone, ChromaDB, or FAISS) without using them as a "black box". It uses the **Cosine Similarity** formula to find deep semantic connections between search queries and documentation.

## 🧬 How It Works Under the Hood

1. **Text Embedding Generation:** Every text string or user query is processed through the `all-MiniLM-L6-v2` model, transforming raw human language into a high-dimensional vector (384 float numbers).
2. **Vector Space Mapping:** Sentences with similar meanings are located close to each other in this geometric coordinate system.
3. **Mathematical Search (Cosine Similarity):** The search engine evaluates the angle between the user's query vector and stored vectors using the geometric formula:

$$\text{Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

## 📊 Live Classic Demonstration (Tech Support FAQ)

Even if the user query contains **zero exact word matches** with the database, the engine accurately understands the intent:

* **User Query:** `"Hey, how can I cash out or pay for my subscription with crypto?"`
* **AI Vector Search Best Match:** `-> "We accept payments via credit cards, PayPal, and Bitcoin transactions."` (Confidence Score: ~0.55+)

## 🛠️ Tech Stack & Requirements

* **Language:** Python 3.10+
* **Core Libraries:** `sentence-transformers`, `math`
* **Architecture:** Object-Oriented Programming (OOP)

## 🚀 Quick Start & Installation

1. Clone this repository to your local machine.
2. Install the embedding client:
   ```bash
   pip install sentence-transformers
   ```
3. Run the vector database engine:
   ```bash
   python vector_engine.py
   ```

---
*Developed by Spartak-Digital Studio. Engineering behind Artificial Intelligence.*
