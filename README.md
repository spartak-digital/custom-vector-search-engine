# Custom Semantic Vector Search Engine from Scratch 🚀

A lightweight, high-performance Semantic Search Engine built in pure Python using **Sentence-Transformers** for generating document embeddings and **NumPy** for lightning-fast matrix mathematics. 

The entire engine is wrapped into an asynchronous web microservice using **FastAPI** and **Uvicorn**, demonstrating the inner workings of modern Vector Databases (like Pinecone or ChromaDB) without using them as a "black box".

## 🧬 How It Works Under the Hood

1. **Text Embedding Generation:** Every text string or user query is processed through the `all-MiniLM-L6-v2` model, transforming raw human language into a high-dimensional vector (384 float numbers).
2. **Optimized Matrix Math (NumPy):** Instead of slow Python loops, the database converts all stored documents into a single matrix and calculates similarity scores for all items simultaneously using the `np.dot` operation.
3. **Mathematical Search (Cosine Similarity):** The search engine evaluates the angle between the user's query vector and stored vectors using the geometric formula:

\[\text{Similarity}(A, B) = \frac{A \cdot B}{\Vert{}A\Vert{} \Vert{}B\Vert{}}\]

## 📊 Live Classic Demonstration (Tech Support FAQ)

Even if the user query contains **zero exact word matches** with the database, the engine accurately understands the intent:

* **User Query:** `"Hey, how can I cash out or pay for my subscription with crypto?"`
* **AI Vector Search Best Match:** `-> "We accept payments via credit cards, PayPal, and Bitcoin transactions."` (Confidence Score: ~0.4699)

## 🛠️ Tech Stack & Requirements

* **Language:** Python 3.10+
* **Core Math & AI:** `numpy`, `sentence-transformers`
* **Server Architecture:** `fastapi`, `uvicorn`, `pydantic`, `asyncio`

## 🚀 Quick Start & Installation

1. Clone this repository to your local machine.
2. Install all required high-performance libraries:
   ```bash
   pip install sentence-transformers numpy fastapi uvicorn
   ```
3. Run the asynchronous FastAPI web reloader server:
   ```bash
   uvicorn main:app --reload
   ```
4. Open your browser and navigate to the interactive API test dashboard:
   ```text
   http://127.0.0
   ```

---
*Developed by Spartak-Digital Studio. Engineering behind Artificial Intelligence.*
