import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from vector_engine import CustomVectorDB

# Initialize FastAPI Server
app = FastAPI(
    title="Spartak Semantic Search API 🚀",
    description="High-performance custom vector search microservice powered by NumPy"
)

# Initialize and seed our Vector Database
db = CustomVectorDB()
print("\n📦 Pre-loading Knowledge Base into memory...")
db.add_document("To reset your account password, go to the security settings page and click 'Forgot Password'.")
db.add_document("We accept payments via credit cards, PayPal, and Bitcoin transactions.")
db.add_document("Cloud server deployment takes approximately 5 to 10 minutes after payment verification.")
print("✅ Knowledge Base is ready!\n")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 1


@app.post("/search")
async def search_documents(data: SearchRequest):
    if not data.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty")

    try:
        loop = asyncio.get_running_loop()
        raw_results = await loop.run_in_executor(None, db.search, data.query, data.top_k)
        
        formatted_results = []
        for doc, score in raw_results:
            formatted_results.append({
                "document": doc,
                "confidence_score": round(score, 4)
            })
            
        return {
            "status": "success",
            "query": data.query,
            "results": formatted_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Search Error: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Spartak Semantic Search API is running online! 🦾"}
