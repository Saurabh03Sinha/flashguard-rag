import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from ollama import Client

# Import the updated FlashRank-powered HybridRAG class
from app.rag_engine import HybridRAG

app = FastAPI(
    title="Local Production-Ready Hybrid RAG API",
    description="A containerized RAG backend featuring BM25 keyword matching, Chroma vector search, FlashRank reranking, and a smart fallback router.",
    version="1.0.0"
)

# Global tracker for our core search engine
rag_engine = None

# Configuration constants
GENERATION_MODEL = "llama3.2:1b"
RELIABILITY_THRESHOLD = 0.1  # FlashRank safe baseline relevance threshold

# Bridge connection from Docker container to your Windows 11 host Ollama instance
ollama_client = Client(host='http://host.docker.internal:11434')

class ChatRequest(BaseModel):
    query: str

@app.on_event("startup")
async def startup_event():
    """Runs automatically on app launch inside the container to build the indexes once."""
    global rag_engine
    # Path maps to the root directory where knowledge.txt is mounted
    rag_engine = HybridRAG(data_path="knowledge.txt")
    rag_engine.ingest_data()

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if not rag_engine:
        raise HTTPException(status_code=500, detail="The Hybrid RAG Engine failed to initialize during startup.")

    query = request.query
    
    # 1. Execute Parallel Search Streams & FlashRank Reranking all in one step
    best_chunk, highest_score = rag_engine.retrieve_and_rerank(query, top_k=5)

    # 2. Smart Fallback Routing Decision based on FlashRank score
    if best_chunk and highest_score >= RELIABILITY_THRESHOLD:
        print(f"[ROUTER ROUTE] Match Detected (FlashRank Score: {highest_score:.2f}). Directing to Fact Extraction Prompt.")
        
        system_prompt = (
            "You are a strict factual extraction assistant. You are given a specific piece of context. "
            "Answer the user's question using ONLY the provided context line. Do not extrapolate, "
            "do not use external knowledge, and do not hallucinate. If the answer cannot be found "
            "exactly in the context, say 'Information not found in local documentation.'\n\n"
            f"Context:\n{best_chunk}"
        )
        temperature = 0.0  # Maximum deterministic precision for strict factual extractions
    else:
        print(f"[ROUTER ROUTE] Context Omitted (FlashRank Score: {highest_score:.2f}). Directing to General Knowledge Fallback.")
        
        system_prompt = (
            "You are a helpful conversational AI assistant. Answer the user's question using "
            "your general knowledge base. Be concise, accurate, and professional."
        )
        temperature = 0.7  # Allow conversational flexibility for out-of-bounds inputs

    # 3. Native Server-Sent Events (SSE) Token Generation Loop
    def stream_ollama_tokens():
        try:
            response_stream = ollama_client.chat(
                model=GENERATION_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                options={"temperature": temperature},
                stream=True
            )
            for chunk in response_stream:
                yield chunk['message']['content']
        except Exception as e:
            yield f"\n[Runtime Error: Connection to host model engine failed]: {str(e)}"

    return StreamingResponse(stream_ollama_tokens(), media_type="text/plain")