# FlashGuard Hybrid RAG API 🛡️⚡

A production-ready, air-gapped Retrieval-Augmented Generation (RAG) microservice built with FastAPI, Docker, and Ollama. 

FlashGuard is designed to be a highly secure, ultra-lightweight AI backend. It utilizes a hybrid search architecture and a smart fallback router to ensure strict factual extraction from local documentation while preventing LLM hallucinations.

## 🚀 Key Features

*   **Zero-Hallucination Routing:** Evaluates query relevance using FlashRank before generation. If the local context lacks the answer, the router seamlessly falls back to the LLM's general knowledge base instead of forcing a hallucinated response.
*   **Hybrid Precision Retrieval:** Combines exact keyword matching (BM25) with semantic vector search (ChromaDB) to capture both conceptual queries and specific acronyms/part numbers.
*   **Ultra-Lightweight Reranking:** Bypasses heavy PyTorch/CUDA dependencies by utilizing FlashRank, an optimized CPU-based reranker featuring a ~4MB model footprint.
*   **Real-Time Streaming:** Implements Server-Sent Events (SSE) via FastAPI for instant, token-by-token response streaming.
*   **100% Air-Gapped & Secure:** Runs entirely locally via Docker and host-bridged Ollama. Zero data leaves the local environment, making it compliant for sensitive or proprietary data workflows.

## 🛠️ Tech Stack

*   **Framework:** FastAPI, Uvicorn (Python 3.11)
*   **LLM Engine:** Ollama (Llama 3.2)
*   **Vector Database:** ChromaDB
*   **Keyword Search:** Rank-BM25
*   **Reranker:** FlashRank (TinyBERT)
*   **Deployment:** Docker

## 📦 Local Installation & Setup

### Prerequisites
1. Install [Docker](https://www.docker.com/).
2. Install [Ollama](https://ollama.com/) and pull the required model on your host machine:
   ```bash
   ollama run llama3.2:1b
