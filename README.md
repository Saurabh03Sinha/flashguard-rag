# 🛡️ FlashGuard Hybrid RAG (v2.0)

An enterprise-grade, fully local Retrieval-Augmented Generation (RAG) web application. FlashGuard utilizes a hybrid search architecture (Vector + Keyword) paired with a lightweight reranker to provide highly accurate, hallucination-free answers directly from your private documents. 

## ✨ Key Features
*   **Multi-Format Document Ingestion:** Automatically scans a local folder and extracts text from `.pdf`, `.docx`, `.pptx`, and `.txt` files.
*   **Hybrid Search Engine:** Combines **ChromaDB** (semantic vector search) and **BM25** (exact keyword search) to ensure no context is missed.
*   **Zero-Shot Reranking:** Uses **FlashRank** (`ms-marco-TinyBERT-L-2-v2`) to mathematically score and extract the most relevant text chunks from the combined search results.
*   **Intelligent Anti-Hallucination Routing:** Evaluates reranker scores in real-time. If relevant documents are found, it generates a strict, context-bound answer (🛡️). If no documents match, it safely pivots to a general knowledge fallback (🧠).
*   **Streaming Web UI:** Features a sleek, dark-mode frontend built with Server-Sent Events (SSE) for real-time text generation and smart auto-scrolling.
*   **100% Local & Private:** Containerized via Docker and connected to local LLMs via Ollama. No data leaves your machine.

---

## 🛠️ Tech Stack
*   **Backend:** Python, FastAPI, Uvicorn
*   **Vector Database:** ChromaDB
*   **Keyword Search:** Rank_BM25
*   **Reranker:** FlashRank
*   **LLM Provider:** Ollama 
*   **Document Parsers:** `pypdf`, `python-docx`, `python-pptx`
*   **Frontend:** HTML, CSS, Vanilla JavaScript
*   **Deployment:** Docker

---

## 📂 Project Structure

```text
flashguard-rag/
├── app/
│   ├── main.py             # FastAPI routes, routing logic, and system prompts
│   ├── rag_engine.py       # Document ingestion, Hybrid Search, and Reranking logic
│   └── index.html          # Streaming Web UI
├── knowledge-base/         # Drop your PDFs, Word Docs, and PPTs here!
├── Dockerfile              # Container configuration
└── requirements.txt        # Python dependencies
