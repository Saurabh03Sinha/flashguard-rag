import os
import chromadb
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest

class HybridRAG:
    def __init__(self, data_path="knowledge.txt"):
        self.data_path = data_path
        self.corpus = []
        self.bm25 = None
        
        # Initialize Vector DB (Chroma)
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(name="local_knowledge")
        
        # Initialize the ultra-lightweight CPU FlashRank model (~4MB)
        self.reranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
        
    def ingest_data(self):
        """Reads the text file and populates both Chroma and BM25."""
        if not os.path.exists(self.data_path):
            print(f"Error: {self.data_path} not found.")
            return

        with open(self.data_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            
        self.corpus = lines
        
        # 1. Build the BM25 Keyword Index
        tokenized_corpus = [doc.lower().split(" ") for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # 2. Build the Chroma Vector Index
        documents = []
        metadatas = []
        ids = []
        
        for i, line in enumerate(self.corpus):
            documents.append(line)
            metadatas.append({"source": "knowledge.txt", "line": i})
            ids.append(f"doc_{i}")
            
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Successfully ingested {len(self.corpus)} lines into Hybrid Index.")

    def retrieve_and_rerank(self, query, top_k=5):
        """Fetches results from both engines and scores them using FlashRank."""
        # 1. Keyword Search (BM25)
        tokenized_query = query.lower().split(" ")
        bm25_results = self.bm25.get_top_n(tokenized_query, self.corpus, n=top_k)
        
        # 2. Vector Search (Chroma)
        chroma_response = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        chroma_results = chroma_response['documents'][0] if chroma_response['documents'] else []
        
        # 3. Combine and Deduplicate
        combined_results = list(set(bm25_results + chroma_results))
        
        if not combined_results:
            return None, -99.0
            
        # 4. FlashRank Reranking
        # Convert text chunks to FlashRank format
        passages = [{"id": i, "text": doc} for i, doc in enumerate(combined_results)]
        rerank_request = RerankRequest(query=query, passages=passages)
        
        # Returns a sorted list of dicts based on score
        results = self.reranker.rerank(rerank_request)
        
        if not results:
            return None, -99.0
            
        # Extract the absolute best matching chunk text and score
        best_chunk = results[0]['text']
        highest_score = results[0]['score']
        
        return best_chunk, highest_score