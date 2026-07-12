# 1. Clean Imports
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# 2. Load and Split Data
with open("knowledge.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=1,
    chunk_overlap=0
)
text_chunks = text_splitter.split_text(raw_text)
docs = [Document(page_content=chunk) for chunk in text_chunks if chunk.strip()]

# 3. Database setup
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://host.docker.internal:11434"
)
vectorstore = Chroma.from_documents(docs, embedding=embeddings)

# 4. Model setup
llm = OllamaLLM(
    model="llama3.2:1b",
    base_url="http://host.docker.internal:11434",
    temperature=0.0
)

def ask_assistant(question):
    results = vectorstore.similarity_search_with_relevance_scores(question, k=1)
    
    if results and results[0][1] > 0.4:
        precise_line = results[0][0].page_content
        prompt = f"""Source Sentence:
{precise_line}

Task: Complete or answer the question using only the sentence provided above.

Question: {question}
Answer:"""
    else:
        prompt = f"Question: {question}\nAnswer:"

    return llm.invoke(prompt)

# ==========================================
# 5. LIVE INTERACTIVE CHAT LOOP
# ==========================================
print("\n" + "="*50)
print("🤖 Local AI Assistant is LIVE!")
print("Type your questions below. Type 'exit' to quit.")
print("="*50 + "\n")

while True:
    try:
        # Get user input
        user_input = input("You: ")
        
        # Check for exit commands (THIS IS WHERE IT SHUTS DOWN)
        if user_input.lower() in ['exit', 'quit', 'q']:
            print("AI: Goodbye! Shutting down...\n")
            break
            
        # Skip empty inputs
        if not user_input.strip():
            continue
            
        # Get and print AI response
        response = ask_assistant(user_input)
        print(f"AI: {response}\n")
        
    except KeyboardInterrupt:
        # Handles Ctrl+C gracefully
        print("\nAI: Goodbye! Shutting down...\n")
        break