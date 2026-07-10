from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

# Stable CPU-safe embedding model
embedder = OllamaEmbeddings(model="mxbai-embed-large")

db = Chroma(collection_name="docs", embedding_function=embedder)

docs = [
    "Ollama is a local LLM runner.",
    "RAG stands for Retrieval-Augmented Generation.",
]
db.add_texts(docs)

llm = OllamaLLM(model="llama3")

print("RAG query tool — type your question, or 'exit' to quit.\n")

while True:
    query = input("Question: ").strip()

    if query.lower() in ("exit", "quit"):
        print("Goodbye.")
        break

    if not query:
        continue

    results = db.similarity_search(query, k=2)
    context = "\n".join([d.page_content for d in results])
    prompt = f"Answer using context:\n{context}\n\nQuestion: {query}"

    response = llm.invoke(prompt)
    print(f"\nAnswer: {response}\n")