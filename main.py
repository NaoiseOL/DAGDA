from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

embedder = OllamaEmbeddings(model="mxbai-embed-large")

db = Chroma(collection_name="docs", embedding_function=embedder, persist_directory="./chroma_db")

def document_load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(path)
    elif ext == ".txt" or ext == ".md":
        loader = TextLoader(path, encoding="utf-8")
    elif ext == ".docx":
        loader = Docx2txtLoader(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()

def add_doc(path, chunk_size=1000, chunk_overlap=200):
    raw_doc = document_load(path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(raw_doc)
    db.add_documents(chunks)
    print(f"Added {len(chunks)} chunks from {path} to the database.")

llm = OllamaLLM(model="llama3")

print("Dagda - RAG query tool\n")
print("Commands: 'add <filepath> to ingest a document, 'exit' to quit.\n")

while True:
    query = input("Question: ").strip()

    if query.lower() in ("exit", "quit"):
        print("Goodbye.")
        break

    if not query:
        continue
    
    if query.lower().startswith("add "):
        filepath = query[4:].strip()
        try:
            add_doc(filepath)
        except Exception as e:
            print(f"Error adding document: {e}")
        continue

    results = db.similarity_search(query, k=2)
    context = "\n".join([d.page_content for d in results])
    prompt = f"Answer using context:\n{context}\n\nQuestion: {query}"

    response = llm.invoke(prompt)
    print(f"\nAnswer: {response}\n")