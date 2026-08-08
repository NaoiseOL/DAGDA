from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

embedder = OllamaEmbeddings(model="mxbai-embed-large")

db = Chroma(collection_name="docs", embedding_function=embedder, persist_directory="./chroma_db")

#No of previous chats remembered
MAX_HISTORY_TURNS = 5

#Relevance score threshold
RELEVANCE_DISTANCE_THRESHOLD = 1.0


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


def get_relevant_context(query, k=2):
    results = db.similarity_search_with_score(query, k=k)
    relevant = [doc for doc, score in results if score <= RELEVANCE_DISTANCE_THRESHOLD]

    if not relevant:
        return ""  # nothing in the DB is actually relevant to this question
    return "\n".join(d.page_content for d in relevant)


def build_messages(history, context, question):
    messages = [
        SystemMessage(content=(
            "You are a helpful assistant named Dagda. You have access to conversation history "
            "(previous turns) and, optionally, excerpts from the user's documents. "
            "Use the conversation history to answer follow-up questions about what "
            "was said earlier. Use document excerpts only when they are relevant to "
            "the current question."
        ))
    ]

    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append(HumanMessage(content=turn["question"]))
        messages.append(AIMessage(content=turn["answer"]))

    if context:
        user_content = f"Relevant document excerpts:\n{context}\n\nQuestion: {question}"
    else:
        user_content = question

    messages.append(HumanMessage(content=user_content))
    return messages



llm = ChatOllama(
    model="phi:2.7b",
    num_ctx=2048,
    keep_alive="30m",
    temperature=0.2,          
    top_k=20,                 
    top_p=0.7,                
    num_predict=256, 
)

print("Dagda - RAG query tool\n")
print("Commands: 'add <filepath>' to ingest a document, 'reset' to clear history, 'exit' to quit.\n")

history = []

while True:
    query = input("Question: ").strip()

    if query.lower() in ("exit", "quit"):
        print("Goodbye.")
        break

    if not query:
        continue

    if query.lower() == "reset":
        history = []
        print("Conversation history cleared.\n")
        continue

    if query.lower().startswith("add "):
        filepath = query[4:].strip()
        try:
            add_doc(filepath)
        except Exception as e:
            print(f"Error adding document: {e}")
        continue

    context = get_relevant_context(query, k=2)
    messages = build_messages(history, context, query)

    print("\nAnswer: ", end="", flush=True)
    answer_chunks = []
    for chunk in llm.stream(messages):
        print(chunk.content, end="", flush=True)
        answer_chunks.append(chunk.content)
    print("\n")

    answer = "".join(answer_chunks)
    history.append({"question": query, "answer": answer})