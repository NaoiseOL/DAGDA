from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ddgs import DDGS
import os
import re

embedder = OllamaEmbeddings(model="mxbai-embed-large")

db = Chroma(collection_name="docs", embedding_function=embedder, persist_directory="./chroma_db")

#No of previous chats remembered
MAX_HISTORY_TURNS = 5

#Relevance score threshold (distance: lower = more relevant)
RELEVANCE_DISTANCE_THRESHOLD = 0.6

#Web search settings
MAX_WEB_RESULTS = 3
MAX_SNIPPET_CHARS = 500   # keeps you inside num_ctx=3072

#Print similarity scores for each query (useful while tuning the threshold)
DEBUG_SCORES = True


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

    if DEBUG_SCORES:
        print(f"(doc scores: {[round(score, 2) for _, score in results]})")

    relevant = [doc for doc, score in results if score <= RELEVANCE_DISTANCE_THRESHOLD]

    if not relevant:
        return ""  # nothing in the DB is actually relevant to this question
    return "\n".join(d.page_content for d in relevant)


def web_search(query, max_results=MAX_WEB_RESULTS):
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as e:
        print(f"(web search failed: {e})")
        return ""

    if not results:
        return ""

    return "\n\n".join(
        f"[{i}] {r['title']} ({r['href']})\n{r['body'][:MAX_SNIPPET_CHARS]}"
        for i, r in enumerate(results, 1)
    )


def build_messages(history, context, web_context, question):
    messages = [
        SystemMessage(content=(
            "You are a helpful assistant named Dagda. You have access to conversation history, "
            "excerpts from the user's documents, and live web search results. "
            "When web search results are provided in the message, they are real and current: "
            "use them to answer, and never say you cannot access the internet. "
            "Use document excerpts or web results only when relevant to the question. "
            "When you use web results, mention the source URL."
        ))
    ]

    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append(HumanMessage(content=turn["question"]))
        messages.append(AIMessage(content=turn["answer"]))

    parts = []
    if context:
        parts.append(f"Relevant document excerpts:\n{context}")
    if web_context:
        parts.append(f"Web search results:\n{web_context}")
    parts.append(f"Question: {question}")

    messages.append(HumanMessage(content="\n\n".join(parts)))
    return messages



llm = ChatOllama(
    model="qwen3:4b-instruct",   # instruct build: no thinking output
    num_ctx=3072,        # middle ground; 2048 if it's still sluggish
    keep_alive="30m",
    temperature=0.7,
    top_k=20,
    top_p=0.8,
    num_predict=512,     # shorter cap = faster worst-case replies
)

print("Dagda - RAG query tool\n")
print("Commands:")
print("  add <filepath>   ingest a document")
print("  web <question>   force a web search for this question")
print("  web on / web off toggle automatic web fallback")
print("  reset            clear conversation history")
print("  exit             quit\n")

history = []
use_web = True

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

    if query.lower() in ("web on", "web off"):
        use_web = query.lower() == "web on"
        print(f"Web search {'enabled' if use_web else 'disabled'}.\n")
        continue

    if query.lower().startswith("add "):
        filepath = query[4:].strip()
        try:
            add_doc(filepath)
        except Exception as e:
            print(f"Error adding document: {e}")
        continue

    force_web = False
    if query.lower().startswith("web "):
        query = query[4:].strip()
        force_web = True
        if not query:
            continue

    context = "" if force_web else get_relevant_context(query, k=2)

    web_context = ""
    if (use_web and not context) or force_web:   # go online if docs don't cover it, or if forced
        print("(searching the web...)")
        web_context = web_search(query)
        print(f"(web results: {len(web_context)} chars)")

    messages = build_messages(history, context, web_context, query)

    print("\nAnswer: ", end="", flush=True)
    answer_chunks = []
    for chunk in llm.stream(messages):
        print(chunk.content, end="", flush=True)
        answer_chunks.append(chunk.content)
    print("\n")

    answer = "".join(answer_chunks)
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()  # keep history clean
    history.append({"question": query, "answer": answer})