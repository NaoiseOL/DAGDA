# DAGDA WIP

**DAGDA** is a locally running, document-aware AI assistant powered by open-source language models. It combines conversational memory with Retrieval-Augmented Generation (RAG), allowing users to ask questions about their own documents while maintaining context across conversations.

The project uses Ollama to run language models locally, LangChain to manage document processing and conversations, and ChromaDB to store and retrieve relevant document information.

## Features

- **Local AI:** Runs language models locally through Ollama.
- **Document ingestion:** Load and process PDF, DOCX, TXT and Markdown files.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant document excerpts to provide contextually informed answers.
- **Conversation memory:** Maintains a history of recent questions and answers to support follow-up conversations.
- **Vector database:** Uses ChromaDB to store document embeddings and perform similarity searches.
- **Streaming responses:** Generates answers incrementally for a more interactive experience.
- **Privacy-focused:** Documents and conversations are processed locally rather than relying on external AI APIs.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Language models | Ollama (Phi 2.7B) |
| Embeddings | mxbai-embed-large |
| AI framework | LangChain |
| Vector database | ChromaDB |
| Document processing | PyPDF, Docx2txt and TextLoader |

## Requirements

Before installing DAGDA, ensure you have:

- Python installed.
- [Ollama](https://ollama.com/) installed and running.
- Sufficient local resources to run the selected language models.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/NaoiseOL/DAGDA.git
   cd DAGDA
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows:

   ```bash
   venv\Scripts\activate
   ```

   macOS / Linux:

   ```bash
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the required Ollama models:

   ```bash
   ollama pull phi:2.7b
   ollama pull mxbai-embed-large
   ```

## Usage

Start DAGDA:

```bash
python main.py
```

Once running, you can interact with the assistant through the command-line interface.

### Available Commands

| Command | Description |
|---|---|
| `add <filepath>` | Add a document to the knowledge base |
| `reset` | Clear the current conversation history |
| `exit` | Exit the application |
| `quit` | Exit the application |

### Adding Documents

To add a document, enter:

```text
add ./data/example.pdf
```

Supported document formats:

- PDF (`.pdf`)
- Microsoft Word (`.docx`)
- Plain text (`.txt`)
- Markdown (`.md`)

Documents are automatically split into smaller chunks, converted into embeddings and stored in the ChromaDB vector database.

### Asking Questions

Once documents have been added, simply enter a question:

```text
Question: What are the main findings in the document?
```

DAGDA searches the knowledge base for relevant information and uses the retrieved context to generate an answer.

Follow-up questions can reference previous interactions, allowing conversations to maintain context.

## Project Structure

```text
DAGDA/
│
├── main.py           # Main application and RAG pipeline
├── requirements.txt  # Python dependencies
├── data/             # Document storage
├── chroma_db/        # Persistent vector database
└── .gitignore
```

## Configuration

Several parameters can be adjusted directly in `main.py`:

- `MAX_HISTORY_TURNS`: Number of previous conversation turns retained (default: 5).
- `RELEVANCE_DISTANCE_THRESHOLD`: Similarity distance threshold for document retrieval.
- `chunk_size`: Document chunk size (default: 1000 characters).
- `chunk_overlap`: Overlap between document chunks (default: 200 characters).
- `k`: Number of document chunks retrieved per query (default: 2).

The language model and embedding model can also be changed to other models supported by Ollama.

## Future Development

Potential areas for further development include:

- A graphical user interface.
- Improved document management and indexing.
- Expanded conversation memory.
- Support for additional document formats.
- More advanced retrieval and ranking strategies.
- Customisable language models and embedding configurations.

## License

No license has currently been specified. Please contact the repository owner regarding permissions for use and distribution.

---

**DAGDA** – A local AI assistant designed to make personal knowledge accessible through natural conversation.
