# ⚡ RAG Assistant — Ollama (Offline) + Groq (Online)

A Retrieval-Augmented Generation (RAG) system that works **offline** with Ollama
and **online** with Groq — no external vector DB needed.

---

## 🗂 Project Structure

```
rag_project/
├── app.py               ← Flask backend (RAG engine)
├── requirements.txt
├── static/
│   └── index.html       ← Chat UI (drag-drop upload, mode toggle)
├── uploads/             ← Auto-created
└── vector_store.json    ← Auto-created (persisted embeddings)
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up Ollama (for offline mode)
```bash
# Install Ollama: https://ollama.com/download
ollama pull llama3              # LLM
ollama pull nomic-embed-text    # Embeddings (required for both modes)
```

> ⚠️ Embeddings always use Ollama even in Groq mode — Groq has no embedding API.

### 3. Get a Groq API key (optional, for online mode)
- Sign up free at https://console.groq.com
- Copy your API key

### 4. Run the server
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 🔄 How It Works

```
User uploads document
        │
        ▼
  Split into chunks (500 words, 50 overlap)
        │
        ▼
  Embed with Ollama (nomic-embed-text)  ──► Saved to vector_store.json
        │
User asks question
        │
        ▼
  Embed question with Ollama
        │
        ▼
  Cosine similarity search → top-4 chunks
        │
        ▼
  ┌─────────────────────────────┐
  │ OFFLINE: Ollama (llama3)    │
  │ ONLINE:  Groq API           │
  └─────────────────────────────┘
        │
        ▼
  Answer + sources shown in UI
```

---

## ⚙️ Configuration (all in the UI)

| Setting | Default | Notes |
|---|---|---|
| Ollama URL | `http://localhost:11434` | Change if Ollama runs remotely |
| LLM Model | `llama3` | Any model you have pulled |
| Embed Model | `nomic-embed-text` | Or `mxbai-embed-large` |
| Groq Model | `llama3-70b-8192` | Or `mixtral-8x7b-32768`, `gemma2-9b-it` |

---

## 📄 Supported File Types

- `.txt` — plain text
- `.md` — Markdown
- `.pdf` — PDF (requires PyPDF2)

---

## 🛠 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/status` | Check Ollama + chunk count |
| POST | `/api/upload` | Upload & index a document |
| POST | `/api/query` | RAG query (returns answer + sources) |
| POST | `/api/clear` | Wipe vector store |
