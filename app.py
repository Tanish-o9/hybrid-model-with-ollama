import os
import json
import hashlib
from pathlib import Path
from typing import Optional

import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Vector store (no external DB needed) ─────────────────────────────────────
import numpy as np

# ── Document loaders ──────────────────────────────────────────────────────────
try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static")
CORS(app)

UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)

VECTOR_STORE_FILE = Path("vector_store.json")

# ══════════════════════════════════════════════════════════════════════════════
#  Simple in-memory vector store (cosine similarity, no external DB)
# ══════════════════════════════════════════════════════════════════════════════

class SimpleVectorStore:
    def __init__(self):
        self.chunks: list[str] = []
        self.embeddings: list[list[float]] = []
        self.metadata: list[dict] = []
        self.load()

    def save(self):
        data = {"chunks": self.chunks, "embeddings": self.embeddings, "metadata": self.metadata}
        VECTOR_STORE_FILE.write_text(json.dumps(data))

    def load(self):
        if VECTOR_STORE_FILE.exists():
            data = json.loads(VECTOR_STORE_FILE.read_text())
            self.chunks = data.get("chunks", [])
            self.embeddings = data.get("embeddings", [])
            self.metadata = data.get("metadata", [])

    def add(self, chunk: str, embedding: list[float], meta: dict):
        self.chunks.append(chunk)
        self.embeddings.append(embedding)
        self.metadata.append(meta)
        self.save()

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        if not self.embeddings:
            return []
        q = np.array(query_embedding)
        scores = []
        for i, emb in enumerate(self.embeddings):
            e = np.array(emb)
            score = float(np.dot(q, e) / (np.linalg.norm(q) * np.linalg.norm(e) + 1e-10))
            scores.append((score, i))
        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:top_k]:
            results.append({"chunk": self.chunks[idx], "score": score, "meta": self.metadata[idx]})
        return results

    def clear(self):
        self.chunks, self.embeddings, self.metadata = [], [], []
        self.save()

    def count(self):
        return len(self.chunks)


vector_store = SimpleVectorStore()


# ══════════════════════════════════════════════════════════════════════════════
#  Embedding: Ollama (offline) — uses nomic-embed-text or mxbai-embed-large
# ══════════════════════════════════════════════════════════════════════════════

def embed_text(text: str, ollama_url: str = "http://localhost:11434",
               embed_model: str = "nomic-embed-text") -> Optional[list[float]]:
    """Get embeddings from Ollama (always local — Groq has no embedding API)."""
    try:
        resp = requests.post(
            f"{ollama_url}/api/embeddings",
            json={"model": embed_model, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]
    except Exception as e:
        print(f"[Embed error] {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  Text splitting
# ══════════════════════════════════════════════════════════════════════════════

def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return [c for c in chunks if c.strip()]


# ══════════════════════════════════════════════════════════════════════════════
#  LLM: Groq (online) or Ollama (offline)
# ══════════════════════════════════════════════════════════════════════════════

def call_groq(prompt: str, api_key: str, model: str = "llama3-70b-8192") -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    resp = requests.post("https://api.groq.com/openai/v1/chat/completions",
                         headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def call_ollama(prompt: str, ollama_url: str, model: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    resp = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]


def answer_with_rag(question: str, context_chunks: list[str], mode: str,
                    groq_api_key: str = "", groq_model: str = "llama3-70b-8192",
                    ollama_url: str = "http://localhost:11434",
                    ollama_model: str = "llama3") -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a helpful assistant. Use the following context to answer the question.
If the answer is not in the context, say "I don't have enough information in the documents to answer this."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
    if mode == "groq":
        return call_groq(prompt, groq_api_key, groq_model)
    else:
        return call_ollama(prompt, ollama_url, ollama_model)


# ══════════════════════════════════════════════════════════════════════════════
#  Flask routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/status", methods=["GET"])
def status():
    ollama_url = request.args.get("ollama_url", "http://localhost:11434")
    ollama_ok = False
    ollama_models = []
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=3)
        if r.status_code == 200:
            ollama_ok = True
            ollama_models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return jsonify({"ollama_online": ollama_ok, "ollama_models": ollama_models,
                    "chunks_indexed": vector_store.count()})


@app.route("/api/upload", methods=["POST"])
def upload():
    """Upload + chunk + embed a document."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    ollama_url  = request.form.get("ollama_url", "http://localhost:11434")
    embed_model = request.form.get("embed_model", "nomic-embed-text")

    # Read text
    filename = file.filename
    ext = Path(filename).suffix.lower()
    raw = file.read()

    if ext == ".pdf":
        if not PDF_SUPPORT:
            return jsonify({"error": "PyPDF2 not installed. Run: pip install PyPDF2"}), 400
        import io
        reader = PyPDF2.PdfReader(io.BytesIO(raw))
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
    elif ext in (".txt", ".md"):
        text = raw.decode("utf-8", errors="ignore")
    else:
        return jsonify({"error": "Unsupported file type. Use .txt, .md, or .pdf"}), 400

    if not text.strip():
        return jsonify({"error": "Could not extract text from file"}), 400

    chunks = split_text(text)
    embedded, failed = 0, 0
    for i, chunk in enumerate(chunks):
        emb = embed_text(chunk, ollama_url, embed_model)
        if emb:
            vector_store.add(chunk, emb, {"source": filename, "chunk_idx": i})
            embedded += 1
        else:
            failed += 1

    return jsonify({"message": f"Indexed {embedded} chunks from '{filename}'",
                    "total_chunks": vector_store.count(), "failed": failed})


@app.route("/api/query", methods=["POST"])
def query():
    """RAG query endpoint."""
    data = request.json or {}
    question    = data.get("question", "").strip()
    mode        = data.get("mode", "ollama")          # "groq" or "ollama"
    groq_key    = data.get("groq_api_key", "")
    groq_model  = data.get("groq_model", "llama3-70b-8192")
    ollama_url  = data.get("ollama_url", "http://localhost:11434")
    ollama_model= data.get("ollama_model", "llama3")
    embed_model = data.get("embed_model", "nomic-embed-text")
    top_k       = int(data.get("top_k", 4))

    if not question:
        return jsonify({"error": "No question provided"}), 400
    if vector_store.count() == 0:
        return jsonify({"error": "No documents indexed yet. Upload files first."}), 400
    if mode == "groq" and not groq_key:
        return jsonify({"error": "Groq API key required for online mode"}), 400

    # Embed the query
    q_emb = embed_text(question, ollama_url, embed_model)
    if q_emb is None:
        return jsonify({"error": "Could not embed query. Is Ollama running?"}), 500

    # Retrieve
    results = vector_store.search(q_emb, top_k=top_k)
    context_chunks = [r["chunk"] for r in results]
    sources = list({r["meta"]["source"] for r in results})

    # Generate
    try:
        answer = answer_with_rag(question, context_chunks, mode,
                                 groq_key, groq_model, ollama_url, ollama_model)
    except Exception as e:
        return jsonify({"error": f"LLM error: {e}"}), 500

    return jsonify({"answer": answer, "sources": sources,
                    "retrieved_chunks": len(results), "mode": mode})


@app.route("/api/clear", methods=["POST"])
def clear():
    vector_store.clear()
    return jsonify({"message": "Vector store cleared."})


if __name__ == "__main__":
    print("🚀  RAG Server starting on http://localhost:5000")
    app.run(debug=True, port=5000)
