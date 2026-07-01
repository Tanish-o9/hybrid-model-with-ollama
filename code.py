
"""
Hybrid LLM System (Ollama + Groq + RAG + Memory + Smart Router)

Author: You
Goal: Build an advanced AI system with routing + memory + retrieval
"""

# ==============================
# 📦 IMPORTS
# ==============================
import subprocess
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from groq import Groq


# ==============================
# 🔐 CONFIG
# ==============================
GROQ_API_KEY = "YOUR_API_KEY"


# ==============================
# 🧠 MEMORY MODULE
# ==============================
class Memory:
    def __init__(self, max_history=5):
        self.history = []
        self.max_history = max_history

    def add(self, query, response):
        self.history.append({"user": query, "bot": response})

        # Keep only recent conversations
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_context(self):
        context = ""
        for chat in self.history:
            context += f"User: {chat['user']}\nBot: {chat['bot']}\n"
        return context


# ==============================
# ⚡ GROQ LLM (CLOUD)
# ==============================
class GroqLLM:
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)

    def generate(self, prompt):
        response = self.client.chat.completions.create(
            model="llama3-70b-8192",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content


# ==============================
# 🖥️ OLLAMA LLM (LOCAL)
# ==============================
class OllamaLLM:
    def __init__(self, model="llama3"):
        self.model = model

    def generate(self, prompt):
        result = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt,
            text=True,
            capture_output=True
        )
        return result.stdout


# ==============================
# 📚 RAG MODULE (FAISS + EMBEDDINGS)
# ==============================
class RAG:
    def __init__(self, documents):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        self.documents = documents
        self.embeddings = self.model.encode(documents)

        self.index = faiss.IndexFlatL2(len(self.embeddings[0]))
        self.index.add(np.array(self.embeddings))

    def retrieve(self, query, k=2):
        query_embedding = self.model.encode([query])
        D, I = self.index.search(np.array(query_embedding), k)

        return [self.documents[i] for i in I[0]]


# ==============================
# 🧠 SMART ROUTER
# ==============================
class Router:
    def __init__(self, embed_model):
        self.embed_model = embed_model

    def route(self, query):
        query_lower = query.lower()

        # Rule-based routing
        if "code" in query_lower or "explain" in query_lower:
            return "groq"

        if "define" in query_lower or "simple" in query_lower:
            return "ollama"

        # Semantic routing (advanced)
        embedding = self.embed_model.encode([query])
        score = np.linalg.norm(embedding)

        if score > 10:
            return "groq"

        return "rag"


# ==============================
# 🤖 HYBRID SYSTEM
# ==============================
class HybridLLM:
    def __init__(self):
        # Initialize modules
        self.memory = Memory()

        self.groq = GroqLLM(GROQ_API_KEY)
        self.ollama = OllamaLLM()

        # Sample knowledge base
        docs = [
            "AI is transforming industries worldwide",
            "Machine learning is a subset of artificial intelligence",
            "Deep learning uses neural networks with many layers",
            "Python is widely used for AI and data science",
        ]

        self.rag = RAG(docs)
        self.router = Router(self.rag.model)

    def generate(self, query):
        # Step 1: Add memory context
        context = self.memory.get_context()
        full_prompt = context + "\nUser: " + query

        # Step 2: Decide route
        route = self.router.route(query)
        print(f"[ROUTER] Using: {route}")

        # Step 3: Generate response
        if route == "groq":
            response = self.groq.generate(full_prompt)

        elif route == "ollama":
            response = self.ollama.generate(full_prompt)

        else:  # RAG
            docs = self.rag.retrieve(query)
            rag_prompt = f"""
            Use the context to answer:

            Context: {docs}

            Question: {query}
            """
            response = self.groq.generate(rag_prompt)

        # Step 4: Save memory
        self.memory.add(query, response)

        return response


# ==============================
# 🚀 RUN SYSTEM
# ==============================
if __name__ == "__main__":
    system = HybridLLM()

    print("🔥 Hybrid LLM Started (type 'exit' to quit)\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        response = system.generate(query)
        print("\nAI:", response, "\n")