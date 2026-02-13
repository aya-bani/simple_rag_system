import gradio as gr
import numpy as np
import faiss
import os
import requests
from sentence_transformers import SentenceTransformer

# Load embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load knowledge base
with open("knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Chunking function
def chunk_text(text, chunk_size=300):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

chunks = chunk_text(text)

# Create embeddings
embeddings = embed_model.encode(chunks)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Function to handle questions
def answer_question(query):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k=2)
    retrieved_chunks = [chunks[i] for i in indices[0]]
    context = "\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

    # GitHub Models API
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "openai/gpt-4o",
        "messages": [
            {"role": "system", "content": "You answer using provided context only."},
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(
        "https://models.github.ai/inference/chat/completions",
        headers=headers,
        json=data
    )
    result = response.json()
    return result["choices"][0]["message"]["content"]

# Gradio interface
iface = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(lines=2, placeholder="Ask your question here..."),
    outputs="text",
    title="RAG Chatbot",
    description="Ask questions based on your knowledge base"
)

iface.launch()
