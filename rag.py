import numpy as np
import requests
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed",json={"model": EMBED_MODEL, "input" : texts})
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat",json = 
                      {
        "model" : CHAT_MODEL,"Stream": False,
        "messages": [{"role":"user","Content": prompt}],
    })
    return r.json()["message"]["content"]

chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]


chunk_vectors = embed(chunks)
print(f"Indexed {len(chunks)} chunks\n")

def retrieve(question,k=4):
    q = embed([question])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors,axis=1)*(np.linalg.norm(q)))
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]

while True:
    question = input("Ask:")
    context = "\n\n".join(retrieve(question))
    prompt = f""" answer the question only using the context below.
    If the answer isn't in the context, say 'i dont know',
    Context : {context},
    question : {question}"""
    print("\n"+ask_llm(prompt)+"\n")