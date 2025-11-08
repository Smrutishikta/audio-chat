import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1️⃣ Load JSON CV
with open("knowledge_base.json", "r") as f:
    data = json.load(f)

# 2️⃣ Convert JSON to text chunks
def extract_chunks(data, prefix=""):
    chunks = []
    def recurse(d, p=""):
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, list):
                    chunks.append(f"{p}{k}: {', '.join(map(str, v))}")
                else:
                    recurse(v, f"{p}{k}: ")
        elif isinstance(d, list):
            for item in d:
                recurse(item, p)
        else:
            chunks.append(f"{p}{d}")
    recurse(data, prefix)
    return chunks

text_chunks = extract_chunks(data)

# 3️⃣ Compute embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(text_chunks).astype("float32")

# 4️⃣ Build FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# 5️⃣ Save data as pickle
pickle_data = {
    "text_chunks": text_chunks,
    "embeddings": embeddings,
    "index": index
}

with open("knowledge_base_data.pkl", "wb") as f:
    pickle.dump(pickle_data, f)

print("✅ knowledge_base_data.pkl created successfully!")
