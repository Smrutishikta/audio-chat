# utils.py
import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class KnowledgeBase:
    def __init__(self, json_path="knowledge_base.json"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        with open(json_path, "r") as f:
            self.data = json.load(f)
        self.text_chunks = self._extract_text()
        self.embeddings = self.model.encode(self.text_chunks).astype("float32")
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def _extract_text(self):
        chunks = []
        def recurse(data, prefix=""):
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, list):
                        items = ", ".join(map(str, v))
                        chunks.append(f"{prefix}{k}: {items}")
                    else:
                        recurse(v, f"{prefix}{k}: ")
            elif isinstance(data, list):
                for item in data:
                    recurse(item, prefix)
            else:
                chunks.append(f"{prefix}{data}")
        recurse(self.data)
        return chunks
