import re
from collections import Counter
import numpy as np
from .embeddings import TfidfEmbedder
from .exact_search import exact_search
from .hnsw import HNSWIndex

STOP = set("a an the is are was were be been being to of in on for and or with by from as at it this that these those what how why when where which do does did can could should would into about".split())

class KnowledgeLens:
    def __init__(self, chunks, M=8, seed=42, min_similarity=0.05):
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self.embedder = TfidfEmbedder()
        self.vectors = self.embedder.fit_transform([c.heading + " " + c.text for c in chunks])
        self.hnsw = HNSWIndex(self.vectors, M=M, seed=seed)
        self.min_similarity = float(min_similarity)

    def retrieve(self, question, k=5, method="exact", ef=50):
        query = self.embedder.transform(question)
        if not np.any(query):
            return query, []
        if method == "exact":
            hits = exact_search(query, self.vectors, k)
        elif method == "hnsw":
            hits = self.hnsw.search(query, k=k, ef=max(ef, k))
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        results = []
        for index, score in hits:
            chunk = self.chunks[index]
            results.append({"chunk_id": chunk.chunk_id, "source_path": chunk.source_path,
                            "heading": chunk.heading, "text": chunk.text, "score": score,
                            "index": index})
        return query, results

    @staticmethod
    def build_prompt(question, results):
        blocks = []
        for number, item in enumerate(results, 1):
            blocks.append(f"[{number}] chunk_id={item['chunk_id']}\nsource={item['source_path']}\n{item['text']}")
        context = "\n\n".join(blocks) if blocks else "[No retrieved evidence]"
        return ("Answer the question using ONLY the evidence below. Do not use outside knowledge. "
                "If the evidence does not support an answer, say that the evidence is insufficient. "
                "Cite every factual statement with the exact chunk ID in square brackets.\n\n"
                f"QUESTION: {question}\n\nEVIDENCE:\n{context}\n\nANSWER:")

    @staticmethod
    def _sentences(text):
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    def generate_answer(self, question, results):
        if not results or max(x["score"] for x in results) < self.min_similarity:
            return "Insufficient evidence in the retrieved course guides.", []
        q_terms = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", question)} - STOP
        candidates = []
        for item in results:
            for sentence in self._sentences(item["text"]):
                terms = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", sentence)} - STOP
                overlap = len(q_terms & terms)
                if overlap:
                    # Similarity is a retrieval signal; lexical overlap chooses evidence sentences.
                    score = overlap / max(1, len(q_terms)) + 0.15 * item["score"]
                    candidates.append((score, sentence, item))
        if not candidates:
            return "Insufficient evidence: retrieved passages do not contain a sentence that addresses the question.", []
        candidates.sort(key=lambda x: (-x[0], x[2]["chunk_id"]))
        chosen, seen = [], set()
        for _, sentence, item in candidates:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((sentence, item))
            if len(chosen) == 3:
                break
        answer = " ".join(f"{sentence} [{item['chunk_id']}]" for sentence, item in chosen)
        citations = list(dict.fromkeys(item["chunk_id"] for _, item in chosen))
        return answer, citations

    def ask(self, question, k=5, method="exact", ef=50, diagnostic=False):
        query, results = self.retrieve(question, k=k, method=method, ef=ef)
        prompt = self.build_prompt(question, results)
        if not np.any(query):
            answer, citations = "Insufficient evidence: the question has no usable TF-IDF embedding.", []
        else:
            answer, citations = self.generate_answer(question, results)
        output = {"method": method, "question": question, "results": results,
                  "prompt": prompt if diagnostic else None, "answer": answer,
                  "citations": citations, "diagnostic": diagnostic}
        return output
