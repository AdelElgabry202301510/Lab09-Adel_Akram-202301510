import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class TfidfEmbedder:
    """One shared TF-IDF vocabulary for both document and query vectors."""
    def __init__(self, max_features=None):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          max_features=max_features, norm="l2")
        self.fitted = False

    def fit_transform(self, texts):
        matrix = self.vectorizer.fit_transform(texts).astype(np.float64)
        self.fitted = True
        return matrix.toarray()

    def transform(self, text):
        if not self.fitted:
            raise RuntimeError("Fit the embedder on document passages first")
        return self.vectorizer.transform([text]).toarray()[0]


def normalize_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2D array")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
