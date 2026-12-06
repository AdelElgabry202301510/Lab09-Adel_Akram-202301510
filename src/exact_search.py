import numpy as np


def cosine_similarity(query, vectors):
    query = np.asarray(query, dtype=np.float64).reshape(-1)
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != query.shape[0]:
        raise ValueError("query and vectors dimensions do not match")
    qnorm = np.linalg.norm(query)
    norms = np.linalg.norm(vectors, axis=1)
    denom = norms * qnorm
    return np.divide(vectors @ query, denom, out=np.zeros(len(vectors)), where=denom != 0)


def exact_search(query, vectors, k=5):
    if k <= 0:
        raise ValueError("k must be positive")
    scores = cosine_similarity(query, vectors)
    # Stable sort makes tie handling reproducible; each vector index occurs once.
    order = np.argsort(-scores, kind="stable")[:min(k, len(scores))]
    return [(int(i), float(scores[i])) for i in order]
