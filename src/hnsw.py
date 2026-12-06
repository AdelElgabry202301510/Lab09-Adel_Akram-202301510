"""Educational simplified HNSW: exhaustive neighbor selection on insertion."""
import heapq
import math
import numpy as np
from .exact_search import cosine_similarity

class HNSWIndex:
    def __init__(self, vectors, M=8, seed=42):
        self.vectors = np.asarray(vectors, dtype=np.float64)
        if self.vectors.ndim != 2 or len(self.vectors) == 0:
            raise ValueError("HNSW requires a non-empty 2D vector matrix")
        if M < 2:
            raise ValueError("M must be at least 2")
        self.M = int(M)
        self.rng = np.random.default_rng(seed)
        self.levels = []
        self.graph = []  # graph[node][layer] -> neighbor IDs
        self.entry_point = 0
        self.max_level = 0
        self._build()

    def _random_level(self):
        # Geometric level distribution; seed makes the graph reproducible.
        u = max(float(self.rng.random()), 1e-12)
        return int(-math.log(u) / math.log(self.M))

    def _build(self):
        for node in range(len(self.vectors)):
            level = self._random_level()
            self.levels.append(level)
            self.graph.append([[] for _ in range(level + 1)])
            for layer in range(level + 1):
                existing = [i for i in range(node) if self.levels[i] >= layer]
                if not existing:
                    continue
                sims = cosine_similarity(self.vectors[node], self.vectors[existing])
                nearest_order = np.argsort(-sims, kind="stable")[:self.M]
                neighbors = [existing[int(j)] for j in nearest_order]
                self.graph[node][layer] = neighbors
                for other in neighbors:
                    self.graph[other][layer].append(node)
            if level > self.max_level:
                self.max_level = level
                self.entry_point = node
        # Each newly inserted node chooses at most M outgoing neighbors per layer.
        # Existing nodes retain incoming links; neighbor pruning is intentionally omitted.

    def search(self, query, k=5, ef=50, return_trace=False):
        if k <= 0 or ef <= 0:
            raise ValueError("k and ef must be positive")
        ef = max(ef, k)
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError("query dimension does not match index")
        trace = {"entry_point": self.entry_point, "max_level": self.max_level,
                 "layer_transitions": [], "layer0_candidates": []}
        current = self.entry_point
        current_score = float(cosine_similarity(q, self.vectors[[current]])[0])
        # Greedy descent through upper layers.
        for layer in range(self.max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                for neighbor in self.graph[current][layer]:
                    score = float(cosine_similarity(q, self.vectors[[neighbor]])[0])
                    if score > current_score:
                        current, current_score, changed = neighbor, score, True
            trace["layer_transitions"].append({"layer": layer, "node": current, "score": current_score})
        # Layer 0 best-first exploration with visited set and bounded candidate/result heaps.
        visited = {current}
        candidates = [(-current_score, current)]
        best = [(current_score, current)]  # min heap of retained best ef items
        while candidates:
            neg_score, node = heapq.heappop(candidates)
            score = -neg_score
            if len(best) >= ef and score < best[0][0]:
                break
            for neighbor in self.graph[node][0]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                nscore = float(cosine_similarity(q, self.vectors[[neighbor]])[0])
                if len(best) < ef or nscore > best[0][0]:
                    heapq.heappush(candidates, (-nscore, neighbor))
                    heapq.heappush(best, (nscore, neighbor))
                    if len(best) > ef:
                        heapq.heappop(best)
        ranked = sorted(best, key=lambda item: (-item[0], item[1]))
        trace["layer0_candidates"] = [node for _, node in ranked]
        result = [(int(node), float(score)) for score, node in ranked[:k]]
        return (result, trace) if return_trace else result
