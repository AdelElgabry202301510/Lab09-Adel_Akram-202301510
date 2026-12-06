"""Reproducible exact-vs-HNSW benchmark on synthetic normalized vectors."""
import argparse
import json
import time
import numpy as np
from src.embeddings import normalize_rows
from src.exact_search import exact_search
from src.hnsw import HNSWIndex


def run_benchmark(n=1200, dimensions=64, query_count=10, seed=2026, M=16, k=10):
    rng = np.random.default_rng(seed)
    vectors = normalize_rows(rng.normal(size=(n, dimensions)))
    queries = normalize_rows(rng.normal(size=(query_count, dimensions)))
    index = HNSWIndex(vectors, M=M, seed=seed)
    settings = [("exact", None), ("hnsw", 10), ("hnsw", 50)]
    rows = []
    for method, ef in settings:
        recalls, times = [], []
        for query in queries:
            start = time.perf_counter()
            if method == "exact":
                result = exact_search(query, vectors, k)
            else:
                result = index.search(query, k=k, ef=ef)
            times.append(time.perf_counter() - start)
            if method == "exact":
                recalls.append(1.0)
            else:
                exact_ids = {i for i, _ in exact_search(query, vectors, k)}
                found_ids = {i for i, _ in result}
                recalls.append(len(exact_ids & found_ids) / k)
        rows.append({"method": method, "ef": ef, "M": M, "k": k,
                     "mean_recall_at_10": float(np.mean(recalls)),
                     "mean_query_time_seconds": float(np.mean(times))})
    _, trace = index.search(queries[0], k=k, ef=50, return_trace=True)
    return {"seed": seed, "vector_count": n, "dimensions": dimensions,
            "query_count": query_count, "results": rows,
            "hnsw_trace_for_query_0": trace}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()
    if args.n < 1000 or args.dimensions < 32 or args.queries < 10:
        parser.error("Requirements: at least 1000 vectors, 32 dimensions and 10 queries")
    results = run_benchmark(args.n, args.dimensions, args.queries, args.seed, args.M)
    print(json.dumps(results, indent=2))
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"\nSaved: {args.output}")

if __name__ == "__main__":
    main()
