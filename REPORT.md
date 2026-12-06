# KnowledgeLens — Lab 09 Report

> **Reproducibility note:** This report is a fill-in report, not a claim that experiments have already been run. Run the commands below on the acquired Lab 02–08 corpus and replace every `TO_FILL` field with the generated output. Do not submit this report with placeholders remaining.

## 1. Design

### Document collection and chunking

The corpus is the Markdown guide `README.md` from each of Labs 02–08. The loader reads UTF-8 Markdown files recursively. Chunking is word-based, configurable, and retains the latest Markdown section heading as metadata. Each non-empty chunk has a deterministic ID, relative source path, heading and text. The main application defaults to 150 words with 30 words of overlap.

### Embeddings and exact search

The application uses one fitted scikit-learn TF-IDF vectorizer for both document passages and questions. This guarantees that query and document vectors share one vocabulary and feature space. TF-IDF vectors are L2-normalized by the vectorizer. Exact search computes cosine similarity against every document vector using NumPy, then stable-sorts the scores and returns the top `k` distinct passage indices.

### Simplified HNSW

Each vector receives a reproducible geometric random maximum level using a fixed NumPy seed. Every vector is inserted at layer 0 and at every layer up to its assigned maximum level. On insertion, the implementation exhaustively selects up to `M` nearest existing vectors at each shared layer and creates bidirectional links. The simplified version does not prune older nodes’ incoming links, matching the assignment’s allowance to omit production pruning. The entry point is a vector with the highest assigned level. Query traversal greedily improves the current node from the highest layer down to layer 1, then explores layer 0 using a visited set, a candidate priority queue and a bounded best-results heap of width `ef`. This is an educational simplified implementation, not a complete production HNSW implementation.

### RAG and citations

Retrieved passages are numbered in a prompt containing the question and explicit evidence-only instructions. Diagnostic mode prints the full prompt. The offline answer generator ranks sentences from retrieved passages by query-term overlap and retrieval score, then returns selected original sentences with their exact chunk IDs. It abstains for an empty query vector, insufficient best similarity, or no sentence with query-term overlap. Citation IDs are taken only from retrieved chunks. Similarity alone is not treated as proof of answer support.

## 2. Vector search experiment

Run `python benchmark.py`. The script uses at least 1,000 normalized vectors with at least 32 dimensions and 10 fixed-seed queries. It compares exact search and HNSW with `ef=10` and `ef=50`, using fixed `M=16` and `k=10`.

| Method | M | ef | Mean recall@10 | Mean query time (seconds) |
|---|---:|---:|---:|---:|
| Exact | — | — | 1.000 | 0.000176 |
| HNSW | 16 | 10 | 0.750 | 0.003839 |
| HNSW | 16 | 50 | 1.000 | 0.008755 |

**Observed trade-off:** Increasing `ef` from 10 to 50 improved mean recall@10 from 0.75 to 1.00, while mean HNSW query time increased from about 0.003839 s to 0.008755 s. In this small Python implementation, both HNSW settings were slower than the NumPy exact baseline (about 0.000176 s). The graph traversal has Python-level heap and neighbor-loop overhead, and the test set is only 1,200 vectors; approximate search is not guaranteed to be faster at this scale. The recall trend still shows the expected quality-versus-search-work trade-off.

### HNSW query trace

Copy `hnsw_trace_for_query_0` from `benchmark_results.json` here. It records the entry point, greedy layer transitions and final layer-0 candidate IDs.

```text
Query: the first fixed-seed random query (query index 0)
Entry point: node 58 (maximum level 2)
Greedy layer descent:
  layer 2: node 58, cosine 0.054766
  layer 1: node 1135, cosine 0.259865
Layer-0 best candidate IDs (first 10 of the ef=50 retained candidates):
  1168, 718, 240, 1028, 1096, 905, 74, 1199, 342, 722
```

## 3. RAG evaluation

Run `python evaluate_rag.py`. Expected source paths are declared in `rag_questions.json` before execution.

| ID | Question type | Expected source(s) | Retrieved source(s) | Score(s) | Answer supported? | Citations |
|---|---|---|---|---|---|---|
| Q1 | Direct factual | lab08/README.md | TO_FILL | TO_FILL | TO_FILL | TO_FILL |
| Q2 | Paraphrased | lab07/README.md | TO_FILL | TO_FILL | TO_FILL | TO_FILL |
| Q3 | Two passages | lab02/README.md; lab04/README.md | TO_FILL | TO_FILL | TO_FILL | TO_FILL |
| Q4 | Unrelated | Unsupported | TO_FILL | TO_FILL | TO_FILL | TO_FILL |
| Q5 | Misleading premise | lab08/README.md | TO_FILL | TO_FILL | TO_FILL | TO_FILL |

For every answerable case, manually verify that each factual sentence is supported by the cited chunk. The evaluation JSON includes retrieved text to make this check possible. For Q4, the expected behavior is an explicit insufficient-evidence response with no citations. For Q5, the answer should reject the false premise: Lab 8 describes analysis, redo and undo.

## 4. Chunk-size and k comparisons

The same embedding method and search method are used for each comparison.

### k comparison for Q3

| k | Retrieved sources and scores | Answer | Citation support |
|---:|---|---|---|
| 2 | TO_FILL | TO_FILL | TO_FILL |
| 5 | TO_FILL | TO_FILL | TO_FILL |

### Chunking comparison for Q3 (k=5)

| Chunk size | Overlap | Retrieved sources and scores | Answer | Citation support |
|---:|---:|---|---|---|
| 100 | 20 | TO_FILL | TO_FILL | TO_FILL |
| 200 | 40 | TO_FILL | TO_FILL | TO_FILL |

## 5. Failure or limitation analysis

TO_FILL: Describe one real retrieval or generation failure observed in `rag_evaluation_results.json`. Identify whether it came from missing/fragmented retrieval evidence, TF-IDF vocabulary mismatch, sentence selection, or unsupported answer generation. Include the relevant question ID and chunk IDs. Do not invent a failure before running the experiment.

## 6. Limitations

- TF-IDF captures lexical overlap and does not understand meaning as well as contextual pretrained embeddings; paraphrases with different vocabulary may retrieve poorly.
- The extractive answer generator cannot synthesize complex explanations and may select a sentence with overlapping words but insufficient semantic support. Human evidence review is therefore required.
- The simplified HNSW graph uses exhaustive neighbor selection during construction and omits several production optimizations and pruning strategies.
- The default similarity threshold is a configurable heuristic, not a calibrated confidence score.
- Benchmark timings depend on hardware, Python load and corpus size; report the values from the actual run environment.
