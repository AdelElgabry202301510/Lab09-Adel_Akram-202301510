# KnowledgeLens — Lab 09

A small, offline semantic document search and RAG application for the CSAI302 Labs 02–08 Markdown guides. Exact vector search, simplified HNSW construction/traversal, chunking, retrieval and prompt construction are implemented in this project; no FAISS, hnswlib, vector database or end-to-end RAG framework is used.

## 1. Requirements

- Python 3.10+
- NumPy
- scikit-learn
- Git (only for obtaining the course repository)

Install dependencies from this folder:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Obtain the course guides

The official course repository is https://github.com/7ossam-amir/csai302-course. Clone it beside this Lab09 folder:

```bash
git clone https://github.com/7ossam-amir/csai302-course.git ../csai302-course
python acquire_guides.py --repo ../csai302-course
```

The script copies `labs/lab02/README.md` through `labs/lab08/README.md` into `data/guides/labNN/README.md`. It does not copy unrelated code, credentials, generated data or virtual environments. If your instructor's repository version uses a different path, update `acquire_guides.py` to point to the corresponding Markdown guide files. Verify that all seven files were copied before running the experiments.

## 3. Run the application

From the Lab09 folder:

```bash
python main.py "What are the two write-ahead logging rules?" --method exact -k 5 --diagnostic
python main.py "How does a transaction snapshot work?" --method hnsw -k 5 --ef 50 --M 8
```

Configurable options:

- `--method`: `exact` or `hnsw`
- `-k`: number of passages to retrieve
- `--ef`: HNSW layer-0 search width
- `--M`: maximum HNSW neighbors per layer
- `--chunk-size` and `--overlap`: word-based chunking settings
- `--min-similarity`: minimum cosine score for evidence consideration (default `0.05`)
- `--diagnostic`: print the complete constructed prompt
- `--data`: Markdown guide folder

The answer generator is an offline extractive method. It selects sentences from retrieved chunks and appends the exact chunk IDs. It abstains when the query has no TF-IDF vector, the best retrieval score is below the configured threshold, or no retrieved sentence has query-term overlap. A similarity threshold is only a retrieval filter; the returned sentences still come directly from retrieved evidence and should be checked for relevance.

## 4. Vector search benchmark

```bash
python benchmark.py
```

Defaults: 1,200 normalized vectors, 64 dimensions, 10 queries, fixed seed 2026, fixed `M=16`, `k=10`. It compares exact search, HNSW `ef=10`, and HNSW `ef=50`; reports mean recall@10 against exact search and mean query time; and saves `benchmark_results.json`. You can change vector count, dimensions, query count, seed and M. The script rejects settings below the assignment minimums.

## 5. RAG evaluation

```bash
python evaluate_rag.py
```

The five question cases and expected source paths are in `rag_questions.json`. The evaluation also compares `k=2` with `k=5`, and 100/20 chunking with 200/40 chunking, keeping the embedding model and search method unchanged. Output is saved to `rag_evaluation_results.json`.

The evaluation's citation/source check is deliberately labelled as an automated proxy. It checks whether expected source paths appear among cited retrieved chunks; it cannot prove semantic entailment. Manually inspect every cited sentence against its source before marking an answer supported. The misleading case expects the system to correct the false premise using Lab 8 evidence.

## 6. Tests

```bash
python -m pytest -q test_search.py
```

Six tests cover exact ranking, HNSW IDs, chunking and headings, citation validity, abstention for an unusable query, and layer-0 membership for every indexed vector.

## 7. Submission ZIP

From the directory containing `Lab09/`:

```bash
# Windows PowerShell
Compress-Archive -Path Lab09\* -DestinationPath Lab09_<student_id>.zip

# macOS/Linux
zip -r Lab09_<student_id>.zip Lab09 -x '*/.venv/*' '*/__pycache__/*' '*/.pytest_cache/*'
```

Include the seven acquired Markdown guide files under `data/guides/` if your course submission expects the collection to be bundled. Do not include a virtual environment or model weights.
