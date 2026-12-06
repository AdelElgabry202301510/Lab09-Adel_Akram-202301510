import numpy as np
from src.chunking import chunk_markdown
from src.exact_search import exact_search
from src.hnsw import HNSWIndex
from src.rag import KnowledgeLens
from src.chunking import Chunk


def test_exact_search_ranks_cosine_similarity():
    vectors = np.array([[1., 0.], [0., 1.], [0.8, 0.2]])
    result = exact_search(np.array([1., 0.]), vectors, 2)
    assert [i for i, _ in result] == [0, 2]
    assert result[0][1] > result[1][1]


def test_hnsw_returns_distinct_valid_ids():
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(100, 40))
    index = HNSWIndex(vectors, M=8, seed=11)
    result = index.search(rng.normal(size=40), k=10, ef=30)
    ids = [i for i, _ in result]
    assert len(ids) == len(set(ids))
    assert len(ids) == 10
    assert all(0 <= i < 100 for i in ids)


def test_chunking_overlap_heading_and_no_empty_chunks():
    text = "# First Section\n\n" + "alpha " * 45 + "\n## Second Section\n\n" + "beta " * 25
    chunks = chunk_markdown(text, "guide.md", chunk_size=20, overlap=5)
    assert chunks
    assert all(c.text.strip() for c in chunks)
    assert any(c.heading == "First Section" for c in chunks)
    assert any(c.heading == "Second Section" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_citations_resolve_to_retrieved_chunks():
    chunks = [Chunk("id-1", "lab02/README.md", "Storage", "Row storage stores complete records together and supports full row lookups."),
              Chunk("id-2", "lab04/README.md", "Indexes", "A B plus tree index supports key lookup and range scans.")]
    engine = KnowledgeLens(chunks, min_similarity=0.0)
    result = engine.ask("How does row storage support full row lookups?", k=2)
    retrieved_ids = {x["chunk_id"] for x in result["results"]}
    assert set(result["citations"]).issubset(retrieved_ids)


def test_rag_abstains_for_zero_embedding():
    chunks = [Chunk("id-1", "lab02/README.md", "Storage", "Row storage keeps complete records together.")]
    engine = KnowledgeLens(chunks)
    result = engine.ask("xyzqv blorpt", k=3)
    assert "Insufficient evidence" in result["answer"]
    assert result["citations"] == []


def test_every_vector_is_present_at_hnsw_layer_zero():
    vectors = np.eye(12, 40)
    index = HNSWIndex(vectors, M=4, seed=2)
    assert len(index.graph) == len(vectors)
    assert all(len(layers) >= 1 for layers in index.graph)
