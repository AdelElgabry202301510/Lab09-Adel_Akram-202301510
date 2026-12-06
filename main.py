import argparse
from src.document_loader import load_markdown_chunks
from src.rag import KnowledgeLens
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="KnowledgeLens semantic document search and RAG")
    parser.add_argument("question", nargs="?", help="Natural-language question")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--ef", type=int, default=50, help="HNSW layer-0 search width")
    parser.add_argument("--M", type=int, default=8, help="HNSW maximum neighbors per layer")
    parser.add_argument("--chunk-size", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--min-similarity", type=float, default=0.05)
    parser.add_argument("--data", default="data/guides")
    parser.add_argument("--diagnostic", action="store_true", help="Show retrieval, full prompt, answer and citations")
    args = parser.parse_args()

    question = args.question or input("Ask KnowledgeLens: ").strip()
    if not question:
        parser.error("A non-empty question is required")
    chunks = load_markdown_chunks(args.data, args.chunk_size, args.overlap)
    engine = KnowledgeLens(chunks, M=args.M, min_similarity=args.min_similarity)
    query_vector, results = engine.retrieve(question, k=args.k, method=args.method, ef=args.ef)
    prompt = engine.build_prompt(question, results)

    print(f"Search method: {args.method}")
    print("\nRetrieved passages:")
    for rank, item in enumerate(results, 1):
        print(f"{rank}. {item['chunk_id']} | {item['source_path']} | cosine={item['score']:.4f}")
        print(f"   Heading: {item['heading']}\n   {item['text'][:450]}{'...' if len(item['text']) > 450 else ''}")

    # The diagnostic prompt is displayed before the answer generator is called.
    if args.diagnostic:
        print("\n========== COMPLETE PROMPT ==========")
        print(prompt)
        print("========== END PROMPT ===============")

    if not np.any(query_vector):
        answer, citations = "Insufficient evidence: the question has no usable TF-IDF embedding.", []
    else:
        answer, citations = engine.generate_answer(question, results)
    print("\nAnswer:")
    print(answer)
    print("\nCitation references:")
    if citations:
        for citation in citations:
            print(f"- {citation}")
    else:
        print("None (abstained)")

if __name__ == "__main__":
    main()
