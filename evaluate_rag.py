"""Run the five specified RAG cases plus k/chunking comparisons."""
import argparse
import json
from pathlib import Path
from src.document_loader import load_markdown_chunks
from src.rag import KnowledgeLens


def evaluate_case(engine, question, k=5, method="exact"):
    result = engine.ask(question["question"], k=k, method=method, diagnostic=True)
    retrieved_sources = list(dict.fromkeys(x["source_path"] for x in result["results"]))
    expected = question["expected_sources"]
    citation_to_source = {x["chunk_id"]: x["source_path"] for x in result["results"]}
    cited_sources = list(dict.fromkeys(citation_to_source[c] for c in result["citations"] if c in citation_to_source))
    if not question["supported_question"]:
        proxy = "PASS" if not result["citations"] and result["answer"].lower().startswith("insufficient") else "REVIEW: expected abstention"
    else:
        proxy = "PASS" if set(expected).issubset(set(cited_sources)) else "REVIEW: expected source not cited"
    return {"id": question["id"], "type": question["type"], "question": question["question"],
            "expected_sources": expected, "retrieved_sources": retrieved_sources,
            "retrieval": [{"chunk_id": x["chunk_id"], "source_path": x["source_path"], "score": x["score"], "text": x["text"]} for x in result["results"]],
            "answer": result["answer"], "citations": result["citations"],
            "automated_citation_source_check": proxy,
            "manual_support_review_required": True}


def run(data="data/guides", questions_file="rag_questions.json", method="exact", output="rag_evaluation_results.json"):
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    chunks = load_markdown_chunks(data, 150, 30)
    engine = KnowledgeLens(chunks)
    cases = [evaluate_case(engine, q, 5, method) for q in questions]

    # One answerable question: same model and method, vary k and chunk configuration.
    selected = next(q for q in questions if q["id"] == "Q3_two_passages")
    k_comparison = {str(k): evaluate_case(engine, selected, k, method) for k in (2, 5)}
    chunk_comparison = {}
    for size, overlap in ((100, 20), (200, 40)):
        cfg_chunks = load_markdown_chunks(data, size, overlap)
        cfg_engine = KnowledgeLens(cfg_chunks)
        chunk_comparison[f"{size}_{overlap}"] = evaluate_case(cfg_engine, selected, 5, method)

    output_data = {"method": method, "chunking_for_five_cases": {"chunk_size": 150, "overlap": 30},
                   "five_cases": cases, "k_comparison_for_Q3": k_comparison,
                   "chunking_comparison_for_Q3": chunk_comparison,
                   "note": "Automated citation/source matching is only a proxy. Manually inspect each answer against cited passage text before claiming it is supported."}
    Path(output).write_text(json.dumps(output_data, indent=2), encoding="utf-8")
    print(json.dumps(output_data, indent=2))
    print(f"\nSaved: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/guides")
    parser.add_argument("--questions", default="rag_questions.json")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("--output", default="rag_evaluation_results.json")
    args = parser.parse_args()
    run(args.data, args.questions, args.method, args.output)

if __name__ == "__main__":
    main()
