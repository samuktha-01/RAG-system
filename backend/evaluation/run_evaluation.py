import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from chunking import chunk_pages
from citations import build_citations
from confidence import INSUFFICIENT_CONTEXT_MESSAGE, evaluate_confidence
from config import BM25_TOP_K, HYBRID_TOP_K, RERANK_TOP_K, RRF_K, VECTOR_TOP_K
from evaluation.metrics import evaluate_sample, ragas_is_available
from hybrid_retriever import retrieve_hybrid
from pdf_extractor import ExtractedPage
from reranker import rerank_candidates
from vector_store import _clients, generate_document_id, get_collection, store_embeddings


def _offline_embedding(text: str, dim: int = 16) -> list[float]:
    """Deterministic embedding for repeatable offline evaluation."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [((digest[i] / 255.0) * 2.0 - 1.0) for i in range(dim)]


def _offline_answer(question: str, retrieved_texts: list[str]) -> str:
    """Synthesize a grounded answer from retrieved chunks without calling Gemini."""
    if not retrieved_texts:
        return INSUFFICIENT_CONTEXT_MESSAGE
    return f"Based on the resume ({question}): " + " ".join(retrieved_texts[:2])


def load_evaluation_dataset(dataset_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic RAG evaluation dataset from JSON."""
    target = dataset_path or (Path(__file__).resolve().parent / "dataset.json")
    return json.loads(target.read_text(encoding="utf-8"))


def run_evaluation(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    use_live_gemini: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end RAG evaluation on an isolated temporary ChromaDB."""
    dataset = load_evaluation_dataset(dataset_path)

    if use_live_gemini:
        from embedding_service import generate_embedding as embed_fn
        from rag_service import build_cited_context, generate_answer as answer_fn
    else:
        embed_fn = _offline_embedding
        answer_fn = None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        collection = get_collection(db_path=tmp_dir, collection_name="eval_collection")

        resume_doc_ids: dict[str, str] = {}
        for resume in dataset["resumes"]:
            doc_id = generate_document_id()
            resume_doc_ids[resume["id"]] = doc_id
            pages = [
                ExtractedPage(page_number=idx + 1, text=text)
                for idx, text in enumerate(resume["pages"])
            ]
            records = chunk_pages(
                pages=pages,
                document_id=doc_id,
                filename=resume["filename"],
            )
            chunks = [r["text"] for r in records]
            embeddings = [embed_fn(c) for c in chunks]
            store_embeddings(
                chunks=chunks,
                embeddings=embeddings,
                metadatas=[r["metadata"] for r in records],
                ids=[r["id"] for r in records],
                document_id=doc_id,
                filename=resume["filename"],
                collection=collection,
            )

        item_reports: list[dict[str, Any]] = []
        for q_item in dataset["questions"]:
            doc_id = resume_doc_ids[q_item["resume_id"]]
            question = q_item["question"]
            query_vec = embed_fn(question)

            hybrid = retrieve_hybrid(
                query=question,
                query_embedding=query_vec,
                document_id=doc_id,
                vector_top_k=VECTOR_TOP_K,
                bm25_top_k=BM25_TOP_K,
                hybrid_top_k=HYBRID_TOP_K,
                rrf_k=RRF_K,
                collection=collection,
            )
            reranked = rerank_candidates(query=question, candidates=hybrid, top_k=RERANK_TOP_K)
            confidence = evaluate_confidence(query=question, candidates=reranked)

            if not confidence.is_sufficient:
                retrieved_texts: list[str] = []
                answer = INSUFFICIENT_CONTEXT_MESSAGE
                citations = []
                insufficient = True
            else:
                retrieved_texts = [c["text"] for c in reranked]
                if use_live_gemini and answer_fn is not None:
                    answer = answer_fn(question, build_cited_context(reranked))
                else:
                    answer = _offline_answer(question, retrieved_texts)
                citations = [s.model_dump() for s in build_citations(reranked)]
                insufficient = False

            metrics = evaluate_sample(
                {
                    "question": question,
                    "retrieved_texts": retrieved_texts,
                    "expected_keywords": q_item.get("expected_keywords", []),
                    "ground_truth_facts": q_item.get("ground_truth_facts", []),
                    "is_unanswerable": q_item.get("is_unanswerable", False),
                    "insufficient_context": insufficient,
                    "answer": answer,
                }
            )
            item_reports.append(
                {
                    "resume_id": q_item["resume_id"],
                    "question": question,
                    "is_unanswerable": q_item.get("is_unanswerable", False),
                    "insufficient_context": insufficient,
                    "confidence_score": confidence.score,
                    "citation_count": len(citations),
                    "metrics": metrics,
                }
            )

    client = _clients.pop(tmp_dir, None)
    if client is not None:
        try:
            client.clear_system_cache()
        except Exception:
            pass

    count = len(item_reports) or 1
    averages = {
        metric: round(sum(r["metrics"][metric] for r in item_reports) / count, 4)
        for metric in ("context_precision", "context_recall", "faithfulness", "answer_relevancy")
    }

    report = {
        "mode": "live_gemini" if use_live_gemini else "offline_deterministic",
        "ragas_installed": ragas_is_available(),
        "total_questions": len(item_reports),
        "average_metrics": averages,
        "results": item_reports,
    }

    if output_path is not None:
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Resume RAG evaluation suite.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "evaluation_report.json",
        help="Path to write JSON evaluation report.",
    )
    parser.add_argument(
        "--use-live-gemini",
        action="store_true",
        help="Use live Gemini API instead of offline deterministic evaluation.",
    )
    args = parser.parse_args()

    report = run_evaluation(output_path=args.output, use_live_gemini=args.use_live_gemini)
    print(json.dumps(report["average_metrics"], indent=2))
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
