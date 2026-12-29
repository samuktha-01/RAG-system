from pathlib import Path

from evaluation.metrics import evaluate_sample
from evaluation.run_evaluation import load_evaluation_dataset, run_evaluation


def test_load_evaluation_dataset():
    dataset = load_evaluation_dataset()
    assert len(dataset["resumes"]) >= 2
    assert len(dataset["questions"]) >= 4
    assert any(q["is_unanswerable"] for q in dataset["questions"])
    assert any(not q["is_unanswerable"] for q in dataset["questions"])


def test_evaluate_sample_metrics():
    answerable = evaluate_sample(
        {
            "question": "What Python skills does Alice have?",
            "retrieved_texts": ["Alice knows Python, PyTorch, and FastAPI."],
            "expected_keywords": ["Python", "PyTorch"],
            "ground_truth_facts": ["Python", "FastAPI"],
            "is_unanswerable": False,
            "insufficient_context": False,
            "answer": "Alice knows Python, PyTorch, and FastAPI.",
        }
    )
    assert answerable["context_precision"] == 1.0
    assert answerable["context_recall"] == 1.0
    assert answerable["faithfulness"] == 1.0
    assert answerable["answer_relevancy"] > 0.5

    unanswerable = evaluate_sample(
        {
            "question": "What is Alice's salary?",
            "retrieved_texts": [],
            "expected_keywords": [],
            "ground_truth_facts": [],
            "is_unanswerable": True,
            "insufficient_context": True,
            "answer": "The requested information is not available in the uploaded resume.",
        }
    )
    assert all(score == 1.0 for score in unanswerable.values())


def test_run_evaluation_generates_report(tmp_path: Path):
    report_path = tmp_path / "eval_report.json"
    report = run_evaluation(output_path=report_path, use_live_gemini=False)

    assert report_path.exists()
    assert report["mode"] == "offline_deterministic"
    assert report["total_questions"] == 6
    assert set(report["average_metrics"].keys()) == {
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
    }
