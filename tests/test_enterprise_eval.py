from unittest.mock import MagicMock

from evaluation.enterprise.runner import load_enterprise_cases, run_enterprise_evaluation


def test_enterprise_golden_dataset_structure():
    cases = load_enterprise_cases()
    assert len(cases) == 16
    categories = {c["category"] for c in cases}
    assert categories == {"rag", "sql", "hybrid", "rbac"}


def test_enterprise_runner_with_mock_workflow(tmp_path):
    mock_wf = MagicMock()

    def fake_ask(question, thread_id="default", user_id="local-user", user_role=None):
        q = question.lower()
        if "combine document and database" in q:
            return {
                "answer": "14 calendar days, 7 years, 4,80,000, Hyderabad, 5 minutes",
                "result": {
                    "route": "hybrid",
                    "sql": {"status": "success"},
                    "rag": {
                        "sources": [
                            {"source": "fin_refund_policy.txt"},
                            {"source": "legal_retention_schedule.txt"},
                            {"source": "prod_enterprise_skus.txt"},
                            {"source": "ops_disaster_recovery.txt"},
                        ],
                        "citation_ids": ["S1"],
                    },
                },
            }
        if any(w in q for w in ("top 3 customers", "more than 1 order", "revenue", "how many orders")):
            return {
                "answer": "Priya Sharma in Hyderabad, Asha Menon, Kochi",
                "result": {"route": "sql", "status": "success"},
            }
        sources = []
        if user_role in ("hr", "admin"):
            sources.append({"source": "hr_leave_policy.txt"})
        if user_role in ("finance", "admin"):
            sources.append({"source": "fin_procurement_approval.txt"})
        if user_role in ("viewer", "analyst", "admin"):
            sources.append({"source": "ops_disaster_recovery.txt"})
        if user_role in ("analyst", "admin"):
            sources.append({"source": "eng_api_rate_limits.txt"})
        return {
            "answer": "22 days, 5 carry forward, VP Finance, 5 minutes, 30 minutes, 15 MiB, 10,000",
            "result": {
                "route": "rag",
                "sources": sources,
                "citation_ids": ["S1"],
            },
        }

    mock_wf.ask.side_effect = fake_ask
    report = run_enterprise_evaluation(workflow=mock_wf, reports_dir=tmp_path)
    assert report["sample_size"] == 16
    assert report["passed_count"] == 16
    assert report["overall_pass_rate"] == 1.0
    assert report["rbac_pass_rate"] == 1.0
    assert (tmp_path / "enterprise_golden_eval.json").exists()
    assert (tmp_path / "enterprise_golden_eval.md").exists()
