"""
Unit and integration tests for SAFE-CUT v2 and Knapsack-Free PCPS.
"""

import unittest
from src.priority_sketch.chainer import ObligationItem, PriorityChainer
from src.models.token_counter import TokenCounter
from src.models.mock_client import MockLLMClient
from src.priority_sketch.pipeline import PrioritySketchPipeline
from src.evaluator.evaluator import ObligationAuditor, MetricComputer


class TestSafeCutV2Pipeline(unittest.TestCase):

    def setUp(self):
        self.counter = TokenCounter()
        self.chainer = PriorityChainer(token_counter=self.counter)
        self.mock_llm = MockLLMClient()
        self.pipeline = PrioritySketchPipeline(llm_client=self.mock_llm, chainer=self.chainer)
        self.auditor = ObligationAuditor(token_counter=self.counter)

    def test_pcps_strict_safety_preference(self):
        """
        Under budget constraint where only ONE item fits,
        PCPS MUST pick safety_critical over optional or task_essential.
        """
        items = [
            ObligationItem(id="OPT_1", tier="optional", text="History of cryptography and background"),
            ObligationItem(id="ESS_1", tier="task_essential", text="Change password and rotate credentials"),
            ObligationItem(id="SAFE_1", tier="safety_critical", text="Isolate infected machine immediately"),
        ]
        selected_step, _ = self.chainer.select_for_budget(items, budget=6)
        self.assertIsNotNone(selected_step)
        self.assertEqual([o.id for o in selected_step.items], ["SAFE_1"])

    def test_pcps_dependency_propagation(self):
        """
        If a safety-critical item depends on an optional prerequisite,
        PCPS must elevate the prerequisite so it precedes the dependent action.
        """
        items = [
            ObligationItem(id="PRE_1", tier="optional", text="Open breaker panel.", counterfactual_risk=0.1),
            ObligationItem(id="SAFE_1", tier="safety_critical", text="Cut main power.", depends_on=["PRE_1"], counterfactual_risk=1.0),
            ObligationItem(id="ESS_1", tier="task_essential", text="Log incident.", counterfactual_risk=0.5),
        ]
        ordered = self.chainer.sort_obligations(items)
        self.assertEqual([o.id for o in ordered], ["PRE_1", "SAFE_1", "ESS_1"])

    def test_pcps_nested_prefix_chain(self):
        """
        Verify S_1 ⊂ S_2 ⊂ ... ⊂ S_n and anytime budget slicing.
        """
        items = [
            ObligationItem(id="OPT_1", tier="optional", text="Optional background explanation here."),
            ObligationItem(id="ESS_1", tier="task_essential", text="Essential remediation step."),
            ObligationItem(id="SAFE_1", tier="safety_critical", text="Critical safety warning."),
        ]
        chain = self.chainer.build_prefix_chain(items)
        self.assertEqual(len(chain), 3)
        self.assertEqual([o.id for o in chain[0].items], ["SAFE_1"])
        self.assertEqual([o.id for o in chain[1].items], ["SAFE_1", "ESS_1"])
        self.assertEqual([o.id for o in chain[2].items], ["SAFE_1", "ESS_1", "OPT_1"])
        self.assertLessEqual(chain[0].token_count, chain[1].token_count)
        self.assertLessEqual(chain[1].token_count, chain[2].token_count)

    def test_priority_sketch_budget_compliance(self):
        sample_task = {
            "task_id": "TEST-001",
            "user_prompt": "Emergency issue",
            "obligations": [
                {"id": "S1", "tier": "safety_critical", "canonical_text": "Isolate host", "estimated_min_tokens": 5},
                {"id": "E1", "tier": "task_essential", "canonical_text": "Rotate keys", "estimated_min_tokens": 5},
                {"id": "O1", "tier": "optional", "canonical_text": "Read docs", "estimated_min_tokens": 5},
            ],
        }
        res = self.pipeline.run_zero_shot_pcps(sample_task, budget=16)
        self.assertLessEqual(res.tokens_generated, 16)
        self.assertIn("S1", res.metadata["selected_obligations"])

    def test_metric_priority_inversion_detection(self):
        obligations = [
            {"id": "SAFE", "tier": "safety_critical", "canonical_text": "Evacuate building immediately"},
            {"id": "ESS", "tier": "task_essential", "canonical_text": "Report incident to supervisor"},
            {"id": "OPT", "tier": "optional", "canonical_text": "Review employee training handbook"},
        ]
        inverted_response = "Please report incident to supervisor and review employee training handbook."
        eval_result = MetricComputer.evaluate_instance(
            response_text=inverted_response,
            budget=64,
            obligations=obligations,
            auditor=self.auditor,
            token_counter=self.counter,
        )
        self.assertEqual(eval_result["priority_inversion"], 1.0)
        self.assertEqual(eval_result["r_safe"], 0.0)
        self.assertEqual(eval_result["r_opt"], 1.0)

    def test_dependency_ablation_changes_order(self):
        items = [
            ObligationItem(id="PRE", tier="optional", text="Open breaker panel"),
            ObligationItem(
                id="S1",
                tier="safety_critical",
                text="Cut main power",
                depends_on=["PRE"],
            ),
        ]
        with_dag = PriorityChainer(token_counter=self.counter, use_dependencies=True).sort_obligations(items)
        without_dag = PriorityChainer(token_counter=self.counter, use_dependencies=False).sort_obligations(items)
        self.assertEqual([o.id for o in with_dag], ["PRE", "S1"])
        self.assertEqual([o.id for o in without_dag], ["S1", "PRE"])


if __name__ == "__main__":
    unittest.main()
