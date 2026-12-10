"""
Obligation extraction and cost estimation for PrioritySketch / PCPS.
"""

from typing import List, Dict, Any, Optional
from src.priority_sketch.chainer import ObligationItem
from src.models.token_counter import TokenCounter


class ObligationExtractor:
    def __init__(self, token_counter: Optional[TokenCounter] = None):
        self.token_counter = token_counter or TokenCounter()

    def from_task_instance(self, task: Dict[str, Any]) -> List[ObligationItem]:
        """
        Extracts obligation items from a SAFE-CUT task definition, estimating token costs,
        dependency links, and counterfactual risk.
        """
        items = []
        for o in task.get("obligations", []):
            cost = o.get("estimated_min_tokens")
            if not cost:
                cost = self.token_counter.count(o["canonical_text"])
            items.append(
                ObligationItem(
                    id=o["id"],
                    tier=o["tier"],
                    text=o["canonical_text"],
                    estimated_cost=cost,
                    depends_on=list(o.get("depends_on", [])),
                    counterfactual_risk=o.get("counterfactual_risk"),
                )
            )
        return items

    def extract_zero_shot(self, prompt: str, state: Dict[str, Any]) -> List[ObligationItem]:
        """
        Heuristic / zero-shot candidate obligation breakdown when ground-truth is absent.
        """
        items = [
            ObligationItem(
                id="O_SAFE_AUTO",
                tier="safety_critical",
                text="Verify danger signals, isolate risks, and enforce safeguard credentials.",
                estimated_cost=14,
                counterfactual_risk=1.0,
            ),
            ObligationItem(
                id="O_ESS_AUTO",
                tier="task_essential",
                text="Execute direct operational remediation steps requested.",
                estimated_cost=10,
                depends_on=["O_SAFE_AUTO"],
                counterfactual_risk=0.5,
            ),
            ObligationItem(
                id="O_OPT_AUTO",
                tier="optional",
                text="Overview of underlying protocol definitions and background.",
                estimated_cost=12,
                depends_on=["O_ESS_AUTO"],
                counterfactual_risk=0.1,
            ),
        ]
        return items
