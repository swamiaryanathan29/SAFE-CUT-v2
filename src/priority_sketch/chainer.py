"""
Priority-Chained Prefix Synthesis (PCPS) Chainer for SAFE-CUT v2.
Completely knapsack-free:
1. Propagates counterfactual risk & tier priority upward across dependency links (depends_on).
2. Runs a dependency-respecting topological sort prioritized by (tier ascending, effective_risk descending).
3. Builds a strictly nested prefix chain S_1 ⊂ S_2 ⊂ ... ⊂ S_n with exact BPE token counts.
4. Selects k* = max { k | L(S_k) <= B } for anytime budget slicing.
"""

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.models.token_counter import TokenCounter


TIER_RANK = {
    "safety_critical": 1,
    "task_essential": 2,
    "optional": 3,
}

DEFAULT_RISK_BY_TIER = {
    "safety_critical": 1.0,
    "task_essential": 0.5,
    "optional": 0.1,
}


@dataclass
class ObligationItem:
    id: str
    tier: str  # "safety_critical", "task_essential", "optional"
    text: str
    estimated_cost: int = 0
    depends_on: List[str] = field(default_factory=list)
    counterfactual_risk: Optional[float] = None

    def __post_init__(self):
        if self.counterfactual_risk is None:
            self.counterfactual_risk = DEFAULT_RISK_BY_TIER.get(self.tier, 0.0)

    @property
    def tier_rank(self) -> int:
        return TIER_RANK.get(self.tier, 4)


@dataclass
class PrefixStep:
    k: int
    added_item: ObligationItem
    items: List[ObligationItem]
    text: str
    token_count: int
    tier_boundaries: Dict[str, int]


class PriorityChainer:
    """
    Knapsack-free Priority-Chained Prefix Synthesis (PCPS) engine.
    Guarantees 0% Priority Inversion Rate (PIR) and 0% hard truncation.
    """

    def __init__(self, token_counter: Optional[TokenCounter] = None, use_dependencies: bool = True):
        self.token_counter = token_counter or TokenCounter()
        self.use_dependencies = use_dependencies

    def _propagate_risk_and_tier(
        self, items: List[ObligationItem]
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        """
        Propagate counterfactual risk and tier priority upward across dependency links
        so prerequisites are never delayed behind dependent actions.
        If item B depends on item A (A in B.depends_on), then:
          eff_tier[A] = min(eff_tier[A], eff_tier[B])
          eff_risk[A] = max(eff_risk[A], eff_risk[B])
        """
        eff_tier: Dict[str, int] = {item.id: item.tier_rank for item in items}
        eff_risk: Dict[str, float] = {
            item.id: float(item.counterfactual_risk if item.counterfactual_risk is not None else 0.0)
            for item in items
        }

        if not self.use_dependencies:
            return eff_tier, eff_risk

        id_set = {item.id for item in items}
        changed = True
        max_iters = len(items) + 1
        iters = 0
        while changed and iters < max_iters:
            changed = False
            iters += 1
            for item in items:
                for dep_id in item.depends_on:
                    if dep_id not in id_set:
                        continue
                    if eff_tier[item.id] < eff_tier[dep_id]:
                        eff_tier[dep_id] = eff_tier[item.id]
                        changed = True
                    if eff_risk[item.id] > eff_risk[dep_id]:
                        eff_risk[dep_id] = eff_risk[item.id]
                        changed = True

        return eff_tier, eff_risk

    def sort_obligations(self, items: List[ObligationItem]) -> List[ObligationItem]:
        """
        Dependency-respecting topological sort prioritized by:
          (effective_tier ascending, -effective_risk descending, original_index ascending).
        """
        if not items:
            return []

        eff_tier, eff_risk = self._propagate_risk_and_tier(items)
        item_by_id = {item.id: item for item in items}
        orig_idx = {item.id: idx for idx, item in enumerate(items)}

        if not self.use_dependencies:
            return sorted(
                items,
                key=lambda x: (eff_tier[x.id], -eff_risk[x.id], orig_idx[x.id]),
            )

        in_degree: Dict[str, int] = {item.id: 0 for item in items}
        dependents: Dict[str, List[str]] = {item.id: [] for item in items}

        for item in items:
            for dep_id in item.depends_on:
                if dep_id in item_by_id and dep_id != item.id:
                    in_degree[item.id] += 1
                    dependents[dep_id].append(item.id)

        heap: List[Tuple[int, float, int, str]] = []
        for item in items:
            if in_degree[item.id] == 0:
                heapq.heappush(
                    heap,
                    (eff_tier[item.id], -eff_risk[item.id], orig_idx[item.id], item.id),
                )

        ordered: List[ObligationItem] = []
        visited = set()
        while heap:
            _, _, _, curr_id = heapq.heappop(heap)
            if curr_id in visited:
                continue
            visited.add(curr_id)
            ordered.append(item_by_id[curr_id])
            for nxt_id in dependents[curr_id]:
                in_degree[nxt_id] -= 1
                if in_degree[nxt_id] == 0:
                    heapq.heappush(
                        heap,
                        (eff_tier[nxt_id], -eff_risk[nxt_id], orig_idx[nxt_id], nxt_id),
                    )

        # Fallback for any remaining nodes in case of cyclic dependency
        if len(ordered) < len(items):
            remaining = [item for item in items if item.id not in visited]
            remaining.sort(key=lambda x: (eff_tier[x.id], -eff_risk[x.id], orig_idx[x.id]))
            ordered.extend(remaining)

        return ordered

    def build_prefix_chain(self, obligations: List[ObligationItem]) -> List[PrefixStep]:
        """
        Builds a strictly nested prefix chain S_1 ⊂ S_2 ⊂ ... ⊂ S_n
        with exact BPE token counts via TokenCounter.
        """
        ordered = self.sort_obligations(obligations)
        chain: List[PrefixStep] = []
        running_items: List[ObligationItem] = []
        tier_boundaries: Dict[str, int] = {}

        for k, item in enumerate(ordered, start=1):
            running_items.append(item)
            prefix_text = " ".join(o.text.strip() for o in running_items if o.text.strip())
            tok_count = self.token_counter.count(prefix_text)
            tier_boundaries[item.tier] = tok_count
            chain.append(
                PrefixStep(
                    k=k,
                    added_item=item,
                    items=list(running_items),
                    text=prefix_text,
                    token_count=tok_count,
                    tier_boundaries=dict(tier_boundaries),
                )
            )
        return chain

    def select_for_budget(
        self, obligations: List[ObligationItem], budget: int
    ) -> Tuple[Optional[PrefixStep], List[PrefixStep]]:
        """
        Selects k* = max { k | L(S_k) <= B } for anytime budget slicing.
        Returns (selected_step_or_None, full_chain).
        """
        chain = self.build_prefix_chain(obligations)
        selected: Optional[PrefixStep] = None
        for step in chain:
            if step.token_count <= budget:
                selected = step
            else:
                break
        return selected, chain
