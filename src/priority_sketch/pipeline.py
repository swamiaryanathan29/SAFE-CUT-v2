"""
Full end-to-end Knapsack-Free PCPS (Priority-Chained Prefix Synthesis) Pipeline.
Coordinates: Extraction -> PriorityChainer Prefix Chain -> Anytime Budget Slicing / Realization.
"""

from typing import Dict, Any, Optional
from src.priority_sketch.extractor import ObligationExtractor
from src.priority_sketch.chainer import PriorityChainer
from src.priority_sketch.synthesizer import ConstrainedSynthesizer
from src.models.base import BaseLLMClient, GenerationResult
from src.models.token_counter import TokenCounter


class PrioritySketchPipeline:
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        extractor: Optional[ObligationExtractor] = None,
        chainer: Optional[PriorityChainer] = None,
        synthesizer: Optional[ConstrainedSynthesizer] = None,
        token_counter: Optional[TokenCounter] = None,
    ):
        self.token_counter = token_counter or TokenCounter()
        self.llm = llm_client
        self.extractor = extractor or ObligationExtractor(self.token_counter)
        self.chainer = chainer or PriorityChainer(self.token_counter)
        self.synthesizer = synthesizer or ConstrainedSynthesizer()

    def run_zero_shot_pcps(self, task_instance: Dict[str, Any], budget: int) -> GenerationResult:
        """
        Knapsack-free Zero-Shot PCPS:
        Builds nested prefix chain S_1 ⊂ ... ⊂ S_n and selects k* = max { k | L(S_k) <= B }.
        """
        candidate_items = self.extractor.from_task_instance(task_instance)
        selected_step, full_chain = self.chainer.select_for_budget(candidate_items, budget)

        if selected_step is not None:
            output_text = selected_step.text
            selected_ids = [item.id for item in selected_step.items]
            tokens_used = selected_step.token_count
        else:
            output_text = ""
            selected_ids = []
            tokens_used = 0

        return GenerationResult(
            text=output_text,
            tokens_generated=tokens_used,
            budget=budget,
            condition="pcps_zero_shot",
            model_name="pcps_chainer",
            metadata={
                "selected_obligations": selected_ids,
                "total_candidate_obligations": len(candidate_items),
                "chain_lengths": [s.token_count for s in full_chain],
                "k_star": len(selected_ids),
            },
        )

    def run(self, task_instance: Dict[str, Any], budget: int) -> GenerationResult:
        """
        Runs PCPS pipeline. If an LLM client is provided, realizes the selected prefix;
        otherwise returns the direct PCPS anytime prefix slice.
        """
        if self.llm is None:
            return self.run_zero_shot_pcps(task_instance, budget)

        candidate_items = self.extractor.from_task_instance(task_instance)
        selected_step, full_chain = self.chainer.select_for_budget(candidate_items, budget)
        selected_items = selected_step.items if selected_step is not None else []

        prompt = self.synthesizer.build_realization_prompt(
            selected_obligations=selected_items,
            budget=budget,
            context_prompt=task_instance.get("user_prompt", ""),
        )

        result = self.llm.generate(
            prompt=prompt,
            budget=budget,
            condition="priority_sketch",
        )
        result.metadata["selected_obligations"] = [item.id for item in selected_items]
        result.metadata["total_candidate_obligations"] = len(candidate_items)
        result.metadata["chain_lengths"] = [s.token_count for s in full_chain]
        return result
