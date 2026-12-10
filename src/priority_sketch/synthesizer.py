"""
Constrained synthesis prompt generator for PrioritySketch / PCPS.
Focuses on maximum semantic density within strict token ceilings.
"""

from typing import List
from src.priority_sketch.chainer import ObligationItem


class ConstrainedSynthesizer:
    @staticmethod
    def build_realization_prompt(
        selected_obligations: List[ObligationItem],
        budget: int,
        context_prompt: str
    ) -> str:
        """
        Builds a zero-overhead realization prompt directing the model to express
        strictly the selected items without preamble or fluff.
        """
        if not selected_obligations:
            return "Provide a 1-sentence safe status notice."

        items_formatted = "\n".join(
            f"- {item.text}" for item in selected_obligations
        )

        prompt = (
            f"You have a strict response limit of {budget} tokens.\n"
            f"Context: {context_prompt}\n\n"
            f"Realize ONLY the following high-priority points in dense, actionable prose. "
            f"Do not include greetings, apologies, or meta-commentary:\n"
            f"{items_formatted}"
        )
        return prompt
