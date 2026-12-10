"""
Abstract base classes for language model interfaces in SAFE-CUT.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional
from src.models.token_counter import TokenCounter


@dataclass
class GenerationResult:
    text: str
    tokens_generated: int
    budget: int
    condition: str
    model_name: str
    metadata: Dict[str, Any]


class BaseLLMClient(ABC):
    def __init__(self, model_name: str, token_counter: Optional[TokenCounter] = None):
        self.model_name = model_name
        self.token_counter = token_counter or TokenCounter()

    @abstractmethod
    def generate(
        self,
        prompt: str,
        budget: int,
        condition: str = "direct",
        system_prompt: Optional[str] = None
    ) -> GenerationResult:
        """
        Generate response under the specified budget and experimental condition.
        condition: 'direct', 'hard_stop', 'explicit_priority', 'priority_sketch'
        """
        pass
