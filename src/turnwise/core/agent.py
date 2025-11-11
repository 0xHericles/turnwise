"""Base agent interface for Turnwise."""

from abc import ABC, abstractmethod

from ..data.types import Turn


class BaseAgent(ABC):
    """Abstract base class for all agents in Turnwise."""

    @abstractmethod
    async def ask(self, messages: list[Turn]) -> str:
        """
        Process a conversation and generate a response.

        Args:
            messages: List of conversation turns (history)

        Returns:
            Generated response as a string
        """
        pass

