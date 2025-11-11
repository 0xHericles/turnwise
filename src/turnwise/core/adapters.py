"""Agent adapters for integrating different agent types."""

from collections.abc import Callable

import litellm

from ..data.types import Turn
from .agent import BaseAgent


class AgentWrapper(BaseAgent):
    """Wrap a simple function as an agent."""

    def __init__(self, func: Callable[[str], str]):
        """
        Initialize with a function that takes user input and returns response.

        Args:
            func: Function that takes a string and returns a string
        """
        self.func = func

    async def ask(self, messages: list[Turn]) -> str:
        """
        Process messages and generate response using the wrapped function.

        Args:
            messages: List of conversation turns

        Returns:
            Generated response
        """
        # Convert turns to simple string for function
        last_message = messages[-1].content if messages else ""
        return self.func(last_message)


class LiteLLMAgent(BaseAgent):
    """Wrap LiteLLM as an agent for direct LLM usage."""

    def __init__(self, model: str, **kwargs):
        """
        Initialize with LiteLLM model and parameters.

        Args:
            model: Model name (e.g., 'gpt-4o-mini', 'claude-3-sonnet')
            **kwargs: Additional parameters for LiteLLM completion
        """
        self.model = model
        self.kwargs = kwargs

    async def ask(self, messages: list[Turn]) -> str:
        """
        Generate response using LiteLLM.

        Args:
            messages: List of conversation turns

        Returns:
            Generated response
        """
        litellm_messages = [{"role": turn.role.value, "content": turn.content} for turn in messages]
        response = await litellm.acompletion(
            model=self.model,
            messages=litellm_messages,
            **self.kwargs
        )
        return response.choices[0].message.content


class LLMAgent(BaseAgent):
    """Built-in LLM agent using LiteLLM for easy LLM integration."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "You are a helpful AI assistant.",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ):
        """
        Initialize with LLM model and parameters.

        Args:
            model: Model name (e.g., 'gpt-4o-mini', 'claude-3-sonnet')
            system_prompt: System prompt for the LLM
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters for LiteLLM
        """
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.kwargs = kwargs

    async def ask(self, messages: list[Turn]) -> str:
        """
        Generate response using LiteLLM.

        Args:
            messages: List of conversation turns

        Returns:
            Generated response
        """
        import litellm

        # Convert turns to LiteLLM format
        litellm_messages = [{"role": "system", "content": self.system_prompt}]
        litellm_messages.extend([{"role": turn.role.value, "content": turn.content} for turn in messages])

        response = await litellm.acompletion(
            model=self.model,
            messages=litellm_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **self.kwargs
        )
        return response.choices[0].message.content


class LangChainAgent(BaseAgent):
    """Wrap a LangChain chain as an agent."""

    def __init__(self, chain):
        """
        Initialize with a LangChain chain.

        Args:
            chain: LangChain chain object
        """
        self.chain = chain

    async def ask(self, messages: list[Turn]) -> str:
        """
        Process messages using LangChain chain.

        Args:
            messages: List of conversation turns

        Returns:
            Generated response
        """
        # Convert turns to LangChain format
        input_text = "\n".join([f"{turn.role.value}: {turn.content}" for turn in messages])
        result = await self.chain.ainvoke({"input": input_text})
        return result["text"]
