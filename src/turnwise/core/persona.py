"""Persona implementation for autonomous user simulation."""


from ..data.types import Turn
from .agent import BaseAgent


class Persona(BaseAgent):
    """
    A persona that generates user messages based on context and conversation history.

    This class simulates a user by generating realistic user messages based on
    the scenario description and conversation context, similar to scenario's UserSimulatorAgent.
    """

    def __init__(
        self,
        prompt: str = "You are a user testing an AI agent. Be natural, concise, and direct.",
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        name: str | None = None
    ):
        """
        Initialize the persona.

        Args:
            prompt: System prompt defining the persona's behavior
            model: LLM model to use for generation
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens to generate
            name: Optional name for the persona
        """
        self.prompt = prompt
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._name = name
        self._agent = None

    def _get_agent(self):
        """Lazy initialization of LiteLLM client."""
        if self._agent is None:
            import litellm
            # LiteLLM handles all model providers automatically
            self._agent = litellm
            self._system_prompt = self.prompt

        return self._agent

    def _reverse_roles(self, messages: list[dict]) -> list[dict]:
        """Reverse user/assistant roles in messages so persona sees conversation from user's perspective."""
        role_mapping = {
            "user": "assistant",
            "assistant": "user",
            "system": "system"
        }

        return [
            {**msg, "role": role_mapping.get(msg["role"], msg["role"])}
            for msg in messages
        ]

    async def ask(self, messages: list[Turn], context: str) -> str:
        """
        Generate a user message based on conversation history and scenario context.

        Args:
            messages: List of conversation turns (history)
            context: Scenario description/context

        Returns:
            Generated user message as a string
        """
        # Build complete message list with proper role reversal structure
        litellm_messages = [
            {
                "role": "system",
                "content": f"""
You are simulating a human user in a conversation with an AI assistant. Your role is to generate realistic user messages that would naturally occur in this scenario.

SCENARIO: {context}

PERSONA: {self.prompt}

INSTRUCTIONS:
- You are acting as a user, NOT as an assistant
- Generate natural, human-like user messages (questions, requests, responses)
- Keep messages conversational and realistic
- Stay focused on the scenario context
- Do NOT provide answers or advice - only ask questions or make requests
- End your response after generating the user message - do not continue the conversation

Remember: You are the USER, not the assistant. Generate user messages only.
"""
            },
            {"role": "assistant", "content": "Hello, how can I help you today?"},
            *[{"role": turn.role.value, "content": turn.content} for turn in messages]
        ]

        # Apply role reversal to the entire message list (like scenario does)
        # This is crucial because LLM models are biased to always be the assistant
        litellm_messages = self._reverse_roles(litellm_messages)

        # Use LiteLLM for completion
        litellm_client = self._get_agent()
        response = await litellm_client.acompletion(
            model=self.model,
            messages=litellm_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        return response.choices[0].message.content
