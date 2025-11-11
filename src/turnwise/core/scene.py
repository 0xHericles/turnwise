"""Scene implementation for autonomous conversation simulation."""

from dataclasses import dataclass, field
from typing import Any

from ..data.types import Conversation, Role, Turn
from .agent import BaseAgent
from .persona import Persona


@dataclass
class Scene:
    """
    A scene that orchestrates autonomous conversations between an agent and persona.

    The scene runs completely autonomously, alternating between persona (user) and
    agent (assistant) turns until max_turns is reached.
    """

    name: str
    description: str
    agent: BaseAgent
    persona: Persona
    max_turns: int = 10
    metadata: dict[str, Any] = field(default_factory=dict)
    log_conversation: bool = False

    async def run(self) -> Conversation:
        """
        Run the scene and generate a complete conversation.

        Returns:
            Conversation object containing all turns
        """
        messages: list[Turn] = []

        for turn_num in range(self.max_turns):
            if turn_num % 2 == 0:
                # Persona (user) turn
                if self.log_conversation:
                    print("🤖 Persona generating user message...")
                content = await self.persona.ask(messages, self.description)
                turn = Turn(role=Role.USER, content=content)
                if self.log_conversation:
                    print(f"👤 USER: {content}")
            else:
                # Agent (assistant) turn
                if self.log_conversation:
                    print("🤖 Agent generating response...")
                content = await self.agent.ask(messages)
                turn = Turn(role=Role.ASSISTANT, content=content)
                if self.log_conversation:
                    print(f"🤖 ASSISTANT: {content}")

            messages.append(turn)

            if self.log_conversation:
                print("-" * 50)

        return Conversation(turns=messages, metadata=self.metadata)
