"""Tests for Scene functionality."""

from unittest.mock import AsyncMock

import pytest

from turnwise import AgentWrapper, Conversation, Persona, Role, Scene, Turn


class MockAgent(AgentWrapper):
    """Mock agent for testing."""

    def __init__(self):
        super().__init__(lambda x: f"Mock response to: {x}")


@pytest.mark.asyncio
async def test_scene_basic_functionality():
    """Test basic scene functionality with mock components."""

    # Create mock agent and persona
    agent = MockAgent()

    # Mock the persona's ask method to avoid actual LLM calls
    persona = Persona(prompt="Test persona", model="gpt-4o-mini")
    persona.ask = AsyncMock(return_value="Mock user message")

    # Create scene
    scene = Scene(
        name="test_scene",
        description="Test scenario",
        agent=agent,
        persona=persona,
        max_turns=4
    )

    # Run scene
    conversation = await scene.run()

    # Verify conversation structure
    assert isinstance(conversation, Conversation)
    assert len(conversation.turns) == 4

    # Verify turn alternation
    assert conversation.turns[0].role == Role.USER
    assert conversation.turns[1].role == Role.ASSISTANT
    assert conversation.turns[2].role == Role.USER
    assert conversation.turns[3].role == Role.ASSISTANT

    # Verify content
    assert conversation.turns[0].content == "Mock user message"
    assert "Mock response to: Mock user message" in conversation.turns[1].content


@pytest.mark.asyncio
async def test_agent_wrapper():
    """Test AgentWrapper functionality."""

    def test_func(user_input: str) -> str:
        return f"Processed: {user_input}"

    agent = AgentWrapper(test_func)

    # Test with empty messages
    result = await agent.ask([])
    assert result == "Processed: "

    # Test with messages
    messages = [Turn(role=Role.USER, content="Hello")]
    result = await agent.ask(messages)
    assert result == "Processed: Hello"


def test_scene_metadata():
    """Test scene metadata handling."""

    agent = MockAgent()
    persona = Persona(prompt="Test", model="gpt-4o-mini")

    metadata = {"test_key": "test_value"}
    scene = Scene(
        name="test",
        description="test",
        agent=agent,
        persona=persona,
        metadata=metadata
    )

    assert scene.metadata == metadata

