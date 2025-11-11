"""Simple example demonstrating Turnwise Scene functionality without API calls."""

import asyncio

from turnwise import AgentWrapper, Evaluator, Role, Scene


def simple_agent(user_input: str) -> str:
    """A simple function-based agent for demonstration."""
    if "hello" in user_input.lower():
        return "Hello! How can I help you today?"
    elif "help" in user_input.lower():
        return "I'm here to assist you. What do you need help with?"
    elif "bye" in user_input.lower():
        return "Goodbye! Have a great day!"
    else:
        return f"I understand you said: {user_input}. How can I help you further?"


class MockPersona(AgentWrapper):
    """Mock persona that generates predictable user messages."""

    def __init__(self):
        def mock_user_response(user_input: str) -> str:
            if not user_input or "hello" in user_input.lower():
                return "hi, can you help me with something?"
            elif "help" in user_input.lower():
                return "i need help with python programming"
            elif "python" in user_input.lower():
                return "thanks! can you also help with data analysis?"
            else:
                return "that's helpful, thanks!"

        super().__init__(mock_user_response)

    async def ask(self, messages, context: str) -> str:
        """Generate a user message based on conversation history."""
        # Simple logic: if no messages, start with hello
        if not messages:
            return "hello"

        # Get the last assistant message
        last_assistant = None
        for turn in reversed(messages):
            if turn.role == Role.ASSISTANT:
                last_assistant = turn.content
                break

        # Generate response based on last assistant message
        if not last_assistant:
            return "hello"
        elif "hello" in last_assistant.lower():
            return "hi, can you help me with something?"
        elif "help" in last_assistant.lower():
            return "i need help with python programming"
        elif "python" in last_assistant.lower():
            return "thanks! can you also help with data analysis?"
        else:
            return "that's helpful, thanks!"


async def main():
    """Run a scene simulation and evaluation."""

    # Create a simple agent
    agent = AgentWrapper(simple_agent)

    # Create a mock persona (no API calls needed)
    persona = MockPersona()

    # Create a scene with live logging enabled
    scene = Scene(
        name="helpful_assistant_test",
        description="User asks for help with various tasks and the assistant should be helpful and friendly",
        agent=agent,
        persona=persona,
        max_turns=6,
        log_conversation=True
    )

    print("🎬 Running scene simulation with live logging...")
    print("=" * 50)

    # Run the scene
    conversation = await scene.run()

    print(f"\n📝 Generated conversation with {len(conversation.turns)} turns:")
    print("=" * 50)

    for i, turn in enumerate(conversation.turns, 1):
        role_emoji = "👤" if turn.role == Role.USER else "🤖"
        print(f"Turn {i} {role_emoji} {turn.role.value.upper()}: {turn.content}")

    print("\n🔍 Running evaluation...")

    # Evaluate the conversation with some basic metrics
    from turnwise import ConversationLengthMetric, ResponseRelevanceMetric
    evaluator = Evaluator(metrics=[
        ConversationLengthMetric(),
        ResponseRelevanceMetric()
    ])
    report = evaluator.run(conversation)

    print("\n📊 Evaluation Results:")
    print(f"Overall Score: {report.overall_score:.2f}")
    print(f"Metrics evaluated: {len(report.results)}")

    for result in report.results:
        print(f"  - {result.metric_name}: {result.score:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
