"""Example demonstrating Turnwise Scene functionality with LLM agent."""

import asyncio

from turnwise import Evaluator, LLMAgent, Persona, Scene


async def main():
    """Run a scene simulation and evaluation."""

    # Create an LLM agent
    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful AI assistant. Provide clear, useful responses to user questions.",
        temperature=0.7
    )

    # Create a persona (user simulator)
    persona = Persona(
        prompt="You are a helpful user testing an AI assistant. Be friendly and ask for help with various tasks.",
        model="gpt-4o-mini",
        temperature=0.7
    )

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

    # Run the scene with live logging
    conversation = await scene.run()

    print(f"\n📝 Generated conversation with {len(conversation.turns)} turns:")
    print("=" * 50)

    for i, turn in enumerate(conversation.turns, 1):
        role_emoji = "👤" if turn.role.value == "user" else "🤖"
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
