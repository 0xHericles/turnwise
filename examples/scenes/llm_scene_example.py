"""Example demonstrating Turnwise Scene with built-in LLM agent."""

import asyncio

from turnwise import (
    ConversationLengthMetric,
    Evaluator,
    LLMAgent,
    Persona,
    ResponseRelevanceMetric,
    Scene,
)


async def main():
    """Run a scene simulation with LLM agent and evaluation."""

    # Create an LLM agent with a helpful system prompt
    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful AI assistant that provides clear, concise, and useful responses. Always try to be helpful and address the user's specific needs.",
        temperature=0.7,
        max_tokens=500
    )

    # Create a persona (user simulator)
    persona = Persona(
        prompt="You are a curious user testing an AI assistant. Ask for help with various tasks like programming, cooking, planning, or general questions. Be specific about what you need help with.",
        model="gpt-4o-mini",
        temperature=0.8
    )

    # Create a scene with live logging enabled
    scene = Scene(
        name="llm_assistant_test",
        description="User asks for help with various tasks and the LLM assistant should provide helpful, detailed responses",
        agent=agent,
        persona=persona,
        max_turns=8,
        log_conversation=True
    )

    print("🎬 Running scene simulation with LLM agent...")
    print("=" * 50)

    try:
        # Run the scene with live logging
        conversation = await scene.run()

        print(f"\n📝 Generated conversation with {len(conversation.turns)} turns:")
        print("=" * 50)

        for i, turn in enumerate(conversation.turns, 1):
            role_emoji = "👤" if turn.role.value == "user" else "🤖"
            print(f"Turn {i} {role_emoji} {turn.role.value.upper()}: {turn.content}")

        print("\n🔍 Running evaluation...")

        # Evaluate the conversation with metrics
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

    except Exception as e:
        print(f"❌ Error during scene simulation: {e}")
        print("   Make sure your OPENAI_API_KEY is set and you have API credits.")
        print("   Also ensure the model is available and accessible.")


if __name__ == "__main__":
    asyncio.run(main())
