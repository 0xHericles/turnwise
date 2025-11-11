"""Focused example: Testing a math tutor with short, specific interactions."""

import asyncio

from turnwise import (
    ConversationLengthMetric,
    Evaluator,
    LLMAgent,
    Persona,
    ResponseRelevanceMetric,
    Scene,
)


async def math_tutor_example():
    """Test a math tutor with focused, short conversations."""
    print("🧮 Math Tutor Testing")
    print("=" * 30)

    # Create a focused math tutor agent
    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a math tutor. Give short, clear explanations with examples. Keep responses under 2 sentences.",
        temperature=0.3,
        max_tokens=100
    )

    # Create a student persona
    persona = Persona(
        prompt="You are a student struggling with math. Ask specific questions about algebra and geometry. Keep questions short.",
        model="gpt-4o-mini",
        temperature=0.6
    )

    # Create scene with short conversation
    scene = Scene(
        name="math_tutor_test",
        description="Student asks for help with math problems",
        agent=agent,
        persona=persona,
        max_turns=4,  # Very short conversation
        log_conversation=True
    )

    print("🎬 Running math tutor simulation...")
    print()

    try:
        conversation = await scene.run()

        print("\n📝 Conversation Summary:")
        print(f"Turns: {len(conversation.turns)}")
        print(f"User messages: {len([t for t in conversation.turns if t.role.value == 'user'])}")
        print(f"Assistant messages: {len([t for t in conversation.turns if t.role.value == 'assistant'])}")

        # Evaluate the conversation
        evaluator = Evaluator(metrics=[
            ConversationLengthMetric(),
            ResponseRelevanceMetric()
        ])
        report = evaluator.run(conversation)

        print("\n📊 Evaluation Results:")
        print(f"Overall Score: {report.overall_score:.2f}")
        for result in report.results:
            print(f"  - {result.metric_name}: {result.score:.2f}")
    except Exception as e:
        print(f"❌ Error during math tutor simulation: {e}")
        print("   Make sure your OPENAI_API_KEY is set and you have API credits.")


async def main():
    """Run the focused math tutor example."""
    await math_tutor_example()


if __name__ == "__main__":
    asyncio.run(main())

