"""Programming help example with short conversation."""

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
    """Programming help example with short conversation."""
    print("💻 Programming Help Example")
    print("=" * 40)

    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful programming tutor. Give concise, practical answers.",
        temperature=0.3,
        max_tokens=200
    )

    persona = Persona(
        prompt="You are a beginner programmer asking for help. Keep questions specific and short.",
        model="gpt-4o-mini",
        temperature=0.6
    )

    scene = Scene(
        name="coding_help",
        description="User asks for programming help",
        agent=agent,
        persona=persona,
        max_turns=6,
        log_conversation=True
    )

    try:
        conversation = await scene.run()

        # Evaluate
        evaluator = Evaluator(metrics=[ConversationLengthMetric(), ResponseRelevanceMetric()])
        report = evaluator.run(conversation)
        print(f"\n📊 Score: {report.overall_score:.2f}")
        print()
    except Exception as e:
        print(f"❌ Error during scene simulation: {e}")
        print("   Make sure your OPENAI_API_KEY is set and you have API credits.")


if __name__ == "__main__":
    asyncio.run(main())
