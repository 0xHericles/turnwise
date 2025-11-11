"""Customer service example with short conversation."""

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
    """Customer service example with short conversation."""
    print("🎧 Customer Service Example")
    print("=" * 40)

    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a customer service representative. Be helpful and concise.",
        temperature=0.4,
        max_tokens=100
    )

    persona = Persona(
        prompt="You are a customer with a problem. Be direct and specific about your issue.",
        model="gpt-4o-mini",
        temperature=0.7
    )

    scene = Scene(
        name="customer_service",
        description="Customer contacts support with an issue",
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
