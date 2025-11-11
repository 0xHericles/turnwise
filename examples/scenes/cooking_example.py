"""Cooking assistant example with short conversation."""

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
    """Cooking assistant example with short conversation."""
    print("🍳 Cooking Assistant Example")
    print("=" * 40)

    agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a cooking assistant. Provide quick, practical cooking tips.",
        temperature=0.7,
        max_tokens=150
    )

    persona = Persona(
        prompt=("You're a 30-year-old woman living in New York City."
                "You're trying to make a meal for yourself and your husband."
                "He likes spicy food, and you're not sure what to make."),
        model="gpt-4o-mini",
        temperature=0.8
    )

    scene = Scene(
        name="cooking_help",
        description="User asks for cooking advice",
        agent=agent,
        persona=persona,
        max_turns=10,
        log_conversation=True
    )

    conversation = await scene.run()

    # Evaluate
    evaluator = Evaluator(metrics=[ConversationLengthMetric(), ResponseRelevanceMetric()])
    report = evaluator.run(conversation)
    print(f"\n📊 Score: {report.overall_score:.2f}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
