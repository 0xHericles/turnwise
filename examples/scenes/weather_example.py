"""Weather assistant example with short conversation."""

import asyncio

from turnwise import (
    AgentWrapper,
    ConversationLengthMetric,
    Evaluator,
    Persona,
    ResponseRelevanceMetric,
    Scene,
)


def weather_agent(user_input: str) -> str:
    """Simple weather agent for demonstration."""
    if "weather" in user_input.lower():
        return "It's sunny and 75°F today!"
    elif "rain" in user_input.lower():
        return "No rain expected today."
    else:
        return "I can help with weather information. What would you like to know?"


async def main():
    """Weather assistant example with short conversation."""
    print("🌤️  Weather Assistant Example")
    print("=" * 40)

    agent = AgentWrapper(weather_agent)
    persona = Persona(
        prompt="You are a user asking about weather. Keep questions short and simple.",
        model="gpt-4o-mini",
        temperature=0.5
    )

    scene = Scene(
        name="weather_test",
        description="User asks about weather conditions",
        agent=agent,
        persona=persona,
        max_turns=4,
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
