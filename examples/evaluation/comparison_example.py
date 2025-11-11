"""Comparison example: Simple agent vs LLM agent with short conversations."""

import asyncio

from turnwise import (
    AgentWrapper,
    ConversationLengthMetric,
    Evaluator,
    LLMAgent,
    Persona,
    ResponseRelevanceMetric,
    Scene,
)


def simple_help_agent(user_input: str) -> str:
    """Simple rule-based help agent."""
    if "help" in user_input.lower():
        return "I can help you with basic tasks."
    elif "time" in user_input.lower():
        return "It's currently 3:00 PM."
    elif "weather" in user_input.lower():
        return "The weather is nice today."
    else:
        return "I'm not sure how to help with that."


async def test_agent(agent, agent_name, max_turns=4):
    """Test an agent with a short conversation."""
    print(f"🤖 Testing {agent_name}")
    print("-" * 30)

    persona = Persona(
        prompt="You are a user asking for help. Keep questions short and simple.",
        model="gpt-4o-mini",
        temperature=0.5
    )

    scene = Scene(
        name=f"{agent_name.lower().replace(' ', '_')}_test",
        description="User asks for help with various tasks",
        agent=agent,
        persona=persona,
        max_turns=max_turns,
        log_conversation=True
    )

    try:
        conversation = await scene.run()

        # Evaluate
        evaluator = Evaluator(metrics=[ConversationLengthMetric(), ResponseRelevanceMetric()])
        report = evaluator.run(conversation)

        print(f"\n📊 {agent_name} Score: {report.overall_score:.2f}")
        print()
    except Exception as e:
        print(f"❌ Error during {agent_name} simulation: {e}")
        if "LLM" in agent_name:
            print("   Make sure your OPENAI_API_KEY is set and you have API credits.")


async def main():
    """Compare simple agent vs LLM agent."""
    print("⚖️  Agent Comparison Test")
    print("=" * 40)
    print()

    # Test simple agent
    simple_agent = AgentWrapper(simple_help_agent)
    await test_agent(simple_agent, "Simple Agent")

    # Test LLM agent
    llm_agent = LLMAgent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful assistant. Give short, useful responses.",
        temperature=0.5,
        max_tokens=80
    )
    await test_agent(llm_agent, "LLM Agent")

    print("✅ Comparison complete!")


if __name__ == "__main__":
    asyncio.run(main())

