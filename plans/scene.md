# Scene Implementation Plan for Turnwise

## Overview

This document outlines the implementation plan for adding **Scene** capability to Turnwise, enabling agent simulation and testing. A Scene represents a complete conversation between an agent and a persona, which can then be evaluated using Turnwise's existing evaluation framework.

## Architecture

### Core Concepts

- **Turn** = Single message (user/assistant) in a conversation
- **Scene** = Complete conversation between agent and persona (multiple turns)
- **Agent** = The AI assistant being tested
- **Persona** = User simulation strategy
- **Evaluator** = Existing evaluation system (judges the conversation)

### Flow
1. **Scene** runs agent + persona → generates `Conversation`
2. **Evaluator** takes `Conversation` → produces `EvaluationReport`

## Implementation Plan

### Phase 1: Core Scene Infrastructure (Week 1)

#### 1.1 Create Scene Module Structure
```
src/turnwise/scene/
├── __init__.py
├── types.py          # Scene, Agent, Persona types
├── agents.py         # Agent implementations
├── personas.py       # Persona implementation
└── adapters.py       # Agent adapters for different frameworks
```

#### 1.2 Core Types (`scene/types.py`)

```python
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union, Callable
from abc import ABC, abstractmethod

@dataclass
class Scene:
    """A complete conversation scenario between an agent and persona."""
    name: str
    description: str
    agent: "Agent"
    persona: "Persona"
    max_turns: int = 10
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    async def run(self) -> "Conversation":
        """Execute the scene and return a conversation."""
        pass


class Agent(ABC):
    """Abstract base class for agents being tested."""
    
    @abstractmethod
    async def ask(self, messages: List["Turn"]) -> str:
        """Generate response based on conversation history."""
        pass
    
    @property
    def name(self) -> str:
        return self.__class__.__name__

class Persona(Agent):
    """Persona that simulates user behavior - inherits from Agent."""
    
    @abstractmethod
    async def ask(self, messages: List["Turn"], context: str) -> str:
        """Generate user message based on conversation history and scenario context."""
        pass
```

#### 1.3 Scene Implementation

```python
# In scene/types.py - Scene class with run method
@dataclass
class Scene:
    """A complete conversation scenario between an agent and persona."""
    name: str
    description: str
    agent: "Agent"
    persona: "Persona"
    max_turns: int = 10
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    async def run(self) -> "Conversation":
        """Execute the scene and return a conversation."""
        messages = []
        
        # Scene is 100% autonomous - alternate between user and assistant
        for turn_num in range(self.max_turns):
            if turn_num % 2 == 0:
                # User turn - always generated from persona
                content = await self.persona.ask(messages, self.description)
                turn = Turn(role=Role.USER, content=content)
            else:
                # Assistant turn - generated from agent
                content = await self.agent.ask(messages)
                turn = Turn(role=Role.ASSISTANT, content=content)
            
            messages.append(turn)
        
        return Conversation(turns=messages)
```

### Phase 2: Agent Implementations (Week 2)

#### 2.1 Base Agent Adapters (`scene/adapters.py`)

```python
class AgentWrapper(Agent):
    """Wrap a simple function as an agent."""
    
    def __init__(self, func: Callable[[str], str], name: str = "AgentWrapper"):
        self.func = func
        self._name = name
    
    async def ask(self, messages: List[Turn]) -> str:
        last_user_turn = next((t for t in reversed(messages) if t.role == Role.USER), None)
        if not last_user_turn:
            return "I'm ready to help!"
        return self.func(last_user_turn.content)


class LangChainAgent(Agent):
    """LangChain agent adapter."""
    
    def __init__(self, chain, name: str = "LangChainAgent"):
        self.chain = chain
        self._name = name
    
    async def ask(self, messages: List[Turn]) -> str:
        # Convert to LangChain format
        messages = []
        for turn in messages:
            messages.append({"role": turn.role.value, "content": turn.content})
        
        result = await self.chain.ainvoke({"messages": messages})
        return result.content
```

#### 2.2 Persona Implementation (`scene/personas.py`)

```python
class Persona(Agent):
    """Persona that simulates user behavior - based on scenario's UserSimulatorAgent."""
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        prompt: str = None,
        temperature: float = 0.0,
        max_tokens: int = None,
        name: str = "Persona"
    ):
        self.model = model
        self.prompt = prompt or """
<role>
You are pretending to be a user, you are testing an AI Agent based on a scenario.
Approach this naturally, as a human user would, with very short inputs, few words, all lowercase, imperative, not periods, like when they google or talk to chatgpt.
</role>

<goal>
Your goal is to interact with the Agent Under Test as if you were a human user to see if it can complete the scenario successfully.
</goal>

<rules>
- DO NOT carry over any requests yourself, YOU ARE NOT the assistant today, you are the user, send the user message and just STOP.
</rules>
"""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._name = name
        self._agent = None
    
    def _get_agent(self):
        if self._agent is None:
            import litellm
            # LiteLLM handles all model providers automatically
            self._agent = litellm
            self._system_prompt = self.prompt
        
        return self._agent
    
    async def ask(self, messages: List[Turn], context: str) -> str:
        # Build messages like scenario's UserSimulatorAgent
        litellm_messages = [
            {
                "role": "system",
                "content": f"{self.prompt}\n\n<scenario>\n{context}\n</scenario>"
            },
            {"role": "assistant", "content": "Hello, how can I help you today?"},
            *[{"role": turn.role.value, "content": turn.content} for turn in messages]
        ]
        
        # Use role reversal like scenario does
        from scenario._utils.utils import reverse_roles
        litellm_messages = reverse_roles(litellm_messages)
        
        # Use LiteLLM for completion
        litellm_client = self._get_agent()
        response = await litellm_client.acompletion(
            model=self.model,
            messages=litellm_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return response.choices[0].message.content
```

### Phase 3: Integration with Existing Evaluation (Week 3)

#### 3.1 Scene + Evaluator Integration

```python
# In main turnwise/__init__.py
from .scene import Scene, Agent, Persona, AgentWrapper, LangChainAgent
from .core import Evaluator  # Existing evaluator

# Simple integration - Scene.run() returns Conversation
# Evaluator.run() takes Conversation and returns EvaluationReport
```

### Phase 4: Documentation and Examples (Week 4)

#### 4.1 Usage Examples

```python
# Basic usage
scene = Scene(
    name="python_help",
    description="User asks for help with Python programming",
    agent=AgentWrapper(my_agent),
    persona=Persona(model="gpt-4o-mini", prompt="You are a Python beginner"),
    max_turns=6
)

# Run scene
conversation = await scene.run()

# Evaluate with existing evaluator
evaluator = Evaluator(metrics=[ConversationLengthMetric(), ResponseRelevanceMetric()])
report = evaluator.run(conversation)
```

## Model Support Strategy

### LiteLLM (Chosen)
- **Pros**: More model providers, battle-tested, no need to implement clients
- **Cons**: More complex API than PydanticAI
- **Decision**: Use LiteLLM for Persona's internal model handling
- **Benefits**: Supports 100+ models out of the box, consistent with scenario library

### Agent Adapters Only
```python
class AgentWrapper(Agent):
    """Wrap a simple function as an agent."""
    pass

class LangChainAgent(Agent):
    """LangChain agent adapter."""
    pass

class LiteLLMAgent(Agent):
    """Wrap LiteLLM as an agent for direct LLM usage."""
    
    def __init__(self, model: str, **kwargs):
        self.model = model
        self.kwargs = kwargs
    
    async def ask(self, messages: List[Turn]) -> str:
        import litellm
        
        litellm_messages = [{"role": turn.role.value, "content": turn.content} for turn in messages]
        response = await litellm.acompletion(
            model=self.model,
            messages=litellm_messages,
            **self.kwargs
        )
        return response.choices[0].message.content

class CustomAgent(Agent):
    """Users implement their own agents."""
    pass
```

## API Examples

### Basic Usage
```python
from turnwise import Scene, AgentWrapper, Persona, Evaluator

# Simple function agent
def my_agent(user_input: str) -> str:
    return f"I understand: {user_input}"

# Create scene - 100% autonomous
scene = Scene(
    name="basic_test",
    description="User asks for help with Python programming",
    agent=AgentWrapper(my_agent),
    persona=Persona(prompt="You are a Python beginner who asks clear questions"),
    max_turns=6  # 3 user turns, 3 assistant turns
)

# Run scene - all user messages generated from persona
conversation = await scene.run()

# Evaluate
evaluator = Evaluator(metrics=[ConversationLengthMetric(), ResponseRelevanceMetric()])
report = evaluator.run(conversation)

print(f"Test {'PASSED' if report.passed else 'FAILED'}")
```

### Advanced Usage
```python
# LangChain agent adapter
agent = LangChainAgent(my_langchain_chain)

# Custom persona
persona = Persona(
    model="gpt-4o-mini",
    prompt="You are a technical user who asks detailed questions about Python"
)

# Complex scene - fully autonomous
scene = Scene(
    name="python_expert_test",
    description="User needs help with advanced Python concepts like decorators and metaclasses",
    agent=agent,
    persona=persona,
    max_turns=8  # 4 user turns, 4 assistant turns
)

# Run and evaluate
conversation = await scene.run()
evaluator = Evaluator(metrics=[
    ConversationLengthMetric(min_turns=6),
    ResponseRelevanceMetric(threshold=0.8),
    ResponseHelpfulnessMetric()
])
report = evaluator.run(conversation)
```

## Migration Strategy

### Phase 1: Add Scene alongside existing evaluation
- No breaking changes to existing API
- Scene functionality is additive

### Phase 2: Update documentation and examples
- Show both evaluation-only and simulation workflows
- Provide migration guides

### Phase 3: Consider deprecation warnings
- If any APIs need to change, provide clear migration path

## Testing Strategy

### Unit Tests
- Test individual Scene components
- Mock LLM calls for deterministic testing
- Test error handling and edge cases

### Integration Tests
- Test Scene + Evaluator integration
- Test with real LLM providers (optional)
- Test CLI functionality

### Example Tests
- Include working examples in documentation
- Test with different agent types
- Validate against real-world scenarios

## Success Metrics

1. **Simplicity**: Write a scene in 5 lines or less
2. **Performance**: Scenes run in under 30 seconds
3. **Reliability**: 99%+ scene execution success rate
4. **Flexibility**: Works with any agent implementation
5. **Integration**: Seamless integration with existing evaluation
6. **Documentation**: Complete examples and clear API docs

## Timeline

- **Week 1**: Core Scene infrastructure and types
- **Week 2**: Agent and Persona implementations
- **Week 3**: Integration with existing evaluation system
- **Week 4**: CLI integration and documentation

## Future Enhancements

- **Multi-agent scenes**: Test multiple agents interacting
- **Scene templates**: Pre-built scene templates for common use cases
- **Scene validation**: Validate scenes before execution
- **Scene metrics**: Specialized metrics for scene evaluation
- **Scene visualization**: Better debugging and analysis tools
- **Scene datasets**: Collections of scenes for benchmarking

---

This plan provides a comprehensive roadmap for implementing Scene capability in Turnwise while maintaining compatibility with the existing evaluation framework and leveraging the current PydanticAI-based architecture.
