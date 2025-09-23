# Turnwise

A modern Python library for evaluating multi-turn chatbot conversations. Turnwise provides a declarative and lightweight approach to testing conversational AI systems with composable metrics and structured evaluation results.

## Features

- **Multi-turn Conversation Support**: Evaluate complete conversation flows, not just single interactions
- **Composable Metrics**: Mix and match evaluation metrics to create custom evaluation suites
- **Declarative API**: Define conversations and metrics, then evaluate with a simple function call
- **Structured Results**: Get detailed, structured evaluation reports with scores and pass/fail status
- **Batch Evaluation**: Evaluate multiple conversations at once with summary statistics
- **Dataset Management**: Organize and filter conversation datasets for evaluation
- **CLI Interface**: Run evaluations from the command line
- **Extensible**: Easy to create custom metrics for specific use cases

## Installation

```bash
pip install turnwise
```

## Quick Start

### Basic Usage

```python
from turnwise import (
    Turn, Conversation, Role,
    ConversationLengthMetric, TurnAlternationMetric, 
    ResponseRelevanceMetric, ConversationCoherenceMetric,
    evaluate
)

# Create a conversation
conversation = Conversation(
    turns=[
        Turn(role=Role.USER, content="What is machine learning?"),
        Turn(role=Role.ASSISTANT, content="Machine learning is a subset of AI that enables computers to learn from data."),
        Turn(role=Role.USER, content="Can you give me an example?"),
        Turn(role=Role.ASSISTANT, content="Sure! Image recognition is a common example of machine learning.")
    ]
)

# Define evaluation metrics
metrics = [
    ConversationLengthMetric(min_turns=2, max_turns=10),
    TurnAlternationMetric(threshold=0.8),
    ResponseRelevanceMetric(threshold=0.6),
    ConversationCoherenceMetric(threshold=0.7)
]

# Evaluate the conversation
report = evaluate(conversation, metrics)

print(f"Overall Score: {report.overall_score:.3f}")
print(f"Status: {'PASSED' if report.passed else 'FAILED'}")

for result in report.results:
    status = "✓" if result.passed else "✗"
    print(f"{status} {result.metric_name}: {result.score:.3f}")
```

### Batch Evaluation

```python
from turnwise import evaluate_batch, create_summary_report

# Evaluate multiple conversations
reports = evaluate_batch(conversations, metrics)

# Create summary report
summary = create_summary_report(reports)
print(f"Overall Pass Rate: {summary['overall_pass_rate']:.1%}")
```

### Dataset Management

```python
from turnwise import ConversationDataset, create_conversation_from_dicts

# Create dataset from conversation data
conversation_data = [
    {
        "turns": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ],
        "metadata": {"session_id": "001"}
    }
]

conversations = [create_conversation_from_dicts(conv["turns"], conv.get("metadata")) 
                for conv in conversation_data]
dataset = ConversationDataset(conversations)

# Filter conversations
short_conversations = dataset.filter_by_length(min_turns=1, max_turns=3)
```

## Built-in Metrics

### ConversationLengthMetric
Evaluates if conversations have appropriate length.

```python
ConversationLengthMetric(min_turns=1, max_turns=20, threshold=0.5)
```

### TurnAlternationMetric
Ensures turns properly alternate between user and assistant.

```python
TurnAlternationMetric(threshold=0.8)
```

### ResponseRelevanceMetric
Evaluates if assistant responses are relevant to user inputs.

```python
ResponseRelevanceMetric(threshold=0.6)
```

### ConversationCoherenceMetric
Evaluates overall conversation coherence and flow.

```python
ConversationCoherenceMetric(threshold=0.7)
```

## Command Line Interface

### Evaluate a single conversation

```bash
turnwise evaluate-file conversation.json --metrics length alternation relevance
```

### Batch evaluate multiple conversations

```bash
turnwise batch-evaluate conversations.json --output results.json --format json
```

### Conversation JSON format

```json
{
  "turns": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"}
  ],
  "metadata": {"session_id": "001"}
}
```

For batch evaluation, use an array of conversation objects:

```json
[
  {
    "turns": [{"role": "user", "content": "Hello"}],
    "metadata": {"session_id": "001"}
  },
  {
    "turns": [{"role": "user", "content": "Hi"}],
    "metadata": {"session_id": "002"}
  }
]
```

## Creating Custom Metrics

```python
from turnwise import Metric, EvaluationResult

class CustomMetric(Metric):
    def __init__(self, name="custom_metric", threshold=0.5):
        super().__init__(name, threshold)
    
    def evaluate(self, conversation):
        # Your evaluation logic here
        score = 0.8  # Calculate your score
        details = {"custom_info": "value"}
        
        return self._create_result(score, details)
```

## Examples

See the `examples/` directory for complete examples:

- `basic_usage.py` - Simple conversation evaluation
- `batch_evaluation.py` - Batch evaluation with summary reports
- `cli_usage.py` - CLI usage example with sample data
- `llm_evaluation.py` - LLM-based evaluation example

## Development

### Setup

```bash
git clone https://github.com/your-username/turnwise.git
cd turnwise
pip install -e .
```

### Running Tests

```bash
pytest
```

### Code Quality

```bash
ruff check .
ruff format .
mypy src/
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
