#!/usr/bin/env python3
"""
Smoke test to verify the package can be imported and basic functionality works.
This test runs against the built wheel/source distribution to ensure nothing is missing.
"""

import sys


def test_import():
    """Test that the package can be imported."""
    import turnwise
    print(f"✓ Successfully imported turnwise version {turnwise.__version__}")
    assert turnwise.__version__ is not None


def test_cli():
    """Test that the CLI can be imported and basic commands work."""
    from turnwise.cli import cli
    print("✓ CLI module imported successfully")
    assert cli is not None


def test_core_modules():
    """Test that core modules can be imported."""
    from turnwise.config import config
    from turnwise.core import Evaluator
    from turnwise.data.types import Conversation, Role, Turn
    print("✓ Core modules imported successfully")
    assert Evaluator is not None
    assert Conversation is not None
    assert Role is not None
    assert Turn is not None
    assert config is not None


def test_metrics():
    """Test that metrics can be imported."""
    from turnwise.metrics import (
        ConversationCoherenceMetric,
        ConversationLengthMetric,
        ResponseRelevanceMetric,
    )
    print("✓ Metrics imported successfully")
    assert ConversationLengthMetric is not None
    assert ResponseRelevanceMetric is not None
    assert ConversationCoherenceMetric is not None


def test_basic_functionality():
    """Test basic functionality without external dependencies."""
    from turnwise.data.types import Conversation, Role, Turn

    # Create a simple conversation
    conversation = Conversation(
        turns=[
            Turn(role=Role.USER, content="Hello"),
            Turn(role=Role.ASSISTANT, content="Hi there!")
        ]
    )

    # Test conversation properties
    assert len(conversation.turns) == 2
    assert conversation.turns[0].role == Role.USER
    assert conversation.turns[1].role == Role.ASSISTANT

    print("✓ Basic functionality works")


def main():
    """Run all smoke tests."""
    print("Running smoke tests for turnwise package...")
    print("=" * 50)

    tests = [
        test_import,
        test_cli,
        test_core_modules,
        test_metrics,
        test_basic_functionality,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print("=" * 50)
    print(f"Smoke tests completed: {passed}/{total} passed")

    if passed == total:
        print("✓ All smoke tests passed!")
        return 0
    else:
        print("✗ Some smoke tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
