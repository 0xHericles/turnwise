#!/usr/bin/env python3
"""
Smoke test to verify the package can be imported and basic functionality works.
This test runs against the built wheel/source distribution to ensure nothing is missing.
"""

import sys
import traceback


def test_import():
    """Test that the package can be imported."""
    try:
        import turnwise
        print(f"✓ Successfully imported turnwise version {turnwise.__version__}")
        return True
    except Exception as e:
        print(f"✗ Failed to import turnwise: {e}")
        traceback.print_exc()
        return False


def test_cli():
    """Test that the CLI can be imported and basic commands work."""
    try:
        from turnwise.cli.main import cli
        print("✓ CLI module imported successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to import CLI: {e}")
        traceback.print_exc()
        return False


def test_core_modules():
    """Test that core modules can be imported."""
    try:
        from turnwise.core.evaluator import Evaluator
        from turnwise.data.types import Turn, Conversation, Role
        from turnwise.data.dataset import ConversationDataset
        print("✓ Core modules imported successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to import core modules: {e}")
        traceback.print_exc()
        return False


def test_metrics():
    """Test that metrics can be imported."""
    try:
        from turnwise.metrics.conversation.length import ConversationLengthMetric
        from turnwise.metrics.conversation.coherence import ConversationCoherenceMetric
        from turnwise.metrics.relevance.response_relevance import ResponseRelevanceMetric
        print("✓ Metrics imported successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to import metrics: {e}")
        traceback.print_exc()
        return False


def test_basic_functionality():
    """Test basic functionality without external dependencies."""
    try:
        from turnwise.data.types import Turn, Conversation, Role
        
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
        return True
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        traceback.print_exc()
        return False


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
