"""Main evaluation functions for Turnwise."""

from typing import Any

from .data.types import Conversation, EvaluationReport, EvaluationResult
from .metrics import Metric


def evaluate(
    conversation: Conversation,
    metrics: list[Metric],
    metadata: dict[str, Any] | None = None,
) -> EvaluationReport:
    """Evaluate a conversation against a list of metrics.

    Args:
        conversation: The conversation to evaluate
        metrics: List of metrics to evaluate against
        metadata: Optional metadata to include in the report

    Returns:
        EvaluationReport with all metric results and overall assessment
    """
    if not metrics:
        raise ValueError("At least one metric must be provided")

    results = []

    for metric in metrics:
        try:
            result = metric.evaluate(conversation)
            results.append(result)
        except Exception as e:
            # Create error result for failed metric
            error_result = EvaluationResult(
                metric_name=metric.name, score=0.0, passed=False, error=str(e)
            )
            results.append(error_result)

    # Calculate overall score as average of all metric scores
    valid_scores = [r.score for r in results if r.error is None]
    overall_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

    # Pass if all metrics pass
    passed = all(result.passed for result in results)

    return EvaluationReport(
        conversation=conversation,
        results=results,
        overall_score=overall_score,
        passed=passed,
        metadata=metadata,
    )


def evaluate_batch(
    conversations: list[Conversation],
    metrics: list[Metric],
    metadata: dict[str, Any] | None = None,
) -> list[EvaluationReport]:
    """Evaluate multiple conversations against a list of metrics.

    Args:
        conversations: List of conversations to evaluate
        metrics: List of metrics to evaluate against
        metadata: Optional metadata to include in reports

    Returns:
        List of EvaluationReport objects, one per conversation
    """
    if not conversations:
        raise ValueError("At least one conversation must be provided")

    if not metrics:
        raise ValueError("At least one metric must be provided")

    reports = []

    for i, conversation in enumerate(conversations):
        # Add conversation index to metadata
        conv_metadata = metadata.copy() if metadata else {}
        conv_metadata["conversation_index"] = i

        report = evaluate(conversation, metrics, conv_metadata)
        reports.append(report)

    return reports


def create_summary_report(reports: list[EvaluationReport]) -> dict[str, Any]:
    """Create a summary report from multiple evaluation reports.

    Args:
        reports: List of evaluation reports to summarize

    Returns:
        Dictionary containing summary statistics
    """
    if not reports:
        return {"error": "No reports provided"}

    total_conversations = len(reports)
    passed_conversations = sum(1 for r in reports if r.passed)

    # Collect all metric results
    all_metric_results = {}
    for report in reports:
        for result in report.results:
            metric_name = result.metric_name
            if metric_name not in all_metric_results:
                all_metric_results[metric_name] = []
            all_metric_results[metric_name].append(result)

    # Calculate per-metric statistics
    metric_stats = {}
    for metric_name, results in all_metric_results.items():
        valid_scores = [r.score for r in results if r.error is None]
        passed_count = sum(1 for r in results if r.passed)

        metric_stats[metric_name] = {
            "total_evaluations": len(results),
            "passed_evaluations": passed_count,
            "pass_rate": passed_count / len(results) if results else 0.0,
            "average_score": sum(valid_scores) / len(valid_scores)
            if valid_scores
            else 0.0,
            "min_score": min(valid_scores) if valid_scores else 0.0,
            "max_score": max(valid_scores) if valid_scores else 0.0,
            "error_count": sum(1 for r in results if r.error is not None),
        }

    # Calculate overall statistics
    all_scores = [r.overall_score for r in reports]

    summary = {
        "total_conversations": total_conversations,
        "passed_conversations": passed_conversations,
        "overall_pass_rate": passed_conversations / total_conversations,
        "average_overall_score": sum(all_scores) / len(all_scores),
        "min_overall_score": min(all_scores),
        "max_overall_score": max(all_scores),
        "metric_statistics": metric_stats,
    }

    return summary
