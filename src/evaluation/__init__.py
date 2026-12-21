"""Phase 5 evaluation metrics, rolling historical validation, and leakage prevention.

Uses lazy module attribute resolution (PEP 562) so importing lightweight entry points
such as ``src.evaluation.phase5_audit`` does not eagerly import NumPy/Pandas/SciPy
before numerical thread limits are configured.
"""

from __future__ import annotations

from typing import Any

_METRICS_EXPORTS = {
    "UNDEFINED_ENV_POLICY_NOTES",
    "EnvironmentMetricRecord",
    "EvaluationContractError",
    "EvaluationResult",
    "aggregate_fold_evaluations",
    "evaluate_predictions",
    "pearson_r_safe",
    "validate_and_align_predictions",
}

_VALIDATION_EXPORTS = {
    "PREDICTION_OUTPUT_COLUMNS",
    "LeakageViolationError",
    "Phase43AblationGuardrails",
    "RollingFoldBundle",
    "RollingFoldSpec",
    "build_inner_rolling_splits",
    "build_rolling_outer_folds",
    "classify_validation_hybrids",
    "format_model_predictions",
    "verify_fold_isolation",
    "verify_prediction_interface_isolation",
}

__all__ = sorted(_METRICS_EXPORTS | _VALIDATION_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _METRICS_EXPORTS:
        from src.evaluation import metrics

        return getattr(metrics, name)
    if name in _VALIDATION_EXPORTS:
        from src.evaluation import validation

        return getattr(validation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
