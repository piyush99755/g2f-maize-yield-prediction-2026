"""Phase 6 modeling baselines using lazy PEP 562 exports for pre-import thread limiting."""

from __future__ import annotations

from typing import Any

_BASELINES_EXPORTS = {
    "HistoricalRawHybridMeanModel",
    "HistoricalCenteredHybridMeanModel",
}

_RIDGE_EXPORTS = {
    "DEFAULT_ALPHA_GRID",
    "GenomicRidgeModel",
    "TrainingTargetBundle",
    "aggregate_training_targets_by_hybrid",
    "prepare_training_target_bundle",
    "select_ridge_alpha_nested",
}

__all__ = sorted(_BASELINES_EXPORTS | _RIDGE_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _BASELINES_EXPORTS:
        from src.models import baselines

        return getattr(baselines, name)
    if name in _RIDGE_EXPORTS:
        from src.models import genomic_ridge

        return getattr(genomic_ridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
