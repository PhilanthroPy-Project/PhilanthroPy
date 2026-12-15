"""
philanthropy.inspection
========================
Model-agnostic interpretability helpers for donor-scoring estimators.
"""

from ._drift import compare_to_training
from ._explain import explain_donor_scores
from ._importance import donor_feature_importance

__all__ = [
    "compare_to_training",
    "donor_feature_importance",
    "explain_donor_scores",
]