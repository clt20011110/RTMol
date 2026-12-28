"""Fixed Generator (text-to-molecule) reward module.

Delegates to the unified multi-fingerprint reward in rtmol_reward.py
(MACCS + RDKit + Morgan r=2 Tanimoto + validity + connectivity & isomeric exact match),
matching Paper Eq. (7)-(8).
"""

from .rtmol_reward import (
    compute_generator_metrics,
    compute_score,
    compute_scores,
)

__all__ = ["compute_generator_metrics", "compute_score", "compute_scores"]
