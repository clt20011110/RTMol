"""Fixed Captioner (molecule-to-text) round-trip reward module.

Replaces the broken per-step TP=8 vLLM re-instantiation with concurrent HTTP calls
to a persistent frozen Generator vLLM server (temperature=0.0, zero OOM), adds
an Anti-SMILES-Leakage guard, and uses the true multi-fingerprint reward from Paper Eq. (7)-(8).
"""

from .rtmol_reward import (
    compute_generator_metrics,
    compute_score,
    compute_scores,
    is_smiles_leaked,
)

__all__ = ["compute_generator_metrics", "compute_score", "compute_scores", "is_smiles_leaked"]
