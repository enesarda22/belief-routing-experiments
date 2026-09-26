"""Theory quantities used as fixed predictions in empirical checks."""

from .stationary import (
    belief_spectrum,
    exponential_kernel,
    optimal_attention_window,
    optimal_ssm_decays,
    symmetric_square_root,
    uniform_kernel,
)

__all__ = [
    "belief_spectrum",
    "exponential_kernel",
    "optimal_attention_window",
    "optimal_ssm_decays",
    "symmetric_square_root",
    "uniform_kernel",
]
