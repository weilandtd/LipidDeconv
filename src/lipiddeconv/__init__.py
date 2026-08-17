"""LipidDeconv: forward model and inference for 13C labeling of intact lipids.

An intact lipid's mass isotopologue distribution (MID) is the convolution of
its tails (built from acetyl-CoA units) and its head group (an arbitrary
labeled pool). See ``lipiddeconv.model`` for the forward model and
``lipiddeconv.infer`` for fitting it to LC/MS data.
"""

from lipiddeconv.infer import FitConfig, FitResult, bootstrap_fit, fit
from lipiddeconv.io import (
    Dataset,
    load_elmaven_wide,
    load_long_format,
    load_wide_isotopologue,
)
from lipiddeconv.mid import (
    conv_power,
    convolve,
    delta,
    normalize,
    pad,
    single_carbon_marginal,
)
from lipiddeconv.model import (
    acetyl_chain_mid,
    lipid_mid,
    tail_mid,
)
from lipiddeconv.spec import LipidSpec, parse_lipid_name

__all__ = [
    "Dataset",
    "FitConfig",
    "FitResult",
    "LipidSpec",
    "acetyl_chain_mid",
    "bootstrap_fit",
    "conv_power",
    "convolve",
    "delta",
    "fit",
    "lipid_mid",
    "load_elmaven_wide",
    "load_long_format",
    "load_wide_isotopologue",
    "normalize",
    "pad",
    "parse_lipid_name",
    "single_carbon_marginal",
    "tail_mid",
]
