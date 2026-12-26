import importlib.metadata

from ._distribution import (
    BinomialDistribution,
    ExponentialDispersionModel,
    GammaDistribution,
    GeneralizedHyperbolicSecant,
    InverseGaussianDistribution,
    NegativeBinomialDistribution,
    NormalDistribution,
    PoissonDistribution,
    TweedieDistribution,
)
from ._gam import GeneralizedAdditiveRegressor
from ._glm import GeneralizedLinearRegressor, get_family, get_link
from ._glm_cv import GeneralizedLinearRegressorCV
from ._link import CloglogLink, IdentityLink, Link, LogitLink, LogLink, TweedieLink
from ._smooth import basis_and_penalty

try:
    __version__ = importlib.metadata.distribution(__name__).version
except Exception:
    __version__ = "unknown"

__all__ = [
    "BinomialDistribution",
    "ExponentialDispersionModel",
    "GammaDistribution",
    "GeneralizedHyperbolicSecant",
    "InverseGaussianDistribution",
    "NormalDistribution",
    "PoissonDistribution",
    "TweedieDistribution",
    "NegativeBinomialDistribution",
    "IdentityLink",
    "Link",
    "LogitLink",
    "LogLink",
    "TweedieLink",
    "CloglogLink",
    "GeneralizedLinearRegressor",
    "GeneralizedLinearRegressorCV",
    "GeneralizedAdditiveRegressor",
    "basis_and_penalty",
    "get_family",
    "get_link",
]
