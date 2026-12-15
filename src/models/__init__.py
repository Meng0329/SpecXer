"""Model registry. Every model returns (mu, var) with var > 0.

forward(x, cov=None): x (B, 3450) per-pixel standardized flux; cov optional
(B, K) standardized exogenous covariates (used by TimeXer transfer).
"""
from .specte import SpecTE
from .starnet import StarNet
from .srsnet import SRSNet
from .timemixer import TimeMixerNet
from .timexer import TimeXerNet, TimeXerMS, TimeXerMSLocal
from .sst import SSTNet
from .kairos import KairosSpec
from .mixlinear import MixLinearSpec
from .pamod import PAModSpec
from .rvalign import RVAlignNet
from .stargru import StarGRUNet

REGISTRY = {
    "specte": SpecTE,
    "starnet": StarNet,
    "srsnet": SRSNet,
    "timemixer": TimeMixerNet,
    "timexer": TimeXerNet,
    "timexer_ms": TimeXerMS,
    "timexer_ms2": TimeXerMSLocal,
    "sst": SSTNet,
    "kairos": KairosSpec,
    "mixlinear": MixLinearSpec,
    "pamod": PAModSpec,
    "rvalign": RVAlignNet,
    "stargru": StarGRUNet,
}


def build_model(name: str, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
