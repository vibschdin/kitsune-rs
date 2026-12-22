"""High-performance Rust implementation of Kitsune (AfterImage + KitNET)."""

from __future__ import annotations

from . import compat
from ._kitsune_rs import (
    CorClust,
    DenoisingAutoencoder,
    FeatureExtractor,
    IncStatDB,
    KitNET,
    Kitsune,
    LogNormalCalibrator,
    NetStat,
    __version__,
)
from .compat import FE, corClust, dA, dA_params, incStatDB, netStat

__all__ = [
    "FE",
    "CorClust",
    "DenoisingAutoencoder",
    "FeatureExtractor",
    "IncStatDB",
    "KitNET",
    "Kitsune",
    "LogNormalCalibrator",
    "NetStat",
    "__version__",
    "compat",
    "corClust",
    "dA",
    "dA_params",
    "incStatDB",
    "netStat",
]
