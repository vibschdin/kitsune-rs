"""High-performance Rust implementation of Kitsune (AfterImage + KitNET)."""

from __future__ import annotations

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

# Legacy `Kitsune-py` / `KitNET-py` aliases for seamless migration
FE = FeatureExtractor
netStat = NetStat
incStatDB = IncStatDB
corClust = CorClust
dA = DenoisingAutoencoder


class dA_params:
    """Compatibility parameter container mirroring `KitNET.dA.dA_params`."""

    def __init__(
        self,
        n_visible: int = 5,
        n_hidden: int = 3,
        lr: float = 0.001,
        corruption_level: float = 0.0,
        gracePeriod: int = 10_000,
        hiddenRatio: float | None = None,
        seed: int = 1234,
    ) -> None:
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = lr
        self.corruption_level = corruption_level
        self.grace_period = gracePeriod
        self.hidden_ratio = hiddenRatio
        self.seed = seed

    @property
    def gracePeriod(self) -> int:
        """Legacy camelCase alias for ``grace_period``."""
        return self.grace_period

    @gracePeriod.setter
    def gracePeriod(self, value: int) -> None:
        self.grace_period = value

    @property
    def hiddenRatio(self) -> float | None:
        """Legacy camelCase alias for ``hidden_ratio``."""
        return self.hidden_ratio

    @hiddenRatio.setter
    def hiddenRatio(self, value: float | None) -> None:
        self.hidden_ratio = value

    def build(self) -> DenoisingAutoencoder:
        """Instantiate a ``DenoisingAutoencoder`` from these parameters."""
        return DenoisingAutoencoder(
            n_visible=self.n_visible,
            n_hidden=self.n_hidden,
            lr=self.lr,
            corruption_level=self.corruption_level,
            grace_period=self.grace_period,
            hidden_ratio=self.hidden_ratio,
            seed=self.seed,
        )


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
    "corClust",
    "dA",
    "dA_params",
    "incStatDB",
    "netStat",
]
