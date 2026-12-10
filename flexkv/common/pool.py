from enum import IntEnum


class PoolId(IntEnum):
    """Wire identifiers for independent physical slot spaces."""

    FULL_KV = 0
    SWA = 1
    MAMBA = 2

    @property
    def is_mamba(self):
        return self is PoolId.MAMBA

    @property
    def is_swa(self):
        return self is PoolId.SWA

    @classmethod
    def from_is_swa(cls, is_swa):
        return cls.SWA if is_swa else cls.FULL_KV
