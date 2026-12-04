"""Small private helpers shared by ranking.py and diagnose.py: read-only copies and percent text."""

import math
from types import MappingProxyType


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _pct(p: float) -> str:
    if p <= 0:
        return "0%"
    if p < 0.005:
        return "<1%"
    if 0.995 <= p < 1:
        return ">99%"
    return f"{int(math.floor(100 * p + 0.5))}%"
