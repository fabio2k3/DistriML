"""Umbrales de confirmación. Ninguna regla depende de un número fijo de nodos."""
from __future__ import annotations


def quorum(n: int) -> int:
    """Mayoría de un conjunto de `n` nodos: ⌊n/2⌋ + 1. Con n = 1 basta la copia local."""
    if n < 1:
        raise ValueError("el conjunto debe tener al menos un nodo")
    return n // 2 + 1
