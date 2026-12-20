"""Relojes vectoriales por entrada del WAL.

Un reloj es un diccionario {(leader_id, incarnation): counter}; las componentes ausentes valen 0. No usa
ningún reloj de pared: el orden causal sale solo de los contadores.
"""
from __future__ import annotations

from typing import Mapping

Key = tuple[str, str]
VClock = Mapping[Key, int]


def merge(a: VClock, b: VClock) -> dict[Key, int]:
    """Máximo componente a componente."""
    out = dict(a)
    for k, v in b.items():
        if v > out.get(k, 0):
            out[k] = v
    return out


def leq(a: VClock, b: VClock) -> bool:
    """a ≤ b componente a componente."""
    return all(v <= b.get(k, 0) for k, v in a.items())


def happened_before(a: VClock, b: VClock) -> bool:
    """a es causalmente anterior a b: a ≤ b y a ≠ b."""
    return leq(a, b) and not leq(b, a)


def concurrent(a: VClock, b: VClock) -> bool:
    return not leq(a, b) and not leq(b, a)


def weight(a: VClock) -> int:
    """Suma de las componentes. Si a es anterior a b, weight(a) < weight(b)."""
    return sum(a.values())


def tie_key(vc: VClock, entry_id: tuple[str, str, int]) -> tuple[int, tuple[str, str, int]]:
    """Orden total de desempate: (peso, entry_id). Respeta la causalidad; entre entradas concurrentes es
    arbitrario pero idéntico en todas las DBs."""
    return (weight(vc), entry_id)
