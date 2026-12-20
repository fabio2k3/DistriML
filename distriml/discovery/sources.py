"""Fuentes de direcciones candidatas.

Cada fuente devuelve direcciones `host:puerto`. Separadas del algoritmo para poder sustituirlas en las pruebas
(por ejemplo, un DNS falso que cambia sus respuestas entre llamadas).
"""
from __future__ import annotations

from typing import Callable, Protocol


class AddressSource(Protocol):
    def addresses(self) -> list[str]: ...


class DnsSource:
    def __init__(self, name: str, port: int, resolver: Callable[[str], list[str]] | None = None):
        """`resolver` permite inyectar una resolución falsa en las pruebas (por defecto, la del sistema)."""
        raise NotImplementedError   # TODO(WD-2)

    def addresses(self) -> list[str]:
        """Resuelve el nombre; si el DNS falla devuelve [] (no es un error: la ip-cache sigue funcionando)."""
        raise NotImplementedError   # TODO(WD-2)


class SeedSource:
    def __init__(self, seeds: tuple[str, ...]):
        raise NotImplementedError   # TODO(WD-2)

    def addresses(self) -> list[str]:
        raise NotImplementedError   # TODO(WD-2)
