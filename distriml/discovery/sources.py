"""Fuentes de direcciones candidatas.

Cada fuente devuelve direcciones `host:puerto`. Separadas del algoritmo para poder sustituirlas en las pruebas
(por ejemplo, un DNS falso que cambia sus respuestas entre llamadas).
"""
from __future__ import annotations

from typing import Callable, Protocol
import socket

class AddressSource(Protocol):
    def addresses(self) -> list[str]: ...


def _system_resolver(name: str) -> list[str]:
    """IPs (IPv4) del nombre según el sistema. Levanta OSError si no se puede resolver."""
    infos = socket.getaddrinfo(name, None, family=socket.AF_INET, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]

class DnsSource:
    def __init__(self, name: str, port: int, resolver: Callable[[str], list[str]] | None = None):
        """`resolver` permite inyectar una resolución falsa en las pruebas (por defecto, la del sistema)."""
        self.name = name
        self.port = port
        self.resolver = resolver or _system_resolver

    def addresses(self) -> list[str]:
        """Resuelve el nombre; si el DNS falla devuelve [] (no es un error: la ip-cache sigue funcionando)."""
        if not self.name:
            return []
        try:
            ips = self.resolver(self.name)
        except OSError:
            return []
        return list(dict.fromkeys(f"{ip}:{self.port}" for ip in ips))


class SeedSource:
    def __init__(self, seeds: tuple[str, ...]):
        self.seeds = seeds 

    def addresses(self) -> list[str]:
        return list(dict.fromkeys(self.seeds))