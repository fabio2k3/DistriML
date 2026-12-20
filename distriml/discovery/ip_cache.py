"""Caché de direcciones persistida en disco: node_id -> lista de direcciones (la más reciente primero).

Se escribe de forma atómica (fichero temporal, fsync, rename) para que un fallo a
mitad de escritura no deje la caché corrupta; si el fichero no se puede leer se empieza vacía (es solo una
ayuda: las semillas y el DNS siguen ahí).
"""
from __future__ import annotations

from pathlib import Path


class IpCache:
    def __init__(self, path: Path, max_per_node: int = 3):
        raise NotImplementedError   # TODO(WD-2)

    def get(self, node_id: str) -> list[str]:
        raise NotImplementedError   # TODO(WD-2)

    def all_addresses(self) -> list[str]:
        raise NotImplementedError   # TODO(WD-2)

    def record(self, node_id: str, address: str) -> None:
        """Marca `address` como la última desde la que respondió `node_id`."""
        raise NotImplementedError   # TODO(WD-2)

    def save(self) -> None:
        raise NotImplementedError   # TODO(WD-2)
