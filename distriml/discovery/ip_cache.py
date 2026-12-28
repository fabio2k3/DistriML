"""Caché de direcciones persistida en disco: node_id -> lista de direcciones (la más reciente primero).

Se escribe de forma atómica (fichero temporal, fsync, rename) para que un fallo a
mitad de escritura no deje la caché corrupta; si el fichero no se puede leer se empieza vacía (es solo una
ayuda: las semillas y el DNS siguen ahí).
"""
from __future__ import annotations

from pathlib import Path
import json
import tempfile
import threading
import os

class IpCache:
    def __init__(self, path: Path, max_per_node: int = 3):
        self.path = Path(path)
        self.max_per_node = max_per_node
        self._lock = threading.Lock()
        self._entries = self._load()

    def _load(self) -> dict[str, list[str]]:
        """Lee el fichero; si no existe o está dañado devuelve un diccionario vacío."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {node_id: [a for a in addresses if isinstance(a, str)][:self.max_per_node]
                for node_id, addresses in data.items() if isinstance(addresses, list)}

    def get(self, node_id: str) -> list[str]:
        with self._lock:
            return list(self._entries.get(node_id, []))

    def all_addresses(self) -> list[str]:
        with self._lock:
            return list(dict.fromkeys(a for addresses in self._entries.values() for a in addresses))

    def record(self, node_id: str, address: str) -> None:
        """Marca `address` como la última desde la que respondió `node_id`."""
        with self._lock:
            others = [a for a in self._entries.get(node_id, []) if a != address]
            self._entries[node_id] = [address, *others][:self.max_per_node]

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._entries, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
