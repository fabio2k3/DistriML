"""Sincronización entre DBs.

Cada t_sync todas las DBs intercambian lo que les falta. Es el camino de reparación y convergencia (el WALAppend
inmediato del CA es el camino rápido). Todas las tablas se comparten implícitamente porque cada DB las deriva del
mismo conjunto de entradas.

Ronda:
  1. Enviar a cada nodo de la membership un Digest{node_id, incarnation, term, root_hash, ca_address, stats_delta}.
  2. Al recibir un Digest: actualizar last_seen; mezclar stats_delta (máximo por clave); si el root_hash coincide,
     responder Ack (estado estable: casi cero bytes); si no, responder Need.
  3. Tras Need ambos envían Summary{watermark, huecos}.
  4. Con los dos Summary cada lado calcula lo que le falta al otro y se lo manda en PushPull{entries} (por lotes,
     ordenadas por (leader_id, incarnation, counter)).
  5. Al recibir entradas: verificar, fsync, unir al conjunto, recalcular las claves afectadas y responder Ack.
  6. Sin respuesta durante t_fail => FAILED (derivado local, no se escribe).
  7. Recalcular `reachable` y el CA.
Salvaguarda: cada 10 × t_sync se fuerza el intercambio de Summary aunque los hashes coincidan.

`root_hash` = hash de CONJUNTO de las entradas conocidas: suma módulo 2^256 de SHA-256(entry_id). Se actualiza en
O(1) al añadir una entrada y no depende del orden.

Watermark por (leader_id, incarnation) = mayor counter contiguo aplicado; solo se guardan los huecos. Si un hueco
persiste > t_gap y esa incarnation ya no puede reaparecer, el CA escribe GAP_CLOSED.

Un nodo en JOINING recibe el WAL completo (esta versión no compacta).
"""
from __future__ import annotations

from distriml.db.wal import WALEntry


def entry_hash(entry_id: tuple[str, str, int]) -> int:
    """SHA-256 del entry_id como entero de 256 bits."""
    raise NotImplementedError   # TODO(DB-4)


class EntrySet:
    """Conjunto de entradas conocidas con su root_hash y su watermark."""

    def __init__(self):
        raise NotImplementedError   # TODO(DB-4)

    def add(self, entry: WALEntry) -> bool:
        """True si la entrada era nueva."""
        raise NotImplementedError   # TODO(DB-4)

    def root_hash(self) -> int: raise NotImplementedError          # TODO(DB-4)
    def summary(self) -> dict: raise NotImplementedError           # TODO(DB-4)
    def missing_for(self, other_summary: dict) -> list[WALEntry]:
        """Entradas que tengo y la otra DB no, según su summary."""
        raise NotImplementedError   # TODO(DB-4)


class SyncLoop:
    def __init__(self, node):
        raise NotImplementedError   # TODO(DB-4)

    def start(self) -> None: raise NotImplementedError             # TODO(DB-4)
    def stop(self) -> None: raise NotImplementedError              # TODO(DB-4)
    def round(self) -> None:
        """Una ronda completa; separada del bucle para poder probarla sin hilos ni tiempo."""
        raise NotImplementedError   # TODO(DB-4)
