"""El registro de entradas (WAL): formato de una entrada y su almacenamiento en disco.

El WAL es un conjunto de entradas inmutables y es la única fuente de verdad: las tablas se derivan de él
(`state.py`). Una entrada ya confirmada nunca se modifica ni se borra.

Fichero `wal.csv` (solo anexado): una fila por entrada con las columnas
    leader_id, incarnation, counter, term, vc (JSON), op, payload (JSON), crc32 de la fila
Se hace `fsync` ANTES de confirmar la entrada a quien la espera.

Arranque: se leen las filas verificando el crc32. Una última fila truncada (escritura interrumpida) se
descarta: ninguna entrada ya confirmada puede estar en ese estado. Una fila inválida en medio del fichero se
trata como disco perdido: nueva incarnation y entrada como JOINING.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# Operaciones del WAL (las demás cosas —workers registrados, stats, reachable— no pasan por el WAL).
DATASET_CREATED = "DATASET_CREATED"
JOB_CREATED = "JOB_CREATED"
JOB_ASSIGNED = "JOB_ASSIGNED"
ATTEMPT_REVOKED = "ATTEMPT_REVOKED"
BATCH_CONFIRMED = "BATCH_CONFIRMED"
JOB_COMPLETED = "JOB_COMPLETED"
JOB_FAILED = "JOB_FAILED"
JOB_CANCELLED = "JOB_CANCELLED"
MEMBERSHIP_CHANGED = "MEMBERSHIP_CHANGED"
GAP_CLOSED = "GAP_CLOSED"
ARTIFACT_GC = "ARTIFACT_GC"
OPS = (DATASET_CREATED, JOB_CREATED, JOB_ASSIGNED, ATTEMPT_REVOKED, BATCH_CONFIRMED, JOB_COMPLETED,
       JOB_FAILED, JOB_CANCELLED, MEMBERSHIP_CHANGED, GAP_CLOSED, ARTIFACT_GC)

EntryId = tuple[str, str, int]      # (leader_id, incarnation, counter)


@dataclass(frozen=True)
class WALEntry:
    entry_id: EntryId
    term: int                       # mandato del coordinador que la creó (fencing dentro de una vista)
    vc: dict                        # reloj vectorial de la entrada (ver vclock.py)
    op: str
    payload: dict = field(default_factory=dict)


class WALStore:
    """Almacenamiento en disco del conjunto de entradas de este nodo."""

    def __init__(self, path: Path):
        raise NotImplementedError   # TODO(DB-1)

    def load(self) -> list[WALEntry]:
        """Lee todas las entradas validando el crc32 (ver reglas de arranque arriba)."""
        raise NotImplementedError   # TODO(DB-1)

    def append(self, entry: WALEntry) -> None:
        """Escribe la entrada y hace fsync. Idempotente por entry_id."""
        raise NotImplementedError   # TODO(DB-1)

    def contains(self, entry_id: EntryId) -> bool:
        raise NotImplementedError   # TODO(DB-1)

    def entries(self) -> Iterator[WALEntry]:
        raise NotImplementedError   # TODO(DB-1)

    def max_counter(self, leader_id: str, incarnation: str) -> int:
        """Mayor counter propio ya escrito: tras reiniciar con disco intacto el coordinador continúa desde aquí."""
        raise NotImplementedError   # TODO(DB-1)
