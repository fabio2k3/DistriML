"""Nodo DB: ensambla las piezas y ofrece `DBService` completo.

Es lo único que ven la API del cliente y las rutas de worker: implementa los métodos de `common/interfaces.DBService`
(cliente y worker) con la misma firma que el prototipo. Por dentro delega:

    escrituras de cliente      -> WritePath (idempotencia, reenvío al CA, quórum de R0)
    lecturas                   -> ReadPath (locales o contra el CA)
    operaciones de worker      -> Assigner (en el CA; las demás DBs reenvían al CA de su vista)
    sync / reachable / CA      -> SyncLoop, Reachability, Election
    artefactos                 -> ArtifactStore (common/) + ArtifactReplicator
    predicción y estadísticas  -> InferenceService

Arranque: carga `wal.csv` (descartando una última fila truncada), reconstruye el estado derivado por replay,
decide su incarnation (nueva si el disco estaba vacío o corrupto) y arranca el sync. Si no hay respuesta de nadie
no se inventa un cluster: con |reachable| = 1 el nodo es su propio CA.

Registro: todas las operaciones de red se escriben en los loggers `distriml.db` y `distriml.proxy`.
"""
from __future__ import annotations

from distriml.common.config import Config
from distriml.discovery.discovery import Discovery


class DBNode:
    def __init__(self, cfg: Config, discovery: Discovery):
        raise NotImplementedError   # TODO(DB-13)

    def start(self) -> None: raise NotImplementedError    # TODO(DB-13)
    def stop(self) -> None: raise NotImplementedError     # TODO(DB-13)

    # El resto de métodos son los de `DBService` (ver common/interfaces.py).
