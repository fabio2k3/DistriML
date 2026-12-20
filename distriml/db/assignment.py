"""Asignación de trabajos (lado del CA).

Atiende las operaciones de los workers (`register_worker`, `request_job`, `renew_lease`, `upload_checkpoint`,
`complete_job`, `report_failure`, `report_unavailable`) con la misma firma y los mismos resultados que
`common/interfaces.DBService`; esa interfaz es el contrato con los workers. Reutilizar la lógica de
`db/service.py` del prototipo (leases, backoff, presupuestos de reintento) cambiando el almacén: ahora cada
cambio de estado es una entrada del WAL confirmada por la mayoría.

Invariante: un solo attempt vigente por job dentro de una vista. Solo el CA crea attempt_id, comprueba que no hay
otro vigente antes de crear, y lo escribe en el WAL ANTES de responder al worker. Un RenewLease o UploadCheckpoint
con un attempt no vigente se rechaza. Entre vistas distintas pueden coexistir dos attempts del mismo job: se
resuelven por el merge (attempt ganador).

El registro de workers y sus heartbeats viven en memoria del CA (no van al WAL): tras un cambio de CA los workers
se re-registran. Un worker que deja de renovar durante 3 × t_sync se da por perdido y su attempt se revoca.

Un checkpoint k está confirmado solo cuando su artefacto está replicado en quorum(|R0|) nodos Y la entrada
BATCH_CONFIRMED está confirmada en el WAL; solo entonces el worker recibe CONFIRMED.
"""
from __future__ import annotations

from distriml.common.interfaces import Assignment, WorkerConfig


class Assigner:
    def __init__(self, node):
        raise NotImplementedError   # TODO(DB-10)

    def register_worker(self, worker_id: str) -> WorkerConfig: raise NotImplementedError          # TODO(DB-10)
    def request_job(self, worker_id: str) -> Assignment | None: raise NotImplementedError        # TODO(DB-10)
    def renew_lease(self, worker_id: str, attempt_id: str) -> str: raise NotImplementedError     # TODO(DB-10)
    def upload_checkpoint(self, worker_id: str, attempt_id: str, batch_idx: int,
                          sha256: str, metrics: dict) -> str: raise NotImplementedError          # TODO(DB-10)
    def complete_job(self, worker_id: str, attempt_id: str, model_sha256: str,
                     metrics: dict) -> str: raise NotImplementedError                            # TODO(DB-10)
    def report_failure(self, worker_id: str, attempt_id: str, error: str) -> None: raise NotImplementedError  # TODO(DB-10)
    def report_unavailable(self, worker_id: str, attempt_id: str, sha256: str) -> None: raise NotImplementedError  # TODO(DB-10)
    def reap(self) -> None:
        """Revoca los attempts cuyo worker dejó de renovar; se llama periódicamente."""
        raise NotImplementedError   # TODO(DB-10)
