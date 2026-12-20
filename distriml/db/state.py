"""Estado derivado: tablas que se calculan a partir del conjunto de entradas.

`Resolve(E)` es una función pura del conjunto de entradas: no depende del orden de llegada ni del orden de
aplicación, y al recibir una entrada solo se recalcula la clave afectada (job, dataset, modelo o nodo). No hay
rollback ni snapshots. Una entrada cuya clave aún está incompleta (p. ej. un BATCH_CONFIRMED que llega antes
que su JOB_ASSIGNED) se guarda y espera; al llegar lo que falta, el resultado es el mismo.

Las reglas de decisión (ganador entre attempts, máximo monótono de estados, conflictos de versión) viven en
`merge.py`; este módulo mantiene los índices y llama a esas reglas.

Las vistas que devuelve coinciden con las de la API del cliente (ver `common/interfaces.py`), de modo que
`DBNode` puede responder lecturas locales sin traducir.
"""
from __future__ import annotations

from distriml.db.wal import WALEntry


class DerivedState:
    def __init__(self):
        raise NotImplementedError   # TODO(DB-2)

    def apply(self, entry: WALEntry) -> set[str]:
        """Une la entrada al conjunto, recalcula las claves que toca y devuelve esas claves.
        Idempotente: aplicar dos veces la misma entrada no cambia nada."""
        raise NotImplementedError   # TODO(DB-2)

    # Lecturas (devuelven las mismas formas que `DBService`)
    def dataset(self, client_id: str, dataset_id: str) -> dict | None: raise NotImplementedError   # TODO(DB-2)
    def datasets(self, client_id: str) -> list[dict]: raise NotImplementedError                    # TODO(DB-2)
    def job(self, job_id: str) -> dict | None: raise NotImplementedError                           # TODO(DB-2)
    def jobs(self, client_id: str) -> list[dict]: raise NotImplementedError                        # TODO(DB-2)
    def model(self, model_id: str) -> dict | None: raise NotImplementedError                       # TODO(DB-2)
    def models(self, client_id: str) -> list[dict]: raise NotImplementedError                      # TODO(DB-2)
    def membership(self) -> dict[str, dict]: raise NotImplementedError                             # TODO(DB-2)
    def pending_jobs(self) -> list[dict]:
        """Jobs en PENDIENTE (con su next_batch y la base desde la que continuar), en orden de llegada."""
        raise NotImplementedError   # TODO(DB-2)
