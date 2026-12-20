"""`DBService` (parte de worker) sobre HTTP, con cambio de DB cuando una deja de responder.

`worker.py` y `trainer.py` no cambian porque solo conocen la interfaz `DBService`.

Comportamiento:
  * Elige una DB con `Discovery.any_db()` y la mantiene mientras responda.
  * Si falla la conexión, avisa con `mark_unreachable` y prueba otra DB; si no queda ninguna, levanta
    `ContractError(503, "no_ca")` para que el worker espere y se vuelva a registrar (es lo que ya hace
    `Worker._main_loop`).
  * La DB que lo recibe reenvía al coordinador; el worker nunca recibe redirecciones. Un 503 no_ca significa que
    el fragmento de red de esa DB no tiene coordinador.
  * `get_artifact` / `put_artifact` prueban varias DBs antes de rendirse (los artefactos pueden estar solo
    en algunas).
  * Cada llamada se registra en el logger `distriml.proxy`.
"""
from __future__ import annotations

from distriml.common.config import Config
from distriml.common.interfaces import Assignment, WorkerConfig
from distriml.common.transport import PeerClient
from distriml.discovery.discovery import Discovery


class RemoteDB:
    def __init__(self, cfg: Config, discovery: Discovery, transport: PeerClient):
        raise NotImplementedError   # TODO(WD-5)

    def register_worker(self, worker_id: str) -> WorkerConfig:
        raise NotImplementedError   # TODO(WD-5)

    def request_job(self, worker_id: str) -> Assignment | None:
        raise NotImplementedError   # TODO(WD-5)

    def renew_lease(self, worker_id: str, attempt_id: str) -> str:
        raise NotImplementedError   # TODO(WD-5)

    def put_artifact(self, sha256: str, data: bytes) -> None:
        raise NotImplementedError   # TODO(WD-5)

    def get_artifact(self, sha256: str) -> bytes:
        raise NotImplementedError   # TODO(WD-5)

    def upload_checkpoint(self, worker_id: str, attempt_id: str, batch_idx: int,
                          sha256: str, metrics: dict) -> str:
        raise NotImplementedError   # TODO(WD-5)

    def complete_job(self, worker_id: str, attempt_id: str, model_sha256: str, metrics: dict) -> str:
        raise NotImplementedError   # TODO(WD-5)

    def report_failure(self, worker_id: str, attempt_id: str, error: str) -> None:
        raise NotImplementedError   # TODO(WD-5)

    def report_unavailable(self, worker_id: str, attempt_id: str, sha256: str) -> None:
        raise NotImplementedError   # TODO(WD-5)
