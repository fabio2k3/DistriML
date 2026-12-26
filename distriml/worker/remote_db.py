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

import threading
from typing import Callable, TypeVar

from distriml.common.config import Config
from distriml.common.interfaces import Assignment, WorkerConfig
from distriml.common.transport import PeerClient
from distriml.discovery.discovery import Discovery
from distriml.common import routes
from distriml.common.errors import ContractError, unavailable
from distriml.common.ids import sha256_hex
from distriml.common.log import get_logger
from distriml.common.messages import NodeInfo, Role
from distriml.common.transport import PeerClient, TransportError

RENEW_TIMEOUT_S = 1.5
_TRY_ANOTHER = ("no_ca",)
_TRY_ANOTHER_ARTIFACT = ("no_ca", "artifact_unavailable")
T = TypeVar("T")

class RemoteDB:
    def __init__(self, cfg: Config, discovery: Discovery, transport: PeerClient):
        self.cfg = cfg
        self.discovery = discovery
        self.transport = transport
        self.log = get_logger("proxy")
        self._lock = threading.Lock()       # el bucle de trabajo y el del lease llaman a la vez
        self._current: NodeInfo | None = None

    def _pick(self, tried: set[str]) -> NodeInfo | None:
        """La DB en uso si no se ha probado ya; si no, otra de las que conoce el descubrimiento."""
        with self._lock:
            if self._current is not None and self._current.address not in tried:
                return self._current
        for _ in range(2 * len(self.discovery.peers(Role.DB))):
            node = self.discovery.any_db()
            if node is None:
                return None
            if node.address not in tried:
                return node
        return None

    def _keep(self, node: NodeInfo) -> None:
        with self._lock:
            if self._current != node:
                self.log.info("usando la DB %s (%s)", node.node_id, node.address)
            self._current = node

    def _drop(self, node: NodeInfo) -> None:
        with self._lock:
            if self._current == node:
                self._current = None

    def _call(self, send: Callable[[str], T], try_another: tuple[str, ...] = _TRY_ANOTHER) -> T:
        """Ejecuta `send(dirección)` contra una DB y, si no puede atender, contra las siguientes."""
        tried: set[str] = set()
        refusal: ContractError | None = None
        while (node := self._pick(tried)) is not None:
            tried.add(node.address)
            try:
                result = send(node.address)
            except TransportError:
                self.log.warning("la DB %s no responde; pruebo otra", node.node_id)
                self.discovery.mark_unreachable(node.address)
                self._drop(node)
                continue
            except ContractError as exc:
                if exc.status != 503 or exc.reason not in try_another:
                    raise
                refusal = exc
                if exc.reason == "no_ca":       # no ve coordinador: se deja de usar
                    self._drop(node)
                continue
            self._keep(node)
            return result
        raise refusal or unavailable("no_ca", "ninguna DB responde")

    def _post(self, path: str, body: dict, timeout_s: float | None = None) -> dict | None:
        return self._call(lambda address: self.transport.post_json(address, path, body, timeout_s=timeout_s))


    def register_worker(self, worker_id: str) -> WorkerConfig:
        return WorkerConfig(**self._post(routes.WORKER_REGISTER, {"worker_id": worker_id}))

    def request_job(self, worker_id: str) -> Assignment | None:
        reply = self._post(routes.WORKER_REQUEST_JOB, {"worker_id": worker_id})
        return None if reply is None else Assignment(**reply)

    def renew_lease(self, worker_id: str, attempt_id: str) -> str:
        body = {"worker_id": worker_id, "attempt_id": attempt_id}
        return self._post(routes.WORKER_RENEW, body, timeout_s=RENEW_TIMEOUT_S)["result"]

    def put_artifact(self, sha256: str, data: bytes) -> None:
        path = routes.ARTIFACT.format(sha256=sha256)
        self._call(lambda address: self.transport.put_bytes(address, path, data), _TRY_ANOTHER_ARTIFACT)
    
    def get_artifact(self, sha256: str) -> bytes:
        path = routes.ARTIFACT.format(sha256=sha256)

        def fetch(address: str) -> bytes:
            data = self.transport.get_bytes(address, path)
            if sha256_hex(data) != sha256:      # copia dañada: se busca en otra DB
                raise unavailable("artifact_unavailable", f"artefacto {sha256[:12]}… dañado")
            return data

        return self._call(fetch, _TRY_ANOTHER_ARTIFACT)

    def upload_checkpoint(self, worker_id: str, attempt_id: str, batch_idx: int,
                          sha256: str, metrics: dict) -> str:
        return self._post(routes.WORKER_CHECKPOINT, {
            "worker_id": worker_id, "attempt_id": attempt_id, "batch_idx": batch_idx,
            "sha256": sha256, "metrics": metrics})["result"]

    def complete_job(self, worker_id: str, attempt_id: str, model_sha256: str, metrics: dict) -> str:
        return self._post(routes.WORKER_COMPLETE, {
            "worker_id": worker_id, "attempt_id": attempt_id,
            "model_sha256": model_sha256, "metrics": metrics})["result"]

    def report_failure(self, worker_id: str, attempt_id: str, error: str) -> None:
        self._post(routes.WORKER_FAILURE, {"worker_id": worker_id, "attempt_id": attempt_id, "error": error})

    def report_unavailable(self, worker_id: str, attempt_id: str, sha256: str) -> None:
        self._post(routes.WORKER_UNAVAILABLE, {"worker_id": worker_id, "attempt_id": attempt_id, "sha256": sha256})
