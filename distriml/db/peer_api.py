"""Rutas HTTP de la DB: cliente, worker, artefactos y /peer/*.

Construye la aplicación FastAPI de un nodo DB juntando:
  * la API del cliente (`distriml/api/app.py`, ya hecha; recibe el `DBNode` como `DBService`);
  * las rutas de worker (`common/routes.py`: /worker/*), que llaman a los métodos de worker del `DBNode`;
  * el router de artefactos de `storage/artifact_router.py`;
  * la ruta /node/hello de `Discovery.handle_hello`;
  * las rutas /peer/* (digest, summary, pushpull ya; WALAppend, lease, voto y reenvío al CA: DB-5/7/8).

Los errores de las rutas de worker usan el mismo formato que la API del cliente (`ContractError.to_body()`), que
`RemoteDB` interpreta en el otro extremo.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Callable

from fastapi import APIRouter, Body, FastAPI

from distriml.api.app import create_app
from distriml.common import routes
from distriml.common.errors import bad_request
from distriml.db.node import DBNode
from distriml.discovery.router import hello_router
from distriml.storage.artifact_router import create_artifact_router


def _field(body: dict, name: str):
    if name not in body:
        raise bad_request("invalid_request", f"falta el campo {name!r}")
    return body[name]


def worker_router(node: DBNode) -> APIRouter:
    """Rutas /worker/*: cada una extrae los campos del cuerpo y llama al método del mismo nombre del nodo."""
    router = APIRouter()

    @router.post(routes.WORKER_REGISTER)
    def register(body: dict = Body(...)):
        return asdict(node.register_worker(_field(body, "worker_id")))

    @router.post(routes.WORKER_REQUEST_JOB)
    def request_job(body: dict = Body(...)):
        assignment = node.request_job(_field(body, "worker_id"))
        return None if assignment is None else asdict(assignment)

    @router.post(routes.WORKER_RENEW)
    def renew(body: dict = Body(...)):
        return {"result": node.renew_lease(_field(body, "worker_id"), _field(body, "attempt_id"))}

    @router.post(routes.WORKER_CHECKPOINT)
    def checkpoint(body: dict = Body(...)):
        return {"result": node.upload_checkpoint(_field(body, "worker_id"), _field(body, "attempt_id"),
                                                 _field(body, "batch_idx"), _field(body, "sha256"),
                                                 _field(body, "metrics"))}

    @router.post(routes.WORKER_COMPLETE)
    def complete(body: dict = Body(...)):
        return {"result": node.complete_job(_field(body, "worker_id"), _field(body, "attempt_id"),
                                            _field(body, "model_sha256"), _field(body, "metrics"))}

    @router.post(routes.WORKER_FAILURE)
    def failure(body: dict = Body(...)):
        node.report_failure(_field(body, "worker_id"), _field(body, "attempt_id"), _field(body, "error"))
        return {}

    @router.post(routes.WORKER_UNAVAILABLE)
    def unavailable_(body: dict = Body(...)):
        node.report_unavailable(_field(body, "worker_id"), _field(body, "attempt_id"), _field(body, "sha256"))
        return {}

    return router


def peer_router(node: DBNode) -> APIRouter:
    """Rutas /peer/* de sincronización (DB-4). WALAppend, lease, voto y reenvío llegan con DB-5/DB-7/DB-8."""
    router = APIRouter()

    @router.post(routes.PEER_DIGEST)
    def digest(body: dict = Body(...)):
        return node.sync.handle_digest(body)

    @router.post(routes.PEER_SUMMARY)
    def summary(body: dict = Body(...)):
        return node.sync.handle_summary(body)

    @router.post(routes.PEER_PUSHPULL)
    def pushpull(body: dict = Body(...)):
        return node.sync.handle_pushpull(body)

    return router


def create_db_app(node: DBNode, *, artifact_router: Callable = create_artifact_router) -> FastAPI:
    """Aplicación de un nodo DB. `artifact_router` se inyecta en las pruebas mientras `storage/artifact_router.py`
    (WD-7) no esté hecho: con el stub actual, arrancar un nodo falla de forma explícita aquí."""
    app = create_app(node)                       # API del cliente + manejadores de error del contrato
    app.include_router(worker_router(node))
    app.include_router(peer_router(node))
    app.include_router(artifact_router(node.store))
    app.include_router(hello_router(node.discovery))
    return app
