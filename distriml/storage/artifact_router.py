"""Rutas HTTP de artefactos que sirve cada DB (PUT / GET / HEAD /artifacts/{sha256}).

Usa el `ArtifactStore` de common/artifacts.py (ya hecho). La replicación entre DBs para confirmar un checkpoint
(escribir en la mayoría de las alcanzables) la coordina el coordinador, que es parte de la DB; este
módulo solo expone almacenar, leer y comprobar existencia, y deja que el coordinador pida a otras DBs
`put_bytes` con el cliente de transporte.
"""
from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool

from distriml.common import routes
from distriml.common.artifacts import ArtifactStore


def create_artifact_router(store: ArtifactStore) -> APIRouter:
    """Devuelve un `fastapi.APIRouter` con las tres rutas; la DB lo monta en su aplicación."""
    router = APIRouter()

    @router.put(routes.ARTIFACT)
    async def put_artifact(sha256: str, request: Request):
        data = await request.body()
        # guardar hace fsync: se ejecuta en otro hilo para no frenar las demás peticiones (400 si el hash no coincide)
        return {"stored": await run_in_threadpool(store.put, sha256, data)}

    @router.get(routes.ARTIFACT)
    def get_artifact(sha256: str):
        return Response(store.get(sha256), media_type="application/octet-stream")   # 503 si falta o está corrupto

    @router.head(routes.ARTIFACT)
    def has_artifact(sha256: str):
        return Response(status_code=200 if store.has(sha256) else 404)

    return router
