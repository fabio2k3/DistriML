"""Rutas HTTP de artefactos que sirve cada DB (PUT / GET / HEAD /artifacts/{sha256}).

Usa el `ArtifactStore` de common/artifacts.py (ya hecho). La replicación entre DBs para confirmar un checkpoint
(escribir en la mayoría de las alcanzables) la coordina el coordinador, que es parte de la DB; este
módulo solo expone almacenar, leer y comprobar existencia, y deja que el coordinador pida a otras DBs
`put_bytes` con el cliente de transporte.
"""
from __future__ import annotations

from distriml.common.artifacts import ArtifactStore


def create_artifact_router(store: ArtifactStore):
    """Devuelve un `fastapi.APIRouter` con las tres rutas; la DB lo monta en su aplicación."""
    raise NotImplementedError   # TODO(WD-7)
