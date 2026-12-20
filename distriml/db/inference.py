"""Inferencia sobre modelos propios y estadísticas de uso.

Reutilizar `db/inference.py` y el caché de modelos del prototipo. Cualquier DB atiende `predict`
desde su estado derivado local y su almacén de artefactos; si no tiene el artefacto lo reclama a otra DB.

Estadísticas: G-Counter por nodo fuera del WAL: clave (model_id, version, minute, node_id, incarnation) ->
(count, latency_sum). Cada nodo incrementa solo sus claves y las difunde en el Digest; el merge es el máximo por
clave (idempotente) y el total es la suma sobre (node_id, incarnation).
"""
from __future__ import annotations


class InferenceService:
    def __init__(self, node):
        raise NotImplementedError   # TODO(WD-10)

    def predict(self, client_id: str, model_id: str, input: dict,
                version_id: str | None = None, version: int | None = None) -> dict:
        raise NotImplementedError   # TODO(WD-10)

    def stats_delta(self) -> dict: raise NotImplementedError                 # TODO(WD-10)
    def merge_stats(self, delta: dict) -> None: raise NotImplementedError    # TODO(WD-10)
    def model_stats(self, client_id: str, model_id: str, version_id: str | None,
                    from_minute: int | None, to_minute: int | None) -> dict: raise NotImplementedError  # TODO(WD-10)
