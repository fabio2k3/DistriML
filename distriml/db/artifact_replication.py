"""Replicación de artefactos a la mayoría de R0.

Antes de confirmar una entrada que referencia un artefacto (BATCH_CONFIRMED, JOB_COMPLETED, DATASET_CREATED) el
CA se asegura de que el artefacto esté en quorum(|R0|) nodos de R0: si le falta en alguno, lo recupera de otro
que lo tenga o responde RETRY al worker. El resto de DBs lo reciben después por sync, reclamándolo por sha256 a
cualquier DB que lo tenga.

Si todas las DBs que tenían un checkpoint se pierden, el CA retrocede `next_batch` al último checkpoint cuyo
artefacto sigue disponible (con |R0| = 1 puede costar más de k_ckpt batches).
"""
from __future__ import annotations


class ArtifactReplicator:
    def __init__(self, node):
        raise NotImplementedError   # TODO(WD-9)

    def ensure_replicated(self, sha256: str, r0: list[str], timeout_s: float) -> bool:
        """True si el artefacto está en la mayoría de R0 antes de `timeout_s`."""
        raise NotImplementedError   # TODO(WD-9)

    def fetch_missing(self, sha256: str) -> bool:
        """Intenta traer el artefacto de otra DB alcanzable."""
        raise NotImplementedError   # TODO(WD-9)
