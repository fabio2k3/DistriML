"""Simulador de coordinadores que producen entradas del WAL con relojes vectoriales coherentes.

Cada `SimNode` lleva su propio vector V (el máximo de los `vc` de las entradas que conoce): al crear una entrada
incrementa su componente y la sella con una copia de V; al recibir entradas ajenas, las une a V. Con eso se
pueden reproducir particiones (dos nodos que crean entradas sin verse) y relaciones causales reales entre entradas.
"""
from __future__ import annotations

from distriml.common import ids
from distriml.db import vclock, wal as W
from distriml.db.wal import WALEntry

CLIENT = "c" * 64
OTHER_CLIENT = "d" * 64


class SimNode:
    def __init__(self, node_id: str = "db-1", incarnation: str = "i1"):
        self.node_id, self.incarnation = node_id, incarnation
        self.V: dict = {}

    def create(self, op: str, payload: dict, term: int = 1) -> WALEntry:
        key = (self.node_id, self.incarnation)
        counter = self.V.get(key, 0) + 1
        self.V[key] = counter
        return WALEntry((self.node_id, self.incarnation, counter), term, dict(self.V), op, payload)

    def receive(self, *entries: WALEntry) -> None:
        for e in entries:
            self.V = vclock.merge(self.V, e.vc)


# ----------------------------------------------------------------------------------------------- payloads
def dataset(did="ds-1", client=CLIENT, sha="a" * 64, **extra) -> dict:
    return {"dataset_id": did, "client_id": client, "name": "iris", "sha256": sha, "size": 100, "n_rows": 10,
            "n_features": 2, "classes": [0, 1], "feature_mean": [0.0, 1.0], "feature_std": [1.0, 1.0],
            "at": 1000, **extra}


def job(jid="job-1", client=CLIENT, dataset_id="ds-1", total=3, **extra) -> dict:
    return {"job_id": jid, "client_id": client, "dataset_id": dataset_id, "model_def_id": "md-1",
            "hyperparams": {"epochs": 1, "batch_size": 4, "seed": 1}, "total_batches": total, "at": 2000, **extra}


def assign(aid, jid="job-1", worker="w1", base=None, **extra) -> dict:
    return {"job_id": jid, "attempt_id": aid, "worker_id": worker, "lease_duration_ms": 5000,
            "base": list(base) if base else None, "at": 3000, **extra}


def revoke(aid, reason="WORKER_LOST", jid="job-1", **extra) -> dict:
    return {"job_id": jid, "attempt_id": aid, "reason": reason, **extra}


def batch(aid, k, jid="job-1", sha=None, **extra) -> dict:
    return {"job_id": jid, "attempt_id": aid, "batch_idx": k,
            "checkpoint_sha256": sha or f"{aid}-{k}".ljust(64, "0"), "metrics": {"n": k, "score": 0.5}, **extra}


def complete(aid, jid="job-1", sha=None, **extra) -> dict:
    return {"job_id": jid, "attempt_id": aid, "model_sha256": sha or f"model-{aid}".ljust(64, "0"),
            "metrics": {"accuracy": 0.9}, "at": 9000, **extra}


def member(node_id, incarnation, status, address=None, **extra) -> dict:
    p = {"node_id": node_id, "incarnation": incarnation, "status": status, **extra}
    if address:
        p["address"] = address
    return p


def model_id_of(jid="job-1") -> str:
    return ids.derive_model_id(jid)


def delete_version(aid, jid="job-1", client=CLIENT, **extra) -> dict:
    return {"model_id": model_id_of(jid), "version_id": aid, "client_id": client, **extra}


OPS = W
