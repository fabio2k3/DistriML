"""Nodo DB: ensambla las piezas y ofrece `DBService` completo.

Es lo único que ven la API del cliente y las rutas de worker: implementa los métodos de `common/interfaces.DBService`
(cliente y worker) con la misma firma que el prototipo. Por dentro delega:

    escrituras de cliente      -> WritePath (idempotencia, reenvío al CA, quórum de R0)
    lecturas                   -> DerivedState (en Hito 1, siempre local; ReadPath llega en el Hito 3)
    operaciones de worker      -> Assigner (en el CA; las demás DBs reenvían al CA de su vista)
    artefactos                 -> ArtifactStore (common/); la replicación (ArtifactReplicator) llega en el Hito 2
    predicción y estadísticas  -> InferenceService (WD-10), inyectado

Arranque: carga `wal.csv` (descartando una última fila truncada; una fila inválida en medio detiene el arranque con
`WALCorruptedError` en vez de descartar datos), reconstruye el estado derivado por replay y construye la ruta de
escritura y el asignador con la incarnation que le da `Discovery.me` (la fijó `common/bootstrap.load_identity`:
nueva si el disco estaba vacío). Alcance de este hito: una sola DB, que es su propio CA; sync, membresía, lease y
elección se añaden en los Hitos 2 y 3 inyectando `reachable` / `current_ca` / `term` en `WritePath`.

Registro: todas las operaciones de red se escriben en los loggers `distriml.db` y `distriml.proxy`.
"""
from __future__ import annotations

import threading
from typing import Callable

from distriml.common import catalog, dataset, ids
from distriml.common import constants as C
from distriml.common.artifacts import ArtifactStore
from distriml.common.config import Config
from distriml.common.errors import bad_request, conflict, not_found, unavailable
from distriml.common.interfaces import Assignment, WorkerConfig
from distriml.common.dataset import DatasetMeta
from distriml.common.log import get_logger, short
from distriml.db import wal as W
from distriml.db.assignment import Assigner
from distriml.db.state import DerivedState
from distriml.db.wal import EntryId, WALStore
from distriml.db.write_path import WritePath
from distriml.common.messages import Role
from distriml.common.transport import PeerClient
from distriml.db.sync import EntrySet, SyncLoop, SyncService
from distriml.discovery.discovery import Discovery

log = get_logger("db")


def entry_text(entry_id: EntryId | list | tuple) -> str:
    """`entry_id` como se entrega al cliente: "<leader_id>:<incarnation>:<counter>" (se separa por la derecha)."""
    leader, incarnation, counter = entry_id
    return f"{leader}:{incarnation}:{counter}"


def page(rows: list[dict], key: str, limit, cursor: str | None) -> list[dict]:
    """Paginación por cursor: las filas posteriores a la que tiene `key == cursor`, hasta `limit`. Un cursor
    desconocido da una página vacía."""
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise bad_request("invalid_limit", "limit debe ser un entero >= 1")
    if cursor:
        keys = [r[key] for r in rows]
        rows = rows[keys.index(cursor) + 1:] if cursor in keys else []
    return rows[:limit]


class DBNode:
    def __init__(self, cfg: Config, discovery: Discovery, *, store: ArtifactStore | None = None,
                 inference=None, clock: Callable[[], int] | None = None, now_ms: Callable[[], int] | None = None,
                 transport=None):
        """`store`, `inference`, `clock` y `now_ms` se inyectan en las pruebas; por defecto el almacén cuelga de
        `cfg.data_dir`, no hay inferencia (WD-10) y los relojes son los del sistema."""
        self.cfg = cfg
        self.discovery = discovery
        self.node_id = cfg.node_id
        self.incarnation = discovery.me.incarnation
        self.store = store if store is not None else ArtifactStore(cfg.data_dir)
        self.inference = inference
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.wal = WALStore(cfg.data_dir / "wal.csv")
        entries = self.wal.load()
        if self.wal.recovered_tail_bytes:
            log.warning("WAL: se descartaron %d bytes de una última fila truncada", self.wal.recovered_tail_bytes)
        self.state = DerivedState()
        self.state.apply_many(entries)
        self.write = WritePath(self.node_id, self.incarnation, self.wal, self.state, now_ms=now_ms)
        self.assigner = Assigner(cfg, self.write, self.state, self.store, clock=clock)
        # Sincronización entre DBs (DB-4). El conjunto se mantiene al día con cada entrada nueva del WAL.
        self.entries = EntrySet(entries)
        self.wal.subscribe(self.entries.add)
        self.sync = SyncService(self.node_id, self.incarnation, self.wal, self.state, self.entries,
                                observe=self.write.observe)
        self.sync_loop = SyncLoop(self.sync, self._db_peers, transport if transport is not None else PeerClient(),
                                  clock=clock, t_sync_ms=cfg.t_sync_ms)
        self._lock = threading.RLock()
        self._running = False
        log.info("nodo %s (incarnation %s): %d entradas en el WAL", self.node_id, short(self.incarnation), len(entries))

    def start(self) -> None:
        with self._lock:
            self._running = True
        self.sync_loop.start()
        log.info("nodo %s listo", self.node_id)

    def stop(self) -> None:
        self.sync_loop.stop()
        with self._lock:
            self._running = False
            self.wal.close()
        log.info("nodo %s detenido", self.node_id)

    def _db_peers(self) -> list:
        return [p for p in self.discovery.peers(Role.DB) if p.node_id != self.node_id]

    # ------------------------------------------------------------------------------------------ común
    def ping(self) -> dict:
        return {"status": "ok"}

    def list_model_definitions(self) -> list[dict]:
        return catalog.list_definitions()

    # ------------------------------------------------------------------------------------------ helpers
    def _submit(self, op: str, payload: dict, key: str) -> dict:
        try:
            return self.write.submit(op, payload, key=key)
        except ValueError as exc:              # payload que el estado no aceptaría: es culpa de la petición
            raise bad_request("invalid_request", str(exc)) from None

    def _own_job(self, client_id: str, job_id: str) -> dict:
        job = self.state.job(job_id) if isinstance(job_id, str) else None
        if job is None or self.state.job_client(job_id) != client_id:
            raise not_found()                  # ajeno e inexistente se responden igual
        return job

    def _own_model(self, client_id: str, model_id: str) -> dict:
        model = self.state.model(model_id) if isinstance(model_id, str) else None
        if model is None or self.state.model_client(model_id) != client_id:
            raise not_found()
        return model

    # ------------------------------------------------------------------------------------------ cliente: datasets
    def create_dataset(self, client_id, client_request_id, name, sha256, size, data) -> dict:
        if ids.sha256_hex(data) != sha256 or len(data) != size:
            raise bad_request("hash_mismatch", "sha256/size no coinciden con el contenido")
        did = ids.derive_dataset_id(client_id, client_request_id)
        row = self.state.dataset(client_id, did)
        if row is not None:
            if row["sha256"] != sha256:
                raise conflict("request_id_reused", "client_request_id ya se usó con otro contenido")
            return self._dataset_response(row)
        same = self.state.dataset_by_sha(client_id, sha256)
        if same is not None:                    # el mismo contenido ya está guardado para este cliente
            log.info("dataset %s ya existía (mismo contenido): no se guarda otra copia", short(same["dataset_id"]))
            return {**self._dataset_response(same), "already_existed": True}
        meta = dataset.analyze(data, self.cfg.max_dataset_bytes)            # 400 si el CSV es inválido
        self.store.put(sha256, data)           # primero el artefacto: ninguna entrada apunta a un dataset ausente
        payload = {"dataset_id": did, "client_id": client_id, "name": name, "sha256": sha256, "size": size,
                   **meta.to_dict(), "client_request_id": client_request_id}
        names = dataset.class_names_of(data)
        if names is not None:
            payload["class_names"] = names
        self._submit(W.DATASET_CREATED, payload, did)
        row = self.state.dataset(client_id, did)
        log.info("dataset %s guardado: %d filas, %d características, clases=%s", short(did), row["n_rows"],
                 row["n_features"], row["classes"])
        return self._dataset_response(row)

    @staticmethod
    def _dataset_response(row: dict) -> dict:
        out = {"dataset_id": row["dataset_id"], "n_rows": row["n_rows"], "n_features": row["n_features"],
               "classes": row["classes"], "entry_id": entry_text(row["entry_id"])}
        if row.get("class_names") is not None:
            out["class_names"] = row["class_names"]
        return out

    def list_datasets(self, client_id, limit=100, cursor=None) -> list[dict]:
        return page(self.state.datasets(client_id), "dataset_id", limit, cursor)

    def get_dataset(self, client_id, dataset_id) -> dict:
        row = self.state.dataset(client_id, dataset_id) if isinstance(dataset_id, str) else None
        if row is None:
            raise not_found()
        return {"dataset_id": row["dataset_id"], "name": row["name"], "sha256": row["sha256"], "size": row["size"],
                "replicas": 1 if self.store.has(row["sha256"]) else 0}

    # ------------------------------------------------------------------------------------------ cliente: jobs
    def create_job(self, client_id, client_request_id, dataset_id, model_def_id, hyperparams=None) -> dict:
        jid = ids.derive_job_id(client_id, client_request_id)
        md = catalog.get(model_def_id)                                          # 400
        if hyperparams is not None and not isinstance(hyperparams, dict):
            raise bad_request("invalid_hyperparams", "hyperparams debe ser un objeto")
        hp = catalog.merge_hyperparams(md, hyperparams)                         # 400
        existing = self.state.job(jid)
        if existing is not None:
            if (existing["dataset_id"], existing["model_def_id"], existing["hyperparams"]) != (dataset_id, model_def_id, hp):
                raise conflict("request_id_reused", "client_request_id ya se usó con otros parámetros")
            return {"job_id": jid, "entry_id": entry_text(self.state.request_entry(jid))}
        ds = self.state.dataset(client_id, dataset_id) if isinstance(dataset_id, str) else None
        if ds is None:
            raise bad_request("dataset_not_found", "el dataset no existe o no es tuyo")
        catalog.check_compatibility(md, DatasetMeta.from_dict(ds))             # 400
        if not self.store.has(ds["sha256"]):
            raise unavailable("dataset_unavailable", "el dataset aún no está disponible")
        total = catalog.compute_total_batches(hp, ds["n_rows"])
        result = self._submit(W.JOB_CREATED, {
            "job_id": jid, "client_id": client_id, "dataset_id": dataset_id, "model_def_id": model_def_id,
            "hyperparams": hp, "total_batches": total, "client_request_id": client_request_id}, jid)
        log.info("job %s creado: %s sobre dataset %s, %d batches", short(jid), md.algorithm, short(dataset_id), total)
        return {"job_id": jid, "entry_id": entry_text(result["entry_id"])}

    def get_job(self, client_id, job_id) -> dict:
        self.assigner.reap()
        return self._own_job(client_id, job_id)

    def list_jobs(self, client_id, estado=None, limit=100, cursor=None) -> list[dict]:
        self.assigner.reap()
        rows = [j for j in self.state.jobs(client_id) if estado is None or j["estado"] == estado]
        return page(rows, "job_id", limit, cursor)

    def cancel_job(self, client_id, client_request_id, job_id) -> dict:
        with self._lock:
            job = self._own_job(client_id, job_id)
            cid = ids.derive_cancel_id(client_id, client_request_id)
            if self.state.request_entry(cid) is None:                          # no es un reintento
                self.assigner.reap()
                if self.state.job(job_id)["estado"] in C.TERMINAL_STATES:
                    raise conflict("job_terminal", f"el job ya está {self.state.job(job_id)['estado']}")
                self.assigner.revoke_for_cancel(job["job_id"])
            result = self._submit(W.JOB_CANCELLED, {"job_id": job["job_id"]}, cid)    # 409 si cid era de otro job
            if result["created"]:
                log.info("job %s CANCELADO", short(job_id))
            return {"estado": C.CANCELADO, "entry_id": entry_text(result["entry_id"])}

    def get_job_metrics(self, client_id, job_id) -> dict:
        self.assigner.reap()
        job = self._own_job(client_id, job_id)
        rows = [{"batch_idx": b["batch_idx"], "metrics": b["metrics"]} for b in self.state.batches(job["job_id"])]
        final = None
        if job["model_id"]:                                                    # solo los COMPLETADO; None si el modelo se borró
            final = next((v["metrics"] for v in self.state.model_versions(job["model_id"]) if v["canonical"]), None)
        return {"job_id": job["job_id"], "estado": job["estado"], "batches": rows, "final": final}

    # ------------------------------------------------------------------------------------------ cliente: modelos
    def list_models(self, client_id, limit=100, cursor=None) -> list[dict]:
        return page(self.state.models(client_id), "model_id", limit, cursor)

    def list_model_versions(self, client_id, model_id) -> list[dict]:
        self._own_model(client_id, model_id)
        return self.state.model_versions(model_id)

    def get_model_version(self, client_id, model_id, version_id) -> dict:
        self._own_model(client_id, model_id)
        version = self.state.model_version(model_id, version_id)
        if version is None:
            raise not_found()
        return version

    def delete_model_version(self, client_id, client_request_id, model_id, version_id) -> dict:
        with self._lock:
            key = ids.derive_delete_id(client_id, client_request_id)
            payload = {"model_id": model_id, "version_id": version_id, "client_id": client_id}
            if self.state.request_entry(key) is None:                          # no es un reintento
                self._own_model(client_id, model_id)
                if self.state.model_version(model_id, version_id) is None:
                    raise not_found()
            result = self._submit(W.MODEL_VERSION_DELETED, payload, key)      # 409 si key era de otra versión
            remaining = self.state.model(model_id)
            if result["created"]:
                log.info("versión %s borrada del modelo %s%s", short(version_id), short(model_id),
                         "" if remaining else " (era la única: el modelo desaparece)")
            return {"deleted": version_id, "model_deleted": remaining is None,
                    "canonical_version_id": remaining["canonical_version_id"] if remaining else None,
                    "entry_id": entry_text(result["entry_id"])}

    def get_model_stats(self, client_id, model_id, version_id=None, from_minute=None, to_minute=None) -> dict:
        if self.inference is None:
            raise NotImplementedError("InferenceService")      # TODO(WD-10)
        return self.inference.model_stats(client_id, model_id, version_id, from_minute, to_minute)

    def predict(self, client_id, model_id, input, version_id=None, version=None) -> dict:
        if self.inference is None:
            raise NotImplementedError("InferenceService")      # TODO(WD-10)
        return self.inference.predict(client_id, model_id, input, version_id, version)

    # ------------------------------------------------------------------------------------------ worker
    def register_worker(self, worker_id) -> WorkerConfig:
        return self.assigner.register_worker(worker_id)

    def request_job(self, worker_id) -> Assignment | None:
        return self.assigner.request_job(worker_id)

    def renew_lease(self, worker_id, attempt_id) -> str:
        return self.assigner.renew_lease(worker_id, attempt_id)

    def put_artifact(self, sha256, data) -> None:
        self.store.put(sha256, data)           # 400 si el hash no coincide

    def get_artifact(self, sha256) -> bytes:
        return self.store.get(sha256)          # 503 artifact_unavailable si falta o está corrupto

    def upload_checkpoint(self, worker_id, attempt_id, batch_idx, sha256, metrics) -> str:
        return self.assigner.upload_checkpoint(worker_id, attempt_id, batch_idx, sha256, metrics)

    def complete_job(self, worker_id, attempt_id, model_sha256, metrics) -> str:
        return self.assigner.complete_job(worker_id, attempt_id, model_sha256, metrics)

    def report_failure(self, worker_id, attempt_id, error) -> None:
        self.assigner.report_failure(worker_id, attempt_id, error)

    def report_unavailable(self, worker_id, attempt_id, sha256) -> None:
        self.assigner.report_unavailable(worker_id, attempt_id, sha256)
