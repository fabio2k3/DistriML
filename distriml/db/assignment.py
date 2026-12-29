"""Asignación de trabajos (lado del CA).

Atiende las operaciones de los workers (`register_worker`, `request_job`, `renew_lease`, `upload_checkpoint`,
`complete_job`, `report_failure`, `report_unavailable`) con la misma firma y los mismos resultados que
`common/interfaces.DBService`; esa interfaz es el contrato con los workers. Reutilizar la lógica de
`db/service.py` del prototipo (leases, backoff, presupuestos de reintento) cambiando el almacén: ahora cada
cambio de estado es una entrada del WAL confirmada por la mayoría.

Invariante: un solo attempt vigente por job dentro de una vista. Solo el CA crea attempt_id, comprueba que no hay
otro vigente antes de crear, y lo escribe en el WAL ANTES de responder al worker. Un RenewLease o UploadCheckpoint
con un attempt no vigente se rechaza. Entre vistas distintas pueden coexistir dos attempts del mismo job: se
resuelven por el merge (attempt ganador).

El registro de workers y sus heartbeats viven en memoria del CA (no van al WAL): tras un cambio de CA los workers
se re-registran. Un worker que deja de renovar durante 3 × t_sync se da por perdido y su attempt se revoca.

Un checkpoint k está confirmado solo cuando su artefacto está replicado en quorum(|R0|) nodos Y la entrada
BATCH_CONFIRMED está confirmada en el WAL; solo entonces el worker recibe CONFIRMED.

Qué guarda el WAL y qué no
  - En el WAL (todo lo que cambia el estado del job): JOB_ASSIGNED, BATCH_CONFIRMED, ATTEMPT_REVOKED, JOB_COMPLETED y
    JOB_FAILED. El estado PENDIENTE de un job tras una revocación NO se escribe: lo deriva `DerivedState`.
  - En memoria (volátil): cuándo renovó cada attempt, cuáles ya arrancaron (renovaron o confirmaron un batch), a
    partir de cuándo se puede reasignar un job tras perder a su worker y qué workers se han visto.

Presupuestos de reintento: los contadores (`attempts_count`, `lost_count`, `unstarted_count`) los DERIVA el estado
del conjunto de revocaciones; este módulo solo compara contra los topes de `Config` y escribe JOB_FAILED cuando
alguno se agota (también en `request_job`, por si una caída dejó el job PENDIENTE con el tope ya superado).

Alcance actual (una sola DB, Hito 1): el artefacto de un checkpoint o del modelo final se comprueba contra el
almacén local. La replicación a quorum(|R0|) antes de confirmar la entrada la aporta `ArtifactReplicator` (WD-9) en
el Hito 2. Si un artefacto de partida falta, el job no arranca hasta que vuelva a estar disponible (no se retrocede
`next_batch`).

Dependencias inyectadas: `cfg` (tiempos y topes), `write` (WritePath: todas las escrituras pasan por `as_ca`),
`state` (DerivedState: todas las lecturas), `store` (ArtifactStore local) y `clock` (ms monótono; mide leases y
retardos, nunca se usa para ordenar entradas).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable

from distriml.common import catalog, constants as C, ids
from distriml.common.artifacts import ArtifactStore
from distriml.common.config import Config
from distriml.common.dataset import DatasetMeta
from distriml.common.errors import bad_request, unavailable
from distriml.common.interfaces import Assignment, WorkerConfig
from distriml.db import scheduler, wal as W
from distriml.db.state import DerivedState
from distriml.db.write_path import WritePath

log = logging.getLogger("distriml.db.assign")


def _short(text: str, n: int = 8) -> str:
    return str(text)[:n]


class Assigner:
    def __init__(self, cfg: Config, write: WritePath, state: DerivedState, store: ArtifactStore, *,
                 clock: Callable[[], int] | None = None):
        self.cfg = cfg
        self._write, self._state, self._store = write, state, store
        self._clock = clock or (lambda: int(time.monotonic() * 1000))
        self._lock = threading.RLock()
        # Estado volátil del CA.
        self._last_renew_ms: dict[str, int] = {}        # SOLO attempts ACTIVOS -> último renew
        self._started: set[str] = set()                 # attempts activos que ya renovaron o confirmaron un batch
        self._not_before_ms: dict[str, int] = {}        # job_id -> no reasignar antes de este instante
        self._workers: dict[str, int] = {}              # worker_id -> última vez visto
        # Tras un arranque, los attempts vigentes reciben un plazo nuevo completo: sus workers pudieron no poder
        # renovar mientras la DB estaba caída.
        now = self._clock()
        for a in state.active_attempts():
            self._last_renew_ms[a["attempt_id"]] = now
            if any(b["attempt_id"] == a["attempt_id"] for b in state.batches(a["job_id"])):
                self._started.add(a["attempt_id"])

    # ------------------------------------------------------------------------------------------ workers
    def register_worker(self, worker_id: str) -> WorkerConfig:
        with self._lock:
            if not isinstance(worker_id, str) or not worker_id:
                raise bad_request("invalid_worker_id", "worker_id debe ser un texto no vacío")
            self._touch(worker_id)
            return WorkerConfig(worker_id, self.cfg.renew_interval_ms, self.cfg.lease_duration_ms)

    def request_job(self, worker_id: str) -> Assignment | None:
        with self._lock:
            self._check_worker(worker_id)
            self._touch(worker_id)
            self.reap()
            pending = []
            for job in self._state.pending_jobs():
                job = self._retreat_over_lost_checkpoints(job)
                if self._exhausted(job):                    # tope superado sin que nadie escribiera JOB_FAILED
                    self._fail(job["job_id"], "presupuesto de reintentos agotado")
                else:
                    pending.append(job)
            job = scheduler.pick_next_job(pending, self._clock(), self._not_before_ms, self._startable)
            if job is None:
                return None
            ds = self._state.dataset(job["client_id"], job["dataset_id"])
            base = job["base"]
            aid = ids.new_attempt_id()
            # El attempt se escribe en el WAL ANTES de responder al worker.
            self._write.as_ca(W.JOB_ASSIGNED, {
                "job_id": job["job_id"], "attempt_id": aid, "worker_id": worker_id,
                "lease_duration_ms": self.cfg.lease_duration_ms,
                "base": [base["attempt_id"], base["batch_idx"]] if base else None})
            self._last_renew_ms[aid] = self._clock()
            self._not_before_ms.pop(job["job_id"], None)
            log.info("job %s asignado a %s: attempt %s desde el batch %d de %d", _short(job["job_id"]), worker_id,
                     _short(aid), job["next_batch"], job["total_batches"])
            return Assignment(job["job_id"], aid, job["next_batch"], job["total_batches"], ds["sha256"],
                              DatasetMeta.from_dict(ds).to_dict(), catalog.get(job["model_def_id"]).algorithm,
                              dict(job["hyperparams"]), self.cfg.lease_duration_ms,
                              base["checkpoint_sha256"] if base else None)

    def renew_lease(self, worker_id: str, attempt_id: str) -> str:
        with self._lock:
            self._touch(worker_id)
            self.reap()
            if self._vigente(attempt_id) is None:
                return C.RENEW_REVOKED
            self._last_renew_ms[attempt_id] = self._clock()
            self._started.add(attempt_id)
            return C.RENEW_CONTINUE

    def upload_checkpoint(self, worker_id: str, attempt_id: str, batch_idx: int,
                          sha256: str, metrics: dict) -> str:
        with self._lock:
            self.reap()
            a = self._vigente(attempt_id)
            if a is None:
                return C.CKPT_REJECTED
            job = self._state.job(a["job_id"])
            if not isinstance(batch_idx, int) or isinstance(batch_idx, bool):
                return C.CKPT_REJECTED
            existing = self._state.batch(job["job_id"], batch_idx)
            if existing is not None:                        # reintento de un batch ya confirmado
                return C.CKPT_CONFIRMED if existing["attempt_id"] == attempt_id else C.CKPT_REJECTED
            if batch_idx != job["last_confirmed_batch"] + 1 or batch_idx > job["total_batches"]:
                return C.CKPT_REJECTED
            self._check_metrics(metrics)
            if not self._store.has(sha256):                 # TODO(WD-9, Hito 2): replicar a quorum(|R0|)
                return C.CKPT_RETRY
            self._write.as_ca(W.BATCH_CONFIRMED, {
                "job_id": job["job_id"], "attempt_id": attempt_id, "batch_idx": batch_idx,
                "checkpoint_sha256": sha256, "metrics": metrics})
            self._last_renew_ms[attempt_id] = self._clock()
            self._started.add(attempt_id)
            return C.CKPT_CONFIRMED

    def complete_job(self, worker_id: str, attempt_id: str, model_sha256: str, metrics: dict) -> str:
        with self._lock:
            self.reap()
            a = self._state.attempt(attempt_id) if isinstance(attempt_id, str) else None
            if a is not None and self._state.job(a["job_id"])["canonical_version_id"] == attempt_id:
                return C.COMPLETE_OK                        # reintento de un cierre que ya se aplicó
            a = self._vigente(attempt_id)
            if a is None:
                return C.COMPLETE_REJECTED
            job = self._state.job(a["job_id"])
            if job["last_confirmed_batch"] != job["total_batches"]:
                return C.COMPLETE_REJECTED
            self._check_metrics(metrics)
            if not self._store.has(model_sha256):           # TODO(WD-9, Hito 2): replicar a quorum(|R0|)
                raise unavailable("artifact_unavailable", "el modelo final no está en el almacén")
            self._write.as_ca(W.JOB_COMPLETED, {
                "job_id": job["job_id"], "attempt_id": attempt_id, "model_sha256": model_sha256, "metrics": metrics})
            self._forget(attempt_id)
            log.info("job %s COMPLETADO por el attempt %s", _short(job["job_id"]), _short(attempt_id))
            return C.COMPLETE_OK

    def report_failure(self, worker_id: str, attempt_id: str, error: str) -> None:
        with self._lock:
            a = self._vigente(attempt_id)
            if a is not None:
                log.warning("worker %s reporta fallo en el attempt %s: %s", worker_id, _short(attempt_id),
                            _short(str(error), 200))
                self._revoke(a, C.WORKER_ERROR)

    def report_unavailable(self, worker_id: str, attempt_id: str, sha256: str) -> None:
        with self._lock:
            a = self._vigente(attempt_id)
            if a is not None:
                log.warning("worker %s no pudo obtener el artefacto %s (attempt %s)", worker_id, _short(str(sha256)),
                            _short(attempt_id))
                self._revoke(a, C.ARTIFACT_UNAVAILABLE)

    def revoke_for_cancel(self, job_id: str) -> None:
        """Revoca (motivo CANCEL) el attempt vigente de un job que su dueño cancela. No cuenta en ningún tope. Si no
        hay attempt vigente no hace nada. El nodo escribe después JOB_CANCELLED."""
        with self._lock:
            self.reap()
            job = self._state.job(job_id)
            aid = job["attempt_vigente"] if job else None
            if aid is not None:
                self._write.as_ca(W.ATTEMPT_REVOKED, {"job_id": job_id, "attempt_id": aid, "reason": C.CANCEL})
                self._forget(aid)
                log.info("attempt %s revocado (CANCEL): job %s", _short(aid), _short(job_id))
            self._not_before_ms.pop(job_id, None)

    def reap(self) -> None:
        """Revoca los attempts cuyo lease venció (plazo = último renew + lease + margen). Se llama al inicio de
        cada operación de worker y periódicamente desde el nodo."""
        with self._lock:
            now = self._clock()
            for aid, last in list(self._last_renew_ms.items()):
                a = self._state.attempt(aid)
                if a is None or a["estado"] != C.ATTEMPT_ACTIVO:        # lo cerró otro camino (cancelación, cierre)
                    self._forget(aid)
                    continue
                deadline = scheduler.lease_deadline_ms(last, a["lease_duration_ms"], self.cfg.epsilon_ms)
                if now > deadline:
                    self._revoke(a, scheduler.revoke_reason_for_expired(aid in self._started), lost_at_ms=deadline)

    # ------------------------------------------------------------------------------------------ internos
    def _touch(self, worker_id: str) -> None:
        if worker_id not in self._workers:
            log.info("worker %s visto por primera vez", worker_id)
        self._workers[worker_id] = self._clock()

    @staticmethod
    def _check_worker(worker_id) -> None:
        if not isinstance(worker_id, str) or not worker_id:
            raise bad_request("invalid_worker_id", "worker_id debe ser un texto no vacío")

    @staticmethod
    def _check_metrics(metrics) -> None:
        """Las métricas van al WAL en JSON canónico: deben ser un objeto sin NaN ni infinitos."""
        try:
            if not isinstance(metrics, dict):
                raise TypeError
            json.dumps(metrics, allow_nan=False)
        except (TypeError, ValueError):
            raise bad_request("invalid_metrics", "metrics debe ser un objeto JSON con números finitos") from None

    def _vigente(self, attempt_id: str) -> dict | None:
        """El attempt si está ACTIVO (es el vigente de su job); si no, None."""
        a = self._state.attempt(attempt_id) if isinstance(attempt_id, str) else None
        return a if a is not None and a["estado"] == C.ATTEMPT_ACTIVO else None

    def _forget(self, attempt_id: str) -> None:
        self._last_renew_ms.pop(attempt_id, None)
        self._started.discard(attempt_id)

    def _startable(self, job: dict) -> bool:
        """El job puede arrancar si su dataset y el checkpoint de partida están en el almacén."""
        ds = self._state.dataset(job["client_id"], job["dataset_id"])
        if ds is None or not self._store.has(ds["sha256"]):
            return False
        base = job["base"]
        return base is None or self._store.has(base["checkpoint_sha256"])

    def _exhausted(self, job: dict) -> bool:
        """Algún presupuesto de reintentos agotado, sobre los contadores derivados del conjunto de revocaciones."""
        return (job["attempts_count"] >= self.cfg.max_attempts or job["lost_count"] >= self.cfg.max_lost
                or job["unstarted_count"] >= self.cfg.max_unstarted)

    def _retreat_over_lost_checkpoints(self, job: dict) -> dict:
        """Si el checkpoint desde el que continuaría el job ya no está disponible, el job retrocede al último que sí
        lo está (o a empezar de cero si no queda ninguno), en lugar de esperar indefinidamente.

        El retroceso es un hecho del WAL, no una edición del estado: se escribe ATTEMPT_REVOKED{ARTIFACT_UNAVAILABLE,
        lost_batch = k} sobre el attempt dueño del batch k, que invalida ese batch y los suyos posteriores y deja la
        cadena en k - 1 en todas las DBs. Se repite mientras el nuevo punto de partida también falte; cada vuelta
        acorta la cadena, así que termina. No gasta presupuesto de reintentos.

        TODO(WD-9, Hito 2): "no disponible" será "ninguna DB alcanzable lo tiene tras intentar recuperarlo"; con una
        sola DB basta con que falte en el almacén local."""
        while job["base"] is not None and not self._store.has(job["base"]["checkpoint_sha256"]):
            base = job["base"]
            self._write.as_ca(W.ATTEMPT_REVOKED, {"job_id": job["job_id"], "attempt_id": base["attempt_id"],
                                                  "reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": base["batch_idx"]})
            log.warning("job %s: se perdió el checkpoint %d del attempt %s; retrocede", _short(job["job_id"]),
                        base["batch_idx"], _short(base["attempt_id"]))
            job = next(j for j in self._state.pending_jobs() if j["job_id"] == job["job_id"])
            if job["base"] == base:                                # no avanzó: no se entra en bucle
                break
        return job

    def _fail(self, job_id: str, why: str) -> None:
        self._write.as_ca(W.JOB_FAILED, {"job_id": job_id})
        self._not_before_ms.pop(job_id, None)
        log.warning("job %s -> FALLIDO (%s)", _short(job_id), why)

    def _revoke(self, attempt: dict, reason: str, lost_at_ms: int | None = None) -> None:
        """Escribe la revocación de un attempt vigente y, si agota un presupuesto, JOB_FAILED. `lost_at_ms` es el
        instante en que se perdió al worker (el vencimiento de su lease): el retardo de reasignación cuenta desde ahí
        y no desde que la DB lo detecta, porque la revisión es perezosa."""
        aid, jid = attempt["attempt_id"], attempt["job_id"]
        self._write.as_ca(W.ATTEMPT_REVOKED, {"job_id": jid, "attempt_id": aid, "reason": reason})
        self._forget(aid)
        job = self._state.job(jid)                           # los contadores ya incluyen esta revocación
        if self._exhausted(job):
            self._fail(jid, f"{reason}: errores {job['attempts_count']}/{self.cfg.max_attempts}, "
                            f"pérdidas {job['lost_count']}/{self.cfg.max_lost}, "
                            f"sin arrancar {job['unstarted_count']}/{self.cfg.max_unstarted}")
            return
        delay = ""
        if reason == C.WORKER_LOST:
            wait = scheduler.backoff_ms(job["lost_count"], self.cfg.t_sync_ms)
            self._not_before_ms[jid] = (self._clock() if lost_at_ms is None else lost_at_ms) + wait
            delay = f", se reasigna en {wait} ms"
        level = log.warning if reason in (C.WORKER_LOST, C.WORKER_ERROR) else log.info
        level("attempt %s revocado (%s): job %s -> %s (errores %d/%d, pérdidas %d/%d%s)", _short(aid), reason,
              _short(jid), job["estado"], job["attempts_count"], self.cfg.max_attempts, job["lost_count"],
              self.cfg.max_lost, delay)
