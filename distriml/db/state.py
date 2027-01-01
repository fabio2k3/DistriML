"""Estado derivado: tablas que se calculan a partir del conjunto de entradas.

`Resolve(E)` es una función pura del conjunto de entradas: no depende del orden de llegada ni del orden de
aplicación, y al recibir una entrada solo se recalcula la clave afectada (job, dataset, modelo o nodo). No hay
rollback ni snapshots. Una entrada cuya clave aún está incompleta (p. ej. un BATCH_CONFIRMED que llega antes
que su JOB_ASSIGNED) se guarda y espera; al llegar lo que falta, el resultado es el mismo.

Las reglas de decisión (ganador entre attempts, máximo monótono de estados, versión canónica de un modelo)
viven en `merge.py`; este módulo mantiene los índices, valida los payloads y llama a esas reglas.

Las vistas que devuelve coinciden con las de la API del cliente (ver `common/interfaces.py`), de modo que
`DBNode` puede responder lecturas locales sin traducir. Lo que devuelven son copias: se pueden modificar.

Contenido (payload) de cada operación. Todas pueden llevar `at` (ms desde epoch según el reloj del coordinador
al admitirla; es informativo y NO decide nada) y `key` (el id derivado de la petición del cliente, para
reconocer los reintentos):

    DATASET_CREATED        dataset_id, client_id, name, sha256, size, n_rows, n_features, classes (lista o null),
                           feature_mean, feature_std; opcionales: class_names, client_request_id
    JOB_CREATED            job_id, client_id, dataset_id, model_def_id, hyperparams (ya mezclados con los por
                           defecto), total_batches; opcional: client_request_id
    JOB_ASSIGNED           job_id, attempt_id, worker_id, lease_duration_ms, base ([attempt_id, batch] o null)
    ATTEMPT_REVOKED        job_id, attempt_id, reason (una de constants.REVOKE_REASONS); opcional: lost_batch (k >= 1,
                           solo con reason ARTIFACT_UNAVAILABLE): el checkpoint k de ESE attempt dejó de estar
                           disponible, así que los batches k, k+1... del attempt que el CA ya conocía al escribir la
                           entrada (los causalmente anteriores) dejan de valer y la cadena retrocede al batch k - 1.
                           No cuenta en ningún presupuesto de reintentos.
    BATCH_CONFIRMED        job_id, attempt_id, batch_idx (desde 1), checkpoint_sha256, metrics
    JOB_COMPLETED          job_id, attempt_id, model_sha256, metrics   (el modelo es UUIDv5(job_id); su versión es
                           el attempt_id, así que dos finalizaciones del mismo job no chocan de clave)
    JOB_FAILED             job_id
    JOB_CANCELLED          job_id
    MODEL_VERSION_DELETED  model_id, version_id, client_id
    MEMBERSHIP_CHANGED     node_id, incarnation, status (JOINING | ACTIVE | LEAVING | REMOVED); opcional: address
    GAP_CLOSED             leader_id, incarnation, from_counter, to_counter
    ARTIFACT_GC            sha256 (lista)

Una entrada cuyo payload no cumple su forma se conserva (el conjunto no se toca) pero NO tiene efecto, igual en
todas las DBs: ver `invalid_entries()`.

Qué no es estado derivado: los workers registrados, los leases y el último `renew` de cada attempt (viven en
memoria del coordinador), `reachable` y los estados FAILED / CATCHING_UP (locales de cada DB) y las
estadísticas de inferencia (G-Counter fuera del WAL).
"""
from __future__ import annotations

import copy
import threading
from typing import Iterable

from distriml.common import constants as C, ids
from distriml.db import merge, vclock, wal as W
from distriml.db.wal import EntryId, WALEntry

REVOKED_BY_MERGE = "MERGE"      # motivo mostrado de un attempt que queda fuera de la cadena ganadora (derivado)

_SCHEMA: dict[str, dict[str, str]] = {
    W.DATASET_CREATED: {"dataset_id": "str", "client_id": "str", "name": "str", "sha256": "str", "size": "int",
                        "n_rows": "int", "n_features": "int", "classes": "list|none", "feature_mean": "list",
                        "feature_std": "list"},
    W.JOB_CREATED: {"job_id": "str", "client_id": "str", "dataset_id": "str", "model_def_id": "str",
                    "hyperparams": "dict", "total_batches": "int"},
    W.JOB_ASSIGNED: {"job_id": "str", "attempt_id": "str", "worker_id": "str", "lease_duration_ms": "int",
                     "base": "base"},
    W.ATTEMPT_REVOKED: {"job_id": "str", "attempt_id": "str", "reason": "str"},
    W.BATCH_CONFIRMED: {"job_id": "str", "attempt_id": "str", "batch_idx": "pos", "checkpoint_sha256": "str",
                        "metrics": "dict"},
    W.JOB_COMPLETED: {"job_id": "str", "attempt_id": "str", "model_sha256": "str", "metrics": "dict"},
    W.JOB_FAILED: {"job_id": "str"},
    W.JOB_CANCELLED: {"job_id": "str"},
    W.MODEL_VERSION_DELETED: {"model_id": "str", "version_id": "str", "client_id": "str"},
    W.MEMBERSHIP_CHANGED: {"node_id": "str", "incarnation": "str", "status": "status"},
    W.GAP_CLOSED: {"leader_id": "str", "incarnation": "str", "from_counter": "pos", "to_counter": "pos"},
    W.ARTIFACT_GC: {"sha256": "list"},
}
_OPTIONAL = {"at": "int", "key": "str", "client_request_id": "str", "address": "str", "class_names": "list",
             "lost_batch": "pos"}
_JOB_OPS = (W.JOB_CREATED, W.JOB_ASSIGNED, W.ATTEMPT_REVOKED, W.BATCH_CONFIRMED, W.JOB_COMPLETED, W.JOB_FAILED,
            W.JOB_CANCELLED)
_TERMINAL_OF = {W.JOB_CANCELLED: C.CANCELADO, W.JOB_FAILED: C.FALLIDO, W.JOB_COMPLETED: C.COMPLETADO}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _kind_ok(value, kind: str) -> bool:
    if kind == "str":
        return isinstance(value, str) and bool(value)
    if kind == "int":
        return _is_int(value) and value >= 0
    if kind == "pos":
        return _is_int(value) and value >= 1
    if kind == "dict":
        return isinstance(value, dict)
    if kind == "list":
        return isinstance(value, list)
    if kind == "list|none":
        return value is None or isinstance(value, list)
    if kind == "status":
        return value in merge.MEMBERSHIP_ORDER
    if kind == "base":
        return value is None or (isinstance(value, (list, tuple)) and len(value) == 2 and _kind_ok(value[0], "str")
                                 and _kind_ok(value[1], "int"))
    return False


def payload_error(op: str, payload: dict) -> str | None:
    """Por qué un payload no es válido para la operación (texto breve), o None si lo es. Una entrada inválida se
    guarda pero no tiene efecto, así que el camino de escritura la rechaza ANTES de escribirla."""
    schema = _SCHEMA.get(op)
    if schema is None:
        return f"operación desconocida: {op!r}"
    if not isinstance(payload, dict):
        return "el payload debe ser un diccionario"
    for name, kind in schema.items():
        if name not in payload:
            return f"falta el campo {name!r}"
        if not _kind_ok(payload[name], kind):
            return f"el campo {name!r} no es válido ({kind})"
    for name, kind in _OPTIONAL.items():
        if name not in schema and payload.get(name) is not None and not _kind_ok(payload[name], kind):
            return f"el campo opcional {name!r} no es válido ({kind})"
    if payload.get("lost_batch") is not None and (op != W.ATTEMPT_REVOKED
                                                  or payload["reason"] != C.ARTIFACT_UNAVAILABLE):
        return "lost_batch solo va en ATTEMPT_REVOKED con reason ARTIFACT_UNAVAILABLE"
    if op == W.GAP_CLOSED and payload["from_counter"] > payload["to_counter"]:
        return "from_counter no puede superar a to_counter"
    return None


def _well_formed(entry: WALEntry) -> bool:
    return payload_error(entry.op, entry.payload) is None


def _tie(entry: WALEntry) -> tuple:
    """Orden total de desempate (peso del vc, entry_id): respeta la causalidad y es igual en todas las DBs."""
    return vclock.tie_key(entry.vc, entry.entry_id)


def _lowest(entries: Iterable[WALEntry]) -> WALEntry | None:
    return min(entries, key=_tie, default=None)


def _content(entry: WALEntry) -> dict:
    """Contenido de un alta sin los campos informativos: dos altas con el mismo contenido no son conflicto."""
    return {k: v for k, v in entry.payload.items() if k not in ("at", "key")}


class DerivedState:
    def __init__(self):
        self._lock = threading.RLock()
        self._entries: dict[EntryId, WALEntry] = {}
        self._invalid: set[EntryId] = set()
        # Entradas válidas agrupadas por la clave que las resuelve.
        self._by_dataset: dict[str, list[WALEntry]] = {}
        self._by_job: dict[str, list[WALEntry]] = {}
        self._by_node: dict[str, list[WALEntry]] = {}
        self._deletions: dict[str, list[WALEntry]] = {}       # model_id -> MODEL_VERSION_DELETED
        self._job_of_model: dict[str, str] = {}
        self._gap_entries: list[WALEntry] = []
        self._gc_entries: list[WALEntry] = []
        self._requests: dict[str, list[WALEntry]] = {}
        # Resultado de Resolve (se recalcula por clave).
        self._datasets: dict[str, dict] = {}
        self._dataset_tie: dict[str, tuple] = {}
        self._jobs: dict[str, dict] = {}                       # job_id -> resultado completo (ver _resolve_job)
        self._job_tie: dict[str, tuple] = {}
        self._models: dict[str, dict] = {}                     # model_id -> {"summary", "versions", "client_id", "tie"}
        self._membership: dict[str, dict] = {}
        self._conflicts: set[EntryId] = set()
        self._attempt_job: dict[str, str] = {}                 # attempt_id -> job_id

    # ---------------------------------------------------------------------------------------- escritura
    def apply(self, entry: WALEntry) -> set[str]:
        """Une la entrada al conjunto, recalcula las claves que toca y devuelve esas claves.
        Idempotente: aplicar dos veces la misma entrada no cambia nada (y devuelve un conjunto vacío)."""
        return self.apply_many([entry])

    def apply_many(self, entries: Iterable[WALEntry]) -> set[str]:
        """Como `apply` para varias entradas, recalculando cada clave una sola vez (arranque por replay).
        El resultado es el mismo que aplicarlas una a una, en cualquier orden."""
        with self._lock:
            dirty: set[str] = set()
            for entry in entries:
                if entry.entry_id in self._entries:
                    continue
                self._entries[entry.entry_id] = entry
                if not _well_formed(entry):
                    self._invalid.add(entry.entry_id)
                    continue
                dirty |= self._index(entry)
            for key in sorted(dirty):
                kind, _, name = key.partition(":")
                if kind == "dataset":
                    self._resolve_dataset(name)
                elif kind == "job":
                    self._resolve_job(name)
                elif kind == "node":
                    self._resolve_node(name)
            return dirty

    def _index(self, entry: WALEntry) -> set[str]:
        p, op = entry.payload, entry.op
        key = p.get("key") or (p.get("dataset_id") if op == W.DATASET_CREATED else
                               p.get("job_id") if op == W.JOB_CREATED else None)
        if key:
            self._requests.setdefault(key, []).append(entry)
        if op == W.DATASET_CREATED:
            self._by_dataset.setdefault(p["dataset_id"], []).append(entry)
            return {f"dataset:{p['dataset_id']}"}
        if op in _JOB_OPS:
            jid = p["job_id"]
            self._by_job.setdefault(jid, []).append(entry)
            self._job_of_model[ids.derive_model_id(jid)] = jid
            return {f"job:{jid}"} | ({f"model:{ids.derive_model_id(jid)}"} if op == W.JOB_COMPLETED else set())
        if op == W.MODEL_VERSION_DELETED:
            mid = p["model_id"]
            self._deletions.setdefault(mid, []).append(entry)
            jid = self._job_of_model.get(mid)
            return {f"job:{jid}", f"model:{mid}"} if jid else {f"model:{mid}"}
        if op == W.MEMBERSHIP_CHANGED:
            self._by_node.setdefault(p["node_id"], []).append(entry)
            return {f"node:{p['node_id']}"}
        if op == W.GAP_CLOSED:
            self._gap_entries.append(entry)
            return {"gap"}
        if op == W.ARTIFACT_GC:
            self._gc_entries.append(entry)
            return {"gc"}
        return set()

    # ---------------------------------------------------------------------------------------- Resolve
    def _resolve_dataset(self, did: str) -> None:
        entries = sorted(self._by_dataset.get(did, []), key=_tie)
        winner = entries[0] if entries else None
        self._conflicts.difference_update(e.entry_id for e in entries)
        for other in entries[1:]:
            if _content(other) != _content(winner):
                self._conflicts.add(other.entry_id)             # CONFLICTIVA: no tiene efectos
        if winner is None:
            self._datasets.pop(did, None)
            self._dataset_tie.pop(did, None)
            return
        p = winner.payload
        row = {k: p[k] for k in ("dataset_id", "client_id", "name", "sha256", "size", "n_rows", "n_features",
                                 "classes", "feature_mean", "feature_std")}
        if "class_names" in p:
            row["class_names"] = p["class_names"]
        row.update(created_at=p.get("at", 0), client_request_id=p.get("client_request_id"),
                   entry_id=list(winner.entry_id))
        self._datasets[did] = row
        self._dataset_tie[did] = _tie(winner)

    def _resolve_node(self, node_id: str) -> None:
        rows = [{"incarnation": e.payload["incarnation"], "status": e.payload["status"],
                 "address": e.payload.get("address"), "tie": _tie(e)} for e in self._by_node.get(node_id, [])]
        merged = merge.merge_membership(rows)
        if merged:
            self._membership[node_id] = {"node_id": node_id, **merged}
        else:
            self._membership.pop(node_id, None)

    def _resolve_job(self, jid: str) -> None:
        mid = ids.derive_model_id(jid)
        entries = sorted(self._by_job.get(jid, []), key=_tie)
        creations = [e for e in entries if e.op == W.JOB_CREATED]
        created = creations[0] if creations else None
        self._conflicts.difference_update(e.entry_id for e in creations)
        for other in creations[1:]:
            if _content(other) != _content(created):
                self._conflicts.add(other.entry_id)
        if created is None:                      # el alta aún no ha llegado: el job es DESCONOCIDO y espera
            self._jobs.pop(jid, None)
            self._job_tie.pop(jid, None)
            self._drop_model(mid)
            return
        jp = created.payload

        assigned: dict[str, WALEntry] = {}
        revokes: dict[str, list[WALEntry]] = {}
        batch_entries: dict[str, list[WALEntry]] = {}
        completions: dict[str, WALEntry] = {}
        terminals: list[tuple[str, WALEntry]] = []
        for e in entries:                                          # ya ordenadas: la primera es la de menor tie
            aid = e.payload.get("attempt_id")
            if e.op == W.JOB_ASSIGNED:
                assigned.setdefault(aid, e)
            elif e.op == W.ATTEMPT_REVOKED:
                revokes.setdefault(aid, []).append(e)
            elif e.op == W.BATCH_CONFIRMED:
                batch_entries.setdefault(aid, []).append(e)
            elif e.op == W.JOB_COMPLETED:
                completions.setdefault(aid, e)
            if e.op in _TERMINAL_OF:
                terminals.append((_TERMINAL_OF[e.op], e))

        # Batches válidos: salvo que exista una revocación del attempt causalmente ANTERIOR al batch, o una
        # revocación con `lost_batch = k` que el CA escribió DESPUÉS de conocer el batch (causalmente posterior) y
        # que cubre su índice (>= k): su checkpoint ya no está disponible, igual que los siguientes.
        valid_batches: dict[str, dict[int, WALEntry]] = {}
        for aid, es in batch_entries.items():
            for b in es:
                rs = revokes.get(aid, [])
                if any(vclock.happened_before(r.vc, b.vc) for r in rs):
                    continue
                if any(r.payload.get("lost_batch") is not None and b.payload["batch_idx"] >= r.payload["lost_batch"]
                       and vclock.happened_before(b.vc, r.vc) for r in rs):
                    continue
                valid_batches.setdefault(aid, {}).setdefault(b.payload["batch_idx"], b)   # duplicados: la de menor tie

        attempts = {}
        for aid, a in assigned.items():
            base = a.payload["base"]
            attempts[aid] = {"attempt_id": aid, "base_attempt": base[0] if base else None,
                             "base_batch": base[1] if base else 0, "revoked": aid in revokes,
                             "batches": {k: vclock.weight(b.vc) for k, b in valid_batches.get(aid, {}).items()}}
        # Un attempt puede tener revocaciones o batches y no tener (todavía) su JOB_ASSIGNED: espera.
        ranking = merge.rank_attempts(attempts.values())
        winner = ranking[0] if ranking else None
        chain = merge.chain_of(winner, attempts) if winner else []
        chain = chain or []
        in_chain = {owner for owner, _ in chain} | ({winner} if winner else set())
        progress = len(chain)

        terminal = merge.terminal_state(kind for kind, _ in terminals)
        if terminal is not None:
            estado = terminal
        elif winner is not None and not attempts[winner]["revoked"]:
            estado = C.EN_EJECUCION
        else:
            estado = C.PENDIENTE
        vigente = winner if estado == C.EN_EJECUCION else None
        terminal_entry = _lowest(e for kind, e in terminals if kind == terminal) if terminal else None

        # Razón de revocación por attempt: la de su revocación de menor tie.
        reasons = {aid: rs[0].payload["reason"] for aid, rs in revokes.items()}
        counts = {"attempts_count": 0, "lost_count": 0, "unstarted_count": 0}
        for rs in revokes.values():                              # las de `lost_batch` retroceden la cadena, no penalizan
            plain = [r for r in rs if r.payload.get("lost_batch") is None]
            if not plain:
                continue
            reason = plain[0].payload["reason"]
            if reason == C.WORKER_ERROR:
                counts["attempts_count"] += 1
            elif reason == C.WORKER_LOST:
                counts["lost_count"] += 1
            elif reason in (C.NEVER_STARTED, C.ARTIFACT_UNAVAILABLE):
                counts["unstarted_count"] += 1

        attempt_views = []
        for aid, a in sorted(assigned.items(), key=lambda kv: _tie(kv[1])):
            active = aid == vigente
            if active:
                reason = None
            elif aid in reasons:
                reason = reasons[aid]
            elif aid in in_chain:
                reason = None                                     # terminó su parte o la completó
            else:
                reason = REVOKED_BY_MERGE
            attempt_views.append({"attempt_id": aid, "job_id": jid, "worker_id": a.payload["worker_id"],
                                  "estado": C.ATTEMPT_ACTIVO if active else C.ATTEMPT_REVOCADO,
                                  "revoke_reason": reason, "base_attempt": attempts[aid]["base_attempt"],
                                  "base_batch": attempts[aid]["base_batch"], "created_at": a.payload.get("at", 0),
                                  "lease_duration_ms": a.payload["lease_duration_ms"]})

        canonical_batches = set(chain)
        batch_rows = []
        for aid, per_k in valid_batches.items():
            for k, b in per_k.items():
                batch_rows.append({"job_id": jid, "attempt_id": aid, "batch_idx": k,
                                   "checkpoint_sha256": b.payload["checkpoint_sha256"], "metrics": b.payload["metrics"],
                                   "estado": C.BATCH_CONFIRMED if (aid, k) in canonical_batches else C.BATCH_DISCARDED,
                                   "entry_id": list(b.entry_id)})
        batch_rows.sort(key=lambda r: (r["batch_idx"], r["attempt_id"]))
        base_row = next((r for r in batch_rows if chain and (r["attempt_id"], r["batch_idx"]) == chain[-1]), None)

        # Modelo y versiones.
        deleted = {d.payload["version_id"] for d in self._deletions.get(mid, [])
                   if d.payload["client_id"] == jp["client_id"]}
        versions = [{"version_id": aid, "attempt_id": aid, "sha256": c.payload["model_sha256"],
                     "metrics": c.payload["metrics"], "completed_at": c.payload.get("at", 0),
                     "entry_id": list(c.entry_id), "deleted": aid in deleted}
                    for aid, c in sorted(completions.items(), key=lambda kv: _tie(kv[1]))]
        resolved = merge.resolve_model_versions(versions, ranking)
        alive = [v for v in resolved if not v["deleted"]]
        canonical = next((v for v in alive if v["canonical"]), None)
        if alive:
            self._models[mid] = {
                "client_id": jp["client_id"], "tie": _tie(_lowest(completions.values())),
                "summary": {"model_id": mid, "job_id": jid, "model_def_id": jp["model_def_id"],
                            "canonical_version_id": canonical["version_id"], "versions": len(alive),
                            "created_at": canonical["completed_at"], "metrics": canonical["metrics"]},
                "versions": [{"model_id": mid, "version_id": v["version_id"], "version": 1, "job_id": jid,
                              "model_def_id": jp["model_def_id"], "estado": v["estado"], "canonical": v["canonical"],
                              "sha256": v["sha256"], "metrics": v["metrics"]} for v in alive]}
        else:
            self._models.pop(mid, None)

        has_model = estado == C.COMPLETADO and bool(completions)
        view = {"job_id": jid, "dataset_id": jp["dataset_id"], "model_def_id": jp["model_def_id"], "estado": estado,
                "hyperparams": jp["hyperparams"], "total_batches": jp["total_batches"],
                "last_confirmed_batch": progress, "attempt_vigente": vigente, **counts,
                "model_id": mid if has_model else None,
                "canonical_version_id": canonical["version_id"] if has_model and canonical else None,
                "model_version": 1 if has_model and canonical else None, "created_at": jp.get("at", 0),
                "completed_at": terminal_entry.payload.get("at", 0) if terminal_entry else None,
                "attempts": [{k: a[k] for k in ("attempt_id", "worker_id", "estado", "revoke_reason", "base_batch",
                                                "created_at")} for a in attempt_views]}
        self._jobs[jid] = {"client_id": jp["client_id"], "view": view, "attempts": attempt_views,
                           "batches": batch_rows, "next_batch": progress + 1, "base": (
                               {"attempt_id": base_row["attempt_id"], "batch_idx": base_row["batch_idx"],
                                "checkpoint_sha256": base_row["checkpoint_sha256"]} if base_row else None)}
        self._job_tie[jid] = _tie(created)
        for a in attempt_views:
            self._attempt_job[a["attempt_id"]] = jid

    def _drop_model(self, mid: str) -> None:
        self._models.pop(mid, None)

    # ---------------------------------------------------------------------------------------- lecturas
    def _ordered(self, ties: dict[str, tuple], keys: Iterable[str]) -> list[str]:
        return sorted(keys, key=lambda k: (ties[k], k))

    # Datasets
    def dataset(self, client_id: str, dataset_id: str) -> dict | None:
        """Fila completa del dataset (con sus metadatos) o None si no existe o es de otro cliente."""
        with self._lock:
            row = self._datasets.get(dataset_id)
            return copy.deepcopy(row) if row is not None and row["client_id"] == client_id else None

    def datasets(self, client_id: str) -> list[dict]:
        """Datasets del cliente, en orden de creación: [{"dataset_id", "name", "sha256", "size"}]."""
        with self._lock:
            mine = [d for d, r in self._datasets.items() if r["client_id"] == client_id]
            return [{k: self._datasets[d][k] for k in ("dataset_id", "name", "sha256", "size")}
                    for d in self._ordered(self._dataset_tie, mine)]

    def dataset_by_sha(self, client_id: str, sha256: str) -> dict | None:
        """El dataset más antiguo del cliente con ese contenido (para no guardar dos copias)."""
        with self._lock:
            same = [d for d, r in self._datasets.items() if r["client_id"] == client_id and r["sha256"] == sha256]
            return copy.deepcopy(self._datasets[self._ordered(self._dataset_tie, same)[0]]) if same else None

    # Jobs
    def job(self, job_id: str) -> dict | None:
        """Estado completo del job con sus attempts (forma de `get_job`), o None si aún no se conoce su alta."""
        with self._lock:
            j = self._jobs.get(job_id)
            return copy.deepcopy(j["view"]) if j else None

    def job_client(self, job_id: str) -> str | None:
        """Dueño del job (el contrato oculta los jobs ajenos: quien responde compara con el client_id)."""
        with self._lock:
            j = self._jobs.get(job_id)
            return j["client_id"] if j else None

    def jobs(self, client_id: str) -> list[dict]:
        """Jobs del cliente en orden de creación (forma de `list_jobs`)."""
        with self._lock:
            mine = [i for i, j in self._jobs.items() if j["client_id"] == client_id]
            return [{k: self._jobs[i]["view"][k] for k in ("job_id", "dataset_id", "model_def_id", "estado",
                                                           "last_confirmed_batch", "total_batches")}
                    for i in self._ordered(self._job_tie, mine)]

    def attempt(self, attempt_id: str) -> dict | None:
        """Un attempt (job_id, worker_id, estado ACTIVO | REVOCADO, revoke_reason, base_attempt, base_batch,
        created_at, lease_duration_ms). Solo es ACTIVO el vigente de su job: sirve para el fencing."""
        with self._lock:
            j = self._jobs.get(self._attempt_job.get(attempt_id, ""))
            a = next((a for a in j["attempts"] if a["attempt_id"] == attempt_id), None) if j else None
            return copy.deepcopy(a)

    def active_attempts(self) -> list[dict]:
        """Los attempts ACTIVOS de todos los jobs (forma de `attempt`), en orden de creación. Lo usa el CA al
        arrancar para dar un plazo de lease nuevo a los attempts que sus workers pudieron no renovar mientras la DB
        estaba caída."""
        with self._lock:
            rows = [a for j in self._jobs.values() for a in j["attempts"] if a["estado"] == C.ATTEMPT_ACTIVO]
            return copy.deepcopy(sorted(rows, key=lambda a: (a["created_at"], a["attempt_id"])))

    def batches(self, job_id: str, include_discarded: bool = False) -> list[dict]:
        """Batches del job: {"job_id", "attempt_id", "batch_idx", "checkpoint_sha256", "metrics", "estado",
        "entry_id"}. Por defecto solo los canónicos (la cadena del attempt ganador), ordenados por batch_idx."""
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return []
            rows = [r for r in j["batches"] if include_discarded or r["estado"] == C.BATCH_CONFIRMED]
            return copy.deepcopy(rows)

    def batch(self, job_id: str, batch_idx: int) -> dict | None:
        """El batch canónico `batch_idx` del job, o None."""
        with self._lock:                        # solo se copia esa fila: un job puede tener miles de batches
            j = self._jobs.get(job_id)
            if j is None:
                return None
            return copy.deepcopy(next((r for r in j["batches"] if r["batch_idx"] == batch_idx
                                       and r["estado"] == C.BATCH_CONFIRMED), None))

    def pending_jobs(self) -> list[dict]:
        """Jobs en PENDIENTE (con su next_batch y la base desde la que continuar), en orden de llegada.

        Cada elemento: {"job_id", "client_id", "dataset_id", "model_def_id", "hyperparams", "total_batches",
        "created_at", "next_batch", "base" ({"attempt_id", "batch_idx", "checkpoint_sha256"} o None),
        "attempts_count", "lost_count", "unstarted_count"}."""
        with self._lock:
            out = []
            for i in sorted(self._jobs, key=lambda i: (self._jobs[i]["view"]["created_at"], self._job_tie[i], i)):
                j = self._jobs[i]
                if j["view"]["estado"] != C.PENDIENTE:
                    continue
                v = j["view"]
                out.append({"job_id": i, "client_id": j["client_id"], "dataset_id": v["dataset_id"],
                            "model_def_id": v["model_def_id"], "hyperparams": v["hyperparams"],
                            "total_batches": v["total_batches"], "created_at": v["created_at"],
                            "next_batch": j["next_batch"], "base": j["base"], "attempts_count": v["attempts_count"],
                            "lost_count": v["lost_count"], "unstarted_count": v["unstarted_count"]})
            return copy.deepcopy(out)

    # Modelos
    def model(self, model_id: str) -> dict | None:
        """Un modelo (forma de un elemento de `list_models`) o None si no existe o ya no le quedan versiones."""
        with self._lock:
            m = self._models.get(model_id)
            return copy.deepcopy(m["summary"]) if m else None

    def model_client(self, model_id: str) -> str | None:
        with self._lock:
            m = self._models.get(model_id)
            return m["client_id"] if m else None

    def models(self, client_id: str) -> list[dict]:
        """Modelos entrenados del cliente en orden de creación (forma de `list_models`)."""
        with self._lock:
            mine = {i: m["tie"] for i, m in self._models.items() if m["client_id"] == client_id}
            return [copy.deepcopy(self._models[i]["summary"]) for i in self._ordered(mine, mine)]

    def model_versions(self, model_id: str) -> list[dict]:
        """Versiones vigentes (no borradas) de un modelo (forma de `get_model_version`), por orden de creación."""
        with self._lock:
            m = self._models.get(model_id)
            return copy.deepcopy(m["versions"]) if m else []

    def model_version(self, model_id: str, version_id: str) -> dict | None:
        return next((v for v in self.model_versions(model_id) if v["version_id"] == version_id), None)

    # Membership y bookkeeping
    def membership(self) -> dict[str, dict]:
        """Por node_id: {"node_id", "incarnation" (la vigente), "status", "address", "incarnations"}."""
        with self._lock:
            return copy.deepcopy(self._membership)

    def request_entry(self, key: str) -> EntryId | None:
        """entry_id de la entrada que atendió la petición con ese id derivado (la de menor tie), o None. Un
        reintento recibe así exactamente lo mismo que la primera vez."""
        with self._lock:
            e = _lowest(self._requests.get(key, []))
            return e.entry_id if e else None

    def gaps_closed(self) -> dict[tuple[str, str], list[tuple[int, int]]]:
        """Rangos de counter cerrados por GAP_CLOSED, por (leader_id, incarnation), unidos y ordenados."""
        with self._lock:
            ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}
            for e in self._gap_entries:
                p = e.payload
                ranges.setdefault((p["leader_id"], p["incarnation"]), []).append((p["from_counter"], p["to_counter"]))
            merged = {}
            for key, rs in ranges.items():
                out: list[list[int]] = []
                for lo, hi in sorted(rs):
                    if out and lo <= out[-1][1] + 1:
                        out[-1][1] = max(out[-1][1], hi)
                    else:
                        out.append([lo, hi])
                merged[key] = [(lo, hi) for lo, hi in out]
            return merged

    def gc_authorized(self) -> frozenset[str]:
        """Artefactos cuyo borrado autoriza ARTIFACT_GC."""
        with self._lock:
            return frozenset(h for e in self._gc_entries for h in e.payload["sha256"] if isinstance(h, str))

    def invalid_entries(self) -> set[EntryId]:
        """Entradas del conjunto con un payload mal formado: no tienen ningún efecto."""
        with self._lock:
            return set(self._invalid)

    def conflicting_entries(self) -> set[EntryId]:
        """Altas (DATASET_CREATED, JOB_CREATED) con el mismo id que otra y contenido distinto que no prevalecieron."""
        with self._lock:
            return set(self._conflicts)

    def contains(self, entry_id: EntryId) -> bool:
        with self._lock:
            return tuple(entry_id) in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def snapshot(self) -> dict:
        """Todas las tablas derivadas en una estructura comparable (para pruebas y para volcar a `export/`).
        Dos DBs con el mismo conjunto de entradas devuelven exactamente lo mismo."""
        with self._lock:
            return copy.deepcopy({
                "datasets": {d: self._datasets[d] for d in sorted(self._datasets)},
                "jobs": {i: {"view": j["view"], "attempts": j["attempts"], "batches": j["batches"],
                             "next_batch": j["next_batch"], "base": j["base"], "client_id": j["client_id"]}
                         for i, j in sorted(self._jobs.items())},
                "models": {i: {"summary": m["summary"], "versions": m["versions"], "client_id": m["client_id"]}
                           for i, m in sorted(self._models.items())},
                "membership": {n: self._membership[n] for n in sorted(self._membership)},
                "gaps_closed": {f"{k[0]}/{k[1]}": v for k, v in sorted(self.gaps_closed().items())},
                "gc": sorted(self.gc_authorized()),
                "invalid": sorted(map(list, self._invalid)),
                "conflicts": sorted(map(list, self._conflicts)),
                "orders": {"datasets": self._ordered(self._dataset_tie, self._datasets),
                           "jobs": self._ordered(self._job_tie, self._jobs)},
            })
