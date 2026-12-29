"""Camino de escritura.

Contrato:  200 OK  ⇔  el CA tiene lease vigente y quorum(|R0|) nodos de R0 (incluido el CA) han escrito la entrada
con fsync y la han confirmado, con R0 = reachable(CA) fijado en la admisión. R0 no cambia durante la vida de la
entrada. Con |R0| = 1 basta la copia local.

Flujo (cliente -> cualquier DB):
  1. Idempotencia: la identidad de la entidad se deriva de (client_id, client_request_id); si ya existe se devuelve
     su resultado. Mismo id con contenido distinto => 409.
  2. La DB que recibe calcula el CA de su vista: sin CA => 503 no_ca; si el CA es otro, reenvía internamente
     (el cliente nunca recibe redirecciones).
  3. El CA fija R0, asigna entry_id (++counter), vc y term, escribe en su WAL con fsync y manda WALAppend a R0.
  4. Cada nodo de R0 rechaza si tiene promesa a otro CA; si no, escribe con fsync y confirma.
  5. Con quorum(|R0|) confirmaciones y lease vigente => CONFIRMED y 200. Si no llegan en t_confirm => 503 no_confirm:
     la entrada sigue viva y converge por sync (el cliente debe reconciliar por client_request_id; un 503 no
     significa ausencia).
Nunca hay un "aceptado provisional": o 200 o 503.

Alcance actual (una sola DB, |R0| = 1): están los pasos 1, 2 (con la DB como su propio CA), 3 y 5 con la copia local
como única confirmación. Quedan como puntos de extensión que fallan de forma explícita (NotImplementedError) en vez de
confirmar sin cumplir el contrato:
  - |R0| > 1: WALAppend a R0 y espera de la mayoría (varias DBs, `_confirm` y `on_wal_append`);
  - CA distinto de esta DB: reenvío interno al CA (`submit`);
  - lease del CA: lo aporta `current_ca` (devuelve None si no hay lease vigente => 503 no_ca).

Dependencias inyectadas (nada de red ni de reloj de pared dentro de la clase):
  reachable()   -> conjunto de node_id alcanzables desde esta DB (incluye la propia);
  current_ca()  -> node_id del CA de esta vista, o None si no hay uno con lease vigente;
  term()        -> mandato del CA que sella las entradas (fencing dentro de una vista);
  now_ms()      -> instante informativo `at` del payload (no interviene en ningún orden: el orden sale del `vc`).
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Callable

from distriml.common import ids
from distriml.common.errors import conflict, unavailable
from distriml.db import vclock, wal as W
from distriml.db.quorum import quorum
from distriml.db.state import DerivedState, payload_error
from distriml.db.wal import EntryId, WALEntry, WALStore

log = logging.getLogger("distriml.db.write")

_VOLATILE = ("at", "key")       # campos informativos: no cuentan al comparar dos peticiones


def _content(payload: dict) -> str:
    """Contenido de una petición sin los campos informativos, en forma canónica (una tupla y una lista JSON
    resultan iguales, que es lo que ocurre al releer el WAL)."""
    return json.dumps({k: v for k, v in payload.items() if k not in _VOLATILE}, sort_keys=True, ensure_ascii=True)


class WritePath:
    def __init__(self, node_id: str, incarnation: str, wal: WALStore, state: DerivedState, *,
                 reachable: Callable[[], frozenset[str]] | None = None,
                 current_ca: Callable[[], str | None] | None = None,
                 term: Callable[[], int] | None = None,
                 now_ms: Callable[[], int] | None = None):
        """`wal` y `state` ya vienen cargados (el arranque hace el replay). Con los valores por defecto la DB es una
        sola, su propia CA y escribe con term 1."""
        self.node_id, self.incarnation = node_id, incarnation
        self._wal, self._state = wal, state
        self._reachable = reachable or (lambda: frozenset({node_id}))
        self._current_ca = current_ca or (lambda: min(self._reachable() | {node_id}))
        self._term = term or (lambda: 1)
        self._now_ms = now_ms or ids.now_ms
        self._lock = threading.RLock()
        # Reloj vectorial de esta DB: el máximo de los `vc` de todas las entradas que conoce. Se reconstruye del WAL
        # al arrancar, así que tras un reinicio el contador y el reloj continúan donde se quedaron.
        self._vc: dict = {}
        for entry in wal.entries():
            self._vc = vclock.merge(self._vc, entry.vc)
        self._own = (node_id, incarnation)
        self._counter = max(wal.max_counter(node_id, incarnation), self._vc.get(self._own, 0))

    # ------------------------------------------------------------------------------------------ cliente
    def submit(self, op: str, payload: dict, *, key: str | None = None) -> dict:
        """Admite una operación de cliente. `key` es el id derivado que la hace idempotente (None para las
        operaciones internas, que no tienen petición de cliente que reintentar).
        Devuelve {"entry_id", "created"} (`created` False si la petición ya estaba atendida) o levanta
        ContractError (409 request_id_reused / 503 no_ca / 503 no_confirm)."""
        full = self._prepare(op, payload, key)
        found = self._lookup(op, full, key)                  # paso 1: cualquier DB responde a un reintento
        if found is not None:
            log.debug("submit %s key=%s: ya atendida por %s", op, key, found)
            return {"entry_id": found, "created": False}
        ca = self._current_ca()                              # paso 2
        if ca is None:
            raise unavailable("no_ca", "no hay coordinador con lease vigente")
        if ca != self.node_id:
            raise NotImplementedError(f"reenvío interno al CA {ca!r}")   # TODO(DB-9): reenvío al CA (Hito 3)
        entry, created = self._write(op, full, key)
        return {"entry_id": entry.entry_id, "created": created}

    # ------------------------------------------------------------------------------------------ CA
    def as_ca(self, op: str, payload: dict, *, key: str | None = None) -> WALEntry:
        """Parte del CA: admisión, escritura local con fsync, WALAppend a R0 y espera de la mayoría. Si la petición
        ya estaba atendida devuelve la entrada que la atendió."""
        return self._write(op, self._prepare(op, payload, key), key)[0]

    def _write(self, op: str, full: dict, key: str | None) -> tuple[WALEntry, bool]:
        with self._lock:                                     # serializa contador, vc, WAL y estado
            found = self._lookup(op, full, key)              # un reintento concurrente ya pudo escribirla
            if found is not None:
                return self._wal.get(found), False
            if self._current_ca() != self.node_id:                # sin lease vigente (o ya no somos el CA): no se escribe
                raise unavailable("no_ca", "esta DB no es el coordinador con lease vigente")
            r0 = frozenset(self._reachable()) | {self.node_id}   # R0 queda fijado aquí, en la admisión
            if len(r0) > 1:
                raise NotImplementedError("WALAppend a R0")      # TODO(DB-5, Hito 2): varias DBs
            counter = self._counter + 1
            vc = dict(self._vc)
            vc[self._own] = counter
            entry = WALEntry((self.node_id, self.incarnation, counter), self._term(), vc, op, full)
            self._wal.append(entry)                          # fsync antes de volver; si falla, no se consume nada
            self._counter, self._vc = counter, vc
            self._state.apply(entry)
            self._confirm(entry, r0)
            log.info("entrada %s %s confirmada (|R0|=%d, quorum=%d)", entry.entry_id, op, len(r0), quorum(len(r0)))
            return entry, True

    def _confirm(self, entry: WALEntry, r0: frozenset[str]) -> None:
        """Espera quorum(|R0|) confirmaciones. Con |R0| = 1 la copia local, ya escrita con fsync, es la mayoría."""
        if len(r0) > 1:
            raise NotImplementedError("espera de la mayoría de R0")      # TODO(DB-5, Hito 2)

    # ------------------------------------------------------------------------------------------ nodo de R0
    def on_wal_append(self, entry: WALEntry, r0: list[str]) -> bool:
        """Parte de un nodo de R0: rechaza si hay promesa vigente a otro CA; si no, escribe y confirma."""
        raise NotImplementedError   # TODO(DB-5, Hito 2)

    def observe(self, *entries: WALEntry) -> None:
        """Une al reloj de esta DB las entradas que le llegan de otras (sync, WALAppend): lo que cree a partir de
        ahora queda causalmente después de ellas. Idempotente."""
        with self._lock:
            for entry in entries:
                self._vc = vclock.merge(self._vc, entry.vc)

    # ------------------------------------------------------------------------------------------ utilidades
    def _prepare(self, op: str, payload: dict, key: str | None) -> dict:
        """Payload completo (con `key` y `at`) o ValueError si no es válido: una entrada inválida se guardaría pero
        no tendría efecto, y el cliente recibiría un 200 por nada."""
        full = dict(payload)
        if key is not None:
            if full.get("key") not in (None, key):
                raise ValueError("el payload trae una `key` distinta de la de la petición")
            full["key"] = key
        if full.get("at") is None:
            full["at"] = self._now_ms()
        problem = payload_error(op, full)
        if problem is not None:
            raise ValueError(f"payload inválido para {op}: {problem}")
        return full

    def _lookup(self, op: str, full: dict, key: str | None) -> EntryId | None:
        """entry_id de la entrada que ya atendió esta petición, None si es nueva; 409 si el id se reutiliza con otro
        contenido. Para altas la identidad es el id derivado (dataset_id / job_id); para el resto, `key`."""
        identity = key if key is not None else (full.get("dataset_id") if op == W.DATASET_CREATED else
                                                 full.get("job_id") if op == W.JOB_CREATED else None)
        if identity is None:
            return None
        found = self._state.request_entry(identity)
        if found is None:
            return None
        previous = self._wal.get(found)
        if previous is not None and (previous.op != op or _content(previous.payload) != _content(full)):
            raise conflict("request_id_reused", "client_request_id ya se usó con otro contenido")
        return found
