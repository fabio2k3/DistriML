"""Sincronización entre DBs (reparación y convergencia).

Cada t_sync todas las DBs intercambian lo que les falta. Es el camino de reparación (el WALAppend inmediato del CA
es el camino rápido). Todas las tablas se comparten implícitamente porque cada DB las deriva del mismo conjunto de
entradas.

Ronda con cada par (la inicia quien manda el Digest):
  1. POST /peer/digest {Digest}: la otra DB registra que nos vio (`on_seen`), mezcla `stats_delta` y responde
     "ack" si su root_hash coincide con el nuestro (estado estable: casi cero bytes) o "need" si difiere.
  2. Si "need" (o cada `force_every` rondas aunque coincidan, por si el hash no basta): POST /peer/summary con
     nuestro Summary; la respuesta es el suyo.
  3. Con los dos Summary calculamos lo que le falta a la otra DB y se lo mandamos en POST /peer/pushpull, por
     lotes ordenados por (leader_id, incarnation, counter). Cada respuesta trae, a su vez, un lote de lo que nos
     falta a nosotros (calculado con el Summary que va en la petición).
  4. Al recibir entradas: validar, escribir con fsync, unir al estado y al conjunto, avanzar el reloj vectorial.
  5. Sin respuesta durante t_fail => FAILED: es un estado derivado local (membership.py), no se escribe.

`root_hash` = hash de CONJUNTO de las entradas conocidas: suma módulo 2^256 de SHA-256(entry_id). Se actualiza en
O(1) al añadir una entrada y no depende del orden.

Watermark por (leader_id, incarnation) = mayor counter contiguo aplicado; solo se guardan los huecos. Los rangos
cerrados por GAP_CLOSED cuentan como cubiertos. Un hueco que persiste más de t_gap lo detecta `GapWatch`; cerrarlo
(escribir GAP_CLOSED) es del CA y de la membership (Hito 4: solo si esa incarnation ya no puede reaparecer).

Un nodo en JOINING recibe el WAL completo (esta versión no compacta): son las mismas rondas, solo que con más lotes.

Nada de red ni de reloj de pared aquí dentro: el transporte, los pares y el reloj se inyectan.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Callable

from distriml.common.errors import ContractError, bad_request
from distriml.common.log import get_logger
from distriml.common.transport import TransportError
from distriml.db import wal as W
from distriml.db.peer_protocol import Digest, DigestReply, PushPull, PushPullReply, Summary
from distriml.db.wal import EntryId, WALConflictError, WALEntry

log = get_logger("db.sync")

_MOD = 1 << 256
Key = tuple[str, str]                    # (leader_id, incarnation)


def entry_hash(entry_id: tuple[str, str, int]) -> int:
    """SHA-256 del entry_id (codificado de forma canónica) como entero de 256 bits."""
    leader, incarnation, counter = entry_id
    return int.from_bytes(hashlib.sha256(json.dumps([leader, incarnation, counter]).encode()).digest(), "big")


def key_text(key: Key) -> str:
    return f"{key[0]}/{key[1]}"


def key_from_text(text: str) -> Key:
    leader, _, incarnation = text.rpartition("/")
    return leader, incarnation


def _subtract(lo: int, hi: int, closed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """El rango [lo, hi] sin las partes cubiertas por `closed`."""
    out, cursor = [], lo
    for a, b in sorted(closed):
        if b < cursor or a > hi:
            continue
        if a > cursor:
            out.append((cursor, a - 1))
        cursor = max(cursor, b + 1)
    if cursor <= hi:
        out.append((cursor, hi))
    return out


class EntrySet:
    """Conjunto de entradas conocidas con su root_hash y su watermark. No guarda las entradas, solo sus ids: las
    entradas están en el WAL."""

    def __init__(self, entries=()):
        self._lock = threading.RLock()
        self._hash = 0
        self._count = 0
        self._present: dict[Key, set[int]] = {}
        self._watermark: dict[Key, int] = {}
        self._closed: dict[Key, list[tuple[int, int]]] = {}
        for entry in entries:
            self.add(entry)

    def add(self, entry: WALEntry) -> bool:
        """True si la entrada era nueva."""
        leader, incarnation, counter = entry.entry_id
        key = (leader, incarnation)
        with self._lock:
            present = self._present.setdefault(key, set())
            self._watermark.setdefault(key, 0)
            if counter in present:
                return False
            present.add(counter)
            self._hash = (self._hash + entry_hash(entry.entry_id)) % _MOD
            self._count += 1
            if entry.op == W.GAP_CLOSED:
                p = entry.payload
                target = (p["leader_id"], p["incarnation"])
                self._present.setdefault(target, set())
                self._watermark.setdefault(target, 0)
                self._closed.setdefault(target, []).append((p["from_counter"], p["to_counter"]))
                self._advance(target)
            self._advance(key)
            return True

    def _advance(self, key: Key) -> None:
        """Sube el watermark mientras el siguiente counter esté presente o cerrado."""
        present, closed = self._present[key], self._closed.get(key, ())
        wm = self._watermark[key]
        moved = True
        while moved:
            moved = False
            if wm + 1 in present:
                wm += 1
                moved = True
            for a, b in closed:
                if a <= wm + 1 <= b:
                    wm = b
                    moved = True
        self._watermark[key] = wm

    def __len__(self) -> int:
        with self._lock:
            return self._count

    def __contains__(self, entry_id) -> bool:
        with self._lock:
            return entry_id[2] in self._present.get((entry_id[0], entry_id[1]), ())

    def root_hash(self) -> int:
        with self._lock:
            return self._hash

    def root_hex(self) -> str:
        return f"{self.root_hash():064x}"

    def summary(self) -> dict:
        """{"watermark": {"leader/inc": n}, "gaps": {"leader/inc": [counters presentes por encima del watermark]}}"""
        with self._lock:
            wm = {key_text(k): v for k, v in sorted(self._watermark.items())}
            gaps = {}
            for key, present in sorted(self._present.items()):
                above = sorted(c for c in present if c > self._watermark[key])
                if above:
                    gaps[key_text(key)] = above
            return {"watermark": wm, "gaps": gaps}

    def missing_for(self, other_summary: dict) -> list[EntryId]:
        """Ids de las entradas que tengo y la otra DB no, según su summary, ordenados por
        (leader_id, incarnation, counter)."""
        other_wm = {key_from_text(k): v for k, v in other_summary.get("watermark", {}).items()}
        other_gaps = {key_from_text(k): set(v) for k, v in other_summary.get("gaps", {}).items()}
        out: list[EntryId] = []
        with self._lock:
            for key in sorted(self._present):
                wm, gaps = other_wm.get(key, 0), other_gaps.get(key, ())
                for counter in sorted(self._present[key]):
                    if counter > wm and counter not in gaps:
                        out.append((key[0], key[1], counter))
        return out

    def gaps(self) -> dict[Key, list[tuple[int, int]]]:
        """Rangos de counter que faltan por debajo del mayor counter conocido de cada (leader_id, incarnation),
        sin contar los cerrados por GAP_CLOSED. Vacío si no hay huecos."""
        out: dict[Key, list[tuple[int, int]]] = {}
        with self._lock:
            for key, present in self._present.items():
                above = sorted(c for c in present if c > self._watermark[key])
                cursor, missing = self._watermark[key] + 1, []
                for c in above:
                    if c > cursor:
                        missing.extend(_subtract(cursor, c - 1, self._closed.get(key, [])))
                    cursor = c + 1
                if missing:
                    out[key] = missing
        return out


class GapWatch:
    """Cuánto lleva abierto cada hueco. Un hueco que persiste más de `t_gap_ms` es candidato a GAP_CLOSED (lo decide
    el CA en el Hito 4: además la incarnation no debe poder reaparecer)."""

    def __init__(self, clock: Callable[[], int]):
        self._clock = clock
        self._since: dict[tuple[Key, int, int], int] = {}

    def observe(self, gaps: dict[Key, list[tuple[int, int]]]) -> None:
        now = self._clock()
        current = {(k, lo, hi) for k, ranges in gaps.items() for lo, hi in ranges}
        self._since = {g: self._since.get(g, now) for g in current}

    def stale(self, t_gap_ms: int) -> list[tuple[Key, int, int]]:
        """(key, desde, hasta) de los huecos abiertos hace más de t_gap_ms."""
        now = self._clock()
        return sorted(g for g, since in self._since.items() if now - since > t_gap_ms)


class SyncService:
    """Parte pasiva de la sincronización (lo que sirven /peer/digest, /peer/summary y /peer/pushpull) y la
    escritura de las entradas recibidas."""

    def __init__(self, node_id: str, incarnation: str, wal, state, entries: EntrySet, *,
                 observe: Callable[..., None] | None = None, term: Callable[[], int] = lambda: 0,
                 ca_address: Callable[[], str | None] = lambda: None,
                 on_seen: Callable[[str, str], None] | None = None,
                 stats_delta: Callable[[], dict] | None = None, merge_stats: Callable[[dict], None] | None = None,
                 batch_size: int = 200):
        self.node_id, self.incarnation = node_id, incarnation
        self.wal, self.state, self.entries = wal, state, entries
        self._observe, self._term, self._ca_address = observe, term, ca_address
        self._on_seen, self._stats_delta, self._merge_stats = on_seen, stats_delta, merge_stats
        self.batch_size = batch_size
        self._ingest_lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ salida
    def digest(self) -> Digest:
        return Digest(self.node_id, self.incarnation, self._term(), self.entries.root_hex(), self._ca_address(),
                      self._stats_delta() if self._stats_delta else {})

    def batch_for(self, summary: dict) -> tuple[list[dict], bool]:
        """Primer lote de lo que le falta a quien mandó `summary` y si quedan más."""
        ids = self.entries.missing_for(summary)
        batch = []
        for entry_id in ids[:self.batch_size]:
            entry = self.wal.get(entry_id)
            if entry is not None:
                batch.append(entry.to_dict())
        return batch, len(ids) > self.batch_size

    # ------------------------------------------------------------------------------------------ entrada
    def ingest(self, raw_entries: list[dict]) -> int:
        """Valida y escribe (con fsync) las entradas que aún no se tienen, y las une al estado y al reloj vectorial.
        Una entrada inválida o que contradice a otra con el mismo id se descarta y se registra; no impide guardar
        las demás. Devuelve cuántas eran nuevas."""
        new = 0
        with self._ingest_lock:
            for raw in raw_entries:
                try:
                    entry = WALEntry.from_dict(raw)
                    if not self.wal.append(entry):
                        continue
                except (ValueError, KeyError, TypeError) as exc:
                    log.error("entrada recibida inválida, se descarta: %s", exc)
                    continue
                except WALConflictError as exc:
                    log.error("entrada recibida en conflicto con una conocida, se descarta: %s", exc)
                    continue
                self.state.apply(entry)
                if self._observe:
                    self._observe(entry)
                new += 1
        return new

    def handle_digest(self, body: dict) -> dict:
        d = _parse(Digest, body)
        if d.node_id == self.node_id:
            raise bad_request("self_digest", "un digest de esta misma DB")
        if self._on_seen:
            self._on_seen(d.node_id, d.incarnation)
        if d.stats_delta and self._merge_stats:
            self._merge_stats(d.stats_delta)
        result = "ack" if d.root_hash == self.entries.root_hex() else "need"
        return _dump(DigestReply(result, self.node_id, self.incarnation, self._term(), self.entries.root_hex(),
                                 self._ca_address(), self._stats_delta() if self._stats_delta else {}))

    def handle_summary(self, body: dict) -> dict:
        _parse(Summary, body)
        return _dump(Summary(**self.entries.summary()))

    def handle_pushpull(self, body: dict) -> dict:
        req = _parse(PushPull, body)
        if not isinstance(req.entries, list):
            raise bad_request("invalid_request", "entries debe ser una lista")
        got = self.ingest(req.entries)
        batch, more = self.batch_for(req.summary or {})
        if got or batch:
            log.info("pushpull: recibidas %d nuevas de %d, devueltas %d", got, len(req.entries), len(batch))
        return _dump(PushPullReply(batch, more))


def _parse(cls, body):
    fields = cls.__dataclass_fields__
    if not isinstance(body, dict):
        raise bad_request("invalid_request", "el cuerpo debe ser un objeto")
    required = {n for n, f in fields.items() if f.default is f.default_factory is __import__("dataclasses").MISSING}
    missing = required - body.keys()
    if missing:
        raise bad_request("invalid_request", f"faltan campos: {sorted(missing)}")
    try:
        return cls(**{k: v for k, v in body.items() if k in fields})
    except TypeError as exc:
        raise bad_request("invalid_request", str(exc)) from None


def _dump(obj) -> dict:
    import dataclasses
    return dataclasses.asdict(obj)


class SyncLoop:
    """Parte activa: cada t_sync arranca una ronda con cada par."""

    def __init__(self, service: SyncService, peers: Callable[[], list], transport, *,
                 clock: Callable[[], int] | None = None, t_sync_ms: int = 2_000, force_every: int = 10,
                 max_batches: int = 50, timeout_s: float | None = None,
                 on_seen: Callable[[str, str], None] | None = None,
                 on_unreachable: Callable[[object], None] | None = None,
                 after_round: Callable[[], None] | None = None, gap_watch: GapWatch | None = None):
        """`peers()` devuelve los NodeInfo de las demás DBs (node_id, incarnation, address)."""
        self.service, self._peers, self._transport = service, peers, transport
        self._clock = clock or (lambda: int(time.monotonic() * 1000))
        self.t_sync_ms, self.force_every, self.max_batches = t_sync_ms, force_every, max_batches
        self._timeout_s = timeout_s
        self._on_seen, self._on_unreachable, self._after_round = on_seen, on_unreachable, after_round
        self.gap_watch = gap_watch or GapWatch(self._clock)
        self.rounds = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.t_sync_ms / 1000):
            try:
                self.round()
            except Exception:                                   # una ronda fallida no debe parar el bucle
                log.exception("falló una ronda de sync")

    def round(self) -> dict[str, str]:
        """Una ronda completa con todos los pares; separada del bucle para probarla sin hilos ni tiempo. Devuelve
        el resultado por par: "ack" (iguales), "synced" (se intercambiaron entradas), "unreachable" o "error"."""
        self.rounds += 1
        forced = self.rounds % self.force_every == 0
        outcome: dict[str, str] = {}
        for peer in self._peers():
            if peer.node_id == self.service.node_id:
                continue
            try:
                outcome[peer.node_id] = self._with(peer, forced)
            except TransportError:
                outcome[peer.node_id] = "unreachable"
                if self._on_unreachable:
                    self._on_unreachable(peer)
            except ContractError as exc:
                log.warning("%s rechazó la sincronización: %s", peer.node_id, exc.reason)
                outcome[peer.node_id] = "error"
        self.gap_watch.observe(self.service.entries.gaps())
        if self._after_round:
            self._after_round()
        return outcome

    def _post(self, peer, path: str, body: dict) -> dict:
        return self._transport.post_json(peer.address, path, body, self._timeout_s)

    def _with(self, peer, forced: bool) -> str:
        from distriml.common import routes
        svc = self.service
        reply = self._post(peer, routes.PEER_DIGEST, _dump(svc.digest()))
        if reply.get("node_id") != peer.node_id:
            log.warning("la dirección %s respondió como %s, no como %s: se ignora", peer.address,
                        reply.get("node_id"), peer.node_id)
            return "error"
        if self._on_seen:
            self._on_seen(reply["node_id"], reply["incarnation"])
        if svc._merge_stats and reply.get("stats_delta"):
            svc._merge_stats(reply["stats_delta"])
        if reply.get("result") == "ack" and not forced:
            return "ack"
        theirs = self._post(peer, routes.PEER_SUMMARY, _dump(Summary(**svc.entries.summary())))
        push = svc.entries.missing_for(theirs)
        exchanged, i = 0, 0
        for _ in range(self.max_batches):
            ids = push[i:i + svc.batch_size]
            i += len(ids)
            batch = [e.to_dict() for e in (svc.wal.get(x) for x in ids) if e is not None]
            answer = self._post(peer, routes.PEER_PUSHPULL,
                                _dump(PushPull(batch, svc.entries.summary())))
            exchanged += len(batch) + svc.ingest(answer.get("entries", []))
            if i >= len(push) and not answer.get("more"):
                break
        if exchanged:
            log.info("sync con %s: %d entradas intercambiadas", peer.node_id, exchanged)
        return "synced" if exchanged else ("ack" if reply.get("result") == "ack" else "synced")
