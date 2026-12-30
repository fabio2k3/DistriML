"""El registro de entradas (WAL): formato de una entrada y su almacenamiento en disco.

El WAL es un conjunto de entradas inmutables y es la única fuente de verdad: las tablas se derivan de él
(`state.py`). Una entrada ya confirmada nunca se modifica ni se borra.

Fichero `wal.csv` (solo anexado): una fila por entrada con las columnas
    leader_id, incarnation, counter, term, vc (JSON), op, payload (JSON), crc32 de la fila
Se hace `fsync` ANTES de confirmar la entrada a quien la espera.

Arranque: se leen las filas verificando el crc32. Una última fila truncada (escritura interrumpida) se
descarta: ninguna entrada ya confirmada puede estar en ese estado. Una fila inválida en medio del fichero se
trata como disco perdido: `load()` levanta `WALCorruptedError` y quien arranca el nodo (`DBNode`) decide
empezar con una incarnation nueva y entrar como JOINING; este módulo no toma esa decisión.

Detalles del formato:
  * Cada fila termina en "\\n" y el JSON se escribe sin caracteres no ASCII ni saltos de línea, de modo que una
    fila ocupa exactamente una línea del fichero.
  * El crc32 (8 dígitos hexadecimales) cubre los siete primeros campos de la fila.
  * `vc` se guarda como lista ordenada de [leader_id, incarnation, counter].
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import threading
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# Operaciones del WAL (las demás cosas —workers registrados, stats, reachable— no pasan por el WAL).
DATASET_CREATED = "DATASET_CREATED"
JOB_CREATED = "JOB_CREATED"
JOB_ASSIGNED = "JOB_ASSIGNED"
ATTEMPT_REVOKED = "ATTEMPT_REVOKED"
BATCH_CONFIRMED = "BATCH_CONFIRMED"
JOB_COMPLETED = "JOB_COMPLETED"
JOB_FAILED = "JOB_FAILED"
JOB_CANCELLED = "JOB_CANCELLED"
MEMBERSHIP_CHANGED = "MEMBERSHIP_CHANGED"
GAP_CLOSED = "GAP_CLOSED"
ARTIFACT_GC = "ARTIFACT_GC"
MODEL_VERSION_DELETED = "MODEL_VERSION_DELETED"
OPS = (DATASET_CREATED, JOB_CREATED, JOB_ASSIGNED, ATTEMPT_REVOKED, BATCH_CONFIRMED, JOB_COMPLETED,
       JOB_FAILED, JOB_CANCELLED, MEMBERSHIP_CHANGED, GAP_CLOSED, ARTIFACT_GC, MODEL_VERSION_DELETED)

EntryId = tuple[str, str, int]      # (leader_id, incarnation, counter)

log = logging.getLogger("distriml.db.wal")

_COLUMNS = 8                        # leader_id, incarnation, counter, term, vc, op, payload, crc32
_SEP = "\x1f"                       # separador de campos al calcular el crc32


# ---------------------------------------------------------------------------------------------- errores
class WALError(Exception):
    """Error del almacenamiento del WAL."""


class WALCorruptedError(WALError):
    """Una fila inválida en medio del fichero: el disco no es de fiar y el nodo debe tratarlo como perdido."""

    def __init__(self, path: Path, line: int, reason: str):
        super().__init__(f"{path}: fila {line} inválida en medio del WAL ({reason})")
        self.path = path
        self.line = line
        self.reason = reason


class WALConflictError(WALError):
    """Dos entradas distintas con el mismo entry_id: las entradas son inmutables, esto no puede ocurrir."""


# ---------------------------------------------------------------------------------------------- entrada
@dataclass(frozen=True)
class WALEntry:
    entry_id: EntryId
    term: int                       # mandato del coordinador que la creó (fencing dentro de una vista)
    vc: dict                        # reloj vectorial de la entrada (ver vclock.py)
    op: str
    payload: dict = field(default_factory=dict)

    # Forma para la red (cuerpos de PushPull y WALAppend, ver peer_protocol.py): solo tipos de JSON.
    def to_dict(self) -> dict:
        _validate(self)
        return {"entry_id": list(self.entry_id), "term": self.term, "vc": _vc_to_list(self.vc),
                "op": self.op, "payload": self.payload}

    @classmethod
    def from_dict(cls, d: dict) -> "WALEntry":
        """Reconstruye una entrada recibida de otro nodo; levanta ValueError si la forma no es válida."""
        try:
            leader_id, incarnation, counter = d["entry_id"]
            entry = cls(entry_id=(leader_id, incarnation, counter), term=d["term"],
                        vc=_vc_from_list(d["vc"]), op=d["op"], payload=d.get("payload", {}))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"entrada de WAL mal formada: {exc}") from exc
        _validate(entry)
        return entry


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_text(value, what: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} debe ser un texto no vacío")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{what} no puede contener saltos de línea")


def _validate(entry: WALEntry) -> None:
    """Comprueba que la entrada se puede guardar y recuperar sin pérdida. Levanta ValueError si no."""
    try:
        leader_id, incarnation, counter = entry.entry_id
    except (TypeError, ValueError) as exc:
        raise ValueError("entry_id debe ser (leader_id, incarnation, counter)") from exc
    _check_text(leader_id, "leader_id")
    _check_text(incarnation, "incarnation")
    if not _is_int(counter) or counter < 1:
        raise ValueError("counter debe ser un entero >= 1")
    if not _is_int(entry.term) or entry.term < 0:
        raise ValueError("term debe ser un entero >= 0")
    if entry.op not in OPS:
        raise ValueError(f"operación desconocida: {entry.op!r}")
    if not isinstance(entry.vc, dict):
        raise ValueError("vc debe ser un diccionario {(leader_id, incarnation): counter}")
    for key, value in entry.vc.items():
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, str) and k for k in key)):
            raise ValueError("las claves de vc deben ser (leader_id, incarnation)")
        if not _is_int(value) or value < 0:
            raise ValueError("los contadores de vc deben ser enteros >= 0")
    if not isinstance(entry.payload, dict):
        raise ValueError("payload debe ser un diccionario")


def _vc_to_list(vc: dict) -> list:
    return [[leader, inc, counter] for (leader, inc), counter in sorted(vc.items())]


def _vc_from_list(items) -> dict:
    out: dict = {}
    for leader, inc, counter in items:
        out[(leader, inc)] = counter
    return out


def _dumps(value) -> str:
    """JSON canónico en una sola línea y solo ASCII; rechaza NaN e infinitos."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True, allow_nan=False)


def _fields(entry: WALEntry) -> list[str]:
    """Los siete primeros campos de la fila (todo salvo el crc32), en forma canónica."""
    _validate(entry)
    leader_id, incarnation, counter = entry.entry_id
    try:
        vc_json = _dumps(_vc_to_list(entry.vc))
        payload_json = _dumps(entry.payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload o vc no se pueden guardar como JSON: {exc}") from exc
    return [leader_id, incarnation, str(counter), str(entry.term), vc_json, entry.op, payload_json]


def _crc(fields: list[str]) -> str:
    return f"{zlib.crc32(_SEP.join(fields).encode('utf-8')) & 0xFFFFFFFF:08x}"


def _encode_row(entry: WALEntry) -> tuple[bytes, list[str]]:
    fields = _fields(entry)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(fields + [_crc(fields)])
    return buf.getvalue().encode("utf-8"), fields


class _BadRow(Exception):
    pass


def _decode_row(line: bytes) -> tuple[WALEntry, list[str]]:
    """Interpreta una fila (sin el salto de línea final). Levanta _BadRow si no es válida."""
    try:
        text = line.decode("utf-8")
        rows = list(csv.reader([text], strict=True))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise _BadRow(f"no se puede leer: {exc}") from exc
    if len(rows) != 1 or len(rows[0]) != _COLUMNS:
        raise _BadRow("número de columnas incorrecto")
    fields, crc = rows[0][:-1], rows[0][-1]
    if _crc(fields) != crc:
        raise _BadRow("crc32 no coincide")
    leader_id, incarnation, counter, term, vc_json, op, payload_json = fields
    try:
        entry = WALEntry(entry_id=(leader_id, incarnation, int(counter)), term=int(term),
                         vc=_vc_from_list(json.loads(vc_json)), op=op, payload=json.loads(payload_json))
        _validate(entry)
    except (ValueError, TypeError) as exc:
        raise _BadRow(f"contenido inválido: {exc}") from exc
    if _fields(entry) != fields:
        raise _BadRow("la fila no está en forma canónica")
    return entry, fields


def _fsync_dir(directory: Path) -> None:
    """Hace durable la creación del fichero (mejor esfuerzo: no todos los sistemas permiten abrir directorios)."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------------------------- almacén
class WALStore:
    """Almacenamiento en disco del conjunto de entradas de este nodo.

    Seguro para varios hilos. Las entradas se guardan normalizadas (lo que se lee del disco es idéntico a lo que
    devuelve `entries()` antes de reiniciar). No se deben modificar los diccionarios `vc` ni `payload` de las
    entradas devueltas.

    El fichero se lee la primera vez que se usa el almacén (o al llamar a `load()`). Atributos informativos:
    `recovered_tail_bytes` = bytes de la última fila truncada que se descartaron en la última lectura.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.recovered_tail_bytes = 0
        self._lock = threading.RLock()
        self._loaded = False
        self._fd: int | None = None
        self._size = 0                              # bytes válidos en disco
        self._entries: dict[EntryId, WALEntry] = {}   # en orden de escritura
        self._fields: dict[EntryId, list[str]] = {}
        self._max_counter: dict[tuple[str, str], int] = {}
        self._subscribers: list = []

    def subscribe(self, callback) -> None:
        """Registra `callback(entry)`, que se llama con cada entrada NUEVA escrita con `append` (no con las que
        se leen del disco en `load`). Se ejecuta dentro del cierre del almacén: debe ser rápida y no escribir en él.
        Lo usa la sincronización para mantener su conjunto de entradas al día en O(1)."""
        with self._lock:
            self._subscribers.append(callback)

    # ------------------------------------------------------------------ lectura
    def load(self) -> list[WALEntry]:
        """Lee todas las entradas validando el crc32 (ver reglas de arranque arriba).

        Descarta (y recorta del fichero) una última fila truncada o inválida. Levanta `WALCorruptedError` si hay
        una fila inválida en medio. Se puede llamar varias veces: cada llamada vuelve a leer el disco."""
        with self._lock:
            self._close_fd()
            self._entries, self._fields, self._max_counter = {}, {}, {}
            self.recovered_tail_bytes = 0
            self._loaded = False
            try:
                data = self.path.read_bytes()
            except FileNotFoundError:
                data = b""
            lines = data.split(b"\n")
            tail = lines.pop()                      # b"" si el fichero acaba en salto de línea
            valid_len = 0
            for number, raw in enumerate(lines, start=1):
                last_bytes_of_file = number == len(lines) and not tail
                try:
                    entry, fields = _decode_row(raw)
                    self._remember(entry, fields, from_disk=True)
                except _BadRow as exc:
                    if last_bytes_of_file:
                        break                       # última fila completa pero inválida: escritura rota
                    raise WALCorruptedError(self.path, number, str(exc)) from exc
                except WALConflictError as exc:
                    raise WALCorruptedError(self.path, number, str(exc)) from exc
                valid_len += len(raw) + 1
            discarded = len(data) - valid_len
            if discarded:
                self.recovered_tail_bytes = discarded
                log.warning("WAL %s: se descartó una última fila truncada (%d bytes)", self.path, discarded)
                self._truncate(valid_len)
            self._size = valid_len
            self._loaded = True
            return list(self._entries.values())

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def contains(self, entry_id: EntryId) -> bool:
        with self._lock:
            self._ensure_loaded()
            return tuple(entry_id) in self._entries

    def get(self, entry_id: EntryId) -> WALEntry | None:
        with self._lock:
            self._ensure_loaded()
            return self._entries.get(tuple(entry_id))

    def entries(self) -> Iterator[WALEntry]:
        """Las entradas en el orden en que se escribieron en este nodo. Recorre una copia: se puede seguir
        escribiendo mientras se itera."""
        with self._lock:
            self._ensure_loaded()
            snapshot = list(self._entries.values())
        return iter(snapshot)

    def __len__(self) -> int:
        with self._lock:
            self._ensure_loaded()
            return len(self._entries)

    def max_counter(self, leader_id: str, incarnation: str) -> int:
        """Mayor counter propio ya escrito: tras reiniciar con disco intacto el coordinador continúa desde aquí.
        Devuelve 0 si no hay ninguna entrada de ese (leader_id, incarnation)."""
        with self._lock:
            self._ensure_loaded()
            return self._max_counter.get((leader_id, incarnation), 0)

    # ------------------------------------------------------------------ escritura
    def append(self, entry: WALEntry) -> bool:
        """Escribe la entrada y hace fsync antes de volver. Idempotente por entry_id.

        Devuelve True si se escribió y False si ya estaba (misma entrada). Si el entry_id existe con otro
        contenido levanta `WALConflictError`; si la entrada no es válida, `ValueError`. Si falla la escritura, la
        entrada no queda en el almacén."""
        row, fields = _encode_row(entry)            # valida antes de tocar el disco
        with self._lock:
            self._ensure_loaded()
            known = self._fields.get(entry.entry_id)
            if known is not None:
                if known != fields:
                    raise WALConflictError(f"el entry_id {entry.entry_id} ya existe con otro contenido")
                return False
            fd = self._open_fd()
            try:
                self._write_all(fd, row)
                os.fsync(fd)
            except BaseException:
                self._rollback(fd)
                raise
            self._size += len(row)
            stored = self._normalized(fields)
            self._remember(stored, fields)
            for callback in self._subscribers:
                callback(stored)
            return True

    def close(self) -> None:
        with self._lock:
            self._close_fd()

    # ------------------------------------------------------------------ interior
    @staticmethod
    def _normalized(fields: list[str]) -> WALEntry:
        leader_id, incarnation, counter, term, vc_json, op, payload_json = fields
        return WALEntry(entry_id=(leader_id, incarnation, int(counter)), term=int(term),
                        vc=_vc_from_list(json.loads(vc_json)), op=op, payload=json.loads(payload_json))

    def _remember(self, entry: WALEntry, fields: list[str], from_disk: bool = False) -> None:
        known = self._fields.get(entry.entry_id)
        if known is not None:
            if known != fields:
                raise WALConflictError(f"el entry_id {entry.entry_id} aparece con dos contenidos")
            if from_disk:
                return                              # fila repetida e idéntica: se ignora
        self._entries[entry.entry_id] = entry
        self._fields[entry.entry_id] = fields
        key = (entry.entry_id[0], entry.entry_id[1])
        if entry.entry_id[2] > self._max_counter.get(key, 0):
            self._max_counter[key] = entry.entry_id[2]

    def _open_fd(self) -> int:
        if self._fd is None:
            creating = not self.path.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            if creating:
                os.fsync(self._fd)
                _fsync_dir(self.path.parent)
        return self._fd

    def _close_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    @staticmethod
    def _write_all(fd: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]

    def _rollback(self, fd: int) -> None:
        """Una escritura falló a medias: se recorta lo que haya quedado para que el fichero siga siendo válido."""
        try:
            os.ftruncate(fd, self._size)
            os.fsync(fd)
        except OSError:
            # No se pudo dejar el fichero limpio: se fuerza una nueva lectura (que recortará la fila rota).
            log.error("WAL %s: no se pudo deshacer una escritura fallida", self.path)
            self._loaded = False
            self._close_fd()

    def _truncate(self, length: int) -> None:
        fd = os.open(self.path, os.O_WRONLY)
        try:
            os.ftruncate(fd, length)
            os.fsync(fd)
        finally:
            os.close(fd)
