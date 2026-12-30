"""Pruebas de db/wal.py (DB-1): formato, durabilidad, recuperación del arranque e idempotencia."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from distriml.db import wal as walmod
from distriml.db.wal import (JOB_ASSIGNED, JOB_CREATED, OPS, WALConflictError, WALCorruptedError, WALEntry,
                             WALStore)


def make(counter=1, leader="db-1", inc="i1", op=JOB_CREATED, payload=None, term=1, vc=None):
    return WALEntry(entry_id=(leader, inc, counter), term=term,
                    vc=vc if vc is not None else {(leader, inc): counter}, op=op,
                    payload={"n": counter} if payload is None else payload)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data" / "wal.csv"


def fill(path, n):
    store = WALStore(path)
    entries = [make(i) for i in range(1, n + 1)]
    for e in entries:
        store.append(e)
    store.close()
    return entries


# ------------------------------------------------------------------------------------------ lectura y escritura
def test_new_store_is_empty_and_creates_directories(path):
    store = WALStore(path)
    assert store.load() == []
    assert len(store) == 0 and list(store.entries()) == []
    assert store.max_counter("db-1", "i1") == 0
    assert not store.contains(("db-1", "i1", 1))
    store.append(make(1))
    assert path.exists()


def test_round_trip_preserves_entries_and_order(path):
    entries = fill(path, 25)
    reopened = WALStore(path)
    assert reopened.load() == entries
    assert list(reopened.entries()) == entries
    assert len(reopened) == 25


def test_round_trip_of_awkward_content(path):
    nasty = make(1, payload={"text": 'coma, "comillas" y\nsalto\r\nde línea', "uni": "ñandú ✓ \u2028",
                             "nested": {"a": [1, 2.5, None, True], "b": {"c": "d"}}, "empty": {}, "z": ""})
    store = WALStore(path)
    store.append(nasty)
    store.close()
    loaded = WALStore(path).load()
    assert loaded == [nasty]
    assert path.read_bytes().count(b"\n") == 1          # una fila = una línea


def test_vector_clock_keys_survive_as_tuples(path):
    vc = {("db-1", "i1"): 3, ("db-2", "i9"): 1, ("db-3", "i1"): 0}
    store = WALStore(path)
    store.append(make(3, vc=vc))
    store.close()
    (loaded,) = WALStore(path).load()
    assert loaded.vc == vc and all(isinstance(k, tuple) for k in loaded.vc)


def test_entries_before_and_after_restart_are_identical(path):
    """Lo que devuelve el almacén no depende de que se haya reiniciado (p. ej. las tuplas del payload)."""
    store = WALStore(path)
    store.append(make(1, payload={"pair": (1, 2)}))
    before = list(store.entries())
    store.close()
    assert WALStore(path).load() == before and before[0].payload == {"pair": [1, 2]}


def test_append_does_not_alias_the_callers_payload(path):
    payload = {"k": [1]}
    store = WALStore(path)
    store.append(make(1, payload=payload))
    payload["k"].append(2)
    assert list(store.entries())[0].payload == {"k": [1]}


def test_file_is_csv_with_expected_columns(path):
    store = WALStore(path)
    store.append(make(7, leader="db-2", inc="i3", op=JOB_ASSIGNED, term=4, payload={"x": 1}))
    store.close()
    import csv
    (row,) = csv.reader(path.read_text(encoding="utf-8").splitlines())
    assert row[:4] == ["db-2", "i3", "7", "4"]
    assert json.loads(row[4]) == [["db-2", "i3", 7]]
    assert row[5] == JOB_ASSIGNED and json.loads(row[6]) == {"x": 1}
    assert len(row[7]) == 8 and int(row[7], 16) >= 0


# ------------------------------------------------------------------------------------------ idempotencia
def test_append_is_idempotent(path):
    store = WALStore(path)
    e = make(1)
    assert store.append(e) is True
    size = path.stat().st_size
    assert store.append(e) is False
    assert store.append(make(1)) is False                # igual contenido, otro objeto
    assert path.stat().st_size == size and len(store) == 1


def test_same_id_with_different_content_is_a_conflict(path):
    store = WALStore(path)
    store.append(make(1, payload={"a": 1}))
    with pytest.raises(WALConflictError):
        store.append(make(1, payload={"a": 2}))
    assert len(store) == 1 and list(store.entries())[0].payload == {"a": 1}


def test_contains_get_and_max_counter(path):
    store = WALStore(path)
    for c in (1, 2, 5):
        store.append(make(c))
    store.append(make(9, inc="i2"))
    store.append(make(3, leader="db-2"))
    assert store.contains(("db-1", "i1", 5)) and not store.contains(("db-1", "i1", 3))
    assert store.get(("db-1", "i1", 2)).payload == {"n": 2} and store.get(("db-1", "i1", 4)) is None
    assert store.max_counter("db-1", "i1") == 5          # hay huecos: es el mayor, no la cuenta
    assert store.max_counter("db-1", "i2") == 9
    assert store.max_counter("db-2", "i1") == 3
    assert store.max_counter("db-9", "i1") == 0


def test_max_counter_is_recovered_after_restart(path):
    fill(path, 6)
    assert WALStore(path).max_counter("db-1", "i1") == 6


def test_entries_snapshot_is_safe_while_appending(path):
    store = WALStore(path)
    for c in range(1, 4):
        store.append(make(c))
    seen = []
    for e in store.entries():
        seen.append(e.entry_id[2])
        store.append(make(e.entry_id[2] + 100))
    assert seen == [1, 2, 3] and len(store) == 6


# ------------------------------------------------------------------------------------------ validación
@pytest.mark.parametrize("bad", [
    make(0), make(-1), make(1, term=-1), make(1, op="NO_SUCH_OP"), make(1, leader=""), make(1, inc=""),
    make(1, leader="a\nb"), make(1, inc="a\rb"), make(1, vc={"db-1": 1}), make(1, vc={("db-1", "i1"): -1}),
    make(1, payload={"x": float("nan")}), make(1, payload={"x": float("inf")}), make(1, payload={"x": object()}),
    WALEntry(("db-1", "i1", True), 1, {}, JOB_CREATED, {}),
])
def test_invalid_entries_are_rejected_and_leave_no_trace(path, bad):
    store = WALStore(path)
    with pytest.raises(ValueError):
        store.append(bad)
    assert len(store) == 0 and (not path.exists() or path.stat().st_size == 0)


def test_all_ops_are_accepted(path):
    store = WALStore(path)
    for i, op in enumerate(OPS, start=1):
        store.append(make(i, op=op))
    assert [e.op for e in WALStore(path).load()] == list(OPS)


# ------------------------------------------------------------------------------------------ forma de red
def test_dict_round_trip():
    e = make(4, payload={"a": [1, 2]}, vc={("db-1", "i1"): 4, ("db-2", "i1"): 2})
    d = e.to_dict()
    json.dumps(d)                                        # solo tipos de JSON
    assert WALEntry.from_dict(json.loads(json.dumps(d))) == e


@pytest.mark.parametrize("bad", [{}, {"entry_id": ["a", "b"]}, None, "x",
                                 {"entry_id": ["a", "b", 1], "term": 1, "vc": [["a"]], "op": JOB_CREATED},
                                 {"entry_id": ["a", "b", 0], "term": 1, "vc": [], "op": JOB_CREATED},
                                 {"entry_id": ["a", "b", 1], "term": 1, "vc": [], "op": "NOPE"}])
def test_from_dict_rejects_malformed_input(bad):
    with pytest.raises(ValueError):
        WALEntry.from_dict(bad)


# ------------------------------------------------------------------------------------------ durabilidad
def test_fsync_happens_after_the_row_is_written_and_before_append_returns(path, monkeypatch):
    store = WALStore(path)
    store.append(make(1))                               # crea el fichero (su propio fsync no cuenta)
    calls = []
    real_fsync = os.fsync

    def spy(fd):
        calls.append(path.stat().st_size)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    store.append(make(2))
    assert len(calls) == 1
    assert calls[0] == path.stat().st_size and calls[0] > 0   # la fila ya estaba escrita cuando se hizo fsync
    assert len(path.read_bytes().splitlines()) == 2


def test_failed_fsync_leaves_no_entry_and_no_garbage(path, monkeypatch):
    store = WALStore(path)
    store.append(make(1))
    good_size = path.stat().st_size
    real_fsync = os.fsync
    state = {"fail": True}

    def flaky(fd):
        if state["fail"]:
            state["fail"] = False
            raise OSError("disco lleno")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", flaky)
    with pytest.raises(OSError):
        store.append(make(2))
    assert not store.contains(("db-1", "i1", 2)) and len(store) == 1
    assert path.stat().st_size == good_size              # la fila a medias se deshizo
    store.append(make(2))                                # y se puede volver a intentar
    assert [e.entry_id[2] for e in WALStore(path).load()] == [1, 2]


def test_failed_write_is_rolled_back(path, monkeypatch):
    store = WALStore(path)
    store.append(make(1))
    real_write = os.write
    state = {"fail": True}

    def half_write(fd, data):
        if state["fail"]:
            state["fail"] = False
            real_write(fd, bytes(data)[:7])              # escribe solo parte de la fila y falla
            raise OSError("fallo a mitad de escritura")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", half_write)
    with pytest.raises(OSError):
        store.append(make(2))
    monkeypatch.undo()
    store.append(make(3))
    assert [e.entry_id[2] for e in WALStore(path).load()] == [1, 3]


# ------------------------------------------------------------------------------------------ arranque tras un fallo
def test_truncated_last_row_is_discarded_at_every_cut_point(path):
    """Se corta la última fila en CADA byte posible: nunca se pierde una entrada anterior ni se acepta la rota."""
    entries = fill(path, 3)
    data = path.read_bytes()
    last_start = data.rstrip(b"\n").rfind(b"\n") + 1
    for cut in range(last_start, len(data)):             # desde 0 bytes de la fila hasta todo menos el "\n"
        path.write_bytes(data[:cut])
        store = WALStore(path)
        loaded = store.load()
        assert loaded == entries[:2], f"corte en el byte {cut}"
        assert store.recovered_tail_bytes == cut - last_start
        assert path.stat().st_size == last_start          # el fichero quedó recortado
        store.close()


def test_store_is_usable_after_recovering_a_truncated_tail(path):
    entries = fill(path, 3)
    data = path.read_bytes()
    path.write_bytes(data[:-10])
    store = WALStore(path)
    assert store.load() == entries[:2]
    store.append(make(3, payload={"n": "otra"}))         # no se pega a los restos de la fila rota
    store.close()
    reloaded = WALStore(path).load()
    assert [e.entry_id[2] for e in reloaded] == [1, 2, 3] and reloaded[2].payload == {"n": "otra"}


def test_complete_but_invalid_last_row_is_discarded(path):
    entries = fill(path, 3)
    lines = path.read_bytes().splitlines(keepends=True)
    lines[-1] = lines[-1][:-10] + b"0000000\n"             # fila completa con el crc estropeado
    path.write_bytes(b"".join(lines))
    store = WALStore(path)
    assert store.load() == entries[:2] and store.recovered_tail_bytes == len(lines[-1])


def test_garbage_only_file_is_treated_as_empty(path):
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x00\x00\x00 basura sin salto de linea")
    store = WALStore(path)
    assert store.load() == [] and path.stat().st_size == 0


def test_invalid_row_in_the_middle_means_lost_disk(path):
    fill(path, 4)
    lines = path.read_bytes().splitlines(keepends=True)
    lines[1] = lines[1].replace(b'"n\\":2', b'"n\\":9').replace(b'{""n"":2}', b'{""n"":9}')
    path.write_bytes(b"".join(lines))
    store = WALStore(path)
    with pytest.raises(WALCorruptedError) as info:
        store.load()
    assert info.value.line == 2 and "crc32" in info.value.reason


def test_a_flipped_bit_anywhere_in_a_middle_row_is_detected(path):
    fill(path, 3)
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    start = len(lines[0])
    for offset in range(len(lines[1]) - 1):               # todos los bytes de la fila 2 salvo el salto de línea
        mutated = bytearray(original)
        mutated[start + offset] ^= 0x01
        path.write_bytes(bytes(mutated))
        with pytest.raises(WALCorruptedError):
            WALStore(path).load()


def test_garbage_row_followed_by_a_truncated_tail_is_corruption(path):
    fill(path, 2)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"esto no es una fila\n" + lines[1][:5])
    with pytest.raises(WALCorruptedError):
        WALStore(path).load()


def test_blank_line_in_the_middle_is_corruption(path):
    fill(path, 3)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"\n" + lines[1] + lines[2])
    with pytest.raises(WALCorruptedError):
        WALStore(path).load()


def test_duplicate_identical_rows_are_ignored_but_conflicting_ones_are_corruption(path):
    fill(path, 2)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + lines[1] + lines[1])
    assert len(WALStore(path).load()) == 2
    other = WALStore(path.with_name("other.csv"))
    other.append(make(2, payload={"n": "distinto"}))
    other.close()
    other_row = path.with_name("other.csv").read_bytes()
    path.write_bytes(lines[0] + lines[1] + other_row)
    with pytest.raises(WALCorruptedError):
        WALStore(path).load()


def test_load_can_be_repeated_and_sees_the_disk(path):
    store = WALStore(path)
    store.append(make(1))
    assert len(store.load()) == 1
    other = WALStore(path)
    other.append(make(2))
    other.close()
    assert len(store.load()) == 2
    store.append(make(3))
    assert [e.entry_id[2] for e in WALStore(path).load()] == [1, 2, 3]


def test_appends_survive_close_and_reopen_many_times(path):
    for c in range(1, 8):
        store = WALStore(path)
        store.append(make(c))
        store.close()
    assert [e.entry_id[2] for e in WALStore(path).load()] == list(range(1, 8))


# ------------------------------------------------------------------------------------------ concurrencia
def test_concurrent_appends_from_many_threads(path):
    store = WALStore(path)
    errors = []

    def worker(t):
        try:
            for i in range(1, 41):
                store.append(make(i, leader=f"db-{t}"))
                store.append(make(i, leader=f"db-{t}"))      # reintento duplicado
        except Exception as exc:                             # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(store) == 8 * 40
    store.close()
    loaded = WALStore(path).load()
    assert len(loaded) == 320 and len({e.entry_id for e in loaded}) == 320
    for t in range(8):
        assert WALStore(path).max_counter(f"db-{t}", "i1") == 40


# ------------------------------------------------------------------------------------------ proceso que muere
CHILD = textwrap.dedent("""
    import sys
    from distriml.db.wal import WALEntry, WALStore, JOB_CREATED
    store = WALStore(sys.argv[1])
    i = 0
    while True:
        i += 1
        store.append(WALEntry(("db-1", "i1", i), 1, {("db-1", "i1"): i}, JOB_CREATED, {"pad": "x" * 2000, "i": i}))
        print(i, flush=True)             # solo se imprime DESPUÉS de que append haya vuelto (fsync hecho)
""")


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requiere SIGKILL")
def test_every_acknowledged_entry_survives_kill_9(path):
    root = Path(__file__).resolve().parent.parent
    for _ in range(3):
        proc = subprocess.Popen([sys.executable, "-c", CHILD, str(path)], stdout=subprocess.PIPE, text=True,
                                env={**os.environ, "PYTHONPATH": str(root)})
        acknowledged = 0
        try:
            while acknowledged < 40:
                line = proc.stdout.readline()
                assert line, "el proceso hijo terminó antes de tiempo"
                acknowledged = int(line)
        finally:
            proc.send_signal(signal.SIGKILL)
            proc.wait()
        loaded = WALStore(path).load()
        counters = [e.entry_id[2] for e in loaded]
        assert counters == list(range(1, len(counters) + 1))      # sin huecos ni filas a medias
        assert len(counters) >= acknowledged
        path.unlink()


def test_module_still_exposes_the_operation_names():
    assert walmod.GAP_CLOSED in OPS and len(set(OPS)) == len(OPS) == 12 and walmod.MODEL_VERSION_DELETED in OPS
